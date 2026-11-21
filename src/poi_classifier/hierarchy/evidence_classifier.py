"""Multi-evidence, confidence-gated hybrid taxonomy induction and POI classification."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import re
from typing import TYPE_CHECKING
from urllib.parse import urlparse

if TYPE_CHECKING:
    from poi_classifier.hierarchy.semantic_fallback import (
        SemanticFallbackMatcher,
        SemanticMatch,
    )

from poi_classifier.candidate_extraction.morphological_phrases import (
    normalize_token,
)
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.cue_graph import EmpiricalBayesCueCalibrator
from poi_classifier.domain.turkish_morphosyntax import (
    CompoundNPAndContextResolver,
    DEFAULT_TURKISH_MORPHOSYNTAX,
    build_default_morphosyntax_resolver,
)
from poi_classifier.domain.turkish_nlp import (
    NOISE_TOKENS,
    detect_venue_idioms,
    extract_agentive_stem,
    is_noise_candidate_label,
)
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.models import POI
from poi_classifier.taxonomy import (
    POICategoryAssignment,
    Taxonomy,
    TaxonomyEdge,
    TaxonomyNode,
)
from poi_classifier.text import normalize_label

_RICH_ATTRIBUTE_WEIGHTS: dict[str, float] = {
    "menu": 0.88,
    "specialties": 0.88,
    "brand": 0.84,
    "products": 0.84,
    "services": 0.84,
    "tags": 0.80,
    "description": 0.80,
    "summary": 0.80,
    "about": 0.80,
    "wikipedia": 0.82,
    "website": 0.76,
    "reviews": 0.72,
    "amenities": 0.72,
    "operator": 0.66,
}
_NAME_ONLY_STRUCTURAL_CONCEPTS: frozenset[str] = frozenset(
    {"transport.roads", "lodging.residential", "public.settlements.villages"}
)
_URL_STOP_TOKENS: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "www",
        "com",
        "net",
        "org",
        "tr",
        "edu",
        "gov",
        "bel",
        "pol",
        "k12",
        "info",
        "biz",
        "co",
        "io",
        "html",
        "htm",
        "php",
        "aspx",
        "jsp",
        "index",
        "home",
        "default",
        "en",
        "de",
        "ru",
        "fr",
        "page",
        "pages",
        "site",
        "web",
        "iletisim",
        "hakkimizda",
        "kurumsal",
        "anasayfa",
        "sayfalar",
        "subeler",
        "contact",
        "about",
        "facebook",
        "instagram",
        "twitter",
        "youtube",
        "linkedin",
        "tiktok",
        "google",
        "maps",
        "booking",
        "tripadvisor",
        "foursquare",
        "yelp",
    }
)
_TURKIYE_TLD_RULES: tuple[tuple[str, str, float, str, str | None], ...] = (
    (
        ".edu.tr",
        "education.higher.universities",
        0.78,
        "Turkish university domain suffix '.edu.tr'",
        None,
    ),
    (
        ".k12.tr",
        "education.schools",
        0.78,
        "Turkish K-12 school domain suffix '.k12.tr'",
        None,
    ),
    (
        ".pol.tr",
        "public.services.police",
        0.76,
        "Turkish police domain suffix '.pol.tr'",
        None,
    ),
    (
        ".bel.tr",
        "public.local_gov.municipalities",
        0.62,
        "Turkish municipality domain suffix '.bel.tr'",
        "aux:governance",
    ),
    (
        ".gov.tr",
        "public",
        0.58,
        "Turkish government domain suffix '.gov.tr'",
        "aux:governance",
    ),
)
_WIKI_LANG_PREFIX_RE = re.compile(r"^[a-z]{2,3}:", re.IGNORECASE)
_ASCII_FOLD_MAP = str.maketrans(
    {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"}
)
_ADDRESS_HEAD_FOLD_TOKENS: frozenset[str] = frozenset(
    {
        "apartman",
        "apt",
        "site",
        "mahalle",
        "mah",
        "sokak",
        "sk",
        "cadde",
        "cad",
        "bulvar",
        "koy",
        "blok",
    }
)
_RIGHT_HEAD_ONLY_CONCEPTS: frozenset[str] = frozenset({"transport.roads"})
_MODIFIER_POLYSEMOUS_FOLD_TOKENS: frozenset[str] = frozenset(
    {
        "konak",
        "hisar",
        "altin",
        "adliye",
        "saray",
        "kale",
        "yildiz",
        "deniz",
        "gunes",
        "izban",
        "durak",
        "iskele",
        "marina",
        "moda",
    }
)


@dataclass(frozen=True)
class EvidenceSignal:
    """One traceable piece of evidence linking a POI field to an ontology concept."""

    field: str
    source: str | None
    matched_text: str
    concept_id: str
    weight: float
    reason: str
    cue_group: str | None = None


@dataclass(frozen=True)
class POIClassificationDecision:
    """Calibrated hierarchical assignment for a single POI with stopping trace."""

    poi_id: str
    poi_name: str | None
    category_id: str
    category_path: tuple[str, ...]
    confidence: float
    stopping_reason: str
    evidence: tuple[EvidenceSignal, ...]


@dataclass(frozen=True)
class _CompiledKeyword:
    exact_tokens: tuple[str, ...]
    stem_tokens: tuple[str, ...]
    fold_stem_tokens: tuple[str, ...]
    allow_ascii_fold: bool


@dataclass(frozen=True)
class _CompiledConcept:
    spec: OntologyConceptSpec
    name_keywords: tuple[_CompiledKeyword, ...]
    attr_keywords: tuple[_CompiledKeyword, ...]
    agentive_stems: frozenset[str]
    agentive_fold_stems: frozenset[str]


class KnowledgeGuidedHybridInducer:
    """Türkiye-specific multi-evidence taxonomy builder and calibrated classifier.

    Combines a Türkiye backbone ontology, Turkish morphological/idiom analysis,
    multi-source attribute fusion (e.g., scraped menus, descriptions, reviews),
    and confidence-gated top-down traversal (*Non-Mandatory Leaf-Node
    Prediction*, Silla & Freitas 2011):
      - When a POI has sparse evidence (e.g. only ``"Hasan'ın Yeri"``),
        classification stops safely at ``Yeme & İçme > Restoranlar``.
      - When richer observations (e.g. a hamsi-dominant ``menu``) are present,
        multi-source fusion lifts subtype confidence and routes the POI into
        ``Yeme & İçme > Restoranlar > Balık Restoranları > Hamsici``.
    """

    def __init__(
        self,
        *,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        prune_empty_branches: bool = True,
        min_dynamic_support: int | None = 3,
        allow_unverified_cuisine: bool = False,
        secondary_branch_ratio: float = 0.72,
        calibrate_cues: bool = True,
        semantic_fallback: "SemanticFallbackMatcher | None" = None,
        use_morphosyntax_resolver: bool = True,
    ) -> None:
        if not specs:
            raise ValueError("Ontology specs must not be empty.")
        if min_dynamic_support is not None and min_dynamic_support < 2:
            raise ValueError("min_dynamic_support must be at least 2 or None.")
        if not 0.0 < secondary_branch_ratio <= 1.0:
            raise ValueError("secondary_branch_ratio must be in (0, 1].")

        self.specs_by_id: dict[str, OntologyConceptSpec] = {}
        self.children_by_id: dict[str, list[str]] = defaultdict(list)
        self.roots: list[str] = []

        for spec in specs:
            if spec.id in self.specs_by_id:
                raise ValueError(f"Duplicate ontology concept ID: {spec.id}")
            self.specs_by_id[spec.id] = spec

        for spec in specs:
            if spec.parent_id is None:
                self.roots.append(spec.id)
            else:
                if spec.parent_id not in self.specs_by_id:
                    raise ValueError(
                        f"Concept {spec.id!r} references unknown parent {spec.parent_id!r}."
                    )
                self.children_by_id[spec.parent_id].append(spec.id)

        self.depth_by_id = _compute_depths(self.roots, self.children_by_id)
        self.ancestors_by_id = _compute_ancestors(self.specs_by_id)
        self.root_by_id = _compute_roots(self.specs_by_id)
        self.compiled = {
            spec.id: _compile_spec(spec) for spec in specs
        }
        self.prune_empty_branches = prune_empty_branches
        self.min_dynamic_support = min_dynamic_support
        self.allow_unverified_cuisine = allow_unverified_cuisine
        self.secondary_branch_ratio = secondary_branch_ratio
        self.calibrate_cues = calibrate_cues
        self.semantic_fallback = semantic_fallback
        self.use_morphosyntax_resolver = use_morphosyntax_resolver
        self.morphosyntax: CompoundNPAndContextResolver | None = (
            None
            if not use_morphosyntax_resolver
            else (
                DEFAULT_TURKISH_MORPHOSYNTAX
                if specs is TURKIYE_ONTOLOGY_SPECS
                else build_default_morphosyntax_resolver(specs)
            )
        )
        self.calibrated_cue_weights: dict[tuple[str, str], float] = {}
        self.calibrated_cue_supports: dict[str, int] = {}
        self.last_semantic_decisions: dict[str, POIClassificationDecision] = {}

    def extract_poi_evidence(self, poi: POI) -> list[EvidenceSignal]:
        """Extract all traceable signals from a POI's name and allowed attributes."""

        signals: list[EvidenceSignal] = []

        if poi.name and poi.name.strip():
            signals.extend(self._extract_name_signals(poi.name))

        for (
            field_key,
            source_label,
            text,
            source_reliability,
        ) in self._iter_allowed_text_fields(poi):
            if field_key == "website":
                signals.extend(
                    self._extract_website_signals(
                        source_label=source_label,
                        url_text=text,
                        source_reliability=source_reliability,
                    )
                )
            elif field_key == "wikipedia":
                clean_title = _WIKI_LANG_PREFIX_RE.sub("", text).strip()
                # Strip geographic disambiguation qualifiers such as "tr:Çaylaköy, Saray"
                clean_title = clean_title.split(",", 1)[0].strip()
                if clean_title:
                    signals.extend(
                        self._extract_attribute_signals(
                            field_key=field_key,
                            source_label=source_label,
                            text=clean_title,
                            source_reliability=source_reliability,
                        )
                    )
            else:
                signals.extend(
                    self._extract_attribute_signals(
                        field_key=field_key,
                        source_label=source_label,
                        text=text,
                        source_reliability=source_reliability,
                    )
                )

        return signals

    def _build_semantic_decision(
        self,
        poi: POI,
        match: "SemanticMatch",
    ) -> POIClassificationDecision | None:
        spec = self.specs_by_id.get(match.concept_id)
        if spec is None:
            return None
        chain: list[str] = []
        cur: OntologyConceptSpec | None = spec
        while cur is not None:
            chain.append(cur.label)
            cur = (
                self.specs_by_id.get(cur.parent_id)
                if cur.parent_id is not None
                else None
            )
        chain.reverse()
        return POIClassificationDecision(
            poi_id=poi.id,
            poi_name=poi.name or "",
            category_id=match.concept_id,
            category_path=tuple(chain),
            confidence=match.confidence,
            stopping_reason="semantic_fallback_match",
            evidence=(
                EvidenceSignal(
                    field="semantic_fallback",
                    source=match.source,
                    matched_text=poi.name or "",
                    concept_id=match.concept_id,
                    weight=match.confidence,
                    reason=match.reason,
                    cue_group="semantic:prototype",
                ),
            ),
        )

    def classify_poi(self, poi: POI) -> list[POIClassificationDecision]:
        """Classify a single POI via bottom-up Noisy-OR and top-down gating."""

        signals = self.extract_poi_evidence(poi)
        decisions = self._classify_from_signals(poi, signals)
        if not decisions and self.semantic_fallback is not None:
            matches = self.semantic_fallback.match_batch([poi])
            if poi.id in matches:
                sem_dec = self._build_semantic_decision(poi, matches[poi.id])
                if sem_dec is not None:
                    return [sem_dec]
        return decisions

    def _classify_from_signals(
        self,
        poi: POI,
        signals: Sequence[EvidenceSignal],
    ) -> list[POIClassificationDecision]:
        if not signals:
            return []

        def _is_auxiliary(sig: EvidenceSignal) -> bool:
            return sig.field == "operator" or sig.cue_group == "aux:governance"

        # Governance/operator signals (e.g. "Kadıköy Belediyesi", ".bel.tr") describe
        # ownership rather than venue function. When primary signals already support
        # at least one root, auxiliary signals may only reinforce those primary roots
        # and must not open competing roots.
        primary_root_signals: dict[str, list[EvidenceSignal]] = defaultdict(list)
        for sig in signals:
            if not _is_auxiliary(sig):
                root_id = self.root_by_id.get(sig.concept_id)
                if root_id is not None:
                    primary_root_signals[root_id].append(sig)
        primary_supported_roots = {
            root_id
            for root_id, root_sigs in primary_root_signals.items()
            if _aggregate_noisy_or(root_sigs)
            >= self.specs_by_id[root_id].min_descent_confidence
        }

        effective_signals = (
            [
                sig
                for sig in signals
                if not _is_auxiliary(sig)
                or self.root_by_id.get(sig.concept_id) in primary_supported_roots
            ]
            if primary_supported_roots
            else list(signals)
        )

        direct_signals: dict[str, list[EvidenceSignal]] = defaultdict(list)
        for signal in effective_signals:
            direct_signals[signal.concept_id].append(signal)

        subtree_probs: dict[str, float] = {}

        def _collect_subtree_signals(concept_id: str) -> list[EvidenceSignal]:
            collected = list(direct_signals.get(concept_id, ()))
            for child_id in self.children_by_id.get(concept_id, ()):
                collected.extend(_collect_subtree_signals(child_id))
            return collected

        def _compute_subtree_prob(concept_id: str) -> float:
            if concept_id in subtree_probs:
                return subtree_probs[concept_id]
            for child_id in self.children_by_id.get(concept_id, ()):
                _compute_subtree_prob(child_id)
            prob = _aggregate_noisy_or(_collect_subtree_signals(concept_id))
            subtree_probs[concept_id] = prob
            return prob

        for root_id in self.roots:
            _compute_subtree_prob(root_id)

        eligible_roots = [
            root_id
            for root_id in self.roots
            if subtree_probs.get(root_id, 0.0)
            >= self.specs_by_id[root_id].min_descent_confidence
        ]
        if not eligible_roots:
            return []

        top_root_score = max(subtree_probs[root_id] for root_id in eligible_roots)
        selected_roots = [
            root_id
            for root_id in eligible_roots
            if subtree_probs[root_id] >= top_root_score * self.secondary_branch_ratio
            or _has_name_signal_in_subtree(
                root_id, direct_signals, self.children_by_id
            )
            and subtree_probs[root_id] >= 0.70
        ]

        decisions: list[POIClassificationDecision] = []
        for root_id in selected_roots:
            self._traverse_branch(
                poi=poi,
                concept_id=root_id,
                path=(self.specs_by_id[root_id].label,),
                subtree_probs=subtree_probs,
                direct_signals=direct_signals,
                decisions=decisions,
            )

        return sorted(
            decisions,
            key=lambda item: (-item.confidence, item.category_id),
        )

    def _calibrate_cues_from_pois(self, pois: Sequence[POI]) -> None:
        """Fit Empirical Bayes posteriors P_hat(c | cue) from non-idiom anchors."""

        self.calibrated_cue_weights.clear()
        self.calibrated_cue_supports.clear()

        anchor_assignments: dict[str, list[str]] = {}
        for poi in pois:
            anchor_signals = [
                sig
                for sig in self.extract_poi_evidence(poi)
                if sig.cue_group is None
            ]
            if not anchor_signals:
                continue
            anchor_decisions = self._classify_from_signals(poi, anchor_signals)
            if anchor_decisions:
                anchor_assignments[poi.id] = [
                    dec.category_id for dec in anchor_decisions
                ]

        if not anchor_assignments:
            return

        calibrator = EmpiricalBayesCueCalibrator(
            specs=tuple(self.specs_by_id.values())
        )
        for rule in calibrator.calibrate(pois, anchor_assignments):
            if rule.support <= 0:
                continue
            self.calibrated_cue_supports[rule.cue_id] = rule.support
            for cid, posterior in rule.posterior_distribution.items():
                if posterior > 0.0:
                    self.calibrated_cue_weights[(rule.cue_id, cid)] = posterior

    def induce_from_pois(self, pois: Sequence[POI]) -> Taxonomy:
        """Classify POIs and materialize the active pruned Türkiye taxonomy."""

        if not pois:
            return Taxonomy()

        if self.calibrate_cues:
            self._calibrate_cues_from_pois(pois)

        self.last_semantic_decisions.clear()
        deterministic_decisions = [
            decision
            for poi in pois
            for decision in self._classify_from_signals(
                poi, self.extract_poi_evidence(poi)
            )
        ]

        all_decisions = list(deterministic_decisions)
        if self.semantic_fallback is not None:
            pois_by_id_for_anchors = {poi.id: poi for poi in pois}
            anchor_texts: dict[str, list[str]] = defaultdict(list)
            for dec in deterministic_decisions:
                if dec.confidence < 0.85:
                    continue
                poi_obj = pois_by_id_for_anchors.get(dec.poi_id)
                if poi_obj is None or not poi_obj.name:
                    continue
                anchor_texts[dec.category_id].append(poi_obj.name)
                for anc_id in self.ancestors_by_id.get(dec.category_id, ()):
                    anchor_texts[anc_id].append(poi_obj.name)

            self.semantic_fallback.fit_anchor_centroids(anchor_texts)
            resolved_ids = {dec.poi_id for dec in deterministic_decisions}
            unresolved = [poi for poi in pois if poi.id not in resolved_ids]
            sem_matches = self.semantic_fallback.match_batch(unresolved)
            for poi in unresolved:
                match = sem_matches.get(poi.id)
                if match is None:
                    continue
                sem_dec = self._build_semantic_decision(poi, match)
                if sem_dec is not None:
                    self.last_semantic_decisions[poi.id] = sem_dec
                    all_decisions.append(sem_dec)

        if not all_decisions:
            if not self.prune_empty_branches:
                nodes = tuple(
                    TaxonomyNode(id=spec.id, label=spec.label)
                    for spec in self.specs_by_id.values()
                )
                edges = tuple(
                    TaxonomyEdge(parent_id=spec.parent_id, child_id=spec.id)
                    for spec in self.specs_by_id.values()
                    if spec.parent_id is not None
                )
                taxonomy = Taxonomy(nodes=nodes, edges=edges, assignments=())
                taxonomy.validate({poi.id for poi in pois})
                return taxonomy
            return Taxonomy()

        pois_by_id = {poi.id: poi for poi in pois}
        dynamic_nodes, dynamic_edges, reassigned = self._induce_dynamic_subtypes(
            all_decisions,
            pois_by_id,
        )

        active_node_ids: set[str] = set()
        for decision in reassigned:
            current: str | None = decision.category_id
            while current is not None:
                active_node_ids.add(current)
                if current in dynamic_edges:
                    current = dynamic_edges[current]
                elif current in self.specs_by_id:
                    current = self.specs_by_id[current].parent_id
                else:
                    current = None

        if not self.prune_empty_branches:
            active_node_ids.update(self.specs_by_id.keys())

        nodes: list[TaxonomyNode] = []
        edges: list[TaxonomyEdge] = []
        for spec in self.specs_by_id.values():
            if spec.id not in active_node_ids:
                continue
            nodes.append(TaxonomyNode(id=spec.id, label=spec.label))
            if spec.parent_id is not None and spec.parent_id in active_node_ids:
                edges.append(
                    TaxonomyEdge(parent_id=spec.parent_id, child_id=spec.id)
                )

        for node in dynamic_nodes:
            if node.id in active_node_ids:
                nodes.append(node)
                parent_id = dynamic_edges[node.id]
                if parent_id in active_node_ids:
                    edges.append(TaxonomyEdge(parent_id=parent_id, child_id=node.id))

        assignments = tuple(
            sorted(
                {
                    POICategoryAssignment(
                        poi_id=decision.poi_id,
                        category_id=decision.category_id,
                    )
                    for decision in reassigned
                },
                key=lambda item: (item.poi_id, item.category_id),
            )
        )

        taxonomy = Taxonomy(
            nodes=tuple(nodes),
            edges=tuple(sorted(edges, key=lambda e: (e.parent_id, e.child_id))),
            assignments=assignments,
        )
        taxonomy.validate({poi.id for poi in pois})
        return taxonomy

    def _is_compatible_pre_head_concept(self, left_cid: str, head_cid: str) -> bool:
        """Return True when a pre-head signal belongs to the head's branch/sector rather than competing."""
        if (
            left_cid == head_cid
            or head_cid in self.ancestors_by_id.get(left_cid, ())
            or left_cid in self.ancestors_by_id.get(head_cid, ())
        ):
            return True
        left_root = self.root_by_id.get(left_cid)
        head_root = self.root_by_id.get(head_cid)
        if left_root != head_root:
            return False
        if head_root == "services":
            return left_cid.split(".")[:2] == head_cid.split(".")[:2]
        return True

    def _extract_name_signals(self, name: str) -> list[EvidenceSignal]:
        tokens, norm_tokens, stem_tokens, fold_tokens = _tokenize_text(name)

        # Rule A (Right-Headed Address NP Guard): If the trailing meaningful head
        # (ignoring trailing door numbers / block markers) is an address head such as
        # "Caddesi", "Sokak", "Mahallesi", "Apartmanı", the entire phrase denotes
        # an address rather than a venue category.
        effective_last_idx = len(fold_tokens) - 1
        while effective_last_idx >= 0 and (
            fold_tokens[effective_last_idx].isdigit()
            or fold_tokens[effective_last_idx] in {"no", "kat", "blok"}
        ):
            effective_last_idx -= 1
        is_address_headed_name = (
            effective_last_idx >= 1
            and fold_tokens[effective_last_idx] in _ADDRESS_HEAD_FOLD_TOKENS
        )

        # Tuple: (start_idx, end_idx, matched_text, weight, concept_id, reason, is_polysemous_single)
        candidates: list[tuple[int, int, str, float, str, str, bool]] = []

        for concept_id, compiled in self.compiled.items():
            best_cand: tuple[int, int, str, float, str, str, bool] | None = None

            for kw in compiled.name_keywords:
                span_len = len(kw.exact_tokens)
                matches = _find_keyword_match_spans(
                    tokens, norm_tokens, stem_tokens, fold_tokens, kw
                )
                if concept_id == "public.services.police":
                    matches = [
                        (idx, text, mult)
                        for idx, text, mult in matches
                        if not _is_honorific_martyr_security_mention(
                            fold_tokens, idx, span_len
                        )
                    ]
                if is_address_headed_name:
                    matches = [
                        (idx, text, mult)
                        for idx, text, mult in matches
                        if idx + span_len > effective_last_idx
                    ]
                if concept_id in _RIGHT_HEAD_ONLY_CONCEPTS and effective_last_idx >= 0:
                    matches = [
                        (idx, text, mult)
                        for idx, text, mult in matches
                        if idx + span_len - 1 == effective_last_idx
                    ]
                if not matches:
                    continue

                idx, match_text, mult = matches[0]
                base = 0.92 if span_len >= 2 else 0.88
                weight = base * mult
                is_poly = (
                    span_len == 1
                    and fold_tokens[idx] in _MODIFIER_POLYSEMOUS_FOLD_TOKENS
                )
                if best_cand is None or weight > best_cand[3] or (
                    weight == best_cand[3] and span_len > (best_cand[1] - best_cand[0])
                ):
                    best_cand = (
                        idx,
                        idx + span_len,
                        match_text,
                        weight,
                        concept_id,
                        f"Name matches concept keyword '{match_text}'",
                        is_poly,
                    )

            for tok_idx, raw_tok in enumerate(tokens):
                agentive = extract_agentive_stem(raw_tok)
                if agentive is None:
                    continue
                fold_agentive = _ascii_fold(agentive)
                if (
                    agentive in compiled.agentive_stems
                    or (len(agentive) >= 4 and fold_agentive in compiled.agentive_fold_stems)
                ):
                    weight = 0.92
                    if best_cand is None or weight >= best_cand[3]:
                        best_cand = (
                            tok_idx,
                            tok_idx + 1,
                            raw_tok,
                            weight,
                            concept_id,
                            f"Turkish specialist '-ci/-cı' suffix on '{raw_tok}' -> '{agentive}'",
                            False,
                        )

            if best_cand is not None:
                candidates.append(best_cand)

        # Rule B: Suppress shorter sub-spans subsumed by an unrelated multi-token compound span.
        multi_spans = [c for c in candidates if (c[1] - c[0]) >= 2]
        filtered_candidates: list[tuple[int, int, str, float, str, str, bool]] = []
        for cand in candidates:
            s2, e2, _, _, cid2, _, _ = cand
            span2 = e2 - s2
            subsumed = False
            for s1, e1, _, _, cid1, _, _ in multi_spans:
                if (e1 - s1) <= span2 or s2 < s1 or e2 > e1:
                    continue
                related = (
                    cid1 == cid2
                    or cid2 in self.ancestors_by_id.get(cid1, ())
                    or cid1 in self.ancestors_by_id.get(cid2, ())
                )
                if not related:
                    subsumed = True
                    break
            if not subsumed:
                filtered_candidates.append(cand)

        # Rule C: Discount polysemous pre-modifier tokens when an unambiguous match exists in another root.
        unambiguous_roots = {
            self.root_by_id[c[4]]
            for c in filtered_candidates
            if not c[6]
        }

        # Rule D (4-Layer Turkish Morpho-Syntax Compound NP Resolution):
        # Analyze right-headed nominal compound roles (CONCRETE_HEAD vs CONTAINER_HEAD vs LEGAL_SHELL)
        # within each coordinated clause so possessor institutions like "İş Bankası" in
        # "İş Bankası Müzesi" are discounted while same-branch subtypes ("Balık Restoranı")
        # and container-governed domain modifiers ("CRN Sigorta ... Hizmetleri Ltd. Şti.") are preserved.
        np_analysis = (
            self.morphosyntax.analyze_phrase(name)
            if self.morphosyntax is not None
            else None
        )
        # Location-only spatial reference guard ("Adalet Sarayı Karşısı", "Belediye Yanı"):
        # A bare PP_SPATIAL with no subject venue NP gives WHERE a point is, not WHAT it is -> abstain!
        if np_analysis is not None and np_analysis.is_location_only_reference:
            return []

        clause_concrete_head: dict[tuple[int, int], tuple[int, str, str]] = {}
        clause_container_head: dict[tuple[int, int], tuple[int, str]] = {}
        constituent_by_token_idx = {}
        # Compositional semantics maps from Layer 3B (single unified source of truth!)
        effective_subject_spans: list[tuple[int, int]] = []
        suppressed_poly_heads: dict[int, tuple[str | None, tuple[str, ...], str]] = {}
        specialized_mod_targets: dict[int, tuple[tuple[str, ...], str]] = {}
        if np_analysis is not None and len(np_analysis.tokens) == len(tokens):
            for const in np_analysis.constituents:
                for tok_idx in range(const.start_token_index, const.end_token_index):
                    constituent_by_token_idx[tok_idx] = const
            if np_analysis.semantic_interpretations:
                for interp in np_analysis.semantic_interpretations:
                    if interp.is_location_only_reference:
                        continue
                    for subj in interp.subject_entities:
                        effective_subject_spans.append((subj.start_token, subj.end_token))
                        if subj.composition_operator == "SPECIALIZE_POLYMORPHIC":
                            if subj.head_token_index is not None:
                                suppressed_poly_heads[subj.head_token_index] = (
                                    subj.suppressed_default_concept_id,
                                    subj.composed_concept_ids,
                                    subj.explanation,
                                )
                            if subj.specializing_modifier_index is not None and subj.composed_concept_ids:
                                specialized_mod_targets[subj.specializing_modifier_index] = (
                                    subj.composed_concept_ids,
                                    subj.explanation,
                                )
            active_clause_bounds = (
                tuple(effective_subject_spans)
                if effective_subject_spans
                else np_analysis.clause_boundaries
            )
            for c_start, c_end in active_clause_bounds:
                for tok_idx in range(c_end - 1, c_start - 1, -1):
                    t_info = np_analysis.tokens[tok_idx]
                    if t_info.phrase_role == "PRIMARY_CONCRETE_HEAD":
                        h_cid = (
                            t_info.selected_hypothesis.sense.concept_id
                            if (
                                t_info.selected_hypothesis is not None
                                and t_info.selected_hypothesis.sense is not None
                            )
                            else None
                        )
                        if h_cid is not None and h_cid in self.root_by_id:
                            clause_concrete_head[(c_start, c_end)] = (
                                tok_idx,
                                t_info.raw_token,
                                h_cid,
                            )
                        break
                    if t_info.phrase_role == "TRANSPARENT_CONTAINER_HEAD":
                        clause_container_head[(c_start, c_end)] = (
                            tok_idx,
                            t_info.raw_token,
                        )
                        break
        else:
            active_clause_bounds = ()

        matched_token_indices: set[int] = set()
        signals: list[EvidenceSignal] = []
        for s_idx, e_idx, match_text, weight, concept_id, reason, is_poly in filtered_candidates:
            adj_weight = weight
            adj_reason = reason

            if (
                is_poly
                and unambiguous_roots
                and any(root_id != self.root_by_id[concept_id] for root_id in unambiguous_roots)
            ):
                adj_weight = weight * 0.55

            if np_analysis is not None and len(np_analysis.tokens) == len(tokens):
                span_tokens = np_analysis.tokens[s_idx:e_idx]
                # Exclude peeled legal shells, isolated spatial landmarks/relators (WHERE adjuncts),
                # and bare coordinator conjunction tokens from primary category voting!
                if span_tokens and all(
                    t.phrase_role
                    in {
                        "PEELED_LEGAL_SHELL",
                        "SPATIAL_LANDMARK",
                        "SPATIAL_RELATOR",
                        "COORDINATOR_CONJ",
                    }
                    for t in span_tokens
                ):
                    continue
                if span_tokens and all(t.phrase_role == "INSTRUMENTAL_ADJUNCT" for t in span_tokens):
                    adj_weight = round(min(adj_weight, weight * 0.20), 4)
                    adj_reason = f"{reason} (Bileşimsel Anlambilim: araç/birliktelik eklentisi)"

                # Polymorphic Commercial Head Specialization ("Medikal market", "Teknoloji market", "Balık market"):
                # Suppress the head's overridden default grocery sense ("Süpermarketler") and apply the
                # composed specialized target concept from Layer 3B!
                if e_idx - s_idx == 1 and s_idx in suppressed_poly_heads:
                    sup_def_cid, _comp_cids, comp_expl = suppressed_poly_heads[s_idx]
                    if sup_def_cid is None or concept_id == sup_def_cid:
                        continue
                if e_idx - s_idx == 1 and s_idx in specialized_mod_targets:
                    comp_cids, comp_expl = specialized_mod_targets[s_idx]
                    if comp_cids and comp_cids[0] in self.specs_by_id:
                        concept_id = comp_cids[0]
                        adj_weight = round(min(0.95, max(adj_weight, weight) * 1.06), 4)
                        adj_reason = (
                            f"{reason} (Bileşimsel Anlambilim — SPECIALIZE_POLYMORPHIC: {comp_expl})"
                        )

                # Locate the enclosing subject span / clause for this token span
                enclosing_clause = next(
                    (
                        cb
                        for cb in active_clause_bounds
                        if cb[0] <= s_idx and e_idx <= cb[1]
                    ),
                    None,
                )
                has_clause_head = (
                    enclosing_clause in clause_concrete_head
                    or enclosing_clause in clause_container_head
                )
                is_qualifier_only_span = bool(span_tokens) and all(
                    t.phrase_role in {"HONORIFIC_TITLE", "LOCATION_QUALIFIER"}
                    or (
                        constituent_by_token_idx.get(t.token_index) is not None
                        and constituent_by_token_idx[t.token_index].constituent_role
                        == "TITLED_PERSON"
                    )
                    for t in span_tokens
                )
                if has_clause_head and is_qualifier_only_span:
                    adj_weight = round(min(adj_weight, weight * 0.25), 4)
                    adj_reason = (
                        f"{reason} (Morphosyntax: honorific/titled-person/location "
                        "qualifier discounted)"
                    )
                elif enclosing_clause in clause_concrete_head:
                    head_idx, head_raw, head_cid = clause_concrete_head[enclosing_clause]
                    if (
                        e_idx - s_idx == 1
                        and e_idx <= head_idx
                        and span_tokens[0].phrase_role == "COMPOUND_CONCEPT_MODIFIER"
                        and not self._is_compatible_pre_head_concept(concept_id, head_cid)
                    ):
                        continue
                    if e_idx <= head_idx and (
                        not self._is_compatible_pre_head_concept(concept_id, head_cid)
                        or all(
                            t.phrase_role == "SUPPRESSED_POSSESSOR_MODIFIER"
                            for t in span_tokens
                        )
                    ):
                        adj_weight = round(min(adj_weight, weight * 0.30), 4)
                        adj_reason = (
                            f"{reason} (Morphosyntax: possessor/modifier discounted "
                            f"before concrete head '{head_raw}')"
                        )
                    elif s_idx <= head_idx < e_idx:
                        head_tok = np_analysis.tokens[head_idx]
                        head_const = constituent_by_token_idx.get(head_idx)
                        if head_const is not None and head_const.constituent_role == "COMPOUND_CONCEPT_HEAD":
                            head_repr = head_const.decomposition
                        elif head_tok.selected_hypothesis is not None:
                            head_repr = head_tok.selected_hypothesis.segmentation.format_chain()
                        else:
                            head_repr = head_raw
                        if (
                            head_tok.selected_hypothesis is not None
                            and head_tok.selected_hypothesis.has_possessive_3sg
                        ):
                            adj_weight = round(min(0.95, adj_weight + 0.04), 4)
                        comp_note = (
                            f" — {head_const.explanation}"
                            if head_const is not None and head_const.explanation
                            else ""
                        )
                        adj_reason = (
                            f"{reason} (Morphosyntax: primary concrete head '{head_repr}'{comp_note})"
                        )
                elif enclosing_clause in clause_container_head:
                    cont_idx, cont_raw = clause_container_head[enclosing_clause]
                    if e_idx <= cont_idx and any(
                        t.phrase_role == "GOVERNING_DOMAIN_MODIFIER" for t in span_tokens
                    ):
                        adj_weight = round(min(0.95, adj_weight * 1.05), 4)
                        adj_reason = (
                            f"{reason} (Morphosyntax: domain modifier governing "
                            f"container head '{cont_raw}')"
                        )

                # Respect Layer-3 context-disambiguated cross-sector word senses
                # (e.g. "Dondurma" in "Soğuk Hava Dondurma Tesisi" -> industrial,
                #  not dessert shop) when the token is polysemous across roots.
                if e_idx - s_idx == 1 and span_tokens:
                    tok_info = span_tokens[0]
                    sel_hyp = tok_info.selected_hypothesis
                    sel_sense = sel_hyp.sense if sel_hyp is not None else None
                    sel_cid = sel_sense.concept_id if sel_sense is not None else None
                    if (
                        sel_cid is not None
                        and sel_cid in self.specs_by_id
                        and self.root_by_id.get(sel_cid)
                        != self.root_by_id.get(concept_id)
                    ):
                        hyp_roots = {
                            self.root_by_id.get(h.sense.concept_id)
                            for h in tok_info.hypotheses
                            if h.sense is not None
                            and h.sense.concept_id in self.specs_by_id
                        }
                        if (
                            self.root_by_id.get(concept_id) in hyp_roots
                            and self.root_by_id.get(sel_cid) in hyp_roots
                        ):
                            concept_id = sel_cid
                            adj_reason = (
                                f"{adj_reason} [Bağlamsal Anlam Çözümü: "
                                f"'{sel_sense.label}' ({sel_hyp.segmentation.format_chain()})]"
                            )

            matched_token_indices.update(range(s_idx, e_idx))
            signals.append(
                EvidenceSignal(
                    field="name",
                    source="poi.name",
                    matched_text=match_text,
                    concept_id=concept_id,
                    weight=adj_weight,
                    reason=adj_reason,
                )
            )

        # Layer 4 Typo Recovery Signals (only for tokens with no direct keyword match)
        if np_analysis is not None and not is_address_headed_name:
            for adj in np_analysis.candidate_signals:
                if (
                    adj.is_typo_corrected
                    and adj.concept_id is not None
                    and adj.concept_id in self.specs_by_id
                    and adj.token_index not in matched_token_indices
                    and adj.adjusted_weight >= 0.45
                ):
                    matched_token_indices.add(adj.token_index)
                    signals.append(
                        EvidenceSignal(
                            field="name",
                            source="poi.name",
                            matched_text=adj.matched_text,
                            concept_id=adj.concept_id,
                            weight=adj.adjusted_weight,
                            reason=f"Typo-corrected '{adj.matched_text}': {adj.reason}",
                        )
                    )

            # 3) Layer 3B Compositional Semantics fallback for derived governing modifiers
            #    (e.g. "Adliye karşısı avukatlık bürosu" -> avukat + -lık + bürosu => services.finance_legal)
            #    when no surface keyword directly matched the inflected/derived form inside the subject!
            for interp in np_analysis.semantic_interpretations:
                if interp.is_location_only_reference:
                    continue
                for subj in interp.subject_entities:
                    if not subj.composed_concept_ids:
                        continue
                    subj_indices = set(range(subj.start_token, subj.end_token))
                    if subj_indices & matched_token_indices:
                        continue
                    for comp_cid in subj.composed_concept_ids:
                        if comp_cid not in self.specs_by_id:
                            continue
                        matched_token_indices.update(subj_indices)
                        signals.append(
                            EvidenceSignal(
                                field="name",
                                source="poi.name",
                                matched_text=subj.raw_text,
                                concept_id=comp_cid,
                                weight=0.88,
                                reason=(
                                    f"Bileşimsel Anlambilim ({subj.composition_operator}): "
                                    f"'{subj.raw_text}' → '{self.specs_by_id[comp_cid].label}'"
                                    + (f" ({subj.explanation})" if subj.explanation else "")
                                ),
                            )
                        )
                        break

            # General Morphosyntax Fallbacks for unmatched tokens:
            # 1) Derived agentive -CI + -lIk professions ("Fotoğrafçılık", "Çilingirlik", "Kuyumculuk")
            # 2) Purely OOV fused Turkish compound right-heads ("Baydöner", "Etdöner", "Halkekmek")
            for tok in np_analysis.tokens:
                if tok.token_index in matched_token_indices:
                    continue
                if tok.phrase_role in {
                    "PEELED_LEGAL_SHELL",
                    "HONORIFIC_TITLE",
                    "LOCATION_QUALIFIER",
                    "SPATIAL_LANDMARK",
                    "SPATIAL_RELATOR",
                    "COORDINATOR_CONJ",
                    "INSTRUMENTAL_ADJUNCT",
                }:
                    continue
                sel = tok.selected_hypothesis
                if sel is not None and sel.has_agentive and sel.morphotactic_prob >= 0.60:
                    ag_lem = normalize_label(sel.root_entry.lemma)
                    ag_fold = _ascii_fold(ag_lem)
                    for cid, comp in self.compiled.items():
                        if ag_lem in comp.agentive_stems or (
                            len(ag_lem) >= 4 and ag_fold in comp.agentive_fold_stems
                        ):
                            matched_token_indices.add(tok.token_index)
                            signals.append(
                                EvidenceSignal(
                                    field="name",
                                    source="poi.name",
                                    matched_text=tok.raw_token,
                                    concept_id=cid,
                                    weight=0.88,
                                    reason=(
                                        f"Morfolojik uzmanlık/meslek türetimi "
                                        f"'{tok.raw_token}' [{sel.segmentation.format_chain()}]"
                                    ),
                                )
                            )
                            break
                    continue

                # Purely OOV fused Turkish brand/venue compounds (e.g. "Baydöner" -> Bay + döner)
                norm_tok = tok.normalized_token
                if not tok.hypotheses and len(norm_tok) >= 7 and norm_tok.isalpha():
                    fold_tok = _ascii_fold(norm_tok)
                    matched_tail: tuple[int, str, str] | None = None
                    for cid, comp in self.compiled.items():
                        if cid in _NAME_ONLY_STRUCTURAL_CONCEPTS:
                            continue
                        for kw in comp.name_keywords:
                            if len(kw.exact_tokens) != 1:
                                continue
                            kw_tok = kw.exact_tokens[0]
                            kw_fold = _ascii_fold(kw_tok)
                            if (
                                len(kw_tok) >= 5
                                and len(norm_tok) - len(kw_tok) >= 3
                                and (norm_tok.endswith(kw_tok) or fold_tok.endswith(kw_fold))
                            ):
                                if matched_tail is None or len(kw_tok) > matched_tail[0]:
                                    matched_tail = (len(kw_tok), kw_tok, cid)
                    if matched_tail is not None:
                        _, kw_tok, cid = matched_tail
                        matched_token_indices.add(tok.token_index)
                        signals.append(
                            EvidenceSignal(
                                field="name",
                                source="poi.name",
                                matched_text=tok.raw_token,
                                concept_id=cid,
                                weight=0.78,
                                reason=(
                                    f"Bitişik bileşik sağ-kök çözümü "
                                    f"('{tok.raw_token}' → …+{kw_tok})"
                                ),
                            )
                        )

        has_non_health_concrete_head = bool(clause_concrete_head) and all(
            self.root_by_id.get(h_cid) != "health"
            for _, _, h_cid in clause_concrete_head.values()
        )
        has_health_concept_token = np_analysis is not None and any(
            t.selected_hypothesis is not None
            and t.selected_hypothesis.sense is not None
            and t.selected_hypothesis.sense.concept_id is not None
            and self.root_by_id.get(t.selected_hypothesis.sense.concept_id) == "health"
            for t in np_analysis.tokens
        )

        if not is_address_headed_name:
            for idiom in detect_venue_idioms(name, include_secondary_hypotheses=True):
                if (
                    idiom.cue_id == "cue:idiom:medical_title"
                    and has_non_health_concrete_head
                    and not has_health_concept_token
                ):
                    continue
                if idiom.concept_id in self.specs_by_id:
                    cal_key = (idiom.cue_id, idiom.concept_id)
                    if cal_key in self.calibrated_cue_weights:
                        weight = self.calibrated_cue_weights[cal_key]
                        support = self.calibrated_cue_supports.get(idiom.cue_id, 0)
                        reason = (
                            f"{idiom.reason} "
                            f"(Empirical Bayes calibrated, n={support})"
                        )
                    else:
                        weight = idiom.weight
                        reason = idiom.reason
                    signals.append(
                        EvidenceSignal(
                            field="name",
                            source="poi.name",
                            matched_text=idiom.matched_text,
                            concept_id=idiom.concept_id,
                            weight=weight,
                            reason=reason,
                            cue_group=idiom.cue_id,
                        )
                    )

        return signals

    def _iter_allowed_text_fields(
        self,
        poi: POI,
    ) -> list[tuple[str, str | None, str, float | None]]:
        seen: set[tuple[str, str]] = set()
        fields: list[tuple[str, str | None, str, float | None]] = []

        for obs in poi.attribute_observations:
            key = normalize_label(obs.key)
            if key == "cuisine" and not self.allow_unverified_cuisine:
                continue
            if key not in _RICH_ATTRIBUTE_WEIGHTS and not (
                key == "cuisine" and self.allow_unverified_cuisine
            ):
                continue
            value = obs.normalized_value if obs.normalized_value is not None else obs.raw_value
            if isinstance(value, str) and value.strip():
                sig = (key, value.strip())
                if sig not in seen:
                    seen.add(sig)
                    fields.append(
                        (
                            key,
                            obs.source or "observation",
                            value.strip(),
                            obs.source_reliability,
                        )
                    )

        for raw_key, value in poi.attributes.items():
            key = normalize_label(raw_key)
            if key == "cuisine" and not self.allow_unverified_cuisine:
                continue
            if key not in _RICH_ATTRIBUTE_WEIGHTS and not (
                key == "cuisine" and self.allow_unverified_cuisine
            ):
                continue
            if isinstance(value, str) and value.strip():
                sig = (key, value.strip())
                if sig not in seen:
                    seen.add(sig)
                    fields.append((key, "attributes", value.strip(), None))

        return fields

    def _extract_website_signals(
        self,
        *,
        source_label: str | None,
        url_text: str,
        source_reliability: float | None = None,
    ) -> list[EvidenceSignal]:
        raw = url_text.strip()
        if not raw:
            return []
        parsed = urlparse(raw if "://" in raw else f"https://{raw}")
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        reliability_mult = (
            source_reliability if source_reliability is not None else 1.0
        )

        signals: list[EvidenceSignal] = []
        for suffix, concept_id, base_weight, reason, cue_group in _TURKIYE_TLD_RULES:
            if host.endswith(suffix) and concept_id in self.specs_by_id:
                signals.append(
                    EvidenceSignal(
                        field="website",
                        source=source_label,
                        matched_text=host,
                        concept_id=concept_id,
                        weight=round(min(0.90, base_weight * reliability_mult), 4),
                        reason=reason,
                        cue_group=cue_group,
                    )
                )
                break

        raw_parts = re.split(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ]+", f"{host} {path}")
        clean_tokens = [
            tok
            for tok in raw_parts
            if len(tok) >= 3 and tok.lower() not in _URL_STOP_TOKENS and not tok.isdigit()
        ]
        if clean_tokens:
            signals.extend(
                self._extract_attribute_signals(
                    field_key="website",
                    source_label=source_label,
                    text=" ".join(clean_tokens),
                    source_reliability=source_reliability,
                )
            )
        return signals

    def _extract_attribute_signals(
        self,
        *,
        field_key: str,
        source_label: str | None,
        text: str,
        source_reliability: float | None = None,
    ) -> list[EvidenceSignal]:
        tokens, norm_tokens, stem_tokens, fold_tokens = _tokenize_text(text)
        if not tokens:
            return []

        base_reliability = _RICH_ATTRIBUTE_WEIGHTS.get(field_key, 0.72)
        field_reliability = (
            base_reliability * source_reliability
            if source_reliability is not None
            else base_reliability
        )
        concept_hits: dict[str, int] = {}
        concept_examples: dict[str, str] = {}

        for concept_id, compiled in self.compiled.items():
            if concept_id in _NAME_ONLY_STRUCTURAL_CONCEPTS:
                continue
            matched_spans: set[tuple[int, int]] = set()
            example_text = ""

            for kw in (*compiled.attr_keywords, *compiled.name_keywords):
                span_len = len(kw.exact_tokens)
                for idx in range(len(tokens) - span_len + 1):
                    if any(
                        pos in range(s, e)
                        for s, e in matched_spans
                        for pos in range(idx, idx + span_len)
                    ):
                        continue
                    mult = _match_at(
                        norm_tokens, stem_tokens, fold_tokens, idx, kw
                    )
                    if mult is not None:
                        matched_spans.add((idx, idx + span_len))
                        if not example_text:
                            example_text = " ".join(tokens[idx : idx + span_len])

            for idx, raw_tok in enumerate(tokens):
                if any(s <= idx < e for s, e in matched_spans):
                    continue
                stem = stem_tokens[idx]
                agentive = extract_agentive_stem(raw_tok)
                if (
                    stem in compiled.agentive_stems
                    or (agentive is not None and agentive in compiled.agentive_stems)
                ):
                    matched_spans.add((idx, idx + 1))
                    if not example_text:
                        example_text = raw_tok

            if matched_spans:
                concept_hits[concept_id] = len(matched_spans)
                concept_examples[concept_id] = example_text

        if not concept_hits:
            return []

        # Measure dominance against competing (non-ancestor, non-descendant) concepts
        # at depth >= 3 so ancestor keywords never dilute their own child specialties.
        signals: list[EvidenceSignal] = []

        for concept_id, hits in concept_hits.items():
            depth = self.depth_by_id[concept_id]
            competing_hits = sum(
                other_hits
                for other_id, other_hits in concept_hits.items()
                if self.depth_by_id[other_id] >= 3
                and other_id != concept_id
                and other_id not in self.ancestors_by_id[concept_id]
                and concept_id not in self.ancestors_by_id[other_id]
            )
            if depth >= 4:
                denom = hits + competing_hits
                share = hits / denom if denom else 1.0
                raw_weight = (
                    field_reliability
                    * (0.55 + 0.12 * min(hits, 4))
                    * (0.60 + 0.40 * share)
                )
                weight = min(0.92, raw_weight)
            else:
                denom = (hits + competing_hits) if depth >= 3 else hits
                share = hits / denom if denom else 1.0
                dom_factor = (
                    (0.40 + 0.60 * share)
                    if competing_hits > 0 and depth >= 3
                    else (0.70 + 0.30 * share)
                )
                raw_weight = (
                    field_reliability
                    * (0.64 + 0.10 * min(hits, 3))
                    * dom_factor
                )
                weight = min(0.90, raw_weight)

            signals.append(
                EvidenceSignal(
                    field=field_key,
                    source=source_label,
                    matched_text=concept_examples[concept_id],
                    concept_id=concept_id,
                    weight=weight,
                    reason=(
                        f"{hits}x matched '{concept_examples[concept_id]}' in {field_key} "
                        f"(dominance={share:.2f})"
                    ),
                )
            )

        return signals

    def _traverse_branch(
        self,
        *,
        poi: POI,
        concept_id: str,
        path: tuple[str, ...],
        subtree_probs: dict[str, float],
        direct_signals: dict[str, list[EvidenceSignal]],
        decisions: list[POIClassificationDecision],
    ) -> None:
        children = self.children_by_id.get(concept_id, [])
        eligible_children = [
            child_id
            for child_id in children
            if subtree_probs.get(child_id, 0.0)
            >= self.specs_by_id[child_id].min_descent_confidence
        ]

        if not eligible_children:
            reason = (
                "reached_most_specific_concept"
                if not children
                else "stopped_at_supported_ancestor"
            )
            branch_evidence = tuple(
                _collect_branch_evidence(
                    concept_id,
                    direct_signals,
                    self.children_by_id,
                    self.ancestors_by_id,
                )
            )
            decisions.append(
                POIClassificationDecision(
                    poi_id=poi.id,
                    poi_name=poi.name,
                    category_id=concept_id,
                    category_path=path,
                    confidence=subtree_probs[concept_id],
                    stopping_reason=reason,
                    evidence=branch_evidence,
                )
            )
            return

        top_child_score = max(
            subtree_probs[child_id] for child_id in eligible_children
        )
        chosen_children = [
            child_id
            for child_id in eligible_children
            if subtree_probs[child_id] >= top_child_score * self.secondary_branch_ratio
        ]

        for child_id in chosen_children:
            self._traverse_branch(
                poi=poi,
                concept_id=child_id,
                path=(*path, self.specs_by_id[child_id].label),
                subtree_probs=subtree_probs,
                direct_signals=direct_signals,
                decisions=decisions,
            )

    def _induce_dynamic_subtypes(
        self,
        decisions: Sequence[POIClassificationDecision],
        pois_by_id: dict[str, POI],
    ) -> tuple[list[TaxonomyNode], dict[str, str], list[POIClassificationDecision]]:
        """Promote recurring specialist '-ci/-cı' forms under matched parents."""

        if self.min_dynamic_support is None:
            return [], {}, list(decisions)

        by_parent: dict[str, list[POIClassificationDecision]] = defaultdict(list)
        for decision in decisions:
            by_parent[decision.category_id].append(decision)

        dynamic_nodes: list[TaxonomyNode] = []
        dynamic_edges: dict[str, str] = {}
        reassigned: dict[tuple[str, str], POIClassificationDecision] = {
            (d.poi_id, d.category_id): d for d in decisions
        }

        existing_child_labels: dict[str, set[str]] = {
            cid: {
                normalize_label(self.specs_by_id[child].label)
                for child in children
            }
            for cid, children in self.children_by_id.items()
        }

        for parent_id, parent_decisions in by_parent.items():
            # Only induce dynamic subtypes under non-root category nodes.
            if self.depth_by_id.get(parent_id, 1) < 2:
                continue

            agentive_poi_map: dict[str, set[str]] = defaultdict(set)
            agentive_surfaces: dict[str, Counter[str]] = defaultdict(Counter)
            parent_spec = self.specs_by_id[parent_id]
            parent_norm = normalize_label(parent_spec.label)
            parent_vocab = {
                normalize_label(t)
                for text in (parent_spec.label, *parent_spec.keywords)
                for t in TOKEN_PATTERN.findall(text)
                if normalize_label(t)
            }
            parent_stems = {normalize_token(t) for t in parent_vocab}

            for dec in parent_decisions:
                poi = pois_by_id.get(dec.poi_id)
                if poi is None or not poi.name:
                    continue
                for tok in TOKEN_PATTERN.findall(poi.name):
                    stem = extract_agentive_stem(tok)
                    if stem is None:
                        continue
                    tok_norm = normalize_label(tok)
                    if (
                        is_noise_candidate_label(tok_norm)
                        or tok_norm in parent_vocab
                        or normalize_token(tok_norm) in parent_stems
                    ):
                        continue
                    agentive_poi_map[stem].add(poi.id)
                    agentive_surfaces[stem][tok.strip()] += 1

            for stem, supported_poi_ids in sorted(agentive_poi_map.items()):
                if len(supported_poi_ids) < self.min_dynamic_support:
                    continue
                surface = min(
                    agentive_surfaces[stem],
                    key=lambda s: (-agentive_surfaces[stem][s], s.casefold(), s),
                )
                label_norm = normalize_label(surface)
                if label_norm == parent_norm:
                    continue
                if label_norm in existing_child_labels.get(parent_id, set()):
                    continue

                digest = sha256(f"{parent_id}:{stem}".encode("utf-8")).hexdigest()[:10]
                node_id = f"{parent_id}.dyn_{digest}"
                if node_id in self.specs_by_id or node_id in dynamic_edges:
                    continue

                dynamic_nodes.append(TaxonomyNode(id=node_id, label=surface.title()))
                dynamic_edges[node_id] = parent_id
                existing_child_labels.setdefault(parent_id, set()).add(label_norm)

                for dec in parent_decisions:
                    if dec.poi_id in supported_poi_ids:
                        reassigned.pop((dec.poi_id, dec.category_id), None)
                        reassigned[(dec.poi_id, node_id)] = POIClassificationDecision(
                            poi_id=dec.poi_id,
                            poi_name=dec.poi_name,
                            category_id=node_id,
                            category_path=(*dec.category_path, surface.title()),
                            confidence=dec.confidence,
                            stopping_reason="dynamic_corpus_specialist_subtype",
                            evidence=dec.evidence,
                        )

        return dynamic_nodes, dynamic_edges, list(reassigned.values())


def _ascii_fold(text: str) -> str:
    return text.translate(_ASCII_FOLD_MAP)


def _compile_keyword(text: str) -> _CompiledKeyword:
    raw_tokens = TOKEN_PATTERN.findall(text)
    exact = tuple(normalize_label(t) for t in raw_tokens if normalize_label(t))
    stems = tuple(normalize_token(t) for t in raw_tokens if normalize_token(t))
    fold_stems = tuple(_ascii_fold(s) for s in stems)
    allow_fold = len(exact) >= 2 or (len(exact) == 1 and len(exact[0]) >= 4)
    return _CompiledKeyword(
        exact_tokens=exact,
        stem_tokens=stems,
        fold_stem_tokens=fold_stems,
        allow_ascii_fold=allow_fold,
    )


def _compile_spec(spec: OntologyConceptSpec) -> _CompiledConcept:
    agentive = frozenset(normalize_label(s) for s in spec.agentive_stems if s.strip())
    return _CompiledConcept(
        spec=spec,
        name_keywords=tuple(_compile_keyword(k) for k in spec.keywords if k.strip()),
        attr_keywords=tuple(
            _compile_keyword(k) for k in spec.attribute_keywords if k.strip()
        ),
        agentive_stems=agentive,
        agentive_fold_stems=frozenset(_ascii_fold(s) for s in agentive),
    )


def _tokenize_text(
    text: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    tokens = TOKEN_PATTERN.findall(text)
    norm_tokens = [normalize_label(t) for t in tokens]
    stem_tokens = [normalize_token(t) for t in tokens]
    fold_tokens = [_ascii_fold(s) for s in stem_tokens]
    return tokens, norm_tokens, stem_tokens, fold_tokens


def _match_at(
    norm_tokens: Sequence[str],
    stem_tokens: Sequence[str],
    fold_tokens: Sequence[str],
    idx: int,
    kw: _CompiledKeyword,
) -> float | None:
    span_len = len(kw.exact_tokens)
    if span_len == 0 or idx + span_len > len(norm_tokens):
        return None
    if tuple(norm_tokens[idx : idx + span_len]) == kw.exact_tokens:
        return 1.0
    if tuple(stem_tokens[idx : idx + span_len]) == kw.stem_tokens:
        return 0.98
    if (
        kw.allow_ascii_fold
        and tuple(fold_tokens[idx : idx + span_len]) == kw.fold_stem_tokens
    ):
        return 0.94
    return None


def _is_honorific_martyr_security_mention(
    fold_tokens: Sequence[str],
    start_idx: int,
    span_len: int,
) -> bool:
    """Ignore 'polis'/'jandarma' inside martyr dedications like 'Şehit Jandarma ... İlkokulu'."""
    matched_slice = fold_tokens[start_idx : start_idx + span_len]
    if not any(tok in {"polis", "jandarma"} for tok in matched_slice):
        return False
    lookback = fold_tokens[max(0, start_idx - 2) : start_idx]
    return "sehit" in lookback


def _find_keyword_match_spans(
    tokens: Sequence[str],
    norm_tokens: Sequence[str],
    stem_tokens: Sequence[str],
    fold_tokens: Sequence[str],
    kw: _CompiledKeyword,
) -> list[tuple[int, str, float]]:
    span_len = len(kw.exact_tokens)
    if span_len == 0:
        return []
    matches: list[tuple[int, str, float]] = []
    for idx in range(len(tokens) - span_len + 1):
        mult = _match_at(norm_tokens, stem_tokens, fold_tokens, idx, kw)
        if mult is not None:
            matches.append((idx, " ".join(tokens[idx : idx + span_len]), mult))
    return matches


def _find_keyword_matches(
    tokens: Sequence[str],
    norm_tokens: Sequence[str],
    stem_tokens: Sequence[str],
    fold_tokens: Sequence[str],
    kw: _CompiledKeyword,
) -> list[tuple[str, float]]:
    return [
        (text, mult)
        for _, text, mult in _find_keyword_match_spans(
            tokens, norm_tokens, stem_tokens, fold_tokens, kw
        )
    ]


def _compute_depths(
    roots: Sequence[str],
    children_by_id: dict[str, list[str]],
) -> dict[str, int]:
    depths: dict[str, int] = {}
    stack = [(root_id, 1) for root_id in roots]
    while stack:
        cid, depth = stack.pop()
        depths[cid] = depth
        for child_id in children_by_id.get(cid, ()):
            stack.append((child_id, depth + 1))
    return depths


def _aggregate_noisy_or(signals: Sequence[EvidenceSignal]) -> float:
    """Combine signals via Noisy-OR, taking max within any shared mutually exclusive cue_group."""
    complement = 1.0
    grouped_max: dict[str, float] = {}
    for sig in signals:
        w = min(max(sig.weight, 0.0), 0.99)
        if sig.cue_group is None:
            complement *= 1.0 - w
        else:
            prev = grouped_max.get(sig.cue_group, 0.0)
            if w > prev:
                grouped_max[sig.cue_group] = w
    for group_weight in grouped_max.values():
        complement *= 1.0 - group_weight
    return 1.0 - complement


def _compute_roots(
    specs_by_id: dict[str, OntologyConceptSpec],
) -> dict[str, str]:
    roots: dict[str, str] = {}
    for cid in specs_by_id:
        curr = cid
        while specs_by_id[curr].parent_id is not None:
            curr = specs_by_id[curr].parent_id  # type: ignore[assignment]
        roots[cid] = curr
    return roots


def _compute_ancestors(
    specs_by_id: dict[str, OntologyConceptSpec],
) -> dict[str, frozenset[str]]:
    ancestors: dict[str, frozenset[str]] = {}
    for cid in specs_by_id:
        chain: set[str] = set()
        curr = specs_by_id[cid].parent_id
        while curr is not None:
            chain.add(curr)
            curr = specs_by_id[curr].parent_id
        ancestors[cid] = frozenset(chain)
    return ancestors


def _has_name_signal_in_subtree(
    concept_id: str,
    direct_signals: dict[str, list[EvidenceSignal]],
    children_by_id: dict[str, list[str]],
) -> bool:
    if any(
        sig.field == "name" and sig.weight >= 0.55
        for sig in direct_signals.get(concept_id, ())
    ):
        return True
    return any(
        _has_name_signal_in_subtree(child_id, direct_signals, children_by_id)
        for child_id in children_by_id.get(concept_id, ())
    )


def _collect_branch_evidence(
    concept_id: str,
    direct_signals: dict[str, list[EvidenceSignal]],
    children_by_id: dict[str, list[str]],
    ancestors_by_id: dict[str, frozenset[str]],
) -> list[EvidenceSignal]:
    collected: list[EvidenceSignal] = []
    seen: set[tuple[str, str, str]] = set()

    for anc_id in sorted(ancestors_by_id.get(concept_id, ())):
        for sig in direct_signals.get(anc_id, ()):
            key = (sig.field, sig.matched_text, sig.concept_id)
            if key not in seen:
                seen.add(key)
                collected.append(sig)

    def _visit_subtree(node_id: str) -> None:
        for sig in direct_signals.get(node_id, ()):
            key = (sig.field, sig.matched_text, sig.concept_id)
            if key not in seen:
                seen.add(key)
                collected.append(sig)
        for child_id in children_by_id.get(node_id, ()):
            _visit_subtree(child_id)

    _visit_subtree(concept_id)
    return collected
