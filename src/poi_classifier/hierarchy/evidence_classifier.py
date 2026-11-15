"""Multi-evidence, confidence-gated hybrid taxonomy induction and POI classification."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256

from poi_classifier.candidate_extraction.morphological_phrases import (
    normalize_token,
)
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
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
    "products": 0.84,
    "services": 0.84,
    "tags": 0.80,
    "description": 0.80,
    "summary": 0.80,
    "about": 0.80,
    "reviews": 0.72,
    "amenities": 0.72,
}
_ASCII_FOLD_MAP = str.maketrans(
    {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u"}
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
        self.compiled = {
            spec.id: _compile_spec(spec) for spec in specs
        }
        self.prune_empty_branches = prune_empty_branches
        self.min_dynamic_support = min_dynamic_support
        self.allow_unverified_cuisine = allow_unverified_cuisine
        self.secondary_branch_ratio = secondary_branch_ratio

    def extract_poi_evidence(self, poi: POI) -> list[EvidenceSignal]:
        """Extract all traceable signals from a POI's name and allowed attributes."""

        signals: list[EvidenceSignal] = []

        if poi.name and poi.name.strip():
            signals.extend(self._extract_name_signals(poi.name))

        for field_key, source_label, text in self._iter_allowed_text_fields(poi):
            signals.extend(
                self._extract_attribute_signals(
                    field_key=field_key,
                    source_label=source_label,
                    text=text,
                )
            )

        return signals

    def classify_poi(self, poi: POI) -> list[POIClassificationDecision]:
        """Classify a single POI via bottom-up Noisy-OR and top-down gating."""

        signals = self.extract_poi_evidence(poi)
        if not signals:
            return []

        direct_probs: dict[str, float] = {}
        direct_signals: dict[str, list[EvidenceSignal]] = defaultdict(list)
        for signal in signals:
            direct_signals[signal.concept_id].append(signal)

        for concept_id, concept_signals in direct_signals.items():
            # Aggregate independent signals with Noisy-OR.
            complement = 1.0
            for sig in concept_signals:
                complement *= 1.0 - min(max(sig.weight, 0.0), 0.99)
            direct_probs[concept_id] = 1.0 - complement

        subtree_probs: dict[str, float] = {}

        def _compute_subtree_prob(concept_id: str) -> float:
            if concept_id in subtree_probs:
                return subtree_probs[concept_id]
            complement = 1.0 - direct_probs.get(concept_id, 0.0)
            for child_id in self.children_by_id.get(concept_id, ()):
                complement *= 1.0 - _compute_subtree_prob(child_id)
            prob = 1.0 - complement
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

    def induce_from_pois(self, pois: Sequence[POI]) -> Taxonomy:
        """Classify POIs and materialize the active pruned Türkiye taxonomy."""

        if not pois:
            return Taxonomy()

        all_decisions = [
            decision for poi in pois for decision in self.classify_poi(poi)
        ]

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

    def _extract_name_signals(self, name: str) -> list[EvidenceSignal]:
        tokens, norm_tokens, stem_tokens, fold_tokens = _tokenize_text(name)
        signals: list[EvidenceSignal] = []

        for concept_id, compiled in self.compiled.items():
            best_weight = 0.0
            best_text = ""
            best_reason = ""

            for kw in compiled.name_keywords:
                matches = _find_keyword_match_spans(
                    tokens, norm_tokens, stem_tokens, fold_tokens, kw
                )
                if concept_id == "public.services.police":
                    matches = [
                        (idx, text, mult)
                        for idx, text, mult in matches
                        if not _is_honorific_martyr_security_mention(
                            fold_tokens, idx, len(kw.exact_tokens)
                        )
                    ]
                if matches:
                    phrase_len = len(kw.exact_tokens)
                    base = 0.92 if phrase_len >= 2 else 0.88
                    _, match_text, mult = matches[0]
                    weight = base * mult
                    if weight > best_weight:
                        best_weight = weight
                        best_text = match_text
                        best_reason = (
                            f"Name matches concept keyword '{match_text}'"
                        )

            for raw_tok in tokens:
                agentive = extract_agentive_stem(raw_tok)
                if agentive is None:
                    continue
                fold_agentive = _ascii_fold(agentive)
                if (
                    agentive in compiled.agentive_stems
                    or (len(agentive) >= 4 and fold_agentive in compiled.agentive_fold_stems)
                ):
                    weight = 0.92
                    if weight >= best_weight:
                        best_weight = weight
                        best_text = raw_tok
                        best_reason = (
                            f"Turkish specialist '-ci/-cı' suffix on '{raw_tok}' -> '{agentive}'"
                        )

            if best_weight > 0.0:
                signals.append(
                    EvidenceSignal(
                        field="name",
                        source="poi.name",
                        matched_text=best_text,
                        concept_id=concept_id,
                        weight=best_weight,
                        reason=best_reason,
                    )
                )

        for idiom in detect_venue_idioms(name):
            if idiom.concept_id in self.specs_by_id:
                signals.append(
                    EvidenceSignal(
                        field="name",
                        source="poi.name",
                        matched_text=idiom.matched_text,
                        concept_id=idiom.concept_id,
                        weight=idiom.weight,
                        reason=idiom.reason,
                    )
                )

        return signals

    def _iter_allowed_text_fields(
        self,
        poi: POI,
    ) -> list[tuple[str, str | None, str]]:
        seen: set[tuple[str, str]] = set()
        fields: list[tuple[str, str | None, str]] = []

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
                    fields.append((key, obs.source or "observation", value.strip()))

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
                    fields.append((key, "attributes", value.strip()))

        return fields

    def _extract_attribute_signals(
        self,
        *,
        field_key: str,
        source_label: str | None,
        text: str,
    ) -> list[EvidenceSignal]:
        tokens, norm_tokens, stem_tokens, fold_tokens = _tokenize_text(text)
        if not tokens:
            return []

        field_reliability = _RICH_ATTRIBUTE_WEIGHTS.get(field_key, 0.72)
        concept_hits: dict[str, int] = {}
        concept_examples: dict[str, str] = {}

        for concept_id, compiled in self.compiled.items():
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
                raw_weight = (
                    field_reliability
                    * (0.64 + 0.10 * min(hits, 3))
                    * (0.70 + 0.30 * share)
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
            parent_norm = normalize_label(self.specs_by_id[parent_id].label)

            for dec in parent_decisions:
                poi = pois_by_id.get(dec.poi_id)
                if poi is None or not poi.name:
                    continue
                for tok in TOKEN_PATTERN.findall(poi.name):
                    stem = extract_agentive_stem(tok)
                    if stem is None:
                        continue
                    tok_norm = normalize_label(tok)
                    if is_noise_candidate_label(tok_norm):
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
    if any(sig.field == "name" for sig in direct_signals.get(concept_id, ())):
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
