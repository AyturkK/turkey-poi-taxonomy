"""Corpus-driven compositional Turkish concept & compound (tamlama) discovery module."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.concept_induction import (
    CLOSED_CLASS_FUNCTION_WORDS,
    ConceptFrameType,
    InducedConceptCategoryProposal,
    TaxonomyAction,
    TurkishConceptInductionEngine,
    is_latin_turkish_text,
)
from poi_classifier.domain.turkish_morphosyntax import (
    _HEAD_SEMANTIC_ROLES,
    _MODIFIER_SEMANTIC_ROLES,
    CompoundNPAndContextResolver,
    DEFAULT_TURKISH_MORPHOSYNTAX,
    PhraseConstituent,
    PhraseTokenAnalysis,
    ScoredWordHypothesis,
    _is_toponym_token,
    _strip_inflectional_for_bootstrap,
    build_default_morphosyntax_resolver,
    canonical_token_surface,
    describe_compositional_semantics,
)
from poi_classifier.domain.turkiye_ontology import (
    TURKIYE_ONTOLOGY_SPECS,
    OntologyConceptSpec,
)
from poi_classifier.models import POI
from poi_classifier.text import normalize_label

ConstructionType = Literal[
    "possessive_compound",
    "bare_compound",
    "agentive_specialist",
    "single_head",
]

PatternDiscoveryRole = Literal[
    "venue_concept",
    "domain_modifier_pattern",
    "proper_entity_candidate",
]

PATTERN_ROLE_LABELS_TR: dict[PatternDiscoveryRole, str] = {
    "venue_concept": "Mekân / Kavram Örüntüsü (Tamlanan)",
    "domain_modifier_pattern": "Faaliyet / Alan Tamlayan Kalıbı",
    "proper_entity_candidate": "Özel Ad / Marka Adayı (Sol Tamlayan)",
}


@dataclass(frozen=True)
class DistributionalPatternProposal:
    """One recurring CYK subtree pattern proposed for expert review."""

    pattern_key: str
    canonical_label: str
    normalized_pattern: str
    role: PatternDiscoveryRole
    role_label_tr: str
    support: int
    left_accessor_variety: int
    right_accessor_variety: int
    left_contexts: tuple[str, ...]
    right_contexts: tuple[str, ...]
    sample_pois: tuple[str, ...]
    is_known_in_ontology: bool
    is_common_dictionary_word: bool
    requires_expert_review: bool
    suggested_concept_id: str | None
    suggested_category_label: str | None
    possible_category_labels: tuple[str, ...]
    confidence: float
    rationale: str
    expert_review_note: str


@dataclass(frozen=True)
class SeedConceptDefinition:
    """User-supplied custom concept or term definition injected into discovery."""

    concept_id: str
    label: str
    keywords: tuple[str, ...] = ()
    agentive_stems: tuple[str, ...] = ()
    parent_id: str | None = None


@dataclass(frozen=True)
class DiscoveredConceptProposal:
    """One recurring Turkish venue concept/tamlama discovered from a POI corpus."""

    term_key: str
    canonical_label: str
    morphosyntactic_chain: str
    construction_type: ConstructionType
    modifier_lemma: str | None
    modifier_semantic_role: str
    head_lemma: str
    head_semantic_role: str
    support: int
    typo_recovered_count: int
    observed_surface_variants: tuple[str, ...]
    sample_pois: tuple[str, ...]
    is_novel_discovery: bool
    suggested_concept_id: str | None
    suggested_category_label: str | None
    confidence: float
    linguistic_explanation: str
    possible_category_labels: tuple[str, ...] = ()
    left_context_diversity: int = 0


def _turkish_capitalize_word(word: str) -> str:
    if not word:
        return word
    first = "İ" if word[0] == "i" else ("I" if word[0] == "ı" else word[0].upper())
    return first + word[1:]


def _turkish_title_phrase(text: str) -> str:
    return " ".join(_turkish_capitalize_word(w) for w in text.split() if w)


_canonical_token_surface = canonical_token_surface


def _merge_specs_with_custom_concepts(
    base_specs: Sequence[OntologyConceptSpec],
    custom_concepts: Sequence[SeedConceptDefinition],
) -> tuple[OntologyConceptSpec, ...]:
    if not custom_concepts:
        return tuple(base_specs)
    merged: dict[str, OntologyConceptSpec] = {s.id: s for s in base_specs}
    for custom in custom_concepts:
        if custom.concept_id in merged:
            old = merged[custom.concept_id]
            merged[custom.concept_id] = OntologyConceptSpec(
                id=old.id,
                label=custom.label or old.label,
                parent_id=old.parent_id,
                keywords=tuple(dict.fromkeys((*old.keywords, *custom.keywords))),
                attribute_keywords=old.attribute_keywords,
                agentive_stems=tuple(
                    dict.fromkeys((*old.agentive_stems, *custom.agentive_stems))
                ),
                min_descent_confidence=old.min_descent_confidence,
            )
        else:
            merged[custom.concept_id] = OntologyConceptSpec(
                id=custom.concept_id,
                label=custom.label,
                parent_id=custom.parent_id,
                keywords=custom.keywords,
                agentive_stems=custom.agentive_stems,
                min_descent_confidence=0.58,
            )
    return tuple(merged.values())


def _build_known_term_keys(specs: Sequence[OntologyConceptSpec]) -> tuple[set[tuple[str, ...]], set[str]]:
    phrases: set[tuple[str, ...]] = set()
    agentives: set[str] = set()
    for spec in specs:
        for kw in spec.keywords:
            toks = TOKEN_PATTERN.findall(kw)
            if not toks:
                continue
            phrases.add(tuple(_strip_inflectional_for_bootstrap(t) for t in toks))
        for stem in spec.agentive_stems:
            norm = normalize_label(stem)
            if norm:
                agentives.add(norm)
    return phrases, agentives


class TurkishConceptDiscoveryEngine:
    """Mine recurring Turkish tamlama & agentive venue concepts using Layers 1-4."""

    def __init__(
        self,
        *,
        specs: Sequence[OntologyConceptSpec] = TURKIYE_ONTOLOGY_SPECS,
        custom_concepts: Sequence[SeedConceptDefinition] = (),
        resolver: CompoundNPAndContextResolver | None = None,
    ) -> None:
        self.base_specs = tuple(specs)
        self.custom_concepts = tuple(custom_concepts)
        self.specs = _merge_specs_with_custom_concepts(specs, custom_concepts)
        self.specs_by_id: dict[str, OntologyConceptSpec] = {s.id: s for s in self.specs}
        if resolver is not None:
            self.resolver = resolver
        elif not custom_concepts and specs is TURKIYE_ONTOLOGY_SPECS:
            self.resolver = DEFAULT_TURKISH_MORPHOSYNTAX
        else:
            self.resolver = build_default_morphosyntax_resolver(self.specs)
        self._known_phrases, self._known_agentives = _build_known_term_keys(self.specs)
        self.induction_engine = TurkishConceptInductionEngine(
            specs=self.specs,
            resolver=self.resolver,
        )

    def discover_concept_paradigms(
        self,
        pois: Sequence[POI],
        *,
        min_support: int = 2,
    ) -> list[InducedConceptCategoryProposal]:
        """Unify morphological/syntactic frames into basic-level concepts and taxonomy proposals."""
        return self.induction_engine.discover_concept_paradigms(
            pois,
            min_support=min_support,
        )

    @staticmethod
    def proposal_to_seed_concept(
        proposal: InducedConceptCategoryProposal,
    ) -> SeedConceptDefinition:
        """Convert an expert-approved induced concept proposal into a SeedConceptDefinition."""
        return SeedConceptDefinition(
            concept_id=proposal.proposed_concept_id,
            label=proposal.proposed_category_label,
            keywords=proposal.suggested_keywords,
            agentive_stems=proposal.suggested_agentive_stems,
            parent_id=proposal.suggested_parent_id,
        )

    def _infer_concept_suggestion(
        self,
        *,
        mod_lemmas: tuple[str, ...],
        head_lemma: str,
        construction_type: ConstructionType,
        observed_concept_id: str | None,
    ) -> tuple[str | None, str | None, float]:
        if observed_concept_id is not None and observed_concept_id in self.specs_by_id:
            spec = self.specs_by_id[observed_concept_id]
            return spec.id, spec.label, 0.92

        if mod_lemmas:
            comp_sense = self.resolver.lexicon.get_compound_sense(
                mod_lemmas[-1], head_lemma
            )
            if (
                comp_sense is not None
                and comp_sense.concept_id is not None
                and comp_sense.concept_id in self.specs_by_id
            ):
                spec = self.specs_by_id[comp_sense.concept_id]
                return spec.id, spec.label, 0.90

        if construction_type == "agentive_specialist":
            head_norm = normalize_label(head_lemma)
            for spec in self.specs:
                if head_norm in {normalize_label(s) for s in spec.agentive_stems}:
                    return spec.id, spec.label, 0.88
            if mod_lemma_role := _MODIFIER_SEMANTIC_ROLES.get(head_norm):
                if any(w in mod_lemma_role for w in ("yiyecek", "ürün", "mutfak", "içecek", "tatlı")):
                    spec = self.specs_by_id.get("food.restaurants")
                    if spec is not None:
                        return spec.id, spec.label, 0.78

        mod_last = mod_lemmas[-1] if mod_lemmas else ""
        # Compositional head + modifier heuristics for novel Türkiye concepts
        cid: str | None = None
        if head_lemma in {"saha", "kort", "pist", "stadyum", "stat"}:
            cid = (
                "sports_outdoors.facilities.turf"
                if mod_last in {"halı", "futbol"}
                else "sports_outdoors.facilities"
            )
        elif head_lemma in {"stüdyo", "studio", "salon"} and mod_last in {
            "pilates",
            "yoga",
            "jimnastik",
            "spor",
            "fitness",
        }:
            cid = "sports_outdoors.facilities.gyms"
        elif head_lemma == "salon" and mod_last in {"düğün", "balo", "konferans"}:
            cid = "services.events"
        elif head_lemma == "bahçe" and mod_last in {"çay", "kahve"}:
            cid = "food.cafe.tea_gardens"
        elif head_lemma == "bahçe" and mod_last in {"botanik", "millet", "piknik"}:
            cid = "sports_outdoors.parks.parks"
        elif head_lemma == "ocak" and mod_last in {"çay", "kahve"}:
            cid = "food.cafe.tea_gardens"
        elif head_lemma in {"lokanta", "restoran", "sofra", "mutfak", "ocak"}:
            cid = "food.restaurants"
        elif head_lemma in {"fabrika", "imalathane", "atölye"}:
            cid = "services.business.industrial"
        elif head_lemma in {"çiftlik", "sera", "fidanlık"}:
            cid = "services.agriculture"

        if cid is not None and cid in self.specs_by_id:
            return cid, self.specs_by_id[cid].label, 0.78

        # Fallback to head root's lexicon sense
        for entry in self.resolver.lexicon.get_entries(head_lemma):
            for sense in entry.senses:
                if sense.concept_id is not None and sense.concept_id in self.specs_by_id:
                    return sense.concept_id, self.specs_by_id[sense.concept_id].label, 0.72

        return None, None, 0.55

    def _extract_from_constituent_sequence(
        self,
        *,
        constituents: Sequence[PhraseConstituent],
        tokens: Sequence[PhraseTokenAnalysis],
        branch_concept_id: str | None,
    ) -> list[
        tuple[
            str,  # term_key
            tuple[str, ...],  # mod_lemmas
            str,  # head_lemma
            ConstructionType,
            str,  # canonical_label
            str,  # span_decomp
            bool,  # has_poss3
            bool,  # repaired
            str,  # raw_span
            str | None,  # obs_cid
            str | None,  # left_prefix_norm
        ]
    ]:
        extracted = []
        skip_roles = {
            "PROPER_ENTITY",
            "PROPER_ACRONYM",
            "TITLED_PERSON",
            "LOCATION_QUALIFIER",
            "PEELED_LEGAL_SHELL",
            "SUPPRESSED_POSSESSOR_MODIFIER",
            "ADDRESS_HEAD",
            "UNRESOLVED",
        }
        prefix_roles = {
            "PROPER_ENTITY",
            "PROPER_ACRONYM",
            "TITLED_PERSON",
            "LOCATION_QUALIFIER",
            "SUPPRESSED_POSSESSOR_MODIFIER",
        }

        idx = 0
        while idx < len(constituents):
            const = constituents[idx]
            if const.constituent_role in skip_roles:
                idx += 1
                continue

            span_start_c = idx
            span_tokens = tokens[const.start_token_index : const.end_token_index]
            mod_tokens = span_tokens[:-1]
            head_token = span_tokens[-1]

            if (
                const.constituent_role == "GOVERNING_DOMAIN_MODIFIER"
                and idx + 1 < len(constituents)
                and constituents[idx + 1].constituent_role
                in {"CONCEPT_HEAD", "TRANSPARENT_CONTAINER_HEAD"}
            ):
                nxt_const = constituents[idx + 1]
                combined_tokens = tokens[
                    const.start_token_index : nxt_const.end_token_index
                ]
                mod_tokens = combined_tokens[:-1]
                head_token = combined_tokens[-1]
                idx += 2
                span_decomp = " + ".join(
                    t.selected_hypothesis.segmentation.format_chain()
                    if t.selected_hypothesis is not None
                    else t.raw_token
                    for t in combined_tokens
                )
                raw_span = " ".join(t.raw_token for t in combined_tokens)
            else:
                idx += 1
                span_decomp = const.decomposition
                raw_span = const.raw_text

            head_sel = head_token.selected_hypothesis
            head_lemma = (
                head_sel.root_entry.lemma
                if head_sel is not None
                else head_token.normalized_token
            )
            has_poss3 = bool(head_sel is not None and head_sel.has_possessive_3sg)
            has_agentive = bool(head_sel is not None and head_sel.has_agentive)
            mod_lemmas = tuple(
                t.selected_hypothesis.root_entry.lemma
                if t.selected_hypothesis is not None
                else t.normalized_token
                for t in mod_tokens
            )

            if has_agentive and not mod_lemmas:
                ctype: ConstructionType = "agentive_specialist"
            elif mod_lemmas:
                ctype = "possessive_compound" if has_poss3 else "bare_compound"
            else:
                ctype = "single_head"

            repaired = False
            canon_parts: list[str] = []
            for t in (*mod_tokens, head_token):
                canon_t, was_rep = _canonical_token_surface(
                    t.raw_token, t.selected_hypothesis
                )
                canon_parts.append(canon_t)
                if was_rep:
                    repaired = True

            canonical_label = _turkish_title_phrase(" ".join(canon_parts))
            canon_norm = normalize_label(canonical_label)
            term_key = (
                f"{ctype}:{canon_norm}>{head_lemma}"
                if mod_lemmas
                else f"{ctype}:{head_lemma}"
            )

            obs_cid: str | None = None
            if branch_concept_id is not None and branch_concept_id in self.specs_by_id:
                obs_cid = branch_concept_id
            elif (
                head_sel is not None
                and head_sel.sense is not None
                and head_sel.sense.concept_id is not None
            ):
                obs_cid = head_sel.sense.concept_id
            elif len(mod_tokens) == 1 and mod_tokens[0].selected_hypothesis is not None:
                m_sel = mod_tokens[0].selected_hypothesis
                if m_sel.sense is not None and m_sel.sense.concept_id is not None:
                    obs_cid = m_sel.sense.concept_id

            left_parts = [
                normalize_label(c.raw_text)
                for c in constituents[:span_start_c]
                if c.constituent_role in prefix_roles
            ]
            left_prefix = " ".join(p for p in left_parts if p) or None

            extracted.append(
                (
                    term_key,
                    mod_lemmas,
                    head_lemma,
                    ctype,
                    canonical_label,
                    span_decomp,
                    has_poss3,
                    repaired,
                    raw_span,
                    obs_cid,
                    left_prefix,
                )
            )
        return extracted

    def discover_concepts(
        self,
        pois: Sequence[POI],
        *,
        min_support: int = 2,
        include_known_concepts: bool = True,
    ) -> list[DiscoveredConceptProposal]:
        """Extract recurring compositional concepts/tamlamalar across all POI parse branches."""

        if min_support < 1:
            raise ValueError("min_support must be at least 1.")

        grouped_pois: dict[str, set[str]] = defaultdict(set)
        grouped_typo_pois: dict[str, set[str]] = defaultdict(set)
        grouped_variants: dict[str, Counter[str]] = defaultdict(Counter)
        grouped_samples: dict[str, list[str]] = defaultdict(list)
        grouped_left_contexts: dict[str, set[str]] = defaultdict(set)
        grouped_concept_votes: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        grouped_meta: dict[
            str,
            tuple[
                tuple[str, ...],
                str,
                ConstructionType,
                str,
                str,
                bool,
                str | None,
            ],
        ] = {}

        for poi in pois:
            if not poi.name or not poi.name.strip():
                continue
            raw_name = poi.name.strip()
            if not is_latin_turkish_text(raw_name):
                continue
            analysis = self.resolver.analyze_phrase(raw_name)
            if not analysis.constituents:
                continue

            seen_keys_in_poi: set[str] = set()
            seen_variants_in_poi: set[tuple[str, str]] = set()
            has_compound_branch = any(
                b.branch_kind in {"full_compound", "entity_plus_compound"}
                for b in analysis.parse_branches
            )

            # Evaluate primary constituents plus all grammatical parse branches
            candidate_views: list[tuple[Sequence[PhraseConstituent], tuple[str, ...]]] = [
                (analysis.constituents, ())
            ]
            for branch in analysis.parse_branches:
                if (
                    branch.branch_kind == "single_head"
                    and not branch.is_primary_branch
                    and has_compound_branch
                ):
                    continue
                branch_cids = branch.candidate_concept_ids or (
                    (branch.target_concept_id,)
                    if branch.target_concept_id is not None
                    else ()
                )
                candidate_views.append((branch.constituents, branch_cids))

            for seq_consts, branch_cids in candidate_views:
                primary_branch_cid = branch_cids[0] if branch_cids else None
                for (
                    term_key,
                    mod_lemmas,
                    head_lemma,
                    ctype,
                    canonical_label,
                    span_decomp,
                    has_poss3,
                    repaired,
                    raw_span,
                    obs_cid,
                    left_prefix,
                ) in self._extract_from_constituent_sequence(
                    constituents=seq_consts,
                    tokens=analysis.tokens,
                    branch_concept_id=primary_branch_cid,
                ):
                    if term_key not in grouped_meta:
                        grouped_meta[term_key] = (
                            mod_lemmas,
                            head_lemma,
                            ctype,
                            canonical_label,
                            span_decomp,
                            has_poss3,
                            obs_cid,
                        )

                    if left_prefix:
                        grouped_left_contexts[term_key].add(left_prefix)

                    voted_any = False
                    for cand_cid in branch_cids:
                        if cand_cid in self.specs_by_id:
                            grouped_concept_votes[term_key][cand_cid].add(poi.id)
                            voted_any = True
                    if obs_cid is not None and obs_cid in self.specs_by_id:
                        grouped_concept_votes[term_key][obs_cid].add(poi.id)
                        voted_any = True
                    if not voted_any:
                        inferred_cid, _, _ = self._infer_concept_suggestion(
                            mod_lemmas=mod_lemmas,
                            head_lemma=head_lemma,
                            construction_type=ctype,
                            observed_concept_id=obs_cid,
                        )
                        if inferred_cid is not None and inferred_cid in self.specs_by_id:
                            grouped_concept_votes[term_key][inferred_cid].add(poi.id)

                    if (term_key, raw_span) not in seen_variants_in_poi:
                        seen_variants_in_poi.add((term_key, raw_span))
                        grouped_variants[term_key][raw_span] += 1

                    if repaired:
                        grouped_typo_pois[term_key].add(poi.id)

                    if term_key not in seen_keys_in_poi:
                        seen_keys_in_poi.add(term_key)
                        grouped_pois[term_key].add(poi.id)
                        if len(grouped_samples[term_key]) < 5:
                            grouped_samples[term_key].append(raw_name)

        proposals: list[DiscoveredConceptProposal] = []
        for term_key, poi_ids in grouped_pois.items():
            if len(poi_ids) < min_support:
                continue
            (
                mod_lemmas,
                head_lemma,
                ctype,
                canonical_label,
                span_decomp,
                has_poss3,
                obs_cid,
            ) = grouped_meta[term_key]

            canon_stripped = tuple(
                _strip_inflectional_for_bootstrap(tok)
                for tok in TOKEN_PATTERN.findall(canonical_label)
            )
            is_known = (
                (head_lemma in self._known_agentives)
                if ctype == "agentive_specialist"
                else (
                    (*mod_lemmas, head_lemma) in self._known_phrases
                    or canon_stripped in self._known_phrases
                )
            )
            if not include_known_concepts and is_known:
                continue

            votes_by_cid = grouped_concept_votes.get(term_key, {})
            ordered_votes = sorted(
                votes_by_cid.items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
            top_voted_cid = ordered_votes[0][0] if ordered_votes else obs_cid
            sug_cid, sug_label, conf = self._infer_concept_suggestion(
                mod_lemmas=mod_lemmas,
                head_lemma=head_lemma,
                construction_type=ctype,
                observed_concept_id=top_voted_cid,
            )
            possible_labels_list: list[str] = []
            for cid_k, _ in ordered_votes:
                lbl = self.specs_by_id[cid_k].label
                if lbl not in possible_labels_list:
                    possible_labels_list.append(lbl)
            if not possible_labels_list and sug_label is not None:
                possible_labels_list.append(sug_label)

            mod_last = mod_lemmas[-1] if mod_lemmas else None
            mod_role = (
                _MODIFIER_SEMANTIC_ROLES.get(head_lemma, "uzmanlık konusu")
                if ctype == "agentive_specialist"
                else (
                    _MODIFIER_SEMANTIC_ROLES.get(mod_last, "tür/konu tamlayanı")
                    if mod_last
                    else "—"
                )
            )
            head_role = (
                "uzmanlık/servis mekânı yapım eki (-ci/-cı)"
                if ctype == "agentive_specialist"
                else _HEAD_SEMANTIC_ROLES.get(head_lemma, "mekân/hizmet başı")
            )
            explanation = describe_compositional_semantics(
                mod_lemmas,
                head_lemma,
                has_possessive_3sg=has_poss3,
                has_agentive=(ctype == "agentive_specialist"),
            )
            variants = tuple(
                v
                for v, _ in sorted(
                    grouped_variants[term_key].items(),
                    key=lambda item: (-item[1], item[0].casefold()),
                )
            )

            proposals.append(
                DiscoveredConceptProposal(
                    term_key=term_key,
                    canonical_label=canonical_label,
                    morphosyntactic_chain=span_decomp,
                    construction_type=ctype,
                    modifier_lemma=mod_last,
                    modifier_semantic_role=mod_role,
                    head_lemma=head_lemma,
                    head_semantic_role=head_role,
                    support=len(poi_ids),
                    typo_recovered_count=len(grouped_typo_pois.get(term_key, ())),
                    observed_surface_variants=variants,
                    sample_pois=tuple(grouped_samples[term_key]),
                    is_novel_discovery=not is_known,
                    suggested_concept_id=sug_cid,
                    suggested_category_label=sug_label,
                    confidence=conf,
                    linguistic_explanation=explanation,
                    possible_category_labels=tuple(possible_labels_list),
                    left_context_diversity=len(grouped_left_contexts.get(term_key, ())),
                )
            )

        proposals.sort(
            key=lambda p: (
                -p.support,
                0 if p.construction_type != "single_head" else 1,
                p.canonical_label.casefold(),
            )
        )
        return proposals

    def _is_common_dictionary_token(self, token_norm: str) -> bool:
        """Return True if a token is a common non-proper Turkish dictionary word."""
        if not token_norm or token_norm.isdigit():
            return False
        entries = self.resolver.lexicon.get_entries(token_norm)
        if entries:
            return any(
                e.head_role != "PROPER_OR_AMBIGUOUS"
                and not (
                    e.senses
                    and all(s.sense_id.startswith("PROPER") for s in e.senses)
                )
                for e in entries
            )
        # Also check inflected common words (e.g. "boyutlu", "ticari", "dondurma")
        hyps = self.resolver.wrapper.process_word_with_fallback(token_norm)
        if hyps:
            top = hyps[0]
            return (
                not top.segmentation.is_typo_corrected
                and top.morphotactic_prob >= 0.45
                and top.root_entry.head_role != "PROPER_OR_AMBIGUOUS"
                and not (
                    top.sense is not None and top.sense.sense_id.startswith("PROPER")
                )
            )
        return False

    def discover_distributional_patterns(
        self,
        pois: Sequence[POI],
        *,
        min_support: int = 2,
        include_known: bool = True,
    ) -> list[DistributionalPatternProposal]:
        """Discover recurring venue concepts, activity/domain modifiers, and brand/proper candidates.

        Combines formal Turkish CYK parse forests with Left/Right Accessor Variety
        (branching diversity) and a Lexical Common-Word Guard so that:
        - Right-anchored subtrees with diverse left tamlayans (e.g. "Çay Ocağı",
          "5 Boyutlu Sinema", "Dondurma Tesisi") are proposed as ``venue_concept``.
        - Multi-word common-dictionary left tamlayans followed by diverse heads
          (e.g. "Soğuk Hava Dondurma" before "Tesisi" and "Hizmetleri") are
          proposed as ``domain_modifier_pattern``.
        - Left prefixes followed by genuinely different right continuations
          (e.g. "Çaykur" or "Soğuk" before "Hava Dondurma Tesisi" and "Ticari
          Hizmetler") are proposed as ``proper_entity_candidate``, with an
          explicit common-word caution when the word is a standard Turkish
          dictionary adjective/noun.
        """

        if min_support < 2:
            raise ValueError("min_support must be at least 2 for distributional discovery.")

        right_pois: dict[str, set[str]] = defaultdict(set)
        right_left_accessors: dict[str, set[str]] = defaultdict(set)
        right_left_displays: dict[str, Counter[str]] = defaultdict(Counter)
        right_samples: dict[str, list[str]] = defaultdict(list)
        right_concept_votes: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        right_meta: dict[str, tuple[str, tuple[str, ...], str, ConstructionType]] = {}

        left_pois: dict[str, set[str]] = defaultdict(set)
        left_right_accessors: dict[str, set[str]] = defaultdict(set)
        left_right_displays: dict[str, Counter[str]] = defaultdict(Counter)
        left_samples: dict[str, list[str]] = defaultdict(list)
        left_concept_votes: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        left_label_map: dict[str, str] = {}

        for poi in pois:
            if not poi.name or not poi.name.strip():
                continue
            raw_name = poi.name.strip()
            if not is_latin_turkish_text(raw_name):
                continue
            analysis = self.resolver.analyze_phrase(raw_name)
            if not analysis.parse_branches or not analysis.tokens or analysis.is_location_only_reference:
                continue

            tokens = analysis.tokens
            seen_right_in_poi: set[str] = set()
            seen_left_in_poi: set[str] = set()

            for branch in analysis.parse_branches:
                branch_cids = branch.candidate_concept_ids or (
                    (branch.target_concept_id,)
                    if branch.target_concept_id is not None
                    else ()
                )

                # --- A. Right-anchored Tamlanan subtree (venue_concept candidates) ---
                head_const = next(
                    (
                        c
                        for c in reversed(branch.constituents)
                        if c.constituent_role
                        in {
                            "COMPOUND_CONCEPT_HEAD",
                            "CONCEPT_HEAD",
                            "TRANSPARENT_CONTAINER_HEAD",
                        }
                    ),
                    None,
                )
                if head_const is not None:
                    r_start = head_const.start_token_index
                    r_end = head_const.end_token_index
                    r_tokens = tokens[r_start:r_end]
                    head_tok = r_tokens[-1]
                    head_sel = head_tok.selected_hypothesis
                    has_agentive = bool(head_sel is not None and head_sel.has_agentive)
                    if len(r_tokens) >= 2 or has_agentive:
                        canon_parts = [
                            _canonical_token_surface(t.raw_token, t.selected_hypothesis)[0]
                            for t in r_tokens
                        ]
                        canon_label = _turkish_title_phrase(" ".join(canon_parts))
                        norm_pat = normalize_label(canon_label)
                        r_words = norm_pat.split()
                        # A valid right-anchored venue concept CANNOT begin with a closed-class
                        # function word or 1-letter alphabetic article (e.g. "A Car" sliced out of
                        # "Rent A Car", "Of Coffee", "Ve Kebap", "The Hotel") — numeric measure
                        # prefixes like "5 Boyutlu Sinema" remain allowed!
                        starts_with_valid_word = bool(
                            r_words
                            and r_words[0] not in CLOSED_CLASS_FUNCTION_WORDS
                            and (len(r_words[0]) >= 2 or r_words[0].isdigit())
                        )
                        if (
                            norm_pat
                            and len(norm_pat) >= 3
                            and starts_with_valid_word
                            and is_latin_turkish_text(canon_label)
                            and norm_pat not in CLOSED_CLASS_FUNCTION_WORDS
                        ):
                            if r_start == 0:
                                l_acc = "<START>"
                                l_disp = "(Tek başına)"
                            else:
                                l_acc = normalize_label(tokens[r_start - 1].raw_token)
                                l_disp = (
                                    branch.tamlayan_text or tokens[r_start - 1].raw_token
                                )
                            right_left_accessors[norm_pat].add(l_acc)
                            right_left_displays[norm_pat][l_disp] += 1
                            for cid in branch_cids:
                                if cid in self.specs_by_id:
                                    right_concept_votes[norm_pat][cid].add(poi.id)
                            if norm_pat not in right_meta:
                                mod_lemmas = tuple(
                                    t.selected_hypothesis.root_entry.lemma
                                    if t.selected_hypothesis is not None
                                    else t.normalized_token
                                    for t in r_tokens[:-1]
                                )
                                head_lemma = (
                                    head_sel.root_entry.lemma
                                    if head_sel is not None
                                    else head_tok.normalized_token
                                )
                                ctype: ConstructionType = (
                                    "agentive_specialist"
                                    if (has_agentive and not mod_lemmas)
                                    else (
                                        "possessive_compound"
                                        if (head_sel is not None and head_sel.has_possessive_3sg)
                                        else "bare_compound"
                                    )
                                )
                                right_meta[norm_pat] = (
                                    canon_label,
                                    mod_lemmas,
                                    head_lemma,
                                    ctype,
                                )
                            if norm_pat not in seen_right_in_poi:
                                seen_right_in_poi.add(norm_pat)
                                right_pois[norm_pat].add(poi.id)
                                if len(right_samples[norm_pat]) < 5:
                                    right_samples[norm_pat].append(raw_name)

                # --- B. Left-anchored Tamlayan subtree (modifier & proper-entity candidates) ---
                if not branch.tamlayan_text:
                    continue
                if branch.branch_kind == "full_compound" and branch.constituents:
                    full_c = branch.constituents[0]
                    l_start = full_c.start_token_index
                    l_end = full_c.end_token_index - 1
                else:
                    tamlayan_norm = normalize_label(branch.tamlayan_text)
                    left_c = next(
                        (
                            c
                            for c in branch.constituents
                            if c.constituent_role
                            in {
                                "PROPER_ENTITY",
                                "LOCATION_QUALIFIER",
                                "SUPPRESSED_POSSESSOR_MODIFIER",
                                "TITLED_PERSON",
                                "PROPER_ACRONYM",
                            }
                            and c.explanation != "Bağlaç / sözdizimsel ayraç"
                            and normalize_label(c.raw_text) == tamlayan_norm
                        ),
                        None,
                    )
                    if left_c is None:
                        left_c = next(
                            (
                                c
                                for c in branch.constituents
                                if c.constituent_role
                                in {
                                    "PROPER_ENTITY",
                                    "LOCATION_QUALIFIER",
                                    "SUPPRESSED_POSSESSOR_MODIFIER",
                                    "TITLED_PERSON",
                                    "PROPER_ACRONYM",
                                }
                                and c.explanation != "Bağlaç / sözdizimsel ayraç"
                                and normalize_label(c.raw_text)
                                not in CLOSED_CLASS_FUNCTION_WORDS
                            ),
                            None,
                        )
                    if left_c is None:
                        continue
                    l_start = left_c.start_token_index
                    l_end = left_c.end_token_index

                if l_end <= l_start or l_end >= len(tokens):
                    continue
                l_tokens = tokens[l_start:l_end]
                l_canon_parts = [
                    _canonical_token_surface(t.raw_token, t.selected_hypothesis)[0]
                    for t in l_tokens
                ]
                l_canon_label = _turkish_title_phrase(" ".join(l_canon_parts))
                l_norm = normalize_label(l_canon_label)
                l_words = l_norm.split()
                if (
                    not l_norm
                    or len(l_norm) < 3
                    or l_norm.isdigit()
                    or not is_latin_turkish_text(l_canon_label)
                    or l_norm in CLOSED_CLASS_FUNCTION_WORDS
                    or l_words[0] in CLOSED_CLASS_FUNCTION_WORDS
                    or l_words[-1] in CLOSED_CLASS_FUNCTION_WORDS
                ):
                    continue
                if all(
                    _is_toponym_token(t.normalized_token, t.selected_hypothesis)
                    for t in l_tokens
                ):
                    continue
                # Single-word known ontology domain concepts/modifiers ("Spor", "Eğitim", "Sağlık",
                # "Güzellik", "Rehabilitasyon"), concrete venue heads ("Villa"), and institutional/status
                # prefixes ("Özel", "Yeni", "Eski", "Büyük", "T.C.") are NOT proper_entity_candidate brands!
                _STATUS_QUALIFIER_EXCLUSIONS = frozenset(
                    {
                        "özel",
                        "ozel",
                        "yeni",
                        "eski",
                        "büyük",
                        "buyuk",
                        "küçük",
                        "kucuk",
                        "genel",
                        "merkez",
                        "merkezi",
                        "milli",
                        "devlet",
                        "belediye",
                        "ilçe",
                        "ilce",
                        "il",
                        "new",
                        "grand",
                        "tc",
                        "t c",
                        "kardeşler",
                        "kardesler",
                    }
                )
                if l_norm in _STATUS_QUALIFIER_EXCLUSIONS:
                    continue
                if len(l_words) == 1:
                    l_sel0 = l_tokens[0].selected_hypothesis
                    has_non_proper_ont_sense = bool(
                        l_sel0 is not None
                        and l_sel0.sense is not None
                        and l_sel0.sense.concept_id is not None
                        and not l_sel0.sense.sense_id.startswith("PROPER")
                    )
                    is_structural_head_word = bool(
                        l_sel0 is not None
                        and l_sel0.effective_head_role
                        in {"CONCRETE_HEAD", "CONTAINER_HEAD", "ADDRESS_HEAD", "LEGAL_SHELL"}
                    )
                    if (
                        (l_words[0],) in self._known_phrases
                        or l_words[0] in _MODIFIER_SEMANTIC_ROLES
                        or has_non_proper_ont_sense
                        or is_structural_head_word
                    ):
                        continue

                r_acc = normalize_label(tokens[l_end].raw_token)
                r_disp = branch.tamlanan_text or tokens[l_end].raw_token
                left_right_accessors[l_norm].add(r_acc)
                left_right_displays[l_norm][r_disp] += 1
                left_label_map.setdefault(l_norm, l_canon_label)
                for cid in branch_cids:
                    if cid in self.specs_by_id:
                        left_concept_votes[l_norm][cid].add(poi.id)
                if l_norm not in seen_left_in_poi:
                    seen_left_in_poi.add(l_norm)
                    left_pois[l_norm].add(poi.id)
                    if len(left_samples[l_norm]) < 5:
                        left_samples[l_norm].append(raw_name)

        proposals: list[DistributionalPatternProposal] = []

        # 1. Materialize right-anchored venue_concept proposals (filtered by Left Accessor Variety >= 2)
        for norm_pat, poi_ids in right_pois.items():
            l_variety = len(right_left_accessors[norm_pat])
            if len(poi_ids) < min_support or l_variety < 2:
                continue
            canon_label, mod_lemmas, head_lemma, ctype = right_meta[norm_pat]
            canon_stripped = tuple(
                _strip_inflectional_for_bootstrap(tok)
                for tok in TOKEN_PATTERN.findall(canon_label)
            )
            is_known = (
                (head_lemma in self._known_agentives)
                if ctype == "agentive_specialist"
                else (
                    (*mod_lemmas, head_lemma) in self._known_phrases
                    or canon_stripped in self._known_phrases
                )
            )
            if not include_known and is_known:
                continue

            votes = sorted(
                right_concept_votes[norm_pat].items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
            top_cid = votes[0][0] if votes else None
            sug_cid, sug_label, base_conf = self._infer_concept_suggestion(
                mod_lemmas=mod_lemmas,
                head_lemma=head_lemma,
                construction_type=ctype,
                observed_concept_id=top_cid,
            )
            possible_labels: list[str] = []
            for cid_k, _ in votes:
                lbl = self.specs_by_id[cid_k].label
                if lbl not in possible_labels:
                    possible_labels.append(lbl)
            if sug_label is not None and sug_label not in possible_labels:
                possible_labels.insert(0, sug_label)

            l_ctxs = tuple(
                k
                for k, _ in sorted(
                    right_left_displays[norm_pat].items(),
                    key=lambda kv: (-kv[1], kv[0].casefold()),
                )[:6]
            )
            conf = round(min(0.96, base_conf + 0.03 * min(3, l_variety - 1)), 3)
            proposals.append(
                DistributionalPatternProposal(
                    pattern_key=f"venue_concept:{norm_pat}",
                    canonical_label=canon_label,
                    normalized_pattern=norm_pat,
                    role="venue_concept",
                    role_label_tr=PATTERN_ROLE_LABELS_TR["venue_concept"],
                    support=len(poi_ids),
                    left_accessor_variety=l_variety,
                    right_accessor_variety=0,
                    left_contexts=l_ctxs,
                    right_contexts=(),
                    sample_pois=tuple(right_samples[norm_pat]),
                    is_known_in_ontology=is_known,
                    is_common_dictionary_word=all(
                        self._is_common_dictionary_token(w) for w in norm_pat.split()
                    ),
                    requires_expert_review=not is_known,
                    suggested_concept_id=sug_cid,
                    suggested_category_label=sug_label,
                    possible_category_labels=tuple(possible_labels),
                    confidence=conf,
                    rationale=(
                        f"{len(poi_ids)} farklı POI'de {l_variety} ayrı sol bağlamın "
                        f"({', '.join(l_ctxs[:4])}) sağında ortak tamlanan öbeği olarak keşfedildi."
                    ),
                    expert_review_note=(
                        "Ontolojide kayıtlı bilinen mekân kavramı."
                        if is_known
                        else "Yeni keşfedilen mekân/kavram örüntüsü; uzman onayıyla kavram sözlüğüne eklenebilir."
                    ),
                )
            )

        # 2. Materialize left-anchored domain_modifier_pattern & proper_entity_candidate proposals
        #    (filtered strictly by Right Accessor Variety >= 2!)
        for l_norm, poi_ids in left_pois.items():
            r_variety = len(left_right_accessors[l_norm])
            if len(poi_ids) < min_support or r_variety < 2:
                continue
            # Do not duplicate an already discovered venue_concept with the exact same text
            if l_norm in right_pois and len(right_left_accessors[l_norm]) >= 2:
                continue

            canon_label = left_label_map[l_norm]
            words = l_norm.split()
            all_common = all(self._is_common_dictionary_token(w) for w in words)
            r_ctxs = tuple(
                k
                for k, _ in sorted(
                    left_right_displays[l_norm].items(),
                    key=lambda kv: (-kv[1], kv[0].casefold()),
                )[:6]
            )
            votes = sorted(
                left_concept_votes[l_norm].items(),
                key=lambda kv: (-len(kv[1]), kv[0]),
            )
            possible_labels = []
            for cid_k, _ in votes:
                lbl = self.specs_by_id[cid_k].label
                if lbl not in possible_labels:
                    possible_labels.append(lbl)
            sug_cid = votes[0][0] if votes else None
            sug_label = self.specs_by_id[sug_cid].label if sug_cid else None

            if len(words) >= 2 and all_common:
                role: PatternDiscoveryRole = "domain_modifier_pattern"
                conf = round(min(0.90, 0.74 + 0.05 * min(3, r_variety - 1)), 3)
                rationale = (
                    f"Sözlükte geçen {len(words)} ortak sözcükten oluşan '{canon_label}' "
                    f"öbeği, {len(poi_ids)} POI'de {r_variety} farklı sağ başın "
                    f"({', '.join(r_ctxs[:4])}) solunda tutarlı alan/faaliyet kalıbı olarak geçti."
                )
                review_note = (
                    "Yeni faaliyet/alan tamlayan kalıbı adayı; uzman onayıyla tamlama "
                    "tamlayan sözlüğüne eklenebilir."
                )
            else:
                role = "proper_entity_candidate"
                if all_common:
                    # Lexical Common-Word Guard: never blindly promote common adjectives/nouns like "Soğuk"
                    conf = round(min(0.56, 0.36 + 0.06 * min(3, r_variety)), 3)
                    rationale = (
                        f"'{canon_label}' {len(poi_ids)} POI'de {r_variety} farklı sağ devamın "
                        f"({', '.join(r_ctxs[:4])}) solunda tekrarladı."
                    )
                    review_note = (
                        "DİKKAT (Sözlük Kelimesi Freni): Türkçede yaygın sözlük kelimesi "
                        "olduğu için körlemesine özel ad kabul edilmedi; veri setine özgü "
                        "bir marka/özel ad olup olmadığı uzman onayına sunuldu."
                    )
                else:
                    conf = round(min(0.94, 0.78 + 0.05 * min(3, r_variety)), 3)
                    rationale = (
                        f"Sözlük dışı '{canon_label}' ifadesi {len(poi_ids)} POI'de "
                        f"{r_variety} farklı sağ tamlananın ({', '.join(r_ctxs[:4])}) "
                        f"solunda özel ad/marka konumunda tekrarladı."
                    )
                    review_note = (
                        "Yüksek güvenli özel ad / marka adayı; onaylanırsa kurum/marka "
                        "listesine eklenerek sol-tamlayan ayrışımını güçlendirir."
                    )

            proposals.append(
                DistributionalPatternProposal(
                    pattern_key=f"{role}:{l_norm}",
                    canonical_label=canon_label,
                    normalized_pattern=l_norm,
                    role=role,
                    role_label_tr=PATTERN_ROLE_LABELS_TR[role],
                    support=len(poi_ids),
                    left_accessor_variety=0,
                    right_accessor_variety=r_variety,
                    left_contexts=(),
                    right_contexts=r_ctxs,
                    sample_pois=tuple(left_samples[l_norm]),
                    is_known_in_ontology=False,
                    is_common_dictionary_word=all_common,
                    requires_expert_review=True,
                    suggested_concept_id=sug_cid if role == "domain_modifier_pattern" else None,
                    suggested_category_label=sug_label if role == "domain_modifier_pattern" else None,
                    possible_category_labels=tuple(possible_labels),
                    confidence=conf,
                    rationale=rationale,
                    expert_review_note=review_note,
                )
            )

        role_priority: dict[PatternDiscoveryRole, int] = {
            "venue_concept": 0,
            "domain_modifier_pattern": 1,
            "proper_entity_candidate": 2,
        }
        proposals.sort(
            key=lambda p: (
                role_priority[p.role],
                -p.support,
                -p.confidence,
                p.canonical_label.casefold(),
            )
        )
        return proposals
