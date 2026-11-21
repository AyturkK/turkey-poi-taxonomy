"""Corpus-driven compositional Turkish concept & compound (tamlama) discovery module."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.turkish_morphosyntax import (
    _HEAD_SEMANTIC_ROLES,
    _MODIFIER_SEMANTIC_ROLES,
    CompoundNPAndContextResolver,
    DEFAULT_TURKISH_MORPHOSYNTAX,
    PhraseConstituent,
    PhraseTokenAnalysis,
    ScoredWordHypothesis,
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
