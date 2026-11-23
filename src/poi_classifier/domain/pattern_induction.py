"""Unsupervised Two-Stage Subtree Pattern Induction & Semantic Specialization.

Cleanly separates:
  - Stage A (Pure Morpho-Syntactic Subtree Mining): extracts exact and
    boundary-case-abstracted grammatical subtree patterns strictly from
    Layer 1-2 morphological parses and Layer 3A CYK syntax trees (including
    internal nested subtrees, with ZERO semantic or domain hardcoding).
  - Stage B (Semantic Layer Specialization & Distributional Induction):
    groups POIs sharing each discovered grammatical pattern, induces an
    abstract semantic frame from Layer-3B slot behaviors/operators, exposes
    how identical grammatical structures diverge across distinct semantic
    domains (e.g. ``Hamsici Osman`` -> food, ``Lastikçi Fatih`` -> automotive,
    ``Hurdacı Hüseyin'in Mekanı`` -> unseen discovery candidate), and surfaces
    both structural-analogy proposals and multi-branch weighted concept
    emergence across ALL competing N-best candidate trees.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal

from poi_classifier.text import normalize_label

if TYPE_CHECKING:
    from poi_classifier.domain.semantic_world_reasoner import (
        MarginalizedSemanticInference,
    )
    from poi_classifier.domain.turkish_compositional_semantics import (
        EvaluatedSemanticCandidate,
        SemanticTreeNodeTrace,
    )
    from poi_classifier.domain.turkish_morphosyntax import ScoredWordHypothesis

DOMAIN_ROOT_LABELS_TR: dict[str, str] = {
    "food": "Yeme-İçme & Gıda",
    "health": "Sağlık & Medikal",
    "retail": "Perakende & Ticaret",
    "services": "Hizmetler & Teknik",
    "public": "Kamu & Kurumsal",
    "education": "Eğitim & Akademik",
    "lodging": "Konaklama & Turizm",
    "finance": "Finans & Bankacılık",
    "transport": "Ulaşım & Lojistik",
    "culture": "Kültür, Sanat & Spor",
    "religion": "İbadet & Dini Mekânlar",
    "nature": "Park, Doğa & Rekreasyon",
    "address": "Adres / Konum Referansı",
    "unseen": "Ontoloji Dışı (Keşif Adayı)",
    "location_only": "Yalnızca Konum Referansı (Çekinme)",
}

_BOUNDARY_CASES: frozenset[str] = frozenset({"GEN", "LOC", "ABL", "DAT", "ACC"})

_CASE_CODE_BY_FUNC: dict[str, str] = {
    "GENITIVE": "GEN",
    "LOCATIVE": "LOC",
    "ABLATIVE": "ABL",
    "DATIVE": "DAT",
    "ACCUSATIVE": "ACC",
    "INSTRUMENTAL": "INST",
}

_INTERNAL_PEELABLE_RULES: frozenset[str] = frozenset(
    {
        "GEN_MODIFICATION",
        "BARE_MODIFICATION",
        "ADJ_MODIFICATION",
        "NUM_MODIFICATION",
        "MOD_GEN_CHAIN",
    }
)

_STRUCTURAL_MARKERS: tuple[str, ...] = (
    "AGENTIVE",
    "NESS",
    "POSS3",
    "GEN",
    "SPATIAL",
    "INST",
    "COORD",
    "DIR_RANGE",
    "WITH(-LI)",
    "ADJ_REL",
    "DAT",
    "ABL",
    "LOC",
    "ACC",
    "VERB",
)

_TURKISH_LATIN_CHARS: frozenset[str] = frozenset(
    "abcdefghijklmnopqrstuvwxyzçğıöşüâîû0123456789 '-./&"
)


def is_structurally_marked_pattern(canonical_pattern: str) -> bool:
    """True iff the grammatical pattern carries an explicit Turkish morpho-syntactic marker.

    Excludes bare unmarked pairs like ``[NOM_BARE] + [NOM_BARE]`` or ``[NP] + [NOM_BARE]``
    from firing high-confidence structural-analogy proposals on arbitrary adjacent words.
    """
    return any(marker in canonical_pattern for marker in _STRUCTURAL_MARKERS)


def _is_turkish_latin_text(text: str) -> bool:
    low = text.strip().casefold()
    if not low:
        return False
    alpha = [ch for ch in low if ch.isalpha()]
    if not alpha:
        return False
    latin_alpha = sum(1 for ch in alpha if ch in _TURKISH_LATIN_CHARS)
    return (latin_alpha / len(alpha)) >= 0.85


@dataclass(frozen=True)
class ExtractedSubtreePattern:
    """One pure morpho-syntactic binary subtree pattern + its Layer-3B semantic reading."""

    start_token: int
    end_token: int
    raw_text: str
    cyk_rule: str
    cyk_category: str
    is_root: bool
    parent_rule: str | None
    left_text: str
    right_text: str
    left_exact_tag: str
    right_exact_tag: str
    left_canonical_tag: str
    right_canonical_tag: str
    exact_signature: str
    canonical_pattern: str
    peeled_boundary_case: str | None
    operator: str
    left_semantic_role_tr: str
    right_semantic_role_tr: str
    semantic_role_tr: str
    concept_ids: tuple[str, ...]
    head_lemma: str | None
    head_surface: str | None
    depth: int


@dataclass(frozen=True)
class DecisionFactor:
    """One explicit scoring/decision factor explaining why a candidate tree won or lost."""

    source_layer: Literal["L1_L2_MORPH", "L3A_CYK", "L3B_OPERATOR", "L3B_COHESION", "L4_TYPO"]
    kind: str
    delta: float
    span_text: str
    explanation_tr: str


@dataclass(frozen=True)
class GrammaticalPatternInstance:
    """One POI subtree matching a mined pure grammatical pattern."""

    poi_index: int
    poi_text: str
    matched_span: str
    left_text: str
    right_text: str
    exact_signature: str
    cyk_rule: str
    is_root: bool
    parent_rule: str | None
    peeled_boundary_case: str | None
    candidate_rank: int
    candidate_posterior: float
    operator: str
    left_semantic_role_tr: str
    right_semantic_role_tr: str
    domain_root: str
    domain_root_label_tr: str
    concept_id: str | None
    concept_label_tr: str | None
    head_surface: str | None
    head_lemma: str | None
    has_proper_or_toponym_anchor: bool = False


@dataclass(frozen=True)
class SemanticSpecializationGroup:
    """Semantic domain subgroup inside a single shared grammatical pattern."""

    domain_root: str
    domain_root_label_tr: str
    concept_ids: tuple[str, ...]
    concept_labels_tr: tuple[str, ...]
    poi_count: int
    weighted_support: float
    example_spans: tuple[str, ...]
    example_pois: tuple[str, ...]
    head_terms: tuple[str, ...]


@dataclass(frozen=True)
class InductiveConceptProposal:
    """Unseen candidate term inferred via structural analogy inside a frequent grammatical pattern."""

    candidate_term: str
    source_poi: str
    matched_span: str
    shared_grammatical_pattern: str
    induced_semantic_frame_tr: str
    inferred_role_tr: str
    anchor_examples: tuple[str, ...]
    anchor_domains: tuple[str, ...]
    confidence: float
    rationale_tr: str


@dataclass(frozen=True)
class MinedGrammaticalPattern:
    """One unsupervised grammatical subtree pattern paired with Layer-3B semantic specialization."""

    pattern_id: str
    canonical_pattern: str
    exact_variants: tuple[str, ...]
    cyk_rules: tuple[str, ...]
    poi_support: int
    weighted_support: float
    root_match_count: int
    nested_match_count: int
    induced_semantic_frame_tr: str
    dominant_operators: tuple[str, ...]
    unique_domain_count: int
    semantic_divergence_entropy: float
    semantic_specialization_summary_tr: str
    specializations: tuple[SemanticSpecializationGroup, ...]
    instances: tuple[GrammaticalPatternInstance, ...]
    inductive_proposals: tuple[InductiveConceptProposal, ...] = ()
    is_structurally_marked: bool = True


@dataclass(frozen=True)
class WeightedConceptEmergence:
    """Cross-POI accumulation of a candidate concept across ALL N-best Layer-3B branches."""

    concept_text: str
    raw_poi_count: int
    winner_poi_count: int
    alt_only_poi_count: int
    weighted_support: float
    max_posterior: float
    status: Literal["strong_recurring", "emerging_candidate", "low_prob_alternative"]
    status_label_tr: str
    example_pois: tuple[str, ...]
    source_brackets: tuple[str, ...]


@dataclass(frozen=True)
class SemanticWorldPatternInstance:
    """One surviving SemanticWorld matching a multi-part semantic schema pattern."""

    poi_index: int
    poi_text: str
    world_rank: int
    world_posterior: float
    branch_kind: str
    source_brackets: str
    gloss_tr: str
    predicates: tuple[str, ...]


@dataclass(frozen=True)
class MinedSemanticWorldPattern:
    """Recurring multi-part semantic schema mined across all surviving SemanticWorlds."""

    schema_id: str
    schema_signature: str
    poi_support: int
    weighted_support: float
    branch_kinds: tuple[str, ...]
    dominant_predicates: tuple[str, ...]
    dominant_venues: tuple[str, ...]
    summary_tr: str
    instances: tuple[SemanticWorldPatternInstance, ...]


@dataclass(frozen=True)
class AnchoredSlotMotif:
    """Semi-lexicalized structural cue anchored to a recurring semantic slot (e.g. '"seyyar" + <MESLEK(-CI)>')."""

    motif_id: str
    motif_key: str
    slot_position: Literal["PREFIX_MODIFIER", "HEAD_CARRIER", "TITLE_PREFIX"]
    slot_position_label_tr: str
    lexical_anchor: str
    poi_support: int
    weighted_support: float
    status: Literal["recurring_motif", "observing"]
    status_label_tr: str
    example_spans: tuple[str, ...]
    example_pois: tuple[str, ...]
    rationale_tr: str


@dataclass(frozen=True)
class CrossConstructionEvidence:
    """One world-level logical-predicate attestation supporting a discovered concept."""

    poi_text: str
    construction_type: str
    predicate_notation: str
    world_posterior: float
    source_brackets: str


@dataclass(frozen=True)
class CrossConstructionConceptCandidate:
    """Predicate-grounded concept accumulated across distinct grammatical constructions & competing worlds."""

    concept_term: str
    concept_kind: Literal["PRODUCT_OR_DOMAIN", "OCCUPATION_SPECIALTY", "COMPOUND_CONCEPT"]
    concept_kind_label_tr: str
    poi_support: int
    weighted_support: float
    construction_types: tuple[str, ...]
    distinct_construction_count: int
    known_in_ontology: bool
    status: Literal["cross_construction_verified", "recurring_concept", "emerging_single"]
    status_label_tr: str
    example_pois: tuple[str, ...]
    evidence: tuple[CrossConstructionEvidence, ...]
    rationale_tr: str


@dataclass(frozen=True)
class ChainEntityCandidate:
    """Named business or localized entity evaluated under high-evidence chain thresholds.

    Separates generic type concepts (low threshold: e.g. 'köfteci', 'açık ceza infaz kurumu')
    from named businesses / localized institutions ('köfteci yusuf', 'aydın açık ceza infaz kurumu'),
    requiring strong exact-name recurrence (>= min_chain_support) before proposing a chain brand!
    """

    entity_text: str
    exact_poi_count: int
    weighted_support: float
    min_chain_support: int
    has_toponym_anchor: bool
    toponym_anchor_text: str | None
    decomposed_generic_concepts: tuple[str, ...]
    status: Literal[
        "chain_brand_candidate",
        "small_multi_branch_observing",
        "localized_instance_suppressed",
        "singleton_named_suppressed",
    ]
    status_label_tr: str
    example_pois: tuple[str, ...]
    rationale_tr: str


@dataclass(frozen=True)
class BatchPOIInput:
    """One analyzed POI item passed into the batch pattern induction engine."""

    poi_index: int
    poi_text: str
    raw_tokens: Sequence[str]
    raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]]
    candidates: Sequence[EvaluatedSemanticCandidate]
    clause_start: int
    world_inference: MarginalizedSemanticInference | None = None
    toponym_indices: frozenset[int] = frozenset()
    title_indices: frozenset[int] = frozenset()


@dataclass(frozen=True)
class BatchPatternInductionResult:
    """Complete Stage-A + Stage-B + Stage-C (Semantic World) induction result over a batch of POIs."""

    total_pois: int
    total_candidate_trees_scanned: int
    total_subtrees_extracted: int
    recurring_pattern_count: int
    grammatical_patterns: tuple[MinedGrammaticalPattern, ...]
    inductive_proposals: tuple[InductiveConceptProposal, ...]
    weighted_concept_emergence: tuple[WeightedConceptEmergence, ...]
    total_semantic_worlds_scanned: int = 0
    world_schema_patterns: tuple[MinedSemanticWorldPattern, ...] = ()
    anchored_slot_motifs: tuple[AnchoredSlotMotif, ...] = ()
    cross_construction_concepts: tuple[CrossConstructionConceptCandidate, ...] = ()
    chain_brand_candidates: tuple[ChainEntityCandidate, ...] = ()
    min_chain_support: int = 5


# ---------------------------------------------------------------------------
# Stage A: Pure Morpho-Syntactic Leaf Tagging & Subtree Pattern Extraction
# ---------------------------------------------------------------------------


def _hyp_functions(h: ScoredWordHypothesis) -> tuple[str, ...]:
    return tuple(s.function for s in h.applied_suffixes)


def _select_hypothesis_for_cyk_category(
    hyps: Sequence[ScoredWordHypothesis],
    category: str,
) -> ScoredWordHypothesis | None:
    """Pick the Layer-2 morphological hypothesis licensed by CYK's chosen leaf category."""
    if not hyps:
        return None
    if category == "N_POSS3":
        for h in hyps:
            if h.has_possessive_3sg:
                return h
    elif category == "NP_GEN":
        for h in hyps:
            if "GENITIVE" in _hyp_functions(h):
                return h
    elif category == "NP_ACC":
        for h in hyps:
            if "ACCUSATIVE" in _hyp_functions(h):
                return h
    elif category == "NP_DAT":
        for h in hyps:
            if "DATIVE" in _hyp_functions(h):
                return h
    elif category == "NP_ABL":
        for h in hyps:
            if "ABLATIVE" in _hyp_functions(h):
                return h
    elif category == "NP_LOC":
        for h in hyps:
            if "LOCATIVE" in _hyp_functions(h):
                return h
    elif category == "PP_INST":
        for h in hyps:
            if "INSTRUMENTAL" in _hyp_functions(h):
                return h
    elif category == "ADJP_REL":
        for h in hyps:
            if "RELATIONAL_KI" in _hyp_functions(h):
                return h
    elif category == "VERB_HEAD":
        for h in hyps:
            if h.effective_pos == "VERB":
                return h
    elif category == "ADJP":
        for h in hyps:
            if h.effective_pos == "ADJ":
                return h
    elif category == "NP_BARE":
        for h in hyps:
            if h.has_agentive or h.effective_pos == "NOUN":
                if not any(
                    f in {"GENITIVE", "LOCATIVE", "ABLATIVE", "DATIVE", "ACCUSATIVE", "POSSESSIVE_3SG"}
                    for f in _hyp_functions(h)
                ):
                    return h
    return hyps[0]


def _tag_morph_leaf(
    node: SemanticTreeNodeTrace,
    *,
    raw_tokens: Sequence[str],
    raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
    chosen_hyps_by_token: Mapping[int, ScoredWordHypothesis] | None = None,
) -> tuple[str, str, str | None]:
    """Return ``(exact_tag, canonical_tag, outer_case)`` strictly from L1-L2 + L3A."""
    cat = node.category
    start = node.start_token
    end = node.end_token
    span_len = end - start

    # Closed syntactic classes from Layer 3A
    if cat == "CONJ":
        return "CONJ", "CONJ", None
    if cat == "POSTP_INST":
        return "POSTP_INST", "POSTP_INST", None
    if cat == "N_SPATIAL_REL":
        # Check if locative or bare possessive spatial noun
        hyps = raw_hyps_per_token[start] if start < len(raw_hyps_per_token) else ()
        if hyps and "LOCATIVE" in _hyp_functions(hyps[0]):
            return "SPATIAL_REL+POSS3+LOC", "SPATIAL_REL", None
        return "SPATIAL_REL+POSS3", "SPATIAL_REL", None
    if cat == "ADJP_REL":
        return "NOUN+LOC+KI", "ADJ_REL(-KI)", None
    if cat == "PP_INST":
        return "NOUN+INST", "NOUN+INST", "INST"
    if cat == "VERB_HEAD":
        return "VERB", "VERB", None

    # Apostrophe-genitive multi-token leaf fusion (e.g. "Hüseyin'in", "Kemal'in")
    if span_len >= 2 and cat == "NP_GEN":
        stem_h = (
            chosen_hyps_by_token.get(start)
            if chosen_hyps_by_token is not None
            else None
        )
        if stem_h is None:
            stem_hyps = raw_hyps_per_token[start] if start < len(raw_hyps_per_token) else ()
            stem_h = _select_hypothesis_for_cyk_category(stem_hyps, "NP_BARE")
        if stem_h is None:
            return "OOV+GEN", "NOM_BARE+GEN", "GEN"
        stem_funcs = _hyp_functions(stem_h)
        if stem_h.has_agentive or "AGENTIVE" in stem_funcs:
            return "NOUN+AGENTIVE(-CI)+GEN", "NOUN+AGENTIVE(-CI)+GEN", "GEN"
        if "NESS_ABSTRACTION" in stem_funcs:
            return "NOUN+NESS(-LIK)+GEN", "NOUN+NESS(-LIK)+GEN", "GEN"
        return "NOUN+GEN", "NOM_BARE+GEN", "GEN"

    # Standard single-token leaf: prefer THIS candidate's exact chosen morphological reading!
    raw_tok = raw_tokens[start] if start < len(raw_tokens) else node.raw_text
    h = (
        chosen_hyps_by_token.get(start)
        if chosen_hyps_by_token is not None
        else None
    )
    if h is None:
        hyps = raw_hyps_per_token[start] if start < len(raw_hyps_per_token) else ()
        h = _select_hypothesis_for_cyk_category(hyps, cat)

    if h is None:
        cleaned = raw_tok.strip().replace(".", "").replace(",", "")
        if cleaned.isdigit():
            return "NUM", "NUM", None
        if cat == "NP_GEN":
            return "OOV+GEN", "NOM_BARE+GEN", "GEN"
        return "OOV_BARE", "NOM_BARE", None

    funcs = _hyp_functions(h)
    deriv_tag: str | None = None
    if h.has_agentive or "AGENTIVE" in funcs:
        deriv_tag = "NOUN+AGENTIVE(-CI)"
    elif "NESS_ABSTRACTION" in funcs:
        deriv_tag = "NOUN+NESS(-LIK)"
    elif "WITH_LI" in funcs:
        deriv_tag = "ADJ+WITH(-LI)"

    has_poss3 = h.has_possessive_3sg or "POSSESSIVE_3SG" in funcs
    outer_case: str | None = None
    for f in reversed(funcs):
        if f in _CASE_CODE_BY_FUNC:
            outer_case = _CASE_CODE_BY_FUNC[f]
            break

    if deriv_tag is not None:
        exact_base = deriv_tag
        canon_base = deriv_tag
    elif h.effective_pos == "VERB":
        exact_base = "VERB"
        canon_base = "VERB"
    elif h.effective_pos == "ADJ" and cat == "ADJP":
        exact_base = "ADJ_BARE"
        canon_base = "ADJ_BARE"
    elif h.effective_pos == "ADJ" and not has_poss3 and outer_case is None:
        exact_base = "ADJ_BARE"
        canon_base = "NOM_BARE"
    else:
        exact_base = "NOUN_BARE"
        canon_base = "NOM_BARE"

    suffix_parts: list[str] = []
    if has_poss3:
        suffix_parts.append("POSS3")
    if outer_case is not None:
        suffix_parts.append(outer_case)

    if not suffix_parts:
        return exact_base, canon_base, None

    # Clean formatting: "NOUN_BARE" + ["POSS3"] -> "NOUN+POSS3"
    def _join(base: str, parts: Sequence[str]) -> str:
        if base == "NOUN_BARE":
            return "NOUN+" + "+".join(parts)
        if base == "NOM_BARE" and parts == ["POSS3"]:
            return "NOUN+POSS3"
        if base == "NOM_BARE" and "POSS3" in parts:
            return "NOUN+" + "+".join(parts)
        return base + "+" + "+".join(parts)

    return _join(exact_base, suffix_parts), _join(canon_base, suffix_parts), outer_case


def _summarize_child_tag(
    child: SemanticTreeNodeTrace,
    *,
    raw_tokens: Sequence[str],
    raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
    chosen_hyps_by_token: Mapping[int, ScoredWordHypothesis] | None,
    parent_rule: str,
    side: Literal["left", "right"],
) -> tuple[str, str, str | None]:
    """Summarize a binary node's child as ``(exact_tag, canonical_tag, outer_case)``."""
    is_leaf = child.left is None and child.right is None
    if is_leaf:
        ex, ca, oc = _tag_morph_leaf(
            child,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            chosen_hyps_by_token=chosen_hyps_by_token,
        )
        # In DEFINITE_COMPOUND ([NP_GEN] + [N_POSS3]), normalize a single genitive leaf
        # to NP+GEN so "Kemal'in Yeri" and "Hurdacı Hüseyin'in Mekanı" unify cleanly at root!
        if side == "left" and parent_rule == "DEFINITE_COMPOUND" and child.category == "NP_GEN":
            return ex, "NP+GEN", oc
        # In SPATIAL_PP ([NP] + [SPATIAL_REL]), normalize left nominal leaf to NP
        if side == "left" and parent_rule in {"SPATIAL_PP", "SPATIAL_REL_MOD"}:
            return ex, "NP", oc
        return ex, ca, oc

    # Internal subtree child
    cat = child.category
    if cat == "PP_SPATIAL":
        return f"PP_SPATIAL[{child.rule}]", "PP_SPATIAL", None
    if cat == "PP_INST":
        return f"PP_INST[{child.rule}]", "PP_INST", "INST"
    if cat == "PP_DIR_RANGE":
        return "PP_DIR_RANGE[ABL+DAT]", "PP_DIR_RANGE", None
    if cat == "NP_GEN":
        return f"NP_GEN[{child.rule}]", "NP+GEN", "GEN"
    if cat == "NP_POSS":
        if side == "left" and parent_rule in {"SPATIAL_PP", "SPATIAL_REL_MOD"}:
            return f"NP_POSS[{child.rule}]", "NP", None
        return f"NP_POSS[{child.rule}]", "NP+POSS3", None
    if cat == "NP_COORD_MOD":
        return "NP_COORD_MOD", "NP_COORD", None
    if cat == "COORD_TAIL":
        return "COORD_TAIL", "CONJ+NP", None
    if cat == "POI_PHRASE":
        return f"POI_PHRASE[{child.rule}]", "POI_PHRASE", None
    return f"{cat}[{child.rule}]", "NP", None


def _peel_outer_case(tag: str, outer_case: str | None) -> tuple[str, str | None]:
    """Peel a trailing external attachment case (e.g. ``+GEN``) from a canonical tag."""
    if outer_case is None or outer_case not in _BOUNDARY_CASES:
        return tag, None
    suffix = f"+{outer_case}"
    if tag.endswith(suffix):
        stripped = tag[: -len(suffix)]
        if stripped:
            return stripped, outer_case
    return tag, None


def _tree_depth(node: SemanticTreeNodeTrace) -> int:
    if node.left is None and node.right is None:
        return 0
    l_d = _tree_depth(node.left) if node.left is not None else 0
    r_d = _tree_depth(node.right) if node.right is not None else 0
    return 1 + max(l_d, r_d)


def _node_head_surface(
    node: SemanticTreeNodeTrace,
    raw_tokens: Sequence[str],
) -> str | None:
    if node.operator == "APPOSITIVE_PROFESSION_NAME" and node.left is not None:
        return node.left.raw_text
    if node.head_lemma:
        # Try to find surface token matching head_lemma inside span
        for idx in range(node.start_token, min(node.end_token, len(raw_tokens))):
            if normalize_label(raw_tokens[idx]).startswith(node.head_lemma[: min(4, len(node.head_lemma))]):
                return raw_tokens[idx]
    if node.right is not None:
        return node.right.raw_text
    return node.raw_text


def extract_subtree_patterns_from_candidate(
    sem_tree: SemanticTreeNodeTrace,
    *,
    raw_tokens: Sequence[str],
    raw_hyps_per_token: Sequence[Sequence[ScoredWordHypothesis]],
    chosen_hyps_by_token: Mapping[int, ScoredWordHypothesis] | None = None,
) -> list[ExtractedSubtreePattern]:
    """Walk ALL binary nodes of a semantic/CYK tree and extract pure grammatical patterns."""
    extracted: list[ExtractedSubtreePattern] = []

    def _walk(
        node: SemanticTreeNodeTrace,
        *,
        is_root: bool,
        parent_rule: str | None,
    ) -> None:
        if node.left is None or node.right is None:
            return

        l_ex, l_ca, _l_oc = _summarize_child_tag(
            node.left,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            chosen_hyps_by_token=chosen_hyps_by_token,
            parent_rule=node.rule,
            side="left",
        )
        r_ex, r_ca, r_oc = _summarize_child_tag(
            node.right,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            chosen_hyps_by_token=chosen_hyps_by_token,
            parent_rule=node.rule,
            side="right",
        )

        # Pure Turkish Grammar Boundary-Case Abstraction:
        # When an internal subtree (e.g. [Hurdacı Hüseyin'in] inside DEFINITE_COMPOUND
        # "[[Hurdacı Hüseyin'in] Mekanı]") carries an outer attachment case (+GEN) on its
        # right boundary strictly to attach to its parent, peel that external case so the
        # base grammatical pattern ([NOUN+AGENTIVE(-CI)] + [NOM_BARE]) unifies automatically
        # with root-level "Hamsici Osman" and "Lastikçi Fatih"!
        peeled_case: str | None = None
        if not is_root and node.rule in _INTERNAL_PEELABLE_RULES and r_oc in _BOUNDARY_CASES:
            r_ca, peeled_case = _peel_outer_case(r_ca, r_oc)

        exact_sig = f"[{l_ex}] + [{r_ex}]"
        canon_pat = f"[{l_ca}] + [{r_ca}]"

        extracted.append(
            ExtractedSubtreePattern(
                start_token=node.start_token,
                end_token=node.end_token,
                raw_text=node.raw_text,
                cyk_rule=node.rule,
                cyk_category=node.category,
                is_root=is_root,
                parent_rule=parent_rule,
                left_text=node.left.raw_text,
                right_text=node.right.raw_text,
                left_exact_tag=l_ex,
                right_exact_tag=r_ex,
                left_canonical_tag=l_ca,
                right_canonical_tag=r_ca,
                exact_signature=exact_sig,
                canonical_pattern=canon_pat,
                peeled_boundary_case=peeled_case,
                operator=node.operator,
                left_semantic_role_tr=node.left.semantic_role_label_tr,
                right_semantic_role_tr=node.right.semantic_role_label_tr,
                semantic_role_tr=node.semantic_role_label_tr,
                concept_ids=node.concept_ids,
                head_lemma=node.head_lemma,
                head_surface=_node_head_surface(node, raw_tokens),
                depth=_tree_depth(node),
            )
        )

        _walk(node.left, is_root=False, parent_rule=node.rule)
        _walk(node.right, is_root=False, parent_rule=node.rule)

    _walk(sem_tree, is_root=True, parent_rule=None)
    return extracted


# ---------------------------------------------------------------------------
# Single-Candidate Decision Audit ("Neden Bu Karar Verildi?")
# ---------------------------------------------------------------------------


def build_candidate_decision_audit(
    cand: EvaluatedSemanticCandidate,
    winner: EvaluatedSemanticCandidate,
    *,
    used_relaxed: bool,
) -> tuple[list[DecisionFactor], str]:
    """Produce transparent, itemized scoring factors + comparative verdict vs winner."""
    factors: list[DecisionFactor] = [
        DecisionFactor(
            source_layer="L3A_CYK",
            kind=cand.interpretation.winning_root_rule,
            delta=round(cand.structural_prior, 4),
            span_text=cand.interpretation.winning_tree_brackets,
            explanation_tr=(
                f"Katman-3A CYK yapısal ön olasılığı ({cand.interpretation.winning_root_category} / "
                f"{cand.interpretation.winning_root_rule})"
                + (" [gevşetilmiş dilbilgisi]" if (cand.is_colloquial_fallback or used_relaxed) else "")
            ),
        )
    ]

    # Collect every node that added a non-zero Layer-3B local operator bonus
    def _collect_ops(node: SemanticTreeNodeTrace) -> None:
        if node.left is not None:
            _collect_ops(node.left)
        if node.right is not None:
            _collect_ops(node.right)
        if abs(node.local_bonus) >= 1e-4:
            factors.append(
                DecisionFactor(
                    source_layer="L3B_OPERATOR",
                    kind=node.operator,
                    delta=round(node.local_bonus, 4),
                    span_text=node.raw_text,
                    explanation_tr=node.step_explanation,
                )
            )

    _collect_ops(cand.semantic_tree)

    if abs(cand.morph_prior_adjustment) >= 1e-4:
        alt_notes = [
            f"{a.raw_token}→{a.annotated_chain} ({a.word_prob:.2f})"
            for a in cand.leaf_morph_assignments
            if a.is_alternative_reading
        ]
        factors.append(
            DecisionFactor(
                source_layer="L1_L2_MORPH",
                kind="MORPH_READING_PRIOR",
                delta=round(cand.morph_prior_adjustment, 4),
                span_text=", ".join(alt_notes) if alt_notes else cand.semantic_tree.raw_text,
                explanation_tr=(
                    "Katman 1-2 alternatif morfolojik okuma göreli olasılık düzeltmesi"
                    + (f" ({'; '.join(alt_notes)})" if alt_notes else "")
                ),
            )
        )

    if abs(cand.lexical_grounding_bonus) >= 1e-4:
        grounded = [
            f"{a.raw_token}→{a.concept_id}"
            for a in cand.leaf_morph_assignments
            if a.concept_id
        ]
        factors.append(
            DecisionFactor(
                source_layer="L3B_OPERATOR",
                kind="LEXICAL_CONCEPT_GROUNDING",
                delta=round(cand.lexical_grounding_bonus, 4),
                span_text=", ".join(grounded) if grounded else cand.semantic_tree.raw_text,
                explanation_tr=(
                    "Çoklu morfolojik dallar arasında doğrulanmış sözlük/ontoloji kavramı "
                    "taşıyan okuma tercih edildi"
                    + (f" ({'; '.join(grounded)})" if grounded else "")
                ),
            )
        )

    if abs(cand.entity_cohesion_bonus) >= 1e-4:
        for note in cand.cohesion_notes or (
            f"Varlık bütünlüğü düzeltmesi ({cand.entity_cohesion_bonus:+.2f})",
        ):
            factors.append(
                DecisionFactor(
                    source_layer="L3B_COHESION",
                    kind="ENTITY_COHESION",
                    delta=round(cand.entity_cohesion_bonus, 4),
                    span_text=cand.semantic_tree.raw_text,
                    explanation_tr=note,
                )
            )

    for cn in cand.cascade_notes:
        if cn.stage == "STAGE_3_LEXICAL_CONCEPTUAL" and cn.rule_code not in {
            "ENTITY_COHESION_INTACT",
            "ENTITY_COHESION_SPLIT",
        } and abs(cn.delta) >= 1e-4:
            factors.append(
                DecisionFactor(
                    source_layer="L3B_COHESION",
                    kind=cn.rule_code,
                    delta=round(cn.delta, 4),
                    span_text=cn.span_text,
                    explanation_tr=cn.explanation_tr,
                )
            )

    if cand.rank == 1:
        op_count = sum(1 for f in factors if f.source_layer == "L3B_OPERATOR")
        extra_parts: list[str] = []
        if abs(cand.entity_cohesion_bonus) >= 1e-4:
            extra_parts.append(f"varlık bütünlüğü ({cand.entity_cohesion_bonus:+.2f})")
        if abs(cand.conceptual_plausibility_bonus) >= 1e-4:
            extra_parts.append(f"kavram/sözlük uyumu ({cand.conceptual_plausibility_bonus:+.2f})")
        if abs(cand.morph_prior_adjustment) >= 1e-4:
            extra_parts.append(f"morfoloji önsel ({cand.morph_prior_adjustment:+.3f})")
        if abs(cand.lexical_grounding_bonus) >= 1e-4:
            extra_parts.append(f"sözlük temellendirme ({cand.lexical_grounding_bonus:+.2f})")
        extra_txt = (" + " + " + ".join(extra_parts)) if extra_parts else ""
        verdict = (
            f"Baskın yorum (#1, %{cand.posterior_prob * 100:.1f} sonsal olasılık): "
            f"CYK ön olasılığı ({cand.structural_prior:.3f}) + "
            f"{op_count} anlamsal etken ({cand.semantic_bonus:+.3f})"
            f"{extra_txt} = {cand.total_score:.4f}."
        )
    else:
        diff_total = round(cand.total_score - winner.total_score, 4)
        diff_cyk = round(cand.structural_prior - winner.structural_prior, 4)
        diff_sem = round(cand.semantic_bonus - winner.semantic_bonus, 4)
        diff_coh = round(cand.entity_cohesion_bonus - winner.entity_cohesion_bonus, 4)
        diff_conc = round(
            cand.conceptual_plausibility_bonus - winner.conceptual_plausibility_bonus, 4
        )
        diff_lex = round(cand.lexical_grounding_bonus - winner.lexical_grounding_bonus, 4)
        reasons: list[str] = []
        if diff_conc < -0.01:
            reasons.append(f"daha düşük sözlük/kavram uyumu ({diff_conc:+.2f})")
        if diff_coh < -0.01:
            reasons.append(f"varlık bütünlüğü cezası ({diff_coh:+.2f})")
        if diff_sem < -0.01:
            reasons.append(f"daha düşük bileşimsel anlam bonusu ({diff_sem:+.3f})")
        if diff_lex < -0.01:
            reasons.append(f"daha zayıf sözlük/kavram temellendirmesi ({diff_lex:+.2f})")
        if diff_cyk < -0.01:
            reasons.append(f"daha düşük CYK yapısal ön olasılığı ({diff_cyk:+.3f})")
        if not reasons:
            reasons.append("eşit/yakın skor nedeniyle bağ kırma sırası")
        verdict = (
            f"Alternatif dal (#{cand.rank}, %{cand.posterior_prob * 100:.1f}): "
            f"Kazanan #1'e göre Δ = {diff_total:+.4f} ({', '.join(reasons)}); "
            "mantıksal olarak imkânsız olmadığı için düşük olasılıkla korundu."
        )

    return factors, verdict


# ---------------------------------------------------------------------------
# Stage B: Batch Grammatical-to-Semantic Pattern Induction & Divergence
# ---------------------------------------------------------------------------


def _resolve_domain_for_node(
    concept_ids: Sequence[str],
    *,
    is_location_only: bool,
    ontology_root_by_id: Mapping[str, str],
    ontology_label_by_id: Mapping[str, str],
) -> tuple[str, str, str | None, str | None]:
    if is_location_only:
        return "location_only", DOMAIN_ROOT_LABELS_TR["location_only"], None, None
    if concept_ids:
        cid = concept_ids[0]
        root = ontology_root_by_id.get(cid, cid.split(".")[0])
        root_lbl = DOMAIN_ROOT_LABELS_TR.get(root, root)
        c_lbl = ontology_label_by_id.get(cid, cid)
        return root, root_lbl, cid, c_lbl
    return "unseen", DOMAIN_ROOT_LABELS_TR["unseen"], None, None


def _normalized_entropy(counts: Sequence[float]) -> float:
    total = sum(counts)
    if total <= 0 or len(counts) <= 1:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    max_h = math.log(len(counts))
    return round(h / max_h, 4) if max_h > 0 else 0.0


def induce_batch_grammatical_and_semantic_patterns(
    items: Sequence[BatchPOIInput],
    *,
    ontology_root_by_id: Mapping[str, str],
    ontology_label_by_id: Mapping[str, str],
    min_pattern_support: int = 2,
    known_ontology_terms: frozenset[str] = frozenset(),
    min_chain_support: int = 5,
) -> BatchPatternInductionResult:
    """Mine pure grammatical subtree patterns and specialize them semantically across a batch."""
    total_trees = 0
    total_subtrees = 0

    # 1. Extract subtrees from ALL competing candidates per POI.
    # Marginalize posterior probability across all competing trees of the same POI
    # that share the exact same (canonical_pattern, start_token, end_token) span:
    #   P(subtree S | POI) = sum_{t: S in t} P(t | POI)   (Law of Total Probability)
    best_instance_by_key: dict[
        tuple[str, int, int, int], GrammaticalPatternInstance
    ] = {}
    marginal_prob_by_key: dict[tuple[str, int, int, int], float] = defaultdict(float)

    # Cross-POI weighted concept emergence across ALL N-best branches
    concept_poi_weights: dict[str, dict[int, float]] = defaultdict(dict)
    concept_winner_pois: dict[str, set[int]] = defaultdict(set)
    concept_all_pois: dict[str, set[int]] = defaultdict(set)
    concept_examples: dict[str, list[str]] = defaultdict(list)
    concept_brackets: dict[str, list[str]] = defaultdict(list)

    # Track named/toponym-anchored full POI names so generic concept discovery NEVER conflates
    # single/low-count named businesses or localized institutions with generic type concepts!
    named_full_poi_texts: set[str] = set()
    for item in items:
        wi0 = item.world_inference
        if wi0 is not None and wi0.worlds:
            top_w = wi0.worlds[0]
            if top_w.named_instance_text:
                named_full_poi_texts.add(top_w.named_instance_text)
        if item.toponym_indices:
            named_full_poi_texts.add(normalize_label(item.poi_text))

    for item in items:
        for cand in item.candidates:
            total_trees += 1
            chosen_map = (
                dict(cand.chosen_hyps_by_token)
                if cand.chosen_hyps_by_token
                else None
            )
            subtrees = extract_subtree_patterns_from_candidate(
                cand.semantic_tree,
                raw_tokens=item.raw_tokens,
                raw_hyps_per_token=item.raw_hyps_per_token,
                chosen_hyps_by_token=chosen_map,
            )
            total_subtrees += len(subtrees)

            # Fallback domain from phrase-level subject entity if subtree itself has no direct cid
            cand_cids: list[str] = []
            for subj in cand.interpretation.subject_entities:
                for cid in subj.composed_concept_ids:
                    if cid not in cand_cids:
                        cand_cids.append(cid)

            def _span_has_anchor(s_tok: int, e_tok: int) -> bool:
                for k in range(s_tok, e_tok):
                    if k in item.toponym_indices or k in item.title_indices:
                        return True
                    ch_h = chosen_map.get(k) if chosen_map is not None else None
                    if ch_h is None:
                        raw_k = (
                            item.raw_hyps_per_token[k]
                            if k < len(item.raw_hyps_per_token)
                            else ()
                        )
                        if not raw_k or chosen_map is not None:
                            return True
                    elif ch_h.effective_pos == "PROPER":
                        return True
                return False

            for sub in subtrees:
                effective_cids = sub.concept_ids or (
                    tuple(cand_cids) if sub.is_root else ()
                )
                dom_root, dom_lbl, cid, c_lbl = _resolve_domain_for_node(
                    effective_cids,
                    is_location_only=(
                        sub.operator == "LOCATION_ONLY_REF"
                        or (sub.is_root and cand.interpretation.is_location_only_reference)
                    ),
                    ontology_root_by_id=ontology_root_by_id,
                    ontology_label_by_id=ontology_label_by_id,
                )
                span_anchored = _span_has_anchor(sub.start_token, sub.end_token)
                inst = GrammaticalPatternInstance(
                    poi_index=item.poi_index,
                    poi_text=item.poi_text,
                    matched_span=sub.raw_text,
                    left_text=sub.left_text,
                    right_text=sub.right_text,
                    exact_signature=sub.exact_signature,
                    cyk_rule=sub.cyk_rule,
                    is_root=sub.is_root,
                    parent_rule=sub.parent_rule,
                    peeled_boundary_case=sub.peeled_boundary_case,
                    candidate_rank=cand.rank,
                    candidate_posterior=cand.posterior_prob,
                    operator=sub.operator,
                    left_semantic_role_tr=sub.left_semantic_role_tr,
                    right_semantic_role_tr=sub.right_semantic_role_tr,
                    domain_root=dom_root,
                    domain_root_label_tr=dom_lbl,
                    concept_id=cid,
                    concept_label_tr=c_lbl,
                    head_surface=sub.head_surface,
                    head_lemma=sub.head_lemma,
                    has_proper_or_toponym_anchor=span_anchored,
                )
                dedup_key = (
                    sub.canonical_pattern,
                    item.poi_index,
                    sub.start_token,
                    sub.end_token,
                )
                marginal_prob_by_key[dedup_key] = min(
                    1.0, round(marginal_prob_by_key[dedup_key] + cand.posterior_prob, 4)
                )
                prev = best_instance_by_key.get(dedup_key)
                if prev is None or inst.candidate_posterior > prev.candidate_posterior:
                    best_instance_by_key[dedup_key] = inst

            # Accumulate N-best discovery candidates (weighted by candidate posterior!)
            seen_in_cand: set[str] = set()
            for dc in cand.discovery_candidates:
                norm_dc = normalize_label(dc)
                if not norm_dc or norm_dc in seen_in_cand:
                    continue
                seen_in_cand.add(norm_dc)
                concept_all_pois[norm_dc].add(item.poi_index)
                if cand.rank == 1:
                    concept_winner_pois[norm_dc].add(item.poi_index)
                prev_w = concept_poi_weights[norm_dc].get(item.poi_index, 0.0)
                concept_poi_weights[norm_dc][item.poi_index] = min(
                    1.0, round(prev_w + cand.posterior_prob, 4)
                )
                if item.poi_text not in concept_examples[norm_dc]:
                    concept_examples[norm_dc].append(item.poi_text)
                if cand.interpretation.winning_tree_brackets not in concept_brackets[norm_dc]:
                    concept_brackets[norm_dc].append(cand.interpretation.winning_tree_brackets)

    # 2. Group instances by canonical pure grammatical pattern (using marginalized span posteriors)
    grouped_by_pattern: dict[str, list[GrammaticalPatternInstance]] = defaultdict(list)
    for dedup_key, inst in best_instance_by_key.items():
        canon_pat = dedup_key[0]
        marg_p = marginal_prob_by_key.get(dedup_key, inst.candidate_posterior)
        inst_marg = GrammaticalPatternInstance(
            poi_index=inst.poi_index,
            poi_text=inst.poi_text,
            matched_span=inst.matched_span,
            left_text=inst.left_text,
            right_text=inst.right_text,
            exact_signature=inst.exact_signature,
            cyk_rule=inst.cyk_rule,
            is_root=inst.is_root,
            parent_rule=inst.parent_rule,
            peeled_boundary_case=inst.peeled_boundary_case,
            candidate_rank=inst.candidate_rank,
            candidate_posterior=marg_p,
            operator=inst.operator,
            left_semantic_role_tr=inst.left_semantic_role_tr,
            right_semantic_role_tr=inst.right_semantic_role_tr,
            domain_root=inst.domain_root,
            domain_root_label_tr=inst.domain_root_label_tr,
            concept_id=inst.concept_id,
            concept_label_tr=inst.concept_label_tr,
            head_surface=inst.head_surface,
            head_lemma=inst.head_lemma,
            has_proper_or_toponym_anchor=inst.has_proper_or_toponym_anchor,
        )
        grouped_by_pattern[canon_pat].append(inst_marg)

    mined_patterns: list[MinedGrammaticalPattern] = []
    all_proposals: list[InductiveConceptProposal] = []
    seen_proposal_terms: set[str] = set()

    for idx_pat, (canon_pat, raw_insts) in enumerate(grouped_by_pattern.items()):
        # Keep highest-posterior span per POI for POI-level support counts.
        # Prefer pure-generic spans over toponym/proper-anchored outer roots when both exist
        # inside the same POI (e.g. "[Açık Ceza İnfaz Kurumu]" over "[Aydın Açık Ceza İnfaz Kurumu]")!
        per_poi_best: dict[int, GrammaticalPatternInstance] = {}
        for inst in raw_insts:
            p = per_poi_best.get(inst.poi_index)
            if p is None:
                per_poi_best[inst.poi_index] = inst
            elif p.has_proper_or_toponym_anchor and not inst.has_proper_or_toponym_anchor and inst.candidate_posterior >= 0.15:
                per_poi_best[inst.poi_index] = inst
            elif (
                p.has_proper_or_toponym_anchor == inst.has_proper_or_toponym_anchor
                and inst.candidate_posterior > p.candidate_posterior
            ):
                per_poi_best[inst.poi_index] = inst

        poi_support = len(per_poi_best)
        weighted_support = round(sum(i.candidate_posterior for i in per_poi_best.values()), 4)
        ordered_insts = sorted(
            per_poi_best.values(),
            key=lambda x: (-x.candidate_posterior, x.poi_index),
        )

        exact_variants = tuple(dict.fromkeys(i.exact_signature for i in ordered_insts))
        cyk_rules = tuple(dict.fromkeys(i.cyk_rule for i in ordered_insts))
        root_count = sum(1 for i in ordered_insts if i.is_root)
        nested_count = sum(1 for i in ordered_insts if not i.is_root)

        # Stage B: Induce abstract semantic frame from slot roles across matched instances
        left_roles = Counter(i.left_semantic_role_tr for i in ordered_insts)
        right_roles = Counter(i.right_semantic_role_tr for i in ordered_insts)
        op_counts = Counter(i.operator for i in ordered_insts)
        dom_left = left_roles.most_common(1)[0][0]
        dom_right = right_roles.most_common(1)[0][0]
        induced_frame = f"[{dom_left}] + [{dom_right}]"
        dom_ops = tuple(op for op, _c in op_counts.most_common(3))

        # Group by semantic domain root to expose semantic specialization / divergence!
        by_domain: dict[str, list[GrammaticalPatternInstance]] = defaultdict(list)
        for inst in ordered_insts:
            by_domain[inst.domain_root].append(inst)

        spec_groups: list[SemanticSpecializationGroup] = []
        for dom_root, d_insts in sorted(
            by_domain.items(),
            key=lambda kv: (kv[0] == "unseen", -len(kv[1]), kv[0]),
        ):
            cids = tuple(dict.fromkeys(i.concept_id for i in d_insts if i.concept_id))
            clbls = tuple(dict.fromkeys(i.concept_label_tr for i in d_insts if i.concept_label_tr))
            spans = tuple(dict.fromkeys(i.matched_span for i in d_insts))
            pois = tuple(dict.fromkeys(i.poi_text for i in d_insts))
            heads = tuple(
                dict.fromkeys(
                    normalize_label(i.head_surface or i.head_lemma or "")
                    for i in d_insts
                    if (i.head_surface or i.head_lemma)
                )
            )
            spec_groups.append(
                SemanticSpecializationGroup(
                    domain_root=dom_root,
                    domain_root_label_tr=DOMAIN_ROOT_LABELS_TR.get(dom_root, dom_root),
                    concept_ids=cids,
                    concept_labels_tr=clbls,
                    poi_count=len(d_insts),
                    weighted_support=round(sum(i.candidate_posterior for i in d_insts), 4),
                    example_spans=spans,
                    example_pois=pois,
                    head_terms=heads,
                )
            )

        known_domains = [g for g in spec_groups if g.domain_root not in {"unseen", "location_only"}]
        unseen_group = next((g for g in spec_groups if g.domain_root == "unseen"), None)
        entropy = _normalized_entropy([g.weighted_support for g in spec_groups])

        if len(known_domains) >= 2 and unseen_group is not None:
            dom_list = ", ".join(g.domain_root_label_tr for g in known_domains)
            summary_tr = (
                f"Saf dilbilgisi düzeyinde {poi_support} ifade aynı {canon_pat} kalıbına uyuyor; "
                f"anlambilim katmanı ise bunları {len(known_domains)} farklı bilinen sektöre ({dom_list}) "
                f"ve {unseen_group.poi_count} ontoloji-dışı yeni aday kavrama ayrıştırıyor."
            )
        elif len(known_domains) >= 2:
            dom_list = ", ".join(g.domain_root_label_tr for g in known_domains)
            summary_tr = (
                f"Aynı dilbilgisel yapı ({canon_pat}) anlambilim katmanında {len(known_domains)} "
                f"farklı anlamsal alana özelleşiyor: {dom_list}."
            )
        elif len(known_domains) == 1 and unseen_group is not None:
            summary_tr = (
                f"{known_domains[0].poi_count} bilinen örnek ({known_domains[0].domain_root_label_tr}) "
                f"ile {unseen_group.poi_count} ontoloji-dışı örnek aynı {canon_pat} dilbilgisel kalıbını "
                "paylaşıyor → dağılımsal çıkarım adayı üretildi."
            )
        elif len(known_domains) == 1:
            summary_tr = (
                f"Bu dilbilgisel kalıp bu derlemde tutarlı biçimde tek bir anlamsal alanda "
                f"({known_domains[0].domain_root_label_tr}) yoğunlaşıyor."
            )
        else:
            summary_tr = (
                f"Kalıp {poi_support} ifadede yinelendi; tüm örnekler henüz ontoloji dışı veya "
                "konum referansı niteliğinde (uzman incelemesine açık)."
            )

        # Stage B3: Distributional Analogical Concept Proposals!
        # Two-Tier Ontological Purity Law:
        #   1. Strictly require a STRUCTURALLY MARKED Turkish grammatical pattern.
        #   2. Scan ALL unseen nested + root spans per POI (so "[Açık Ceza İnfaz Kurumu]"
        #      and "[Ceza İnfaz Kurumu]" are NEVER overwritten by outer "[Aydın Açık Ceza İnfaz Kurumu]").
        #   3. For non-agentive full-span proposals, FORBID spans containing a toponym or proper/person
        #      anchor (e.g. "aydın açık ceza infaz kurumu", "köfteci yusuf"); named businesses/chains
        #      are evaluated strictly under Channel 4's high-recurrence chain_brand_candidates gate!
        is_marked = is_structurally_marked_pattern(canon_pat)
        pat_proposals: list[InductiveConceptProposal] = []
        if (
            is_marked
            and poi_support >= min_pattern_support
            and known_domains
            and unseen_group is not None
        ):
            anchor_insts = [
                i for i in ordered_insts if i.domain_root not in {"unseen", "location_only"} and i.concept_id
            ]
            # Collect ALL distinct (poi_index, matched_span) unseen subtrees from raw_insts
            unseen_by_span: dict[tuple[int, str], GrammaticalPatternInstance] = {}
            for ri in raw_insts:
                if ri.domain_root != "unseen":
                    continue
                ukey = (ri.poi_index, normalize_label(ri.matched_span))
                prev_u = unseen_by_span.get(ukey)
                if prev_u is None or ri.candidate_posterior > prev_u.candidate_posterior:
                    unseen_by_span[ukey] = ri
            unseen_insts = sorted(
                unseen_by_span.values(),
                key=lambda x: (
                    x.has_proper_or_toponym_anchor,
                    -len(x.matched_span.split()),
                    -x.candidate_posterior,
                ),
            )
            anchors_fmt = tuple(
                dict.fromkeys(
                    f"{i.head_surface or i.matched_span} → {i.concept_id}"
                    for i in anchor_insts[:4]
                )
            )
            anchor_doms = tuple(dict.fromkeys(g.domain_root_label_tr for g in known_domains))
            is_agentive_pat = "AGENTIVE" in canon_pat
            for u_inst in unseen_insts:
                is_agentive_inst = is_agentive_pat or u_inst.operator == "APPOSITIVE_PROFESSION_NAME"
                min_p_req = 0.25 if is_agentive_inst else 0.15
                if u_inst.candidate_posterior < min_p_req:
                    continue
                if not is_agentive_inst and u_inst.has_proper_or_toponym_anchor:
                    # Reject toponym/proper-anchored full names as 1-POI generic proposals!
                    continue
                cand_term = normalize_label(
                    u_inst.head_surface if is_agentive_inst else u_inst.matched_span
                )
                if not cand_term or len(cand_term) < 3 or not _is_turkish_latin_text(cand_term):
                    continue
                if cand_term in seen_proposal_terms:
                    continue
                seen_proposal_terms.add(cand_term)
                inferred_role = (
                    "Meslek / Uzmanlık (-CI) İşletmesi"
                    if is_agentive_inst
                    else f"{induced_frame} Kavramı"
                )
                conf = round(
                    min(0.95, 0.55 + 0.12 * len(anchor_insts) + 0.15 * u_inst.candidate_posterior),
                    3,
                )
                prop = InductiveConceptProposal(
                    candidate_term=cand_term,
                    source_poi=u_inst.poi_text,
                    matched_span=u_inst.matched_span,
                    shared_grammatical_pattern=canon_pat,
                    induced_semantic_frame_tr=induced_frame,
                    inferred_role_tr=inferred_role,
                    anchor_examples=anchors_fmt,
                    anchor_domains=anchor_doms,
                    confidence=conf,
                    rationale_tr=(
                        f"'{cand_term}' özel ad/toponim içermeyen saf tür adayıdır; "
                        f"{len(anchor_insts)} bilinen kavram ({', '.join(anchors_fmt[:3])}) ile "
                        f"aynı dilbilgisel örüntüyü ({canon_pat}) paylaştığı için "
                        f"'{inferred_role}' olarak önerildi."
                    ),
                )
                pat_proposals.append(prop)
                all_proposals.append(prop)

        # Specificity bonus so rich grammatical patterns (e.g. AGENTIVE, SPATIAL, GEN) sort above generic [NOM_BARE]+[NOM_BARE]
        mined_patterns.append(
            MinedGrammaticalPattern(
                pattern_id=f"pat-{idx_pat + 1}",
                canonical_pattern=canon_pat,
                exact_variants=exact_variants,
                cyk_rules=cyk_rules,
                poi_support=poi_support,
                weighted_support=weighted_support,
                root_match_count=root_count,
                nested_match_count=nested_count,
                induced_semantic_frame_tr=induced_frame,
                dominant_operators=dom_ops,
                unique_domain_count=len(spec_groups),
                semantic_divergence_entropy=entropy,
                semantic_specialization_summary_tr=summary_tr,
                specializations=tuple(spec_groups),
                instances=tuple(ordered_insts),
                inductive_proposals=tuple(pat_proposals),
                is_structurally_marked=is_marked,
            )
        )

    def _pattern_richness(pat: MinedGrammaticalPattern) -> int:
        s = pat.canonical_pattern
        score = 0
        for marker in ("AGENTIVE", "SPATIAL", "GEN", "POSS3", "NESS", "INST", "COORD", "DIR_RANGE"):
            if marker in s:
                score += 2
        if pat.nested_match_count > 0 and pat.root_match_count > 0:
            score += 2
        return score

    mined_patterns.sort(
        key=lambda p: (
            -(1 if p.poi_support >= min_pattern_support else 0),
            -(1 if p.is_structurally_marked else 0),
            -p.poi_support,
            -_pattern_richness(p),
            -p.weighted_support,
            p.canonical_pattern,
        )
    )
    # Reassign clean sequential pattern IDs after sorting
    mined_patterns = [
        MinedGrammaticalPattern(
            pattern_id=f"G-{i + 1:02d}",
            canonical_pattern=p.canonical_pattern,
            exact_variants=p.exact_variants,
            cyk_rules=p.cyk_rules,
            poi_support=p.poi_support,
            weighted_support=p.weighted_support,
            root_match_count=p.root_match_count,
            nested_match_count=p.nested_match_count,
            induced_semantic_frame_tr=p.induced_semantic_frame_tr,
            dominant_operators=p.dominant_operators,
            unique_domain_count=p.unique_domain_count,
            semantic_divergence_entropy=p.semantic_divergence_entropy,
            semantic_specialization_summary_tr=p.semantic_specialization_summary_tr,
            specializations=p.specializations,
            instances=p.instances,
            inductive_proposals=p.inductive_proposals,
            is_structurally_marked=p.is_structurally_marked,
        )
        for i, p in enumerate(mined_patterns)
    ]

    # 3. Build cross-POI N-best weighted concept emergence list
    #    Two-Tier Guard: full named/toponym-anchored POI strings (e.g. 'köfteci yusuf',
    #    'aydın açık ceza infaz kurumu') must NEVER be promoted as generic emerging concepts
    #    below min_chain_support — they are routed to Channel 4 (chain_brand_candidates)!
    emergence_list: list[WeightedConceptEmergence] = []
    for norm_dc, poi_w_map in concept_poi_weights.items():
        raw_cnt = len(concept_all_pois[norm_dc])
        win_cnt = len(concept_winner_pois[norm_dc])
        alt_only_cnt = len(concept_all_pois[norm_dc] - concept_winner_pois[norm_dc])
        w_sup = round(sum(poi_w_map.values()), 4)
        max_p = round(max(poi_w_map.values()), 4) if poi_w_map else 0.0

        if norm_dc in named_full_poi_texts and raw_cnt < min_chain_support:
            continue

        if raw_cnt >= 2 and w_sup >= 0.60:
            status: Literal["strong_recurring", "emerging_candidate", "low_prob_alternative"] = (
                "strong_recurring"
            )
            status_lbl = "Güçlü Yinelenen Kavram"
        elif win_cnt >= 1 and w_sup >= 0.45:
            status = "emerging_candidate"
            status_lbl = "Gelişen Aday (Tekil Baskın Dal)"
        else:
            status = "low_prob_alternative"
            status_lbl = "Düşük Olasılıklı Alternatif Dal (Gözlemde)"

        emergence_list.append(
            WeightedConceptEmergence(
                concept_text=norm_dc,
                raw_poi_count=raw_cnt,
                winner_poi_count=win_cnt,
                alt_only_poi_count=alt_only_cnt,
                weighted_support=w_sup,
                max_posterior=max_p,
                status=status,
                status_label_tr=status_lbl,
                example_pois=tuple(concept_examples[norm_dc][:5]),
                source_brackets=tuple(concept_brackets[norm_dc][:4]),
            )
        )

    emergence_list.sort(
        key=lambda e: (-e.raw_poi_count, -e.weighted_support, -e.winner_poi_count, e.concept_text)
    )

    # 4. Stage C: Semantic-World-Driven Multi-Expression Discovery
    #    Mines ALL surviving SemanticWorlds per POI across 3 complementary channels:
    #      (C1) Multi-part Semantic World Schema Patterns
    #      (C2) Semi-Lexicalized Anchored Slot Motifs (e.g. '"seyyar" + <MESLEK(-CI)>')
    #      (C3) Predicate-Grounded Cross-Construction Concept Accumulation (e.g. 'midye' from -CI + X Lokantası)
    total_worlds_scanned = 0
    schema_poi_weights: dict[str, dict[int, float]] = defaultdict(dict)
    schema_best_inst: dict[tuple[str, int], SemanticWorldPatternInstance] = {}
    schema_branch_kinds: dict[str, list[str]] = defaultdict(list)
    schema_pred_counts: dict[str, Counter[str]] = defaultdict(Counter)
    schema_venue_counts: dict[str, Counter[str]] = defaultdict(Counter)

    motif_poi_weights: dict[str, dict[int, float]] = defaultdict(dict)
    motif_meta: dict[str, tuple[str, str]] = {}  # motif_key -> (slot_position, lexical_anchor)
    motif_spans: dict[str, list[str]] = defaultdict(list)
    motif_pois: dict[str, list[str]] = defaultdict(list)

    concept_key_poi_weights: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
    concept_key_constrs: dict[tuple[str, str], list[str]] = defaultdict(list)
    concept_key_pois: dict[tuple[str, str], list[str]] = defaultdict(list)
    concept_key_evidence: dict[tuple[str, str], list[CrossConstructionEvidence]] = defaultdict(list)

    _SLOT_POS_LABELS: dict[str, str] = {
        "PREFIX_MODIFIER": "Başa Gelen Niteleyici İşaretçisi",
        "HEAD_CARRIER": "Taşıyıcı / Tür Başı Kalıbı",
        "TITLE_PREFIX": "Ünvan Öneki Kalıbı",
    }
    _CONCEPT_KIND_LABELS: dict[str, str] = {
        "PRODUCT_OR_DOMAIN": "Ürün / Alan Kavramı",
        "OCCUPATION_SPECIALTY": "Meslek / Uzmanlık Kavramı (-CI)",
        "COMPOUND_CONCEPT": "Bileşik Kavram Öbeği",
    }
    _CONSTR_LABELS_TR: dict[str, str] = {
        "AGENTIVE(-CI)": "Meslek/Uzmanlık (-CI) Kökü",
        "INDEFINITE_COMPOUND": "Belirtisiz İsim Tamlaması (X Y-sı)",
        "NOUN_COMPOUND": "Ad Tamlaması (X Y)",
        "POLYMORPHIC_SPEC": "Çok-Biçimli Ticari Uzmanlaşma",
        "MODIFIED_AGENTIVE": "Niteleyicili Uzmanlık Öbeği",
    }

    for item in items:
        wi = item.world_inference
        if wi is None or not wi.worlds:
            continue
        for w in wi.worlds:
            total_worlds_scanned += 1
            wp = float(w.world_posterior)
            if wp <= 0.0:
                continue

            # C1: Multi-part Semantic World Schema Patterns
            sig = w.semantic_schema_signature.strip()
            if sig:
                prev_sw = schema_poi_weights[sig].get(item.poi_index, 0.0)
                schema_poi_weights[sig][item.poi_index] = min(1.0, round(prev_sw + wp, 4))
                inst_key = (sig, item.poi_index)
                prev_inst = schema_best_inst.get(inst_key)
                w_preds = tuple(p.notation for p in w.predicates)
                if prev_inst is None or wp > prev_inst.world_posterior:
                    schema_best_inst[inst_key] = SemanticWorldPatternInstance(
                        poi_index=item.poi_index,
                        poi_text=item.poi_text,
                        world_rank=w.world_rank,
                        world_posterior=round(wp, 4),
                        branch_kind=w.branch_kind,
                        source_brackets=w.source_brackets,
                        gloss_tr=w.gloss_tr,
                        predicates=w_preds,
                    )
                if w.branch_kind not in schema_branch_kinds[sig]:
                    schema_branch_kinds[sig].append(w.branch_kind)
                for p in w.predicates:
                    schema_pred_counts[sig][p.predicate] += 1
                if w.venue_distribution:
                    schema_venue_counts[sig][w.venue_distribution[0].label_tr] += 1

            # C2: Semi-Lexicalized Anchored Slot Motifs
            seen_motifs_in_w: set[str] = set()
            for motif_key, slot_pos, lex_anchor, m_span in w.anchored_motifs:
                if not motif_key or motif_key in seen_motifs_in_w:
                    continue
                seen_motifs_in_w.add(motif_key)
                prev_mw = motif_poi_weights[motif_key].get(item.poi_index, 0.0)
                motif_poi_weights[motif_key][item.poi_index] = min(1.0, round(prev_mw + wp, 4))
                if motif_key not in motif_meta:
                    motif_meta[motif_key] = (slot_pos, lex_anchor)
                if m_span and m_span not in motif_spans[motif_key]:
                    motif_spans[motif_key].append(m_span)
                if item.poi_text not in motif_pois[motif_key]:
                    motif_pois[motif_key].append(item.poi_text)

            # C3: Predicate-Grounded Cross-Construction Concept Accumulation
            seen_c_in_w: set[tuple[str, str, str]] = set()
            for c_term, c_kind, c_constr, c_pred_not in w.extracted_concepts:
                norm_t = normalize_label(c_term)
                if not norm_t or len(norm_t) < 3 or not _is_turkish_latin_text(norm_t):
                    continue
                if (norm_t, c_kind, c_constr) in seen_c_in_w:
                    continue
                seen_c_in_w.add((norm_t, c_kind, c_constr))
                ckey = (norm_t, c_kind)
                prev_cw = concept_key_poi_weights[ckey].get(item.poi_index, 0.0)
                concept_key_poi_weights[ckey][item.poi_index] = min(1.0, round(prev_cw + wp, 4))
                if c_constr not in concept_key_constrs[ckey]:
                    concept_key_constrs[ckey].append(c_constr)
                if item.poi_text not in concept_key_pois[ckey]:
                    concept_key_pois[ckey].append(item.poi_text)
                # Keep one clean evidence row per (POI, construction_type) keeping highest posterior
                existing_ev = next(
                    (
                        idx_e
                        for idx_e, ev in enumerate(concept_key_evidence[ckey])
                        if ev.poi_text == item.poi_text and ev.construction_type == c_constr
                    ),
                    None,
                )
                new_ev = CrossConstructionEvidence(
                    poi_text=item.poi_text,
                    construction_type=c_constr,
                    predicate_notation=c_pred_not,
                    world_posterior=round(wp, 4),
                    source_brackets=w.source_brackets,
                )
                if existing_ev is None:
                    concept_key_evidence[ckey].append(new_ev)
                elif wp > concept_key_evidence[ckey][existing_ev].world_posterior:
                    concept_key_evidence[ckey][existing_ev] = new_ev

    # Finalize C1: MinedSemanticWorldPattern
    world_schemas: list[MinedSemanticWorldPattern] = []
    for sig, poi_w_map in schema_poi_weights.items():
        p_sup = len(poi_w_map)
        w_sup = round(sum(poi_w_map.values()), 4)
        insts = sorted(
            (
                SemanticWorldPatternInstance(
                    poi_index=schema_best_inst[(sig, pidx)].poi_index,
                    poi_text=schema_best_inst[(sig, pidx)].poi_text,
                    world_rank=schema_best_inst[(sig, pidx)].world_rank,
                    world_posterior=poi_w_map[pidx],
                    branch_kind=schema_best_inst[(sig, pidx)].branch_kind,
                    source_brackets=schema_best_inst[(sig, pidx)].source_brackets,
                    gloss_tr=schema_best_inst[(sig, pidx)].gloss_tr,
                    predicates=schema_best_inst[(sig, pidx)].predicates,
                )
                for pidx in poi_w_map
            ),
            key=lambda x: (-x.world_posterior, x.poi_index),
        )
        dom_preds = tuple(p for p, _c in schema_pred_counts[sig].most_common(5))
        dom_venues = tuple(v for v, _c in schema_venue_counts[sig].most_common(4))
        if p_sup >= min_pattern_support:
            sum_tr = (
                f"{p_sup} farklı ifadede (toplam olasılık kütlesi Σp={w_sup:.2f}) tekrar eden "
                f"çok-parçalı anlamsal dünya şeması; baskın yüklemler: {', '.join(dom_preds[:4])}."
            )
        else:
            sum_tr = (
                f"Şimdilik tek ifadede gözlenen anlamsal dünya şeması (Σp={w_sup:.2f}); "
                "benzer ifadeler geldikçe tekrarlı şema olarak güçlenir."
            )
        world_schemas.append(
            MinedSemanticWorldPattern(
                schema_id="SW-00",
                schema_signature=sig,
                poi_support=p_sup,
                weighted_support=w_sup,
                branch_kinds=tuple(schema_branch_kinds[sig]),
                dominant_predicates=dom_preds,
                dominant_venues=dom_venues,
                summary_tr=sum_tr,
                instances=tuple(insts),
            )
        )
    world_schemas.sort(
        key=lambda s: (
            -(1 if s.poi_support >= min_pattern_support else 0),
            -s.poi_support,
            -s.weighted_support,
            s.schema_signature,
        )
    )
    world_schemas = [
        MinedSemanticWorldPattern(
            schema_id=f"SW-{i + 1:02d}",
            schema_signature=s.schema_signature,
            poi_support=s.poi_support,
            weighted_support=s.weighted_support,
            branch_kinds=s.branch_kinds,
            dominant_predicates=s.dominant_predicates,
            dominant_venues=s.dominant_venues,
            summary_tr=s.summary_tr,
            instances=s.instances,
        )
        for i, s in enumerate(world_schemas)
    ]

    # Finalize C2: AnchoredSlotMotif
    anchored_motifs_out: list[AnchoredSlotMotif] = []
    for m_key, poi_w_map in motif_poi_weights.items():
        p_sup = len(poi_w_map)
        w_sup = round(sum(poi_w_map.values()), 4)
        slot_pos_raw, lex_anchor = motif_meta[m_key]
        slot_pos: Literal["PREFIX_MODIFIER", "HEAD_CARRIER", "TITLE_PREFIX"] = (
            slot_pos_raw  # type: ignore[assignment]
        )
        is_rec = p_sup >= min_pattern_support
        m_status: Literal["recurring_motif", "observing"] = (
            "recurring_motif" if is_rec else "observing"
        )
        m_status_lbl = (
            "Tekrarlı Yapısal İşaretçi Adayı" if is_rec else "Gözlemde (Tekil Örnek)"
        )
        if is_rec:
            rat = (
                f"'{lex_anchor}' sözcüğü {p_sup} farklı ifadede (Σp={w_sup:.2f}) aynı "
                f"yapısal konumda ({m_key}) yinelendi → öğrenilebilir kalıp işaretçisi adayı."
            )
        else:
            rat = (
                f"'{lex_anchor}' sözcüğü şu an 1 ifadede ({m_key}, Σp={w_sup:.2f}) gözlendi; "
                "tekrar ettikçe kalıp işaretçisi olarak önerilir."
            )
        anchored_motifs_out.append(
            AnchoredSlotMotif(
                motif_id="M-00",
                motif_key=m_key,
                slot_position=slot_pos,
                slot_position_label_tr=_SLOT_POS_LABELS.get(slot_pos, slot_pos),
                lexical_anchor=lex_anchor,
                poi_support=p_sup,
                weighted_support=w_sup,
                status=m_status,
                status_label_tr=m_status_lbl,
                example_spans=tuple(motif_spans[m_key][:5]),
                example_pois=tuple(motif_pois[m_key][:5]),
                rationale_tr=rat,
            )
        )
    anchored_motifs_out.sort(
        key=lambda m: (
            -(1 if m.status == "recurring_motif" else 0),
            -m.poi_support,
            -m.weighted_support,
            m.motif_key,
        )
    )
    anchored_motifs_out = [
        AnchoredSlotMotif(
            motif_id=f"M-{i + 1:02d}",
            motif_key=m.motif_key,
            slot_position=m.slot_position,
            slot_position_label_tr=m.slot_position_label_tr,
            lexical_anchor=m.lexical_anchor,
            poi_support=m.poi_support,
            weighted_support=m.weighted_support,
            status=m.status,
            status_label_tr=m.status_label_tr,
            example_spans=m.example_spans,
            example_pois=m.example_pois,
            rationale_tr=m.rationale_tr,
        )
        for i, m in enumerate(anchored_motifs_out[:30])
    ]

    # Finalize C3: CrossConstructionConceptCandidate
    cross_concepts_out: list[CrossConstructionConceptCandidate] = []
    for (c_term, c_kind_raw), poi_w_map in concept_key_poi_weights.items():
        c_kind: Literal["PRODUCT_OR_DOMAIN", "OCCUPATION_SPECIALTY", "COMPOUND_CONCEPT"] = (
            c_kind_raw  # type: ignore[assignment]
        )
        p_sup = len(poi_w_map)
        w_sup = round(sum(poi_w_map.values()), 4)
        constrs = tuple(concept_key_constrs[(c_term, c_kind_raw)])
        dist_c = len(constrs)
        is_known = c_term in known_ontology_terms
        if dist_c >= 2 and p_sup >= 2:
            c_status: Literal["cross_construction_verified", "recurring_concept", "emerging_single"] = (
                "cross_construction_verified"
            )
            c_status_lbl = "Çapraz-Yapı Doğrulamalı Kavram"
            constr_tr = " + ".join(_CONSTR_LABELS_TR.get(c, c) for c in constrs)
            rat = (
                f"'{c_term}' kavramı {dist_c} farklı dilbilgisel yapıdan ({constr_tr}) "
                f"toplam {p_sup} ifadede (Σp={w_sup:.2f}) çapraz mantıksal kanıt topladı!"
            )
        elif p_sup >= min_pattern_support:
            c_status = "recurring_concept"
            c_status_lbl = "Yinelenen Kavram Adayı"
            constr_tr = ", ".join(_CONSTR_LABELS_TR.get(c, c) for c in constrs)
            rat = (
                f"'{c_term}' kavramı {p_sup} ifadede ({constr_tr}, Σp={w_sup:.2f}) "
                "aynı mantıksal rolde yinelendi."
            )
        else:
            c_status = "emerging_single"
            c_status_lbl = "Tekil Mantıksal Kavram (Gözlemde)"
            constr_tr = ", ".join(_CONSTR_LABELS_TR.get(c, c) for c in constrs)
            rat = (
                f"'{c_term}' şu an 1 ifadede ({constr_tr}, Σp={w_sup:.2f}) mantıksal yüklemden "
                "çıkarıldı; başka kalıplarda tekrar ettikçe adaya dönüşür."
            )
        ev_sorted = sorted(
            concept_key_evidence[(c_term, c_kind_raw)],
            key=lambda e: (-e.world_posterior, e.poi_text),
        )
        cross_concepts_out.append(
            CrossConstructionConceptCandidate(
                concept_term=c_term,
                concept_kind=c_kind,
                concept_kind_label_tr=_CONCEPT_KIND_LABELS.get(c_kind, c_kind),
                poi_support=p_sup,
                weighted_support=w_sup,
                construction_types=constrs,
                distinct_construction_count=dist_c,
                known_in_ontology=is_known,
                status=c_status,
                status_label_tr=c_status_lbl,
                example_pois=tuple(concept_key_pois[(c_term, c_kind_raw)][:6]),
                evidence=tuple(ev_sorted[:8]),
                rationale_tr=rat,
            )
        )
    cross_concepts_out.sort(
        key=lambda c: (
            -(2 if c.status == "cross_construction_verified" else (1 if c.status == "recurring_concept" else 0)),
            -c.distinct_construction_count,
            -c.poi_support,
            -c.weighted_support,
            c.concept_term,
        )
    )

    # C4: Two-Tier Named Business / Chain Brand Entity Gate
    #     Tracks every named/toponym-anchored full expression separately from generic type concepts:
    #       - Single/few-branch named businesses ('köfteci yusuf' x1..4) -> suppressed/observing
    #       - Localized toponym institutions ('aydın açık ceza infaz kurumu') -> suppressed (generic core extracted!)
    #       - High-recurrence chains ('köfteci yusuf' x >= min_chain_support) -> promoted as Chain Brand Candidate!
    chain_poi_weights: dict[str, dict[int, float]] = defaultdict(dict)
    chain_has_toponym: dict[str, bool] = {}
    chain_toponym_text: dict[str, str | None] = {}
    chain_decomposed: dict[str, list[str]] = defaultdict(list)
    chain_examples: dict[str, list[str]] = defaultdict(list)

    for item in items:
        wi = item.world_inference
        if wi is None or not wi.worlds:
            continue
        top_w = wi.worlds[0]
        if top_w.named_instance_text:
            ent_txt = top_w.named_instance_text
            chain_poi_weights[ent_txt][item.poi_index] = round(
                max(
                    chain_poi_weights[ent_txt].get(item.poi_index, 0.0),
                    float(top_w.world_posterior),
                ),
                4,
            )
            if ent_txt not in chain_has_toponym or top_w.has_toponym_anchor:
                chain_has_toponym[ent_txt] = bool(top_w.has_toponym_anchor)
                chain_toponym_text[ent_txt] = top_w.toponym_anchor_text
            for c_term, _ck, _cc, _cp in top_w.extracted_concepts:
                nt = normalize_label(c_term)
                if nt and nt not in chain_decomposed[ent_txt]:
                    chain_decomposed[ent_txt].append(nt)
            if item.poi_text not in chain_examples[ent_txt]:
                chain_examples[ent_txt].append(item.poi_text)

    chain_candidates_out: list[ChainEntityCandidate] = []
    for ent_txt, poi_w_map in chain_poi_weights.items():
        cnt = len(poi_w_map)
        w_sup = round(sum(poi_w_map.values()), 4)
        has_topo = chain_has_toponym.get(ent_txt, False)
        topo_txt = chain_toponym_text.get(ent_txt)
        decomp = tuple(chain_decomposed[ent_txt][:5])
        decomp_str = ", ".join(f"'{d}'" for d in decomp[:3]) if decomp else "yok"
        if not has_topo and cnt >= min_chain_support:
            st: Literal[
                "chain_brand_candidate",
                "small_multi_branch_observing",
                "localized_instance_suppressed",
                "singleton_named_suppressed",
            ] = "chain_brand_candidate"
            st_lbl = "Yaygın Zincir / Marka Kavram Adayı"
            rat = (
                f"'{ent_txt}' özel işletme adı tam {cnt} farklı POI'de yinelendi "
                f"(zincir eşiği ≥{min_chain_support} aşıldı, Σp={w_sup:.2f}) → "
                "yaygın zincir/marka kavramı olarak önerilmeye hak kazandı."
            )
        elif has_topo:
            st = "localized_instance_suppressed"
            st_lbl = "Toponimli Yerel Örnek (Bütün Önerilmedi)"
            rat = (
                f"'{ent_txt}' yer adı/toponim ('{topo_txt}') içerdiği için tek başına genel "
                f"kavram olarak önerilmedi; içindeki saf tür kavramları ({decomp_str}) ayrıştırıldı."
            )
        elif cnt >= 2:
            st = "small_multi_branch_observing"
            st_lbl = f"Az Şubeli Özel İşletme ({cnt}/{min_chain_support} · Gözlemde)"
            rat = (
                f"'{ent_txt}' {cnt} POI'de görüldü ancak zincir eşiğinin (≥{min_chain_support}) "
                f"altında kaldığı için bütün olarak önerilmedi; iç tür bileşenleri ({decomp_str}) çıkarıldı."
            )
        else:
            st = "singleton_named_suppressed"
            st_lbl = "Tekil Özel İşletme (Kavram Olarak Önerilmedi)"
            rat = (
                f"'{ent_txt}' yalnızca 1 POI'de görülen özel bir işletme adıdır; "
                f"tek başına kavram olarak önerilmedi, içindeki genel tür bileşenleri ({decomp_str}) ayrıştırıldı."
            )
        chain_candidates_out.append(
            ChainEntityCandidate(
                entity_text=ent_txt,
                exact_poi_count=cnt,
                weighted_support=w_sup,
                min_chain_support=min_chain_support,
                has_toponym_anchor=has_topo,
                toponym_anchor_text=topo_txt,
                decomposed_generic_concepts=decomp,
                status=st,
                status_label_tr=st_lbl,
                example_pois=tuple(chain_examples[ent_txt][:5]),
                rationale_tr=rat,
            )
        )

    _CHAIN_STATUS_PRIORITY = {
        "chain_brand_candidate": 3,
        "small_multi_branch_observing": 2,
        "localized_instance_suppressed": 1,
        "singleton_named_suppressed": 0,
    }
    chain_candidates_out.sort(
        key=lambda c: (
            -_CHAIN_STATUS_PRIORITY[c.status],
            -c.exact_poi_count,
            -c.weighted_support,
            c.entity_text,
        )
    )

    recurring_cnt = sum(1 for p in mined_patterns if p.poi_support >= min_pattern_support)
    return BatchPatternInductionResult(
        total_pois=len(items),
        total_candidate_trees_scanned=total_trees,
        total_subtrees_extracted=total_subtrees,
        recurring_pattern_count=recurring_cnt,
        grammatical_patterns=tuple(mined_patterns),
        inductive_proposals=tuple(all_proposals),
        weighted_concept_emergence=tuple(emergence_list[:40]),
        total_semantic_worlds_scanned=total_worlds_scanned,
        world_schema_patterns=tuple(world_schemas[:30]),
        anchored_slot_motifs=tuple(anchored_motifs_out),
        cross_construction_concepts=tuple(cross_concepts_out[:40]),
        chain_brand_candidates=tuple(chain_candidates_out[:40]),
        min_chain_support=min_chain_support,
    )
