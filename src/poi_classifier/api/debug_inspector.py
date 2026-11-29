"""Developer-grade step-by-step NLP pipeline debug inspector API.

This module exposes deep internal traces of the real domain engines without
adding overhead to production hot paths. Designed to expand incrementally as
additional pipeline stages are added to the Developer Debug Console:
  - Stage 1 (Active): ``POST /api/debug/morphology``
      Tokenization -> Normalization -> Layer 0 Prefix-Trie Scan ->
      Layer 1 Surface Suffix DFS (accepted chains + rejected phonology logs) ->
      Layer 2 Morphotactic Transitions & Exact Multiplicative Score Math ->
      Layer 4 Typo & Loanword Fallback Audit.
  - Future Stages: CYK Chart, Compositional Semantics, Evidence Descent, Discovery Gates.
"""

from __future__ import annotations

from collections import Counter
import itertools
import math
import re
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field

from poi_classifier.api.component_workbench import (
    HEAD_ROLE_LABELS_TR,
    SUFFIX_FUNCTION_LABELS_TR,
)
from poi_classifier.api.phrase_analyzer import _get_inducer
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
from poi_classifier.domain.semantic_world_reasoner import (
    MarginalizedSemanticInference,
    ProbabilisticSemanticWorldReasoner,
)
from poi_classifier.domain.turkish_morphosyntax import (
    LOANWORD_NORMALIZATION_MAP,
    SURFACE_CANONICAL_TO_FUNCTIONS,
    AppliedSuffix,
    BoundKind,
    HeadRole,
    MorphemeSegmentation,
    MorphotacticAndSenseScorer,
    POS,
    RootEntry,
    RootFirstMorphemeSegmenter,
    RootLexicon,
    ScoredWordHypothesis,
    SenseHypothesis,
    SuffixFunction,
    SurfaceSuffix,
    TypoAndLoanwordWrapper,
    _ABBREVIATION_LEMMAS,
    _CASE_FUNCTIONS,
    _COORDINATION_SPLIT_RE,
    _DERIVATIONAL_FUNCTIONS,
    _HONORIFIC_TITLE_LEMMAS,
    _INFLECTIONAL_FUNCTIONS,
    _NP_CHART_PARSER,
    _POSSESSIVE_FUNCTIONS,
    _PRONOMINAL_N_CANONICALS,
    _PRONOMINAL_N_PRECEDING_SURFACES,
    _TRANSITION_PROBS,
    _TURKIYE_TOPONYM_LEMMAS,
    _ascii_fold,
    _classify_bound_kind,
    _is_pure_ascii,
    _resolve_bound_harmony_stem,
    _suffix_transition_prob,
    classify_typo_match_kind,
    compute_lexicalization_economy_prior,
    diagnose_suffix_phonology,
    is_unconditional_honorific_title,
)
from poi_classifier.domain.turkish_np_grammar import (
    GRAMMAR_RULE_LABELS_TR,
    SPATIAL_RELATIONAL_ROOTS,
    AtomicNPUnit,
    GrammarRuleName,
    NPCategory,
    SyntaxTreeNode,
    TurkishNPChartParser,
    _APOSTROPHE_GENITIVE_SURFACES,
    _APOSTROPHE_INFLECTION_MAP,
    _CASE_SUFFIX_FUNCTIONS,
    _COORDINATOR_SURFACES,
    _ILE_SURFACES,
    _NON_GEN_CASE_FUNCTIONS,
    _PERSONAL_POSS_FUNCTIONS,
    _RELAXED_BINARY_RULES_MULTI,
    _SHORT_ASCII_SPATIAL_SURFACES,
    _STRICT_BINARY_RULES_MULTI,
    _has_apostrophe_between,
    _has_period_between,
    is_spatial_relator_token,
)
from poi_classifier.text import normalize_label


# ---------------------------------------------------------------------------
# Labels & Helper Classifiers
# ---------------------------------------------------------------------------

PHONOLOGY_RULE_LABELS_TR: dict[str, str] = {
    "empty_stem": "Boş Gövde",
    "requires_possessive_surface": "Adıl-n İçin İyelik Yüzeyi Eksik",
    "bound_prevocalic_mismatch": "Bağlı Gövde Ünlüyle Başlayan Ek İster",
    "bound_pre_loc_abl_mismatch": "Yön Gövdesi Yalnızca -DA/-DAn Alır",
    "buffer_consonant_requires_vowel": "Kaynaştırma Ünsüzü İçin Ünlü Bitiş Gerekli",
    "requires_vowel_final_stem": "Ünlü-Sonrası Allomorf İçin Ünlü Bitiş Gerekli",
    "vowel_hiatus": "İki Ünlü Yan Yana Gelemez (Hiatus)",
    "consonant_assimilation_voiceless": "Fıstıkçı Şahap Benzeşmesi (Sertleşme)",
    "consonant_assimilation_voiced": "Ünsüz Benzeşmesi (Yumuşak Gövde)",
    "vowel_harmony_mismatch": "Ünlü Uyumu İhlali",
}

TYPO_MATCH_KIND_LABELS_TR: dict[str, str] = {
    "loanword_map": "Yabancı Sözcük / Yazım Sözlüğü",
    "keyboard_neighbor": "Türkçe Q-Klavye Komşu Tuş",
    "phonetic_pair": "Fonetik / Diyakritik Benzerlik Çifti",
    "adjacent_transposition": "Komşu Harf Yer Değiştirme",
    "insertion_or_deletion": "Tek Harf Ekleme / Silme",
    "diacritic_fold": "Türkçe Karakter Katlama (ASCII→TR)",
}

_HEAD_ROLE_PRIOR_ROLES: frozenset[str] = frozenset(
    {
        "CONCRETE_HEAD",
        "POLYMORPHIC_COMMERCIAL",
        "CONTAINER_HEAD",
        "ADDRESS_HEAD",
        "LEGAL_SHELL",
    }
)


def _describe_transition_rule(prev: SuffixFunction, nxt: SuffixFunction) -> tuple[float, str, str]:
    """Return ``(prob, rule_code, rule_label_tr)`` matching ``_suffix_transition_prob``."""

    prob = _suffix_transition_prob(prev, nxt)
    if (prev, nxt) in _TRANSITION_PROBS:
        return prob, "explicit_table", f"Açık geçiş tablosu ({prev} → {nxt})"
    if prev == nxt and prev in _INFLECTIONAL_FUNCTIONS:
        return prob, "same_inflectional_repeat", "Aynı çekim eki tekrar edemez"
    if prev in _POSSESSIVE_FUNCTIONS and nxt in _POSSESSIVE_FUNCTIONS:
        return prob, "possessive_stack_forbidden", "İki iyelik eki arka arkaya gelemez"
    if prev in _INFLECTIONAL_FUNCTIONS and nxt in _DERIVATIONAL_FUNCTIONS:
        return (
            prob,
            "inflectional_to_derivational_forbidden",
            "Türkçede çekim eki sonrası yapım eki gelemez",
        )
    if prev in _CASE_FUNCTIONS and nxt != "RELATIONAL_KI":
        return prob, "case_outermost", "Durum eki en dıştadır (yalnızca -ki izleyebilir)"
    if prev in _POSSESSIVE_FUNCTIONS and nxt == "PLURAL":
        return prob, "possessive_before_plural", "İyelik eki sonrası çoğul eki gelemez"
    return prob, "default_allowed", "Standart geçerli morfotaktik geçiş"


# ---------------------------------------------------------------------------
# Stage 1 DTOs: Morphology & Lexical Lattice Developer Debug
# ---------------------------------------------------------------------------


class MorphologyDebugRequest(BaseModel):
    """Developer debug request for Stage 1 (supports single word or full phrase)."""

    text: str = Field(
        default="Yatağan devlet hastanesi karşısında medikal market",
        max_length=320,
    )
    economy_lambda: float = Field(default=0.35, ge=0.0, le=2.0)
    enable_typo_recovery: bool = True
    typo_penalty: float = Field(default=0.80, ge=0.1, le=1.0)
    include_rejected_dfs: bool = True
    max_rejected_per_root: int = Field(default=60, ge=5, le=250)
    max_hypotheses_per_token: int = Field(default=40, ge=5, le=150)


class MorphologyDebugParamsDTO(BaseModel):
    economy_lambda: float
    enable_typo_recovery: bool
    typo_penalty: float
    include_rejected_dfs: bool
    max_rejected_per_root: int
    max_hypotheses_per_token: int


class LexiconStatsDebugDTO(BaseModel):
    total_unique_surfaces: int
    typo_candidate_roots_count: int
    suffix_inventory_size: int
    loanword_map_size: int


class StageTimingsDTO(BaseModel):
    tokenization_ms: float
    layer0_ms: float
    layer1_ms: float
    layer2_ms: float
    layer4_ms: float
    total_ms: float


class ClauseSpanDebugDTO(BaseModel):
    clause_index: int
    start_token: int
    end_token: int
    raw_clause_text: str
    token_count: int


class RootSenseDebugDTO(BaseModel):
    sense_id: str
    label: str
    concept_id: str | None = None
    prior: float
    required_pos: str
    context_boost_keywords: list[str] = Field(default_factory=list)


class Layer0PrefixDebugDTO(BaseModel):
    matched_prefix: str
    remaining_tail: str
    match_source: Literal["exact_trie", "ascii_fallback_trie"]
    root_surface: str
    lemma: str
    pos: str
    head_role: str
    head_role_label_tr: str
    used_bound_allomorph: bool
    bound_allomorphs: list[str] = Field(default_factory=list)
    harmony_stem: str
    bound_kind: str
    inverse_harmony: bool
    allow_voicing: bool | None = None
    allow_vowel_drop: bool | None = None
    allow_doubling: bool = False
    senses: list[RootSenseDebugDTO] = Field(default_factory=list)
    status: Literal[
        "accepted_for_dfs",
        "exact_full_match",
        "skipped_bound_without_tail",
        "skipped_abbreviation_with_tail",
    ]
    status_reason_tr: str


class SurfaceSuffixDebugDTO(BaseModel):
    surface: str
    canonical: str
    harmony_type: str
    buffer_consonant: str | None = None
    requires_vowel_final_stem: bool = False
    subject_to_consonant_assimilation: bool
    requires_preceding_possessive_surface: bool
    is_bound_suffix: bool


class Layer1AcceptedSegDebugDTO(BaseModel):
    chain: str
    lemma: str
    matched_root_surface: str
    harmony_stem: str
    used_bound_allomorph: bool
    bound_kind: str
    candidate_pos_list: list[str] = Field(default_factory=list)
    suffixes: list[SurfaceSuffixDebugDTO] = Field(default_factory=list)


class Layer1RejectedAttemptDTO(BaseModel):
    depth: int
    current_stem: str
    remaining_tail: str
    prefix_chain: list[str] = Field(default_factory=list)
    attempted_suffix_surface: str
    attempted_suffix_canonical: str
    rule_code: str
    rule_label_tr: str
    explanation_tr: str
    stem_last_vowel: str | None = None
    suffix_first_vowel: str | None = None
    expected_harmony_vowels: list[str] = Field(default_factory=list)
    prev_bound_kind: str
    prev_was_possessive_surface: bool


class Layer1RootDfsTraceDTO(BaseModel):
    lemma: str
    matched_prefix: str
    harmony_stem: str
    tail: str
    used_bound_allomorph: bool
    bound_kind: str
    allow_standard_harmony: bool
    allow_inverse_harmony: bool
    candidate_pos_list: list[str] = Field(default_factory=list)
    accepted_chain_count: int
    nodes_visited: int
    phonology_checks: int
    dead_end_count: int
    rejected_phonology_count: int
    truncated_rejections: bool
    rejected_attempts: list[Layer1RejectedAttemptDTO] = Field(default_factory=list)


class Layer1DfsDebugDTO(BaseModel):
    ascii_relaxed: bool
    max_suffixes: int
    total_nodes_visited: int
    total_phonology_checks: int
    total_phonology_rejections: int
    total_dead_ends: int
    rejection_counts_by_rule: dict[str, int] = Field(default_factory=dict)
    accepted_segmentations: list[Layer1AcceptedSegDebugDTO] = Field(default_factory=list)
    dfs_root_traces: list[Layer1RootDfsTraceDTO] = Field(default_factory=list)


class Layer2TransitionStepDTO(BaseModel):
    step_index: int
    suffix_surface: str
    suffix_canonical: str
    function: str
    function_label_tr: str
    is_derivational: bool
    input_pos: str
    attaches_to_pos: list[str] = Field(default_factory=list)
    pos_compatible: bool
    pos_penalty_mult: float
    resulting_pos: str
    pronominal_n_checked: bool
    pronominal_n_ok: bool
    pronominal_n_mult: float
    prev_function: str | None = None
    transition_prob: float
    transition_rule_code: str
    transition_rule_label_tr: str
    function_prior: float
    cumulative_morph_prob: float


class Layer2HypothesisDebugDTO(BaseModel):
    rank: int
    chain: str
    annotated_chain: str
    lemma: str
    matched_root_surface: str
    root_pos: str
    effective_pos: str
    root_head_role: str
    effective_head_role: str
    effective_head_role_label_tr: str
    transitions: list[Layer2TransitionStepDTO] = Field(default_factory=list)
    morphotactic_prob: float
    n_derivational_suffixes: int
    economy_prior: float
    sense_id: str | None = None
    sense_label: str | None = None
    concept_id: str | None = None
    sense_base_prior: float
    sense_pos_mismatch_applied: bool
    sense_prior: float
    func_prior_product: float
    head_role_prior: float
    raw_score: float
    combined_word_prob: float
    passes_valid_morph_cutoff: bool
    has_possessive_3sg: bool
    has_agentive: bool
    is_typo_corrected: bool = False
    typo_source_candidate: str | None = None
    typo_penalty_applied: float | None = None
    formula_string: str


class Layer2AuditDebugDTO(BaseModel):
    economy_lambda: float
    total_hypotheses_generated: int
    returned_hypotheses_count: int
    raw_score_normalizer_sum: float
    direct_valid_mass: float
    valid_mass_threshold: float = 0.50
    valid_morph_prob_cutoff: float = 0.40
    hypotheses: list[Layer2HypothesisDebugDTO] = Field(default_factory=list)


class Layer4CandidateDebugDTO(BaseModel):
    modified_word: str
    matched_root_surface: str
    tail: str
    match_kind: str
    match_kind_label_tr: str
    priority: int
    recovered_valid_hypotheses_count: int
    best_recovered_chain: str | None = None
    best_recovered_prob: float | None = None


class Layer4AuditDebugDTO(BaseModel):
    enabled: bool
    typo_penalty: float
    direct_valid_mass: float
    threshold: float = 0.50
    needs_fallback: bool
    triggered: bool
    decision_code: Literal[
        "fast_path_skipped",
        "disabled_by_param",
        "skipped_numeric_or_empty",
        "recovered",
        "no_plausible_candidate",
    ]
    decision_explanation_tr: str
    loanword_hit: str | None = None
    candidates: list[Layer4CandidateDebugDTO] = Field(default_factory=list)
    final_hypotheses: list[Layer2HypothesisDebugDTO] = Field(default_factory=list)


class TokenMorphologyDebugDTO(BaseModel):
    token_index: int
    clause_index: int
    raw_token: str
    char_start: int
    char_end: int
    normalized: str
    ascii_folded: str
    normalization_changed: bool
    has_turkish_diacritics: bool
    is_pure_ascii: bool
    ascii_relaxed_mode: bool
    is_numeric: bool
    is_abbreviation_lemma: bool
    is_known_toponym: bool
    is_honorific_title: bool
    status: Literal["resolved_direct", "resolved_typo", "unresolved_oov", "numeric"]
    top_chain: str | None = None
    top_lemma: str | None = None
    top_pos: str | None = None
    top_head_role: str | None = None
    top_prob: float | None = None
    top_concept_id: str | None = None
    layer0_hit_count: int
    layer1_accepted_count: int
    layer1_rejected_count: int
    layer2_hypothesis_count: int
    layer4_triggered: bool
    timings_ms: StageTimingsDTO
    layer0_hits: list[Layer0PrefixDebugDTO] = Field(default_factory=list)
    layer1: Layer1DfsDebugDTO
    layer2: Layer2AuditDebugDTO
    layer4: Layer4AuditDebugDTO


class MorphologyDebugResponse(BaseModel):
    raw_text: str
    normalized_text: str
    hard_separators_found: list[str] = Field(default_factory=list)
    clause_spans: list[ClauseSpanDebugDTO] = Field(default_factory=list)
    parameters: MorphologyDebugParamsDTO
    lexicon_stats: LexiconStatsDebugDTO
    timings_ms: StageTimingsDTO
    tokens: list[TokenMorphologyDebugDTO] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal Deep Tracers (Mirrors Real Domain Engines 1-to-1)
# ---------------------------------------------------------------------------


def _scan_layer0_with_source(
    lexicon: RootLexicon,
    norm: str,
) -> list[tuple[RootEntry, str, bool, Literal["exact_trie", "ascii_fallback_trie"]]]:
    """Scan Layer-0 Prefix-Trie + ASCII fallback trie, preserving exact match source."""

    hits: list[tuple[RootEntry, str, bool, Literal["exact_trie", "ascii_fallback_trie"]]] = []
    seen: set[tuple[str, str, POS, HeadRole, bool]] = set()

    node = lexicon._root
    for idx, ch in enumerate(norm):
        nxt = node.children.get(ch)
        if nxt is None:
            break
        node = nxt
        prefix = norm[: idx + 1]
        for entry, used_bound in node.entries:
            key = (entry.surface, prefix, entry.pos, entry.head_role, used_bound)
            if key not in seen:
                seen.add(key)
                hits.append((entry, prefix, used_bound, "exact_trie"))

    if _is_pure_ascii(norm):
        folded_word = _ascii_fold(norm)
        node = lexicon._ascii_root
        for idx, ch in enumerate(folded_word):
            nxt = node.children.get(ch)
            if nxt is None:
                break
            node = nxt
            prefix = folded_word[: idx + 1]
            for entry, used_bound in node.entries:
                if len(entry.surface) < 4:
                    continue
                key = (entry.surface, prefix, entry.pos, entry.head_role, used_bound)
                if key not in seen:
                    seen.add(key)
                    hits.append((entry, prefix, used_bound, "ascii_fallback_trie"))

    return hits


def _trace_layer1_dfs(
    segmenter: RootFirstMorphemeSegmenter,
    raw_word: str,
    norm: str,
    prefix_hits: list[tuple[RootEntry, str, bool, Literal["exact_trie", "ascii_fallback_trie"]]],
    *,
    include_rejected: bool,
    max_rejected_per_root: int,
) -> tuple[list[MorphemeSegmentation], Layer1DfsDebugDTO]:
    """Run Layer-1 DFS while logging exact accepted chains & phonological rejections."""

    ascii_relaxed = _is_pure_ascii(norm)
    grouped_hits: dict[tuple[str, str, str, bool], list[RootEntry]] = {}
    for root_entry, matched_prefix, used_bound, _src in prefix_hits:
        harmony_stem = _resolve_bound_harmony_stem(
            root_entry,
            matched_prefix,
            used_bound=used_bound,
            ascii_relaxed=ascii_relaxed,
        )
        group_key = (root_entry.lemma, matched_prefix, harmony_stem, used_bound)
        bucket = grouped_hits.setdefault(group_key, [])
        if root_entry not in bucket:
            bucket.append(root_entry)

    results: list[MorphemeSegmentation] = []
    seg_meta: dict[tuple[str, tuple[str, ...]], tuple[str, bool, BoundKind]] = {}
    index_by_surface_key: dict[tuple[str, tuple[str, ...]], int] = {}

    def record_segmentation(
        lemma: str,
        matched_prefix: str,
        harmony_stem: str,
        used_bound: bool,
        bound_kind: BoundKind,
        entries: list[RootEntry],
        suffixes: tuple[SurfaceSuffix, ...],
    ) -> None:
        surface_key = (lemma, tuple(s.surface for s in suffixes))
        existing_idx = index_by_surface_key.get(surface_key)
        if existing_idx is not None:
            prev = results[existing_idx]
            merged_entries = tuple(dict.fromkeys((*prev.root_entries, *entries)))
            if merged_entries != prev.root_entries:
                results[existing_idx] = MorphemeSegmentation(
                    surface_word=prev.surface_word,
                    matched_root_surface=prev.matched_root_surface,
                    root_entries=merged_entries,
                    suffixes=prev.suffixes,
                )
            return
        index_by_surface_key[surface_key] = len(results)
        seg_meta[surface_key] = (harmony_stem, used_bound, bound_kind)
        results.append(
            MorphemeSegmentation(
                surface_word=raw_word,
                matched_root_surface=matched_prefix,
                root_entries=tuple(entries),
                suffixes=suffixes,
            )
        )

    candidates_tuple = (
        segmenter._ascii_suffix_surfaces
        if ascii_relaxed
        else tuple((s.surface, s) for s in segmenter.suffix_inventory)
    )

    root_traces: list[Layer1RootDfsTraceDTO] = []
    rule_counter: Counter[str] = Counter()
    total_nodes = 0
    total_checks = 0
    total_rejections = 0
    total_dead_ends = 0

    for (lemma, matched_prefix, harmony_stem, used_bound), entries in grouped_hits.items():
        tail = norm[len(matched_prefix) :]
        if used_bound and not tail:
            continue
        if lemma in _ABBREVIATION_LEMMAS and tail:
            continue

        initial_bound_kind = _classify_bound_kind(lemma, harmony_stem, used_bound)
        allow_inv = any(e.inverse_harmony for e in entries)
        allow_std = any(not e.inverse_harmony for e in entries)

        if not tail:
            record_segmentation(
                lemma,
                matched_prefix,
                harmony_stem,
                used_bound,
                initial_bound_kind,
                entries,
                (),
            )
            root_traces.append(
                Layer1RootDfsTraceDTO(
                    lemma=lemma,
                    matched_prefix=matched_prefix,
                    harmony_stem=harmony_stem,
                    tail="",
                    used_bound_allomorph=used_bound,
                    bound_kind=initial_bound_kind,
                    allow_standard_harmony=allow_std,
                    allow_inverse_harmony=allow_inv,
                    candidate_pos_list=sorted({e.pos for e in entries}),
                    accepted_chain_count=1,
                    nodes_visited=1,
                    phonology_checks=0,
                    dead_end_count=0,
                    rejected_phonology_count=0,
                    truncated_rejections=False,
                    rejected_attempts=[],
                )
            )
            total_nodes += 1
            continue

        root_nodes = 0
        root_checks = 0
        root_rejections = 0
        root_dead_ends = 0
        rejected_attempts: list[Layer1RejectedAttemptDTO] = []
        truncated = False

        def dfs_trace(
            *,
            stem: str,
            rem_tail: str,
            prev_bound_kind: BoundKind,
            prev_was_possessive_surface: bool,
            depth: int,
            prefix_chain: list[str],
            allow_std_here: bool,
            allow_inv_here: bool,
        ) -> list[list[SurfaceSuffix]]:
            nonlocal root_nodes, root_checks, root_rejections, root_dead_ends, truncated
            root_nodes += 1
            if not rem_tail:
                if prev_bound_kind != "free":
                    root_dead_ends += 1
                    return []
                return [[]]
            if depth >= segmenter.max_suffixes:
                root_dead_ends += 1
                return []

            chains: list[list[SurfaceSuffix]] = []
            matched_any_surface = False
            for match_surface, sfx in candidates_tuple:
                if not rem_tail.startswith(match_surface):
                    continue
                matched_any_surface = True
                root_checks += 1
                detail = diagnose_suffix_phonology(
                    stem,
                    sfx,
                    prev_was_possessive_surface=prev_was_possessive_surface,
                    prev_bound_kind=prev_bound_kind,
                    allow_standard_harmony=(allow_std_here if depth == 0 else True),
                    allow_inverse_harmony=(allow_inv_here if depth == 0 else False),
                )
                if not detail.passed:
                    root_rejections += 1
                    rule_counter[detail.rule_code] += 1
                    if include_rejected:
                        if len(rejected_attempts) < max_rejected_per_root:
                            rejected_attempts.append(
                                Layer1RejectedAttemptDTO(
                                    depth=depth,
                                    current_stem=stem,
                                    remaining_tail=rem_tail,
                                    prefix_chain=list(prefix_chain),
                                    attempted_suffix_surface=sfx.surface,
                                    attempted_suffix_canonical=sfx.canonical,
                                    rule_code=detail.rule_code,
                                    rule_label_tr=PHONOLOGY_RULE_LABELS_TR.get(
                                        detail.rule_code, detail.rule_code
                                    ),
                                    explanation_tr=detail.explanation_tr,
                                    stem_last_vowel=detail.stem_last_vowel,
                                    suffix_first_vowel=detail.suffix_first_vowel,
                                    expected_harmony_vowels=list(
                                        detail.expected_harmony_vowels
                                    ),
                                    prev_bound_kind=prev_bound_kind,
                                    prev_was_possessive_surface=prev_was_possessive_surface,
                                )
                            )
                        else:
                            truncated = True
                    continue

                next_tail = rem_tail[len(match_surface) :]
                next_stem = stem + sfx.surface
                next_bound_kind: BoundKind = (
                    "prevocalic" if sfx.is_bound_suffix else "free"
                )
                sub_chains = dfs_trace(
                    stem=next_stem,
                    rem_tail=next_tail,
                    prev_bound_kind=next_bound_kind,
                    prev_was_possessive_surface=(
                        sfx.surface in _PRONOMINAL_N_PRECEDING_SURFACES
                    ),
                    depth=depth + 1,
                    prefix_chain=[*prefix_chain, f"-{sfx.surface}"],
                    allow_std_here=True,
                    allow_inv_here=False,
                )
                for sub in sub_chains:
                    chains.append([sfx, *sub])

            if not matched_any_surface or not chains:
                root_dead_ends += 1
            return chains

        accepted_chains = dfs_trace(
            stem=harmony_stem,
            rem_tail=tail,
            prev_bound_kind=initial_bound_kind,
            prev_was_possessive_surface=False,
            depth=0,
            prefix_chain=[],
            allow_std_here=allow_std,
            allow_inv_here=allow_inv,
        )
        for chain in accepted_chains:
            record_segmentation(
                lemma,
                matched_prefix,
                harmony_stem,
                used_bound,
                initial_bound_kind,
                entries,
                tuple(chain),
            )

        total_nodes += root_nodes
        total_checks += root_checks
        total_rejections += root_rejections
        total_dead_ends += root_dead_ends
        root_traces.append(
            Layer1RootDfsTraceDTO(
                lemma=lemma,
                matched_prefix=matched_prefix,
                harmony_stem=harmony_stem,
                tail=tail,
                used_bound_allomorph=used_bound,
                bound_kind=initial_bound_kind,
                allow_standard_harmony=allow_std,
                allow_inverse_harmony=allow_inv,
                candidate_pos_list=sorted({e.pos for e in entries}),
                accepted_chain_count=len(accepted_chains),
                nodes_visited=root_nodes,
                phonology_checks=root_checks,
                dead_end_count=root_dead_ends,
                rejected_phonology_count=root_rejections,
                truncated_rejections=truncated,
                rejected_attempts=rejected_attempts,
            )
        )

    results.sort(
        key=lambda seg: (
            len(seg.root_entry.lemma),
            len(seg.suffixes),
            seg.format_chain(),
        )
    )
    accepted_dtos = []
    for seg in results:
        skey = (seg.root_entry.lemma, tuple(s.surface for s in seg.suffixes))
        h_stem, u_bound, b_kind = seg_meta.get(
            skey, (seg.matched_root_surface, False, "free")
        )
        accepted_dtos.append(
            Layer1AcceptedSegDebugDTO(
                chain=seg.format_chain(),
                lemma=seg.root_entry.lemma,
                matched_root_surface=seg.matched_root_surface,
                harmony_stem=h_stem,
                used_bound_allomorph=u_bound,
                bound_kind=b_kind,
                candidate_pos_list=sorted({e.pos for e in seg.root_entries}),
                suffixes=[
                    SurfaceSuffixDebugDTO(
                        surface=s.surface,
                        canonical=s.canonical,
                        harmony_type=s.harmony_type,
                        buffer_consonant=s.buffer_consonant,
                        requires_vowel_final_stem=s.requires_vowel_final_stem,
                        subject_to_consonant_assimilation=s.subject_to_consonant_assimilation,
                        requires_preceding_possessive_surface=s.requires_preceding_possessive_surface,
                        is_bound_suffix=s.is_bound_suffix,
                    )
                    for s in seg.suffixes
                ],
            )
        )

    return results, Layer1DfsDebugDTO(
        ascii_relaxed=ascii_relaxed,
        max_suffixes=segmenter.max_suffixes,
        total_nodes_visited=total_nodes,
        total_phonology_checks=total_checks,
        total_phonology_rejections=total_rejections,
        total_dead_ends=total_dead_ends,
        rejection_counts_by_rule=dict(rule_counter.most_common()),
        accepted_segmentations=accepted_dtos,
        dfs_root_traces=root_traces,
    )


def _audit_layer2_scoring(
    segmentations: list[MorphemeSegmentation],
    *,
    economy_lambda: float,
    max_hypotheses: int,
    typo_source_candidate: str | None = None,
    typo_penalty: float | None = None,
) -> tuple[Layer2AuditDebugDTO, list[Layer2HypothesisDebugDTO]]:
    """Mirror ``MorphotacticAndSenseScorer.score_segmentations`` with full mathematical audit."""

    if not segmentations:
        empty_audit = Layer2AuditDebugDTO(
            economy_lambda=economy_lambda,
            total_hypotheses_generated=0,
            returned_hypotheses_count=0,
            raw_score_normalizer_sum=0.0,
            direct_valid_mass=0.0,
            hypotheses=[],
        )
        return empty_audit, []

    has_exact_whole_word = any(len(seg.suffixes) == 0 for seg in segmentations)
    raw_records: list[tuple[dict[str, object], float]] = []

    for seg in segmentations:
        surface_suffixes = seg.suffixes
        per_pos_specs = []
        missing_spec = False
        for sfx in surface_suffixes:
            specs = SURFACE_CANONICAL_TO_FUNCTIONS.get(sfx.canonical)
            if not specs:
                missing_spec = True
                break
            per_pos_specs.append(specs)
        if missing_spec:
            continue

        for root in seg.root_entries:
            for spec_combo in itertools.product(*per_pos_specs):
                applied = tuple(
                    AppliedSuffix(
                        surface=sfx.surface,
                        canonical=sfx.canonical,
                        function=spec.function,
                        resulting_pos=spec.resulting_pos,
                    )
                    for sfx, spec in zip(surface_suffixes, spec_combo)
                )

                curr_pos: POS = root.pos
                morph_prob = 1.0
                func_prior_prod = 1.0
                transitions: list[Layer2TransitionStepDTO] = []

                for idx, (app, spec) in enumerate(zip(applied, spec_combo)):
                    input_pos = curr_pos
                    func_prior_prod *= spec.function_prior
                    pos_ok = curr_pos in spec.attaches_to_pos
                    pos_mult = 1.0 if pos_ok else 0.001
                    morph_prob *= pos_mult

                    pron_checked = app.canonical in _PRONOMINAL_N_CANONICALS
                    pron_ok = True
                    pron_mult = 1.0
                    if pron_checked:
                        if idx == 0 or applied[idx - 1].function != "POSSESSIVE_3SG":
                            pron_ok = False
                            pron_mult = 0.001
                            morph_prob *= pron_mult

                    prev_func: SuffixFunction | None = (
                        applied[idx - 1].function if idx > 0 else None
                    )
                    if idx > 0 and prev_func is not None:
                        t_prob, t_code, t_label = _describe_transition_rule(
                            prev_func, app.function
                        )
                        morph_prob *= t_prob
                    else:
                        t_prob = 1.0
                        t_code = "root_attachment"
                        t_label = "Köke ilk ek bağlantısı"

                    transitions.append(
                        Layer2TransitionStepDTO(
                            step_index=idx,
                            suffix_surface=app.surface,
                            suffix_canonical=app.canonical,
                            function=app.function,
                            function_label_tr=SUFFIX_FUNCTION_LABELS_TR.get(
                                app.function, app.function
                            ),
                            is_derivational=app.function in _DERIVATIONAL_FUNCTIONS,
                            input_pos=input_pos,
                            attaches_to_pos=sorted(spec.attaches_to_pos),
                            pos_compatible=pos_ok,
                            pos_penalty_mult=pos_mult,
                            resulting_pos=app.resulting_pos,
                            pronominal_n_checked=pron_checked,
                            pronominal_n_ok=pron_ok,
                            pronominal_n_mult=pron_mult,
                            prev_function=prev_func,
                            transition_prob=round(t_prob, 5),
                            transition_rule_code=t_code,
                            transition_rule_label_tr=t_label,
                            function_prior=round(spec.function_prior, 4),
                            cumulative_morph_prob=round(morph_prob, 6),
                        )
                    )
                    curr_pos = app.resulting_pos

                n_deriv = sum(1 for a in applied if a.function in _DERIVATIONAL_FUNCTIONS)
                has_poss = any(a.function == "POSSESSIVE_3SG" for a in applied)
                has_agent = any(a.function == "AGENTIVE" for a in applied)

                eff_role: HeadRole = root.head_role
                if has_agent and eff_role == "DOMAIN_MODIFIER":
                    eff_role = "CONCRETE_HEAD"

                senses: tuple[SenseHypothesis | None, ...] = (
                    root.senses if root.senses else (None,)
                )
                for sense in senses:
                    has_grounded = (
                        sense is not None
                        and sense.concept_id is not None
                        and not sense.sense_id.startswith("PROPER")
                    )
                    econ_prior = compute_lexicalization_economy_prior(
                        economy_lambda=economy_lambda,
                        n_deriv=n_deriv,
                        n_suffixes=len(applied),
                        root_lemma=root.lemma,
                        has_grounded_sense=has_grounded,
                        has_exact_whole_word=has_exact_whole_word,
                        root_head_role=root.head_role,
                        applied_functions=tuple(a.function for a in applied),
                    )
                    if sense is None:
                        sense_base_prior = 1.0
                        sense_pos_mismatch = False
                        sense_prior = 1.0
                    else:
                        sense_base_prior = sense.prior
                        sense_pos_mismatch = sense.required_pos != root.pos
                        sense_prior = (
                            sense.prior * 0.05 if sense_pos_mismatch else sense.prior
                        )

                    head_role_prior = (
                        1.45
                        if (
                            len(root.surface) >= 4
                            and root.head_role in _HEAD_ROLE_PRIOR_ROLES
                        )
                        else 1.0
                    )
                    raw_score = (
                        morph_prob
                        * econ_prior
                        * sense_prior
                        * func_prior_prod
                        * head_role_prior
                    )

                    root_tag = f"{root.lemma}[{root.pos}]"
                    annotated_chain = (
                        root_tag
                        if not applied
                        else " + ".join(
                            [root_tag, *(f"-{a.surface}[{a.function}]" for a in applied)]
                        )
                    )
                    raw_records.append(
                        (
                            {
                                "chain": seg.format_chain(),
                                "annotated_chain": annotated_chain,
                                "lemma": root.lemma,
                                "matched_root_surface": seg.matched_root_surface,
                                "root_pos": root.pos,
                                "effective_pos": curr_pos,
                                "root_head_role": root.head_role,
                                "effective_head_role": eff_role,
                                "transitions": transitions,
                                "morphotactic_prob": round(morph_prob, 5),
                                "n_deriv": n_deriv,
                                "economy_prior": round(econ_prior, 4),
                                "sense": sense,
                                "sense_base_prior": round(sense_base_prior, 4),
                                "sense_pos_mismatch": sense_pos_mismatch,
                                "sense_prior": round(sense_prior, 4),
                                "func_prior_product": round(func_prior_prod, 5),
                                "head_role_prior": head_role_prior,
                                "raw_score": raw_score,
                                "has_poss": has_poss,
                                "has_agent": has_agent,
                                "n_suffixes": len(applied),
                            },
                            raw_score,
                        )
                    )

    total = sum(score for _, score in raw_records)
    if total <= 0.0:
        empty_audit = Layer2AuditDebugDTO(
            economy_lambda=economy_lambda,
            total_hypotheses_generated=0,
            returned_hypotheses_count=0,
            raw_score_normalizer_sum=0.0,
            direct_valid_mass=0.0,
            hypotheses=[],
        )
        return empty_audit, []

    all_dtos: list[Layer2HypothesisDebugDTO] = []
    for rec, raw_score in raw_records:
        base_prob = round(raw_score / total, 4)
        final_prob = (
            round(base_prob * typo_penalty, 4)
            if typo_penalty is not None
            else base_prob
        )
        sense_obj = rec["sense"]
        assert sense_obj is None or isinstance(sense_obj, SenseHypothesis)
        eff_role_str = str(rec["effective_head_role"])
        morph_p = float(rec["morphotactic_prob"])  # type: ignore[arg-type]
        econ_p = float(rec["economy_prior"])  # type: ignore[arg-type]
        n_deriv = int(rec["n_deriv"])  # type: ignore[arg-type]
        s_prior = float(rec["sense_prior"])  # type: ignore[arg-type]
        f_prod = float(rec["func_prior_product"])  # type: ignore[arg-type]
        hr_prior = float(rec["head_role_prior"])  # type: ignore[arg-type]

        formula = (
            f"raw = P_morph({morph_p:.5f}) × Ekonomi(e^(-{economy_lambda:.2f}×{n_deriv})={econ_p:.4f}) "
            f"× P_anlam({s_prior:.4f}) × P_işlev({f_prod:.4f}) × P_baş({hr_prior:.2f}) = {raw_score:.6f}  |  "
            f"P = {raw_score:.6f} / {total:.6f} = {base_prob:.4f}"
        )
        if typo_penalty is not None:
            formula += f" × YazımCezası({typo_penalty:.2f}) = {final_prob:.4f}"

        all_dtos.append(
            Layer2HypothesisDebugDTO(
                rank=0,
                chain=str(rec["chain"]),
                annotated_chain=str(rec["annotated_chain"]),
                lemma=str(rec["lemma"]),
                matched_root_surface=str(rec["matched_root_surface"]),
                root_pos=str(rec["root_pos"]),
                effective_pos=str(rec["effective_pos"]),
                root_head_role=str(rec["root_head_role"]),
                effective_head_role=eff_role_str,
                effective_head_role_label_tr=HEAD_ROLE_LABELS_TR.get(
                    eff_role_str, eff_role_str
                ),
                transitions=rec["transitions"],  # type: ignore[arg-type]
                morphotactic_prob=morph_p,
                n_derivational_suffixes=n_deriv,
                economy_prior=econ_p,
                sense_id=sense_obj.sense_id if sense_obj else None,
                sense_label=sense_obj.label if sense_obj else None,
                concept_id=sense_obj.concept_id if sense_obj else None,
                sense_base_prior=float(rec["sense_base_prior"]),  # type: ignore[arg-type]
                sense_pos_mismatch_applied=bool(rec["sense_pos_mismatch"]),
                sense_prior=s_prior,
                func_prior_product=f_prod,
                head_role_prior=hr_prior,
                raw_score=round(raw_score, 8),
                combined_word_prob=final_prob,
                passes_valid_morph_cutoff=morph_p >= 0.40,
                has_possessive_3sg=bool(rec["has_poss"]),
                has_agentive=bool(rec["has_agent"]),
                is_typo_corrected=typo_penalty is not None,
                typo_source_candidate=typo_source_candidate,
                typo_penalty_applied=typo_penalty,
                formula_string=formula,
            )
        )

    all_dtos.sort(
        key=lambda h: (
            -h.combined_word_prob,
            -h.morphotactic_prob,
            0 if h.concept_id is not None else 1,
            len(h.transitions),
            h.lemma,
        )
    )
    ranked_all = [
        h.model_copy(update={"rank": idx + 1}) for idx, h in enumerate(all_dtos)
    ]
    direct_valid_mass = round(
        sum(h.combined_word_prob for h in ranked_all if h.passes_valid_morph_cutoff),
        4,
    )
    sliced = ranked_all[:max_hypotheses]
    audit = Layer2AuditDebugDTO(
        economy_lambda=economy_lambda,
        total_hypotheses_generated=len(ranked_all),
        returned_hypotheses_count=len(sliced),
        raw_score_normalizer_sum=round(total, 8),
        direct_valid_mass=direct_valid_mass,
        hypotheses=sliced,
    )
    return audit, ranked_all


def _audit_layer4_candidates(
    lexicon: RootLexicon,
    segmenter: RootFirstMorphemeSegmenter,
    norm_word: str,
    *,
    economy_lambda: float,
    typo_penalty: float,
    max_candidates: int = 5,
    max_hypotheses: int = 40,
) -> tuple[str | None, list[Layer4CandidateDebugDTO], list[Layer2HypothesisDebugDTO]]:
    """Mirror ``TypoAndLoanwordWrapper._find_distance1_modifications`` with match-kind audit."""

    loanword_hit = LOANWORD_NORMALIZATION_MAP.get(norm_word)
    raw_candidates: list[tuple[str, str, str, str, int]] = []
    seen: set[str] = set()

    if loanword_hit is not None:
        raw_candidates.append((loanword_hit, loanword_hit, "", "loanword_map", 999))
        seen.add(loanword_hit)

    if len(norm_word) >= 5:
        folded_word = _ascii_fold(norm_word)
        all_roots = lexicon.typo_candidate_roots()
        max_prefix = min(len(norm_word), 14)

        scored_mods: list[tuple[int, str, str, str, str]] = []
        for k in range(4, max_prefix + 1):
            prefix = norm_word[:k]
            folded_prefix = folded_word[:k]
            tail = norm_word[k:]
            for root_surface in all_roots:
                if len(root_surface) < 5:
                    continue
                if abs(len(root_surface) - k) > 1:
                    continue
                entries = lexicon.get_entries(root_surface)
                if not entries or all(
                    e.head_role
                    in {"PROPER_OR_AMBIGUOUS", "LEGAL_SHELL", "CONTAINER_HEAD"}
                    for e in entries
                ):
                    continue
                folded_root = _ascii_fold(root_surface)
                if folded_prefix[0] != folded_root[0]:
                    continue

                match_kind = classify_typo_match_kind(
                    folded_prefix, folded_root, root_len=len(root_surface)
                )
                if match_kind is None and prefix != root_surface and folded_prefix == folded_root:
                    match_kind = "diacritic_fold"
                if match_kind is None:
                    continue

                modified = root_surface + tail
                if modified not in seen:
                    seen.add(modified)
                    same_last = folded_prefix[-1] == folded_root[-1]
                    priority = (2 if same_last else 1) * 100 + len(root_surface)
                    scored_mods.append((priority, modified, root_surface, tail, match_kind))

        scored_mods.sort(key=lambda item: (-item[0], item[1]))
        for priority, modified, root_surface, tail, match_kind in scored_mods[:max_candidates]:
            raw_candidates.append((modified, root_surface, tail, match_kind, priority))

    raw_candidates = raw_candidates[:max_candidates]

    candidate_dtos: list[Layer4CandidateDebugDTO] = []
    recovered_all: list[Layer2HypothesisDebugDTO] = []

    for modified, root_surface, tail, match_kind, priority in raw_candidates:
        segs = segmenter.segment_word(modified)
        _sub_audit, sub_hyps = _audit_layer2_scoring(
            segs,
            economy_lambda=economy_lambda,
            max_hypotheses=max_hypotheses,
            typo_source_candidate=modified,
            typo_penalty=typo_penalty,
        )
        valid_sub = [h for h in sub_hyps if h.passes_valid_morph_cutoff]
        recovered_all.extend(valid_sub)
        best = valid_sub[0] if valid_sub else None
        candidate_dtos.append(
            Layer4CandidateDebugDTO(
                modified_word=modified,
                matched_root_surface=root_surface,
                tail=tail,
                match_kind=match_kind,
                match_kind_label_tr=TYPO_MATCH_KIND_LABELS_TR.get(match_kind, match_kind),
                priority=priority,
                recovered_valid_hypotheses_count=len(valid_sub),
                best_recovered_chain=best.annotated_chain if best else None,
                best_recovered_prob=best.combined_word_prob if best else None,
            )
        )

    recovered_all.sort(
        key=lambda h: (
            -h.combined_word_prob,
            -h.morphotactic_prob,
            len(h.transitions),
            h.lemma,
        )
    )
    ranked_recovered = [
        h.model_copy(update={"rank": idx + 1})
        for idx, h in enumerate(recovered_all[:max_hypotheses])
    ]
    return loanword_hit, candidate_dtos, ranked_recovered


# ---------------------------------------------------------------------------
# Public Endpoint Handler — Stage 1: Morphology & Lexical Lattice Debugger
# ---------------------------------------------------------------------------


def inspect_morphology_debug(payload: MorphologyDebugRequest) -> MorphologyDebugResponse:
    """Run deep developer trace of Tokenization -> Layer 0 -> Layer 1 -> Layer 2 -> Layer 4."""

    t_start = perf_counter()
    inducer = _get_inducer()
    resolver = inducer.morphosyntax
    assert resolver is not None
    lexicon = resolver.lexicon
    segmenter = resolver.wrapper.segmenter

    raw_text = payload.text.strip()
    norm_text = normalize_label(raw_text)

    # Step 0: Tokenization, character offsets & hard clause boundaries
    t_tok0 = perf_counter()
    token_matches = list(TOKEN_PATTERN.finditer(raw_text))
    raw_tokens = [m.group(0) for m in token_matches]
    hard_separators = [m.group(0).strip() for m in _COORDINATION_SPLIT_RE.finditer(raw_text)]
    clause_spans_raw = resolver._detect_clause_spans(raw_text, raw_tokens)

    clause_by_token: dict[int, int] = {}
    clause_dtos: list[ClauseSpanDebugDTO] = []
    for c_idx, (c_start, c_end) in enumerate(clause_spans_raw):
        for t_i in range(c_start, c_end):
            clause_by_token[t_i] = c_idx
        c_char_start = token_matches[c_start].start() if c_start < len(token_matches) else 0
        c_char_end = token_matches[c_end - 1].end() if c_end > c_start else c_char_start
        clause_dtos.append(
            ClauseSpanDebugDTO(
                clause_index=c_idx,
                start_token=c_start,
                end_token=c_end,
                raw_clause_text=raw_text[c_char_start:c_char_end],
                token_count=c_end - c_start,
            )
        )
    tok_ms = (perf_counter() - t_tok0) * 1000.0

    # Per-token deep trace
    sum_l0_ms = 0.0
    sum_l1_ms = 0.0
    sum_l2_ms = 0.0
    sum_l4_ms = 0.0
    token_dtos: list[TokenMorphologyDebugDTO] = []

    for tok_idx, match in enumerate(token_matches):
        t_tok_total = perf_counter()
        raw_tok = match.group(0)
        norm = normalize_label(raw_tok)
        folded = _ascii_fold(norm)
        pure_ascii = _is_pure_ascii(norm)
        is_num = norm.isdigit()

        # Layer 0: Prefix-Trie scan
        t_l0 = perf_counter()
        raw_l0_hits = _scan_layer0_with_source(lexicon, norm) if norm else []
        layer0_dtos: list[Layer0PrefixDebugDTO] = []
        for entry, matched_prefix, used_bound, match_src in raw_l0_hits:
            tail = norm[len(matched_prefix) :]
            h_stem = _resolve_bound_harmony_stem(
                entry,
                matched_prefix,
                used_bound=used_bound,
                ascii_relaxed=pure_ascii,
            )
            b_kind = _classify_bound_kind(entry.lemma, h_stem, used_bound)
            if used_bound and not tail:
                st: Literal[
                    "accepted_for_dfs",
                    "exact_full_match",
                    "skipped_bound_without_tail",
                    "skipped_abbreviation_with_tail",
                ] = "skipped_bound_without_tail"
                st_reason = (
                    "Bağlı kök biçimi (yumuşama/düşme) eksiz tek başına kullanılamaz; elendi."
                )
            elif entry.lemma in _ABBREVIATION_LEMMAS and tail:
                st = "skipped_abbreviation_with_tail"
                st_reason = (
                    f"Kısaltma kökü '{entry.lemma}' bitişik kuyruk ('{tail}') ile eklenemez; elendi."
                )
            elif not tail:
                st = "exact_full_match"
                st_reason = "Sözcüğün tamamı doğrudan kök olarak eşleşti (DFS gerekmez)."
            else:
                st = "accepted_for_dfs"
                st_reason = (
                    f"Katman 1 DFS ek taramasına aktarıldı (kuyruk='{tail}', gövde='{h_stem}')."
                )

            layer0_dtos.append(
                Layer0PrefixDebugDTO(
                    matched_prefix=matched_prefix,
                    remaining_tail=tail,
                    match_source=match_src,
                    root_surface=entry.surface,
                    lemma=entry.lemma,
                    pos=entry.pos,
                    head_role=entry.head_role,
                    head_role_label_tr=HEAD_ROLE_LABELS_TR.get(
                        entry.head_role, entry.head_role
                    ),
                    used_bound_allomorph=used_bound,
                    bound_allomorphs=list(entry.bound_allomorphs),
                    harmony_stem=h_stem,
                    bound_kind=b_kind,
                    inverse_harmony=entry.inverse_harmony,
                    allow_voicing=entry.allow_voicing,
                    allow_vowel_drop=entry.allow_vowel_drop,
                    allow_doubling=entry.allow_doubling,
                    senses=[
                        RootSenseDebugDTO(
                            sense_id=s.sense_id,
                            label=s.label,
                            concept_id=s.concept_id,
                            prior=s.prior,
                            required_pos=s.required_pos,
                            context_boost_keywords=list(s.context_boost_keywords),
                        )
                        for s in entry.senses
                    ],
                    status=st,
                    status_reason_tr=st_reason,
                )
            )
        l0_ms = (perf_counter() - t_l0) * 1000.0
        sum_l0_ms += l0_ms

        # Layer 1: Surface suffix DFS with accepted + rejected phonology logs
        t_l1 = perf_counter()
        segs, layer1_dto = _trace_layer1_dfs(
            segmenter,
            raw_tok,
            norm,
            raw_l0_hits,
            include_rejected=payload.include_rejected_dfs,
            max_rejected_per_root=payload.max_rejected_per_root,
        )
        l1_ms = (perf_counter() - t_l1) * 1000.0
        sum_l1_ms += l1_ms

        # Layer 2: Morphotactic transitions + exact multiplicative score audit
        t_l2 = perf_counter()
        layer2_dto, direct_all_hyps = _audit_layer2_scoring(
            segs,
            economy_lambda=payload.economy_lambda,
            max_hypotheses=payload.max_hypotheses_per_token,
        )
        l2_ms = (perf_counter() - t_l2) * 1000.0
        sum_l2_ms += l2_ms

        # Layer 4: Typo & Loanword fallback audit
        t_l4 = perf_counter()
        direct_valid_mass = layer2_dto.direct_valid_mass
        needs_fallback = (not direct_all_hyps) or (direct_valid_mass < 0.50)

        if not needs_fallback:
            layer4_dto = Layer4AuditDebugDTO(
                enabled=payload.enable_typo_recovery,
                typo_penalty=payload.typo_penalty,
                direct_valid_mass=direct_valid_mass,
                needs_fallback=False,
                triggered=False,
                decision_code="fast_path_skipped",
                decision_explanation_tr=(
                    f"Hızlı yol (Fast-path): Katman 1→2 doğrudan geçerli çözüm buldu "
                    f"(geçerli kütle = {direct_valid_mass:.4f} ≥ 0.50); Katman 4 çağrılmadı."
                ),
                loanword_hit=LOANWORD_NORMALIZATION_MAP.get(norm),
                candidates=[],
                final_hypotheses=layer2_dto.hypotheses,
            )
            final_top = direct_all_hyps[0] if direct_all_hyps else None
            tok_status: Literal[
                "resolved_direct", "resolved_typo", "unresolved_oov", "numeric"
            ] = "numeric" if is_num else "resolved_direct"
        elif not norm or is_num:
            layer4_dto = Layer4AuditDebugDTO(
                enabled=payload.enable_typo_recovery,
                typo_penalty=payload.typo_penalty,
                direct_valid_mass=direct_valid_mass,
                needs_fallback=True,
                triggered=False,
                decision_code="skipped_numeric_or_empty",
                decision_explanation_tr="Sayısal/boş belirteç üzerinde yazım onarımı uygulanmaz.",
                loanword_hit=None,
                candidates=[],
                final_hypotheses=layer2_dto.hypotheses,
            )
            final_top = direct_all_hyps[0] if direct_all_hyps else None
            tok_status = "numeric" if is_num else "unresolved_oov"
        else:
            loan_hit, cand_dtos, recovered_hyps = _audit_layer4_candidates(
                lexicon,
                segmenter,
                norm,
                economy_lambda=payload.economy_lambda,
                typo_penalty=payload.typo_penalty,
                max_hypotheses=payload.max_hypotheses_per_token,
            )
            if not payload.enable_typo_recovery:
                layer4_dto = Layer4AuditDebugDTO(
                    enabled=False,
                    typo_penalty=payload.typo_penalty,
                    direct_valid_mass=direct_valid_mass,
                    needs_fallback=True,
                    triggered=False,
                    decision_code="disabled_by_param",
                    decision_explanation_tr=(
                        f"Doğrudan kütle düşük ({direct_valid_mass:.4f} < 0.50), ancak Katman 4 KAPALI. "
                        f"Açık olsaydı {len(cand_dtos)} aday denenecekti."
                    ),
                    loanword_hit=loan_hit,
                    candidates=cand_dtos,
                    final_hypotheses=layer2_dto.hypotheses,
                )
                final_top = direct_all_hyps[0] if direct_all_hyps else None
                tok_status = "resolved_direct" if final_top else "unresolved_oov"
            elif recovered_hyps:
                layer4_dto = Layer4AuditDebugDTO(
                    enabled=True,
                    typo_penalty=payload.typo_penalty,
                    direct_valid_mass=direct_valid_mass,
                    needs_fallback=True,
                    triggered=True,
                    decision_code="recovered",
                    decision_explanation_tr=(
                        f"Katman 4 tetiklendi (doğrudan kütle = {direct_valid_mass:.4f} < 0.50). "
                        f"{len(cand_dtos)} aday arasından {len(recovered_hyps)} geçerli hipotez "
                        f"×{payload.typo_penalty:.2f} ceza katsayısıyla kurtarıldı."
                    ),
                    loanword_hit=loan_hit,
                    candidates=cand_dtos,
                    final_hypotheses=recovered_hyps,
                )
                final_top = recovered_hyps[0]
                tok_status = "resolved_typo"
            else:
                layer4_dto = Layer4AuditDebugDTO(
                    enabled=True,
                    typo_penalty=payload.typo_penalty,
                    direct_valid_mass=direct_valid_mass,
                    needs_fallback=True,
                    triggered=False,
                    decision_code="no_plausible_candidate",
                    decision_explanation_tr=(
                        f"Katman 4 arandı (doğrudan kütle = {direct_valid_mass:.4f} < 0.50; "
                        f"denenen aday = {len(cand_dtos)}), ancak geçerli (P_morph ≥ 0.40) "
                        f"kök eşleşmesi bulunamadı (özel ad / sözlük dışı)."
                    ),
                    loanword_hit=loan_hit,
                    candidates=cand_dtos,
                    final_hypotheses=layer2_dto.hypotheses,
                )
                final_top = direct_all_hyps[0] if direct_all_hyps else None
                tok_status = "resolved_direct" if final_top else "unresolved_oov"
        l4_ms = (perf_counter() - t_l4) * 1000.0
        sum_l4_ms += l4_ms
        tok_total_ms = (perf_counter() - t_tok_total) * 1000.0

        token_dtos.append(
            TokenMorphologyDebugDTO(
                token_index=tok_idx,
                clause_index=clause_by_token.get(tok_idx, 0),
                raw_token=raw_tok,
                char_start=match.start(),
                char_end=match.end(),
                normalized=norm,
                ascii_folded=folded,
                normalization_changed=(raw_tok != norm),
                has_turkish_diacritics=(norm != folded),
                is_pure_ascii=pure_ascii,
                ascii_relaxed_mode=pure_ascii,
                is_numeric=is_num,
                is_abbreviation_lemma=(norm in _ABBREVIATION_LEMMAS),
                is_known_toponym=(norm in _TURKIYE_TOPONYM_LEMMAS),
                is_honorific_title=(norm in _HONORIFIC_TITLE_LEMMAS),
                status=tok_status,
                top_chain=final_top.chain if final_top else None,
                top_lemma=final_top.lemma if final_top else None,
                top_pos=final_top.effective_pos if final_top else None,
                top_head_role=final_top.effective_head_role if final_top else None,
                top_prob=final_top.combined_word_prob if final_top else None,
                top_concept_id=final_top.concept_id if final_top else None,
                layer0_hit_count=len(layer0_dtos),
                layer1_accepted_count=len(layer1_dto.accepted_segmentations),
                layer1_rejected_count=layer1_dto.total_phonology_rejections,
                layer2_hypothesis_count=layer2_dto.total_hypotheses_generated,
                layer4_triggered=layer4_dto.triggered,
                timings_ms=StageTimingsDTO(
                    tokenization_ms=0.0,
                    layer0_ms=round(l0_ms, 3),
                    layer1_ms=round(l1_ms, 3),
                    layer2_ms=round(l2_ms, 3),
                    layer4_ms=round(l4_ms, 3),
                    total_ms=round(tok_total_ms, 3),
                ),
                layer0_hits=layer0_dtos,
                layer1=layer1_dto,
                layer2=layer2_dto,
                layer4=layer4_dto,
            )
        )

    total_ms = (perf_counter() - t_start) * 1000.0

    return MorphologyDebugResponse(
        raw_text=raw_text,
        normalized_text=norm_text,
        hard_separators_found=hard_separators,
        clause_spans=clause_dtos,
        parameters=MorphologyDebugParamsDTO(
            economy_lambda=payload.economy_lambda,
            enable_typo_recovery=payload.enable_typo_recovery,
            typo_penalty=payload.typo_penalty,
            include_rejected_dfs=payload.include_rejected_dfs,
            max_rejected_per_root=payload.max_rejected_per_root,
            max_hypotheses_per_token=payload.max_hypotheses_per_token,
        ),
        lexicon_stats=LexiconStatsDebugDTO(
            total_unique_surfaces=len(lexicon._entries_by_surface),
            typo_candidate_roots_count=len(lexicon.typo_candidate_roots()),
            suffix_inventory_size=len(segmenter.suffix_inventory),
            loanword_map_size=len(LOANWORD_NORMALIZATION_MAP),
        ),
        timings_ms=StageTimingsDTO(
            tokenization_ms=round(tok_ms, 3),
            layer0_ms=round(sum_l0_ms, 3),
            layer1_ms=round(sum_l1_ms, 3),
            layer2_ms=round(sum_l2_ms, 3),
            layer4_ms=round(sum_l4_ms, 3),
            total_ms=round(total_ms, 3),
        ),
        tokens=token_dtos,
    )


# ---------------------------------------------------------------------------
# Stage 2 DTOs & Deep Tracer: CYK Syntax Chart & Atomic Unit Inspector (Layer 3A)
# ---------------------------------------------------------------------------

CYK_CATEGORY_LABELS_TR: dict[str, str] = {
    "NP_BARE": "Yalın Ad / Niteleyici Öbeği",
    "NP_POSS_PERS": "1./2. Kişi İyelikli Ad (-m/-n/-mIz/-nIz)",
    "N_POSS3": "3T İyelikli Tamlanan (-(s)I)",
    "NP_GEN": "İlgi Ekli Tamlayan (-(n)In)",
    "NP_POSS": "İyelikli İsim Tamlaması",
    "N_SPATIAL_REL": "Konum İlişki Başı",
    "ADJP_REL": "Sıfatlaştıran Yer Öbeği (-dAki)",
    "NP_LOC": "Bulunma Durumlu Ad (-dA)",
    "NP_ACC": "Belirtme Durumlu Nesne (-(y)I)",
    "NP_DAT": "Yönelme Durumlu Ad (-(y)A)",
    "NP_ABL": "Ayrılma Durumlu Ad (-DAn)",
    "PP_DIR_RANGE": "Yön Aralığı Öbeği (-DAn -(y)A)",
    "PP_SPATIAL": "Konum / Referans Eklentisi (WHERE)",
    "CONJ": "Eşgüdüm Bağlacı (ve/veya/ile)",
    "POSTP_INST": "Araç / Birliktelik İlgeci (ile)",
    "PP_INST": "Araç / Yöntem Eklentisi (-(y)lA / ile)",
    "COORD_TAIL_BARE": "Bağlaç + Yalın Sağ Dal",
    "COORD_TAIL_POSS": "Bağlaç + İyelikli Sağ Dal",
    "NP_COORD_BARE": "Eşgüdümlü Tamlayan Öbeği",
    "NP_COORD_MULTI": "Çoklu Mekân Eşgüdümü",
    "POI_PHRASE": "Konum Eklentili Mekân İfadesi",
    "VERB_HEAD": "Eylem Başı (Fiil)",
    "VP": "Eylem Öbeği (Tümleç + Fiil)",
}

CYK_REJECTION_LABELS_TR: dict[str, str] = {
    "no_cfg_rule": "Aktif CFG Tablosunda Kural Yok",
    "adjective_head_guard": "Sıfat Baş Yasağı (Yalnızca Sıfat Baş Olamaz)",
    "duplicate_bracket": "Aynı Parantezleme Zaten Üretildi",
}


class CYKDebugRequest(BaseModel):
    """Developer debug request for Stage 2: Layer-3A CFG/CYK Chart inspection."""

    text: str = Field(
        default="Yatağan devlet hastanesi karşısında medikal market",
        max_length=320,
    )
    grammar_mode: Literal["auto", "strict", "relaxed"] = "auto"
    clause_index: int | None = None
    max_trees_per_cell: int = Field(default=20, ge=2, le=40)
    max_total_trees: int = Field(default=12, ge=1, le=30)
    include_rejected_combinations: bool = True
    max_rejected_per_cell: int = Field(default=60, ge=5, le=200)


class CYKDebugTimingsDTO(BaseModel):
    morphology_ms: float
    atomic_units_ms: float
    strict_cyk_ms: float
    relaxed_cyk_ms: float
    total_ms: float


class CYKClauseOptionDTO(BaseModel):
    clause_index: int
    start_token: int
    end_token: int
    raw_clause_text: str
    token_count: int
    is_selected: bool


class LeafCategoryEvidenceDTO(BaseModel):
    source: Literal[
        "closed_class_conj",
        "closed_class_ile",
        "spatial_relator_rule",
        "layer2_hypothesis",
        "clause_initial_law",
        "oov_bare_fallback",
    ]
    annotated_chain: str | None = None
    morphotactic_prob: float | None = None
    combined_word_prob: float | None = None
    effective_pos: str | None = None
    applied_functions: list[str] = Field(default_factory=list)
    assigned_category: str | None = None
    status: Literal["licensed", "skipped_low_prob", "skipped_no_rule"]
    reason_tr: str


class AtomicUnitDebugDTO(BaseModel):
    unit_index: int
    start_token: int
    end_token: int
    raw_text: str
    fusion_kind: Literal[
        "standard_token",
        "titled_person_span",
        "proper_acronym_span",
        "apostrophe_genitive_fusion",
    ]
    fusion_reason_tr: str
    is_clause_initial: bool
    is_adjective_only: bool
    is_atomic_entity: bool
    is_numeral: bool
    categories: list[str] = Field(default_factory=list)
    lexical_rules: list[str] = Field(default_factory=list)
    evidence: list[LeafCategoryEvidenceDTO] = Field(default_factory=list)


class CYKDerivationDebugDTO(BaseModel):
    category: str
    rule: str
    rule_label_tr: str
    brackets: str
    structural_prior: float
    rule_prior: float
    split: int | None = None
    left_category: str | None = None
    left_text: str | None = None
    left_prior: float | None = None
    right_category: str | None = None
    right_text: str | None = None
    right_prior: float | None = None
    is_colloquial_fallback: bool = False
    is_num_adj_modifier: bool = False
    status: Literal["kept", "beam_pruned"] = "kept"
    supporting_chains: list[str] = Field(default_factory=list)
    formula_string: str


class CYKCellCategoryDebugDTO(BaseModel):
    category: str
    category_label_tr: str
    kept_count: int
    beam_pruned_count: int
    duplicate_bracket_count: int
    derivations: list[CYKDerivationDebugDTO] = Field(default_factory=list)


class CYKRejectedComboDebugDTO(BaseModel):
    split: int
    left_category: str
    left_text: str
    right_category: str
    right_text: str
    reason_code: Literal["no_cfg_rule", "adjective_head_guard", "duplicate_bracket"]
    reason_label_tr: str
    explanation_tr: str
    available_in_relaxed: bool = False
    relaxed_rule: str | None = None


class CYKCellDebugDTO(BaseModel):
    i: int
    j: int
    span_len: int
    span_text: str
    total_kept_trees: int
    total_beam_pruned: int
    total_rejected_combos: int
    truncated_rejections: bool = False
    categories: list[CYKCellCategoryDebugDTO] = Field(default_factory=list)
    rejected_combinations: list[CYKRejectedComboDebugDTO] = Field(default_factory=list)


class CYKRootPriorityStepDTO(BaseModel):
    tier: int
    categories: list[str]
    available_count: int
    selected: bool
    reason_tr: str


class SyntaxTreeNodeDebugDTO(BaseModel):
    category: str
    category_label_tr: str
    rule: str
    rule_label_tr: str
    start_token: int
    end_token: int
    raw_text: str
    structural_prior: float
    is_colloquial_fallback: bool = False
    supporting_chains: list[str] = Field(default_factory=list)
    left: SyntaxTreeNodeDebugDTO | None = None
    right: SyntaxTreeNodeDebugDTO | None = None


SyntaxTreeNodeDebugDTO.model_rebuild()


class CYKCompleteTreeDebugDTO(BaseModel):
    rank: int
    brackets: str
    root_category: str
    root_category_label_tr: str
    root_rule: str
    root_rule_label_tr: str
    structural_prior: float
    is_colloquial_fallback: bool = False
    tree: SyntaxTreeNodeDebugDTO


class CYKDebugResponse(BaseModel):
    raw_text: str
    grammar_mode_requested: Literal["auto", "strict", "relaxed"]
    active_grammar_used: Literal["strict", "relaxed"]
    used_relaxed_fallback: bool
    clause_options: list[CYKClauseOptionDTO] = Field(default_factory=list)
    selected_clause_index: int = 0
    selected_clause_text: str = ""
    peeled_tail_tokens: list[str] = Field(default_factory=list)
    effective_beam_width: int = 20
    truncated_long_span: bool = False
    strict_root_count: int = 0
    relaxed_root_count: int = 0
    total_chart_cells: int = 0
    populated_chart_cells: int = 0
    total_derivations_kept: int = 0
    total_beam_pruned: int = 0
    total_rejected_combos: int = 0
    rejected_counts_by_reason: dict[str, int] = Field(default_factory=dict)
    rule_firing_counts: dict[str, int] = Field(default_factory=dict)
    timings_ms: CYKDebugTimingsDTO
    atomic_units: list[AtomicUnitDebugDTO] = Field(default_factory=list)
    chart_cells: list[CYKCellDebugDTO] = Field(default_factory=list)
    root_priority_trace: list[CYKRootPriorityStepDTO] = Field(default_factory=list)
    complete_trees: list[CYKCompleteTreeDebugDTO] = Field(default_factory=list)


def _serialize_debug_tree(node: SyntaxTreeNode) -> SyntaxTreeNodeDebugDTO:
    return SyntaxTreeNodeDebugDTO(
        category=node.category,
        category_label_tr=CYK_CATEGORY_LABELS_TR.get(node.category, node.category),
        rule=node.rule,
        rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(node.rule, node.rule),
        start_token=node.start_token,
        end_token=node.end_token,
        raw_text=node.raw_text,
        structural_prior=round(node.structural_prior, 4),
        is_colloquial_fallback=node.is_colloquial_fallback,
        supporting_chains=list(node.supporting_chains),
        left=_serialize_debug_tree(node.left) if node.left is not None else None,
        right=_serialize_debug_tree(node.right) if node.right is not None else None,
    )


def _audit_leaf_categories(
    *,
    is_clause_initial: bool,
    raw_token: str,
    raw_hyps: list[ScoredWordHypothesis],
) -> tuple[
    tuple[NPCategory, ...],
    bool,
    tuple[tuple[NPCategory, float], ...],
    tuple[tuple[NPCategory, tuple[str, ...]], ...],
    list[LeafCategoryEvidenceDTO],
]:
    """Mirror pure Layer-3A ``_infer_leaf_categories`` using ONLY Layer 1-2 ``raw_hyps``."""

    cats: set[NPCategory] = set()
    bare_pos_set: set[str] = set()
    cat_mass: dict[NPCategory, float] = {}
    cat_chains: dict[NPCategory, list[str]] = {}
    evidence: list[LeafCategoryEvidenceDTO] = []

    def _license(cat: NPCategory, weight: float, chain: str | None = None) -> None:
        cats.add(cat)
        cat_mass[cat] = cat_mass.get(cat, 0.0) + max(weight, 0.01)
        if chain:
            bucket = cat_chains.setdefault(cat, [])
            if chain not in bucket:
                bucket.append(chain)

    norm_tok = normalize_label(raw_token)

    if norm_tok in _COORDINATOR_SURFACES:
        evidence.append(
            LeafCategoryEvidenceDTO(
                source="closed_class_conj",
                assigned_category="CONJ",
                status="licensed",
                reason_tr=f"Kapalı-sınıf Türkçe eşgüdüm bağlacı ('{norm_tok}') doğrudan CONJ olarak atandı.",
            )
        )
        return ("CONJ",), False, (("CONJ", 1.0),), (("CONJ", (f"{norm_tok}[CONJ]",)),), evidence

    if norm_tok in _ILE_SURFACES:
        evidence.append(
            LeafCategoryEvidenceDTO(
                source="closed_class_ile",
                assigned_category="CONJ",
                status="licensed",
                reason_tr="'ile' çift işlevli kapalı-sınıf sözcüktür: eşgüdüm bağlacı (CONJ) olarak lisanslandı.",
            )
        )
        evidence.append(
            LeafCategoryEvidenceDTO(
                source="closed_class_ile",
                assigned_category="POSTP_INST",
                status="licensed",
                reason_tr="'ile' araç/birliktelik ilgeci (POSTP_INST) olarak da lisanslandı.",
            )
        )
        return (
            ("CONJ", "POSTP_INST"),
            False,
            (("CONJ", 1.0), ("POSTP_INST", 1.0)),
            (("CONJ", ("ile[CONJ]",)), ("POSTP_INST", ("ile[POSTP]",))),
            evidence,
        )

    if raw_token and is_spatial_relator_token(raw_token, raw_hyps):
        sp_hyps = [
            h
            for h in raw_hyps
            if h.morphotactic_prob >= 0.25
            and h.combined_word_prob >= 0.05
            and h.root_entry.lemma in SPATIAL_RELATIONAL_ROOTS
            and (
                h.has_possessive_3sg
                or "LOCATIVE" in {a.function for a in h.applied_suffixes}
                or "RELATIONAL_KI" in {a.function for a in h.applied_suffixes}
            )
        ]
        sp_chains = [h.format_chain(include_functions=True) for h in sp_hyps]
        _license("N_SPATIAL_REL", 1.0, sp_chains[0] if sp_chains else f"{norm_tok}[SPATIAL]")
        for ch in sp_chains[1:]:
            _license("N_SPATIAL_REL", 0.01, ch)

        if norm_tok in _SHORT_ASCII_SPATIAL_SURFACES:
            sp_reason = (
                f"Kısa ASCII yer-yön biçimi ('{norm_tok}') Katman-3A ASCII geri dönüşüyle "
                "N_SPATIAL_REL olarak atandı."
            )
        elif sp_hyps:
            sp_reason = (
                f"Katman-2 analizi '{sp_chains[0]}' çekimli "
                f"yer-yön kökü ('{sp_hyps[0].root_entry.lemma}') taşıdığı için N_SPATIAL_REL lisanslandı."
            )
        else:
            sp_reason = "Çekimli yer-yön ilişkisi olarak N_SPATIAL_REL lisanslandı."
        evidence.append(
            LeafCategoryEvidenceDTO(
                source="spatial_relator_rule",
                annotated_chain=sp_chains[0] if sp_chains else None,
                assigned_category="N_SPATIAL_REL",
                status="licensed",
                reason_tr=sp_reason,
            )
        )
        if not is_clause_initial:
            return (
                ("N_SPATIAL_REL",),
                False,
                (("N_SPATIAL_REL", 1.0),),
                (("N_SPATIAL_REL", tuple(cat_chains.get("N_SPATIAL_REL", ()))),),
                evidence,
            )

    seen_hyp_keys: set[tuple[str, float, float]] = set()
    for h in raw_hyps:
        chain_str = h.format_chain(include_functions=True)
        h_key = (chain_str, h.morphotactic_prob, h.combined_word_prob)
        if h_key in seen_hyp_keys:
            continue
        seen_hyp_keys.add(h_key)

        funcs_list = [a.function for a in h.applied_suffixes]
        funcs = set(funcs_list)

        if h.morphotactic_prob < 0.25 or h.combined_word_prob < 0.05:
            evidence.append(
                LeafCategoryEvidenceDTO(
                    source="layer2_hypothesis",
                    annotated_chain=chain_str,
                    morphotactic_prob=h.morphotactic_prob,
                    combined_word_prob=h.combined_word_prob,
                    effective_pos=h.effective_pos,
                    applied_functions=funcs_list,
                    assigned_category=None,
                    status="skipped_low_prob",
                    reason_tr=(
                        f"Eşik altı hipotez elendi (P_morph={h.morphotactic_prob:.3f} < 0.25 "
                        f"veya P={h.combined_word_prob:.3f} < 0.05)."
                    ),
                )
            )
            continue

        assigned: NPCategory | None = None
        reason = ""
        w = h.combined_word_prob
        if h.root_entry.pos == "CONJ":
            _license("CONJ", w, chain_str)
            assigned = "CONJ"
            reason = "Sözlük türü CONJ → eşgüdüm bağlacı."
        elif h.root_entry.pos == "POSTP" and h.root_entry.lemma == "ile":
            _license("CONJ", w, chain_str)
            _license("POSTP_INST", w, chain_str)
            assigned = "POSTP_INST"
            reason = "POSTP 'ile' → CONJ + POSTP_INST."
        elif "RELATIONAL_KI" in funcs and (
            "LOCATIVE" in funcs or "GENITIVE" in funcs or h.has_possessive_3sg
        ):
            _license("ADJP_REL", w, chain_str)
            assigned = "ADJP_REL"
            reason = "İlgi zamiri/sıfatı (-ki) + yer/iyelik eki → sıfatlaştıran yer öbeği (ADJP_REL)."
        elif "INSTRUMENTAL" in funcs:
            _license("PP_INST", w, chain_str)
            assigned = "PP_INST"
            reason = "Vasıta eki (-(y)lA) → araç/yöntem eklentisi (PP_INST)."
        elif "GENITIVE" in funcs:
            _license("NP_GEN", w, chain_str)
            assigned = "NP_GEN"
            reason = "İlgi/tamlayan eki (-(n)In) → belirtili tamlayan (NP_GEN)."
        elif "LOCATIVE" in funcs and "RELATIONAL_KI" not in funcs:
            _license("NP_LOC", w, chain_str)
            assigned = "NP_LOC"
            reason = "Bulunma durumu (-DA) → konum öbeği (NP_LOC)."
        elif "ABLATIVE" in funcs:
            _license("NP_ABL", w, chain_str)
            assigned = "NP_ABL"
            reason = "Ayrılma durumu (-DAn) → ayrılma tümleci / yön aralığı başlangıcı (NP_ABL)."
        elif "DATIVE" in funcs:
            _license("NP_DAT", w, chain_str)
            assigned = "NP_DAT"
            reason = "Yönelme durumu (-(y)A) → yönelme tümleci / yön aralığı sonu (NP_DAT)."
        elif "ACCUSATIVE" in funcs:
            _license("NP_ACC", w, chain_str)
            assigned = "NP_ACC"
            reason = "Belirtme durumu (-(y)I) → belirtili nesne (NP_ACC)."
        elif h.has_possessive_3sg and not (funcs & _NON_GEN_CASE_FUNCTIONS):
            _license("N_POSS3", w, chain_str)
            assigned = "N_POSS3"
            reason = "3. tekil iyelik (-(s)I), dış durum eki yok → zorunlu sol tamlayanlı tamlanan (N_POSS3)."
        elif (funcs & _PERSONAL_POSS_FUNCTIONS) and not h.has_possessive_3sg and not (
            funcs & _CASE_SUFFIX_FUNCTIONS
        ):
            _license("NP_POSS_PERS", w, chain_str)
            assigned = "NP_POSS_PERS"
            reason = "1./2. kişi iyelik eki (-m/-n/-mIz/-nIz), dış durum eki yok → kişi iyelikli ad (NP_POSS_PERS)."
        elif h.effective_pos == "VERB" and not (funcs & _CASE_SUFFIX_FUNCTIONS):
            _license("VERB_HEAD", w, chain_str)
            assigned = "VERB_HEAD"
            reason = "Fiil kökü/gövdesi (etkin POS=VERB) → eylem başı (VERB_HEAD)."
        elif (
            not h.has_possessive_3sg
            and not (funcs & _PERSONAL_POSS_FUNCTIONS)
            and not (funcs & _CASE_SUFFIX_FUNCTIONS)
        ):
            _license("NP_BARE", w, chain_str)
            bare_pos_set.add(h.effective_pos)
            assigned = "NP_BARE"
            reason = f"İyelik/durum eki taşımayan yalın biçim (etkin POS={h.effective_pos}) → NP_BARE."
        else:
            reason = "Yaprak sözdizimi kategori kuralına girmedi."

        evidence.append(
            LeafCategoryEvidenceDTO(
                source="layer2_hypothesis",
                annotated_chain=chain_str,
                morphotactic_prob=h.morphotactic_prob,
                combined_word_prob=h.combined_word_prob,
                effective_pos=h.effective_pos,
                applied_functions=funcs_list,
                assigned_category=assigned,
                status="licensed" if assigned is not None else "skipped_no_rule",
                reason_tr=reason,
            )
        )

    if not cats:
        _license("NP_BARE", 1.0, f"{raw_token}[OOV]")
        evidence.append(
            LeafCategoryEvidenceDTO(
                source="oov_bare_fallback",
                assigned_category="NP_BARE",
                status="licensed",
                reason_tr="Geçerli Katman-2 kategorisi çıkmadı (OOV / özel ad); varsayılan NP_BARE atandı.",
            )
        )

    if (
        cats
        and "NP_BARE" not in cats
        and "N_POSS3" not in cats
        and not (cats & {"CONJ", "POSTP_INST", "N_SPATIAL_REL", "ADJP_REL"})
    ):
        valid_hyps = [
            h
            for h in raw_hyps
            if h.morphotactic_prob >= 0.25 and h.combined_word_prob >= 0.05
        ]
        has_exact_root = any(not h.applied_suffixes for h in valid_hyps)
        has_core_head_or_concept = any(
            h.root_entry.head_role
            in {"CONCRETE_HEAD", "POLYMORPHIC_COMMERCIAL", "CONTAINER_HEAD", "ADDRESS_HEAD"}
            or (
                h.sense is not None
                and h.sense.concept_id is not None
                and not h.sense.sense_id.startswith("PROPER")
            )
            for h in valid_hyps
        )
        top_is_single_char_accidental = bool(
            valid_hyps
            and len(valid_hyps[0].applied_suffixes) == 1
            and len(valid_hyps[0].applied_suffixes[0].surface) == 1
            and valid_hyps[0].applied_suffixes[0].function
            in {"POSSESSIVE_1SG", "POSSESSIVE_2SG", "DATIVE"}
        )
        if (
            valid_hyps
            and top_is_single_char_accidental
            and not has_exact_root
            and not has_core_head_or_concept
        ):
            if cats == {"NP_POSS_PERS"} and raw_token[:1].isupper():
                open_w = 0.45
            elif raw_token[:1].isupper():
                open_w = 0.15
            else:
                open_w = 0.10
            _license("NP_BARE", open_w, f"{raw_token}[PROPER_OR_OOV]")
            evidence.append(
                LeafCategoryEvidenceDTO(
                    source="oov_bare_fallback",
                    annotated_chain=f"{raw_token}[PROPER_OR_OOV]",
                    assigned_category="NP_BARE",
                    status="licensed",
                    reason_tr=(
                        "Açık sınıf özel ad yumuşatması: tam eksiz sözlük kökü olmayan, yalnızca "
                        "kişi iyeliği veya durum ekiyle ayrışan sözcük için (ör. 'Hasan', 'Emre') "
                        "bölünmemiş özel ad NP_BARE adayı açıldı."
                    ),
                )
            )

    if (
        is_clause_initial
        and "NP_BARE" not in cats
        and "N_POSS3" in cats
    ):
        _license("NP_BARE", 0.05, f"{raw_token}[CLAUSE_INITIAL_BARE]")
        evidence.append(
            LeafCategoryEvidenceDTO(
                source="clause_initial_law",
                assigned_category="NP_BARE",
                status="licensed",
                reason_tr=(
                    "Tümce başı konumsal yasası (i=0): solda tamlayan olamayacağı için "
                    "özel ad eşyazımlılarına (ör. 'Hakkı') NP_BARE izni verildi."
                ),
            )
        )

    is_adj_only = bool(bare_pos_set) and bare_pos_set == {"ADJ"} and "N_POSS3" not in cats
    order: dict[NPCategory, int] = {
        "NP_BARE": 0,
        "NP_POSS_PERS": 1,
        "N_POSS3": 2,
        "NP_GEN": 3,
        "NP_POSS": 4,
        "N_SPATIAL_REL": 5,
        "ADJP_REL": 6,
        "NP_LOC": 7,
        "NP_ACC": 8,
        "NP_DAT": 9,
        "NP_ABL": 10,
        "PP_DIR_RANGE": 11,
        "PP_SPATIAL": 12,
        "CONJ": 13,
        "POSTP_INST": 14,
        "PP_INST": 15,
        "COORD_TAIL_BARE": 16,
        "COORD_TAIL_POSS": 17,
        "NP_COORD_BARE": 18,
        "NP_COORD_MULTI": 19,
        "POI_PHRASE": 20,
        "VERB_HEAD": 21,
        "VP": 22,
    }
    sorted_cats = tuple(sorted(cats, key=lambda c: order[c]))
    max_mass = max((cat_mass.get(c, 0.0) for c in sorted_cats), default=1.0) or 1.0
    cat_priors = tuple(
        (
            c,
            1.0
            if len(sorted_cats) == 1
            else round(0.82 + 0.18 * min(1.0, cat_mass.get(c, 0.0) / max_mass), 4),
        )
        for c in sorted_cats
    )
    cat_chains_tuple = tuple((c, tuple(cat_chains.get(c, ()))) for c in sorted_cats)
    return sorted_cats, is_adj_only, cat_priors, cat_chains_tuple, evidence


def _run_cyk_with_chart_trace(
    units: list[AtomicNPUnit],
    *,
    binary_rules: dict[
        tuple[NPCategory, NPCategory],
        tuple[tuple[NPCategory, GrammarRuleName, float], ...],
    ],
    max_trees_per_cell: int,
    is_fallback: bool,
    include_rejected: bool,
    max_rejected_per_cell: int,
) -> tuple[
    list[SyntaxTreeNode],
    list[CYKCellDebugDTO],
    list[CYKRootPriorityStepDTO],
    int,
    bool,
    dict[str, int],
    dict[str, int],
    int,
    int,
    int,
]:
    """Run exact Beam-CYK mirroring ``TurkishNPChartParser._run_cyk`` while capturing full chart trace."""

    n = len(units)
    if n == 0:
        return [], [], [], max_trees_per_cell, False, {}, {}, 0, 0, 0

    truncated_long_span = False
    if n > 14:
        eff_beam = min(max_trees_per_cell, 4)
    elif n > 10:
        eff_beam = min(max_trees_per_cell, 8)
    elif n > 8:
        eff_beam = min(max_trees_per_cell, 12)
    else:
        eff_beam = max_trees_per_cell

    if n > 24:
        units = units[-16:]
        n = len(units)
        eff_beam = min(eff_beam, 4)
        truncated_long_span = True

    chart: list[list[dict[NPCategory, list[tuple[SyntaxTreeNode, str]]]]] = [
        [{} for _ in range(n + 1)] for _ in range(n)
    ]
    cell_debug_map: dict[tuple[int, int], CYKCellDebugDTO] = {}
    rule_firing_counter: Counter[str] = Counter()
    rejection_reason_counter: Counter[str] = Counter()
    total_kept = 0
    total_pruned = 0
    total_rejected = 0

    # Length-1 lexical leaves (weighted by relative Layer-2 morphological prior)
    for i, unit in enumerate(units):
        cell = chart[i][i + 1]
        cat_dtos: list[CYKCellCategoryDebugDTO] = []
        for cat in unit.categories:
            rule = TurkishNPChartParser._lexical_rule_for_cat(cat)
            pos_prior = 1.0 if cat != "N_POSS3" or i == n - 1 else 0.96
            morph_w = unit.prior_for(cat)
            prior = round(pos_prior * morph_w, 4)
            chains = unit.chains_for(cat)
            node = SyntaxTreeNode(
                category=cat,
                rule=rule,
                start_token=unit.start_token,
                end_token=unit.end_token,
                raw_text=unit.raw_text,
                structural_prior=prior,
                is_colloquial_fallback=is_fallback,
                supporting_chains=chains,
            )
            cell.setdefault(cat, []).append((node, unit.raw_text))
            rule_firing_counter[rule] += 1
            total_kept += 1
            cat_dtos.append(
                CYKCellCategoryDebugDTO(
                    category=cat,
                    category_label_tr=CYK_CATEGORY_LABELS_TR.get(cat, cat),
                    kept_count=1,
                    beam_pruned_count=0,
                    duplicate_bracket_count=0,
                    derivations=[
                        CYKDerivationDebugDTO(
                            category=cat,
                            rule=rule,
                            rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(rule, rule),
                            brackets=unit.raw_text,
                            structural_prior=prior,
                            rule_prior=prior,
                            is_colloquial_fallback=is_fallback,
                            status="kept",
                            supporting_chains=list(chains),
                            formula_string=(
                                f"Yaprak {rule}({cat}): konum({pos_prior:.2f}) × "
                                f"K2_ağırlık({morph_w:.4f}) = {prior:.4f}"
                            ),
                        )
                    ],
                )
            )

        cell_debug_map[(i, i + 1)] = CYKCellDebugDTO(
            i=i,
            j=i + 1,
            span_len=1,
            span_text=unit.raw_text,
            total_kept_trees=len(cat_dtos),
            total_beam_pruned=0,
            total_rejected_combos=0,
            categories=cat_dtos,
            rejected_combinations=[],
        )

    # Bottom-up CYK over span lengths 2..n
    for span_len in range(2, n + 1):
        for i in range(0, n - span_len + 1):
            j = i + span_len
            cell = chart[i][j]
            seen_brackets: dict[NPCategory, dict[str, int]] = {}
            derivations_by_cat: dict[NPCategory, list[tuple[SyntaxTreeNode, str, CYKDerivationDebugDTO]]] = {}
            dup_counts: Counter[NPCategory] = Counter()
            rejected_list: list[CYKRejectedComboDebugDTO] = []
            cell_rejected_total = 0
            truncated_rej = False

            def _record_rejection(item: CYKRejectedComboDebugDTO) -> None:
                nonlocal cell_rejected_total, total_rejected, truncated_rej
                cell_rejected_total += 1
                total_rejected += 1
                rejection_reason_counter[item.reason_code] += 1
                if include_rejected:
                    if len(rejected_list) < max_rejected_per_cell:
                        rejected_list.append(item)
                    else:
                        truncated_rej = True

            for split in range(i + 1, j):
                left_cell = chart[i][split]
                right_cell = chart[split][j]
                if not left_cell or not right_cell:
                    continue

                left_span_txt = " ".join(u.raw_text for u in units[i:split])
                right_span_txt = " ".join(u.raw_text for u in units[split:j])

                for l_cat, l_trees in left_cell.items():
                    for r_cat, r_trees in right_cell.items():
                        prods = binary_rules.get((l_cat, r_cat))
                        if not prods:
                            relaxed_alt = (
                                _RELAXED_BINARY_RULES_MULTI.get((l_cat, r_cat))
                                if not is_fallback
                                else None
                            )
                            rel_rule_name = relaxed_alt[0][1] if relaxed_alt else None
                            _record_rejection(
                                CYKRejectedComboDebugDTO(
                                    split=split,
                                    left_category=l_cat,
                                    left_text=left_span_txt,
                                    right_category=r_cat,
                                    right_text=right_span_txt,
                                    reason_code="no_cfg_rule",
                                    reason_label_tr=CYK_REJECTION_LABELS_TR["no_cfg_rule"],
                                    explanation_tr=(
                                        f"({l_cat}, {r_cat}) çifti için aktif CFG kuralı yok."
                                        + (
                                            f" (Gevşetilmiş modda '{rel_rule_name}' kuralı mevcut.)"
                                            if rel_rule_name
                                            else ""
                                        )
                                    ),
                                    available_in_relaxed=bool(rel_rule_name),
                                    relaxed_rule=rel_rule_name,
                                )
                            )
                            continue

                        for res_cat, rule_name, rule_prior in prods:
                            is_num_adj_modifier = (
                                rule_name == "BARE_MODIFICATION"
                                and j - split == 1
                                and units[split].is_adjective_only
                                and split - i == 1
                                and units[i].is_numeral
                                and j < n
                            )
                            if (
                                rule_name in {"BARE_MODIFICATION", "PERS_POSS_MODIFICATION"}
                                and r_cat == "NP_BARE"
                                and j - split == 1
                                and units[split].is_adjective_only
                                and not is_num_adj_modifier
                            ):
                                _record_rejection(
                                    CYKRejectedComboDebugDTO(
                                        split=split,
                                        left_category=l_cat,
                                        left_text=left_span_txt,
                                        right_category=r_cat,
                                        right_text=right_span_txt,
                                        reason_code="adjective_head_guard",
                                        reason_label_tr=CYK_REJECTION_LABELS_TR[
                                            "adjective_head_guard"
                                        ],
                                        explanation_tr=(
                                            f"Sağdaki '{right_span_txt}' yalnızca sıfat (ADJ) olduğu için "
                                            "BARE_MODIFICATION nominal başı olamaz."
                                        ),
                                    )
                                )
                                continue

                            eff_rule_prior = 0.95 if is_num_adj_modifier else rule_prior
                            cat_seen = seen_brackets.setdefault(res_cat, {})
                            cat_list = cell.setdefault(res_cat, [])
                            deriv_bucket = derivations_by_cat.setdefault(res_cat, [])

                            for lt, lt_br in l_trees:
                                for rt, rt_br in r_trees:
                                    br = f"[{lt_br} {rt_br}]"
                                    node_prior = round(
                                        lt.structural_prior
                                        * rt.structural_prior
                                        * eff_rule_prior,
                                        4,
                                    )
                                    prev_idx = cat_seen.get(br)
                                    if prev_idx is not None:
                                        if node_prior <= cat_list[prev_idx][0].structural_prior:
                                            dup_counts[res_cat] += 1
                                            _record_rejection(
                                                CYKRejectedComboDebugDTO(
                                                    split=split,
                                                    left_category=l_cat,
                                                    left_text=lt.raw_text,
                                                    right_category=r_cat,
                                                    right_text=rt.raw_text,
                                                    reason_code="duplicate_bracket",
                                                    reason_label_tr=CYK_REJECTION_LABELS_TR[
                                                        "duplicate_bracket"
                                                    ],
                                                    explanation_tr=(
                                                        f"'{br}' parantezlemesi {res_cat} için "
                                                        f"daha yüksek veya eşit öncelle ({cat_list[prev_idx][0].structural_prior:.4f} ≥ {node_prior:.4f}) zaten üretilmişti."
                                                    ),
                                                )
                                            )
                                            continue

                                    node = SyntaxTreeNode(
                                        category=res_cat,
                                        rule=rule_name,
                                        start_token=lt.start_token,
                                        end_token=rt.end_token,
                                        raw_text=f"{lt.raw_text} {rt.raw_text}",
                                        structural_prior=node_prior,
                                        left=lt,
                                        right=rt,
                                        is_colloquial_fallback=(
                                            is_fallback
                                            or rule_name == "COLLOQUIAL_POST_POSS_HEAD"
                                        ),
                                    )
                                    rule_firing_counter[rule_name] += 1
                                    formula = (
                                        f"{lt.structural_prior:.4f} ({l_cat}) × "
                                        f"{rt.structural_prior:.4f} ({r_cat}) × "
                                        f"{eff_rule_prior:.4f} ({rule_name}) = {node_prior:.4f}"
                                    )
                                    deriv_dto = CYKDerivationDebugDTO(
                                        category=res_cat,
                                        rule=rule_name,
                                        rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(
                                            rule_name, rule_name
                                        ),
                                        brackets=br,
                                        structural_prior=node_prior,
                                        rule_prior=eff_rule_prior,
                                        split=split,
                                        left_category=l_cat,
                                        left_text=lt.raw_text,
                                        left_prior=lt.structural_prior,
                                        right_category=r_cat,
                                        right_text=rt.raw_text,
                                        right_prior=rt.structural_prior,
                                        is_colloquial_fallback=node.is_colloquial_fallback,
                                        is_num_adj_modifier=is_num_adj_modifier,
                                        status="kept",
                                        formula_string=formula,
                                    )
                                    if prev_idx is not None:
                                        cat_list[prev_idx] = (node, br)
                                        deriv_bucket[prev_idx] = (node, br, deriv_dto)
                                    else:
                                        cat_seen[br] = len(cat_list)
                                        cat_list.append((node, br))
                                        deriv_bucket.append((node, br, deriv_dto))

            # Beam prune per category mirroring _run_cyk exact sort & cutoff
            cell_cat_dtos: list[CYKCellCategoryDebugDTO] = []
            cell_kept_sum = 0
            cell_pruned_sum = 0

            for cat, trees in cell.items():
                all_derivs = derivations_by_cat.get(cat, [])
                pruned_count = 0
                if len(trees) > eff_beam:
                    trees.sort(key=lambda item: (-item[0].structural_prior, item[1]))
                    kept_brackets = {br for _, br in trees[:eff_beam]}
                    pruned_count = len(trees) - eff_beam
                    del trees[eff_beam:]
                    sorted_derivs = sorted(
                        all_derivs, key=lambda item: (-item[0].structural_prior, item[1])
                    )
                    final_deriv_dtos = [
                        dto.model_copy(
                            update={
                                "status": "kept" if br in kept_brackets else "beam_pruned"
                            }
                        )
                        for _, br, dto in sorted_derivs
                    ]
                else:
                    sorted_derivs = sorted(
                        all_derivs, key=lambda item: (-item[0].structural_prior, item[1])
                    )
                    final_deriv_dtos = [dto for _, _, dto in sorted_derivs]

                kept_n = len(trees)
                cell_kept_sum += kept_n
                cell_pruned_sum += pruned_count
                total_kept += kept_n
                total_pruned += pruned_count

                cell_cat_dtos.append(
                    CYKCellCategoryDebugDTO(
                        category=cat,
                        category_label_tr=CYK_CATEGORY_LABELS_TR.get(cat, cat),
                        kept_count=kept_n,
                        beam_pruned_count=pruned_count,
                        duplicate_bracket_count=dup_counts.get(cat, 0),
                        derivations=final_deriv_dtos,
                    )
                )

            cell_debug_map[(i, j)] = CYKCellDebugDTO(
                i=i,
                j=j,
                span_len=span_len,
                span_text=" ".join(u.raw_text for u in units[i:j]),
                total_kept_trees=cell_kept_sum,
                total_beam_pruned=cell_pruned_sum,
                total_rejected_combos=cell_rejected_total,
                truncated_rejections=truncated_rej,
                categories=cell_cat_dtos,
                rejected_combinations=rejected_list,
            )

    # Unified non-destructive root selection mirroring TurkishNPChartParser._run_cyk:
    # Tier 1 collects ALL complete phrasal root categories together so Layer 3A never
    # silently drops valid NP_POSS / NP_BARE / VP parses when another category coexists.
    top_cell = chart[0][n]
    root_pairs: list[tuple[SyntaxTreeNode, str]] = []
    priority_trace: list[CYKRootPriorityStepDTO] = []

    tiers: list[tuple[int, list[NPCategory], str, bool]] = [
        (
            1,
            ["POI_PHRASE", "NP_POSS", "NP_COORD_MULTI", "NP_BARE", "NP_POSS_PERS", "VP"],
            "Tüm geçerli tam öbek kökleri birlikte korunur (konum eklentili, tamlama, eşgüdüm, yalın ad, kişi iyelikli ad, durum-ekli eylem)",
            True,
        ),
        (
            2,
            ["PP_SPATIAL"],
            "Yalnızca konum referansı ('Adalet Sarayı Karşısı' / 'Belediye Yanı')",
            True,
        ),
        (3, ["NP_COORD_BARE"], "Bağımsız eşgüdümlü yalın ad öbeği", True),
        (4, ["VP"], "Yalın tümleçli eylem öbeği (NP_BARE + VERB)", True),
        (
            5,
            ["N_POSS3", "NP_ACC", "NP_DAT", "NP_ABL", "NP_LOC", "VERB_HEAD"],
            "Tek sözcüklü çekimli ad veya fiil (yalnızca n = 1)",
            n == 1,
        ),
        (6, ["NP_GEN"], "Yalnızca ilgi ekli tamlayan parçası", True),
    ]

    for tier_num, tier_cats, desc, eligible in tiers:
        avail_pairs: list[tuple[SyntaxTreeNode, str]] = []
        if eligible:
            for c in tier_cats:
                if c in top_cell:
                    if tier_num == 1 and c == "VP":
                        avail_pairs.extend(
                            item
                            for item in top_cell[c]
                            if item[0].rule != "BARE_COMP_VERB"
                        )
                    else:
                        avail_pairs.extend(top_cell[c])
        selected_now = False
        if avail_pairs and not root_pairs:
            root_pairs.extend(avail_pairs)
            selected_now = True
            reason = f"Seçildi: {len(avail_pairs)} tam kök ağacı birlikte korundu."
        elif not eligible:
            reason = f"Uygulanmaz ({desc})."
        elif root_pairs:
            reason = (
                f"Atlandı: üst kademe zaten tam öbek kökleri üretti (bu kademede {len(avail_pairs)} aday vardı)."
            )
        else:
            reason = f"Bu kademede tam kapsayan ağaç yok ({desc})."

        priority_trace.append(
            CYKRootPriorityStepDTO(
                tier=tier_num,
                categories=list(tier_cats),
                available_count=len(avail_pairs),
                selected=selected_now,
                reason_tr=reason,
            )
        )

    root_pairs.sort(key=lambda item: (-item[0].structural_prior, item[0].category, item[1]))
    ordered_cells = [
        cell_debug_map[(i, i + span_len)]
        for span_len in range(1, n + 1)
        for i in range(0, n - span_len + 1)
    ]
    return (
        [item[0] for item in root_pairs],
        ordered_cells,
        priority_trace,
        eff_beam,
        truncated_long_span,
        dict(rule_firing_counter.most_common()),
        dict(rejection_reason_counter.most_common()),
        total_kept,
        total_pruned,
        total_rejected,
    )


def inspect_cyk_debug(payload: CYKDebugRequest) -> CYKDebugResponse:
    """Run deep developer trace of Stage 2 (Layer 3A: Atomic Units + Full CYK Chart)."""

    t_start = perf_counter()
    inducer = _get_inducer()
    resolver = inducer.morphosyntax
    assert resolver is not None

    text = payload.text.strip()
    if not text:
        return CYKDebugResponse(
            raw_text="",
            grammar_mode_requested=payload.grammar_mode,
            active_grammar_used="strict" if payload.grammar_mode != "relaxed" else "relaxed",
            used_relaxed_fallback=False,
            timings_ms=CYKDebugTimingsDTO(
                morphology_ms=0.0,
                atomic_units_ms=0.0,
                strict_cyk_ms=0.0,
                relaxed_cyk_ms=0.0,
                total_ms=round((perf_counter() - t_start) * 1000.0, 3),
            ),
        )

    # Step 1: Run Layer 1-2 (+ phrase analysis constituents for atomic spans & clauses)
    t_morph = perf_counter()
    analysis = resolver.analyze_phrase(text)
    raw_tokens = [t.raw_token for t in analysis.tokens]
    raw_hyps_per_token = [
        resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
    ]
    hyps_per_token = [list(t.hypotheses) for t in analysis.tokens]
    morph_ms = (perf_counter() - t_morph) * 1000.0

    if not raw_tokens:
        return CYKDebugResponse(
            raw_text=text,
            grammar_mode_requested=payload.grammar_mode,
            active_grammar_used="strict" if payload.grammar_mode != "relaxed" else "relaxed",
            used_relaxed_fallback=False,
            timings_ms=CYKDebugTimingsDTO(
                morphology_ms=round(morph_ms, 3),
                atomic_units_ms=0.0,
                strict_cyk_ms=0.0,
                relaxed_cyk_ms=0.0,
                total_ms=round((perf_counter() - t_start) * 1000.0, 3),
            ),
        )

    clauses = analysis.clause_boundaries or ((0, len(raw_tokens)),)
    sel_clause_idx = (
        payload.clause_index
        if (payload.clause_index is not None and 0 <= payload.clause_index < len(clauses))
        else len(clauses) - 1
    )
    clause_options = [
        CYKClauseOptionDTO(
            clause_index=idx,
            start_token=cs,
            end_token=ce,
            raw_clause_text=" ".join(raw_tokens[cs:ce]),
            token_count=ce - cs,
            is_selected=(idx == sel_clause_idx),
        )
        for idx, (cs, ce) in enumerate(clauses)
    ]

    c_start, c_end = clauses[sel_clause_idx]
    eff_idx = c_end - 1
    while (
        eff_idx >= c_start
        and analysis.tokens[eff_idx].phrase_role == "PEELED_LEGAL_SHELL"
    ):
        eff_idx -= 1
    if eff_idx < c_start:
        eff_idx = c_end - 1

    peeled_tail = [
        analysis.tokens[k].raw_token
        for k in range(eff_idx + 1, c_end)
        if analysis.tokens[k].phrase_role == "PEELED_LEGAL_SHELL"
    ]

    # Step 2.1: Build pure orthographic & morphological atomic units (zero NER/ontology pre-freezing!)
    t_atom = perf_counter()
    units: list[AtomicNPUnit] = []
    unit_dtos: list[AtomicUnitDebugDTO] = []
    cursor = c_start

    while cursor <= eff_idx:
        u_idx = len(units)
        # 1. Pure orthographic dotted initialism ("E.M.L.", "T.C.")
        if len(raw_tokens[cursor]) == 1 and raw_tokens[cursor].isalpha():
            acr_end = cursor + 1
            while (
                acr_end <= eff_idx
                and len(raw_tokens[acr_end]) == 1
                and raw_tokens[acr_end].isalpha()
                and _has_period_between(
                    text, raw_tokens[acr_end - 1], raw_tokens[acr_end]
                )
            ):
                acr_end += 1
            if acr_end - cursor >= 2:
                dotted = (
                    ".".join(raw_tokens[k].upper() for k in range(cursor, acr_end)) + "."
                )
                unit = AtomicNPUnit(
                    start_token=cursor,
                    end_token=acr_end,
                    raw_text=dotted,
                    categories=("NP_BARE",),
                    is_atomic_entity=True,
                    category_priors=(("NP_BARE", 1.0),),
                    category_chains=(("NP_BARE", (f"{dotted}[INITIALISM]",)),),
                )
                units.append(unit)
                f_reason = (
                    f"Noktalı tek-harfli kısaltma ('{dotted}') saf yazım/noktalama onarımıyla "
                    "tek atomik birim olarak korundu."
                )
                unit_dtos.append(
                    AtomicUnitDebugDTO(
                        unit_index=u_idx,
                        start_token=unit.start_token,
                        end_token=unit.end_token,
                        raw_text=unit.raw_text,
                        fusion_kind="proper_acronym_span",
                        fusion_reason_tr=f_reason,
                        is_clause_initial=(cursor == c_start),
                        is_adjective_only=False,
                        is_atomic_entity=True,
                        is_numeral=False,
                        categories=list(unit.categories),
                        lexical_rules=[TurkishNPChartParser._lexical_rule_for_cat("NP_BARE")],
                        evidence=[
                            LeafCategoryEvidenceDTO(
                                source="oov_bare_fallback",
                                annotated_chain=f"{dotted}[INITIALISM]",
                                assigned_category="NP_BARE",
                                status="licensed",
                                reason_tr=f_reason,
                            )
                        ],
                    )
                )
                cursor = acr_end
                continue

        # 2. Pure orthographic apostrophe-split Turkish proper-noun inflections
        #    ("Hasan'ın" -> NP_GEN, "İzmir'de" -> NP_LOC, "Kadıköy'deki" -> ADJP_REL, etc.)
        if cursor + 1 <= eff_idx:
            nxt_norm = normalize_label(raw_tokens[cursor + 1])
            apos_spec = _APOSTROPHE_INFLECTION_MAP.get(nxt_norm)
            if apos_spec is not None and _has_apostrophe_between(
                text, raw_tokens[cursor], raw_tokens[cursor + 1]
            ):
                apos_cats, apos_funcs = apos_spec
                fused_text = f"{raw_tokens[cursor]}'{raw_tokens[cursor + 1]}"
                apos_priors = tuple((c, 1.0) for c in apos_cats)
                apos_chains = tuple(
                    (
                        c,
                        (
                            f"{raw_tokens[cursor]}[PROPER_STEM] + -{raw_tokens[cursor + 1]}[{fn}]",
                        ),
                    )
                    for c, fn in zip(apos_cats, apos_funcs)
                )
                unit = AtomicNPUnit(
                    start_token=cursor,
                    end_token=cursor + 2,
                    raw_text=fused_text,
                    categories=apos_cats,
                    is_atomic_entity=True,
                    category_priors=apos_priors,
                    category_chains=apos_chains,
                )
                units.append(unit)
                f_reason = (
                    f"Kesme işaretiyle ayrılmış özel ad çekimi ('{raw_tokens[cursor]}' + '{raw_tokens[cursor + 1]}') "
                    f"saf yazım onarımıyla tek {'/'.join(apos_cats)} birimi olarak birleştirildi."
                )
                unit_dtos.append(
                    AtomicUnitDebugDTO(
                        unit_index=u_idx,
                        start_token=unit.start_token,
                        end_token=unit.end_token,
                        raw_text=unit.raw_text,
                        fusion_kind="apostrophe_genitive_fusion",
                        fusion_reason_tr=f_reason,
                        is_clause_initial=(cursor == c_start),
                        is_adjective_only=False,
                        is_atomic_entity=True,
                        is_numeral=False,
                        categories=list(unit.categories),
                        lexical_rules=[
                            TurkishNPChartParser._lexical_rule_for_cat(c)
                            for c in unit.categories
                        ],
                        evidence=[
                            LeafCategoryEvidenceDTO(
                                source="layer2_hypothesis",
                                annotated_chain=f"{raw_tokens[cursor]}[PROPER_STEM] + -{raw_tokens[cursor + 1]}[{fn}]",
                                assigned_category=c,
                                status="licensed",
                                reason_tr=f_reason,
                            )
                            for c, fn in zip(apos_cats, apos_funcs)
                        ],
                    )
                )
                cursor += 2
                continue

        # 3. Strictly Layer 1-2 morphological leaf categorization (all competing hypotheses preserved!)
        cats, is_adj_only, cat_priors, cat_chains, ev_list = _audit_leaf_categories(
            is_clause_initial=(cursor == c_start),
            raw_token=raw_tokens[cursor],
            raw_hyps=raw_hyps_per_token[cursor],
        )
        tok_norm = normalize_label(raw_tokens[cursor])
        is_numeral = tok_norm.isdigit() or bool(
            re.fullmatch(r"\d+[a-zçğıöşü]?", tok_norm)
        )
        unit = AtomicNPUnit(
            start_token=cursor,
            end_token=cursor + 1,
            raw_text=raw_tokens[cursor],
            categories=cats,
            is_adjective_only=is_adj_only,
            is_numeral=is_numeral,
            category_priors=cat_priors,
            category_chains=cat_chains,
        )
        units.append(unit)
        unit_dtos.append(
            AtomicUnitDebugDTO(
                unit_index=u_idx,
                start_token=unit.start_token,
                end_token=unit.end_token,
                raw_text=unit.raw_text,
                fusion_kind="standard_token",
                fusion_reason_tr="Tek belirteç (Katman-2 biçimbilim çıktısından yaprak kategorisi çıkarıldı).",
                is_clause_initial=(cursor == c_start),
                is_adjective_only=is_adj_only,
                is_atomic_entity=False,
                is_numeral=is_numeral,
                categories=list(cats),
                lexical_rules=[
                    TurkishNPChartParser._lexical_rule_for_cat(c) for c in cats
                ],
                evidence=ev_list,
            )
        )
        cursor += 1
    atom_ms = (perf_counter() - t_atom) * 1000.0

    # Step 2.2: Run Strict & Relaxed CYK traces according to requested grammar_mode
    t_strict = perf_counter()
    strict_res = _run_cyk_with_chart_trace(
        units,
        binary_rules=_STRICT_BINARY_RULES_MULTI,
        max_trees_per_cell=payload.max_trees_per_cell,
        is_fallback=False,
        include_rejected=payload.include_rejected_combinations,
        max_rejected_per_cell=payload.max_rejected_per_cell,
    )
    strict_ms = (perf_counter() - t_strict) * 1000.0
    strict_roots = strict_res[0]

    t_relaxed = perf_counter()
    if payload.grammar_mode == "relaxed" or (
        payload.grammar_mode == "auto" and not strict_roots
    ):
        relaxed_res = _run_cyk_with_chart_trace(
            units,
            binary_rules=_RELAXED_BINARY_RULES_MULTI,
            max_trees_per_cell=payload.max_trees_per_cell,
            is_fallback=True,
            include_rejected=payload.include_rejected_combinations,
            max_rejected_per_cell=payload.max_rejected_per_cell,
        )
        relaxed_roots = relaxed_res[0]
    else:
        relaxed_roots = _NP_CHART_PARSER._run_cyk(
            units,
            binary_rules=_RELAXED_BINARY_RULES_MULTI,
            max_trees_per_cell=payload.max_trees_per_cell,
            is_fallback=True,
        )
        relaxed_res = None
    relaxed_ms = (perf_counter() - t_relaxed) * 1000.0

    used_relaxed = False
    if payload.grammar_mode == "strict":
        active_grammar: Literal["strict", "relaxed"] = "strict"
        chosen = strict_res
    elif payload.grammar_mode == "relaxed":
        active_grammar = "relaxed"
        assert relaxed_res is not None
        chosen = relaxed_res
        used_relaxed = True
    else:
        if strict_roots:
            active_grammar = "strict"
            chosen = strict_res
        else:
            active_grammar = "relaxed"
            assert relaxed_res is not None
            chosen = relaxed_res
            used_relaxed = bool(relaxed_roots)

    (
        chosen_roots,
        chart_cells,
        root_priority_trace,
        eff_beam,
        truncated_long,
        rule_counts,
        rej_counts,
        total_kept,
        total_pruned,
        total_rejected,
    ) = chosen

    complete_trees = [
        CYKCompleteTreeDebugDTO(
            rank=idx + 1,
            brackets=root.format_brackets(),
            root_category=root.category,
            root_category_label_tr=CYK_CATEGORY_LABELS_TR.get(
                root.category, root.category
            ),
            root_rule=root.rule,
            root_rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(root.rule, root.rule),
            structural_prior=round(root.structural_prior, 4),
            is_colloquial_fallback=root.is_colloquial_fallback,
            tree=_serialize_debug_tree(root),
        )
        for idx, root in enumerate(
            _NP_CHART_PARSER.select_diverse_top_trees(
                chosen_roots, payload.max_total_trees
            )
        )
    ]

    populated_cells = sum(1 for c in chart_cells if c.total_kept_trees > 0)
    total_ms = (perf_counter() - t_start) * 1000.0

    return CYKDebugResponse(
        raw_text=text,
        grammar_mode_requested=payload.grammar_mode,
        active_grammar_used=active_grammar,
        used_relaxed_fallback=used_relaxed,
        clause_options=clause_options,
        selected_clause_index=sel_clause_idx,
        selected_clause_text=" ".join(raw_tokens[c_start : eff_idx + 1]),
        peeled_tail_tokens=peeled_tail,
        effective_beam_width=eff_beam,
        truncated_long_span=truncated_long,
        strict_root_count=len(strict_roots),
        relaxed_root_count=len(relaxed_roots),
        total_chart_cells=len(chart_cells),
        populated_chart_cells=populated_cells,
        total_derivations_kept=total_kept,
        total_beam_pruned=total_pruned,
        total_rejected_combos=total_rejected,
        rejected_counts_by_reason=rej_counts,
        rule_firing_counts=rule_counts,
        timings_ms=CYKDebugTimingsDTO(
            morphology_ms=round(morph_ms, 3),
            atomic_units_ms=round(atom_ms, 3),
            strict_cyk_ms=round(strict_ms, 3),
            relaxed_cyk_ms=round(relaxed_ms, 3),
            total_ms=round(total_ms, 3),
        ),
        atomic_units=unit_dtos,
        chart_cells=chart_cells,
        root_priority_trace=root_priority_trace,
        complete_trees=complete_trees,
    )


# ---------------------------------------------------------------------------
# Stage 3 DTOs & Deep Tracer: Compositional Semantics Tree & N-Best Distribution (Layer 3B)
# ---------------------------------------------------------------------------

COMPOSITION_OPERATOR_LABELS_TR: dict[str, str] = {
    "ATOMIC_HEAD": "Atomik Kök / Baş",
    "ATTACH_SPATIAL": "Konum Eklentisi Ayrıştırma (WHERE → WHAT)",
    "LOCATION_ONLY_REF": "Yalnızca Konum Referansı (Güvenli Çekinme)",
    "SPECIALIZE_POLYMORPHIC": "Çok-Biçimli Ticari Baş Özelleştirmesi",
    "GOVERN_CONTAINER": "Saydam / Taşıyıcı Baş Yönetimi",
    "SUBTYPE_OR_SPONSOR": "Somut Baş Alt-Tür / Kurum Tamlayanı",
    "APPOSITIVE_PROFESSION_NAME": "Meslek / Uzmanlık (-CI) + Özel Ad İşletmesi",
    "COMPOUND_TEMPLATE": "Kayıtlı Bileşik Kavram Şablonu",
    "SHARED_HEAD_COORDINATION": "Ortak Başlı Eşgüdüm Dağıtımı (ve/ile)",
    "MULTI_VENUE_COORDINATION": "Çoklu Mekân Eşgüdümü (Çok-Etiketli)",
    "ATTACH_INSTRUMENTAL": "Araç / Yöntem Eklentisi (ile / -(y)lA)",
    "ADDRESS_PROTECT": "Adres Başı Koruması",
    "PROPER_OR_UNRESOLVED": "Özel Ad / Belirsiz Öbek",
}


class SemanticsDebugRequest(BaseModel):
    """Developer debug request for Stage 3: Layer-3B Compositional Semantics & N-Best Ranking."""

    text: str = Field(
        default="Dr Behçet Uz Çocuk Hastanesi",
        max_length=320,
    )
    grammar_mode: Literal["auto", "strict", "relaxed"] = "auto"
    clause_index: int | None = None
    max_candidate_trees: int = Field(default=12, ge=1, le=24)
    softmax_temperature: float = Field(default=0.25, ge=0.05, le=2.0)


class SemanticsDebugTimingsDTO(BaseModel):
    morphology_ms: float
    cyk_ms: float
    semantics_eval_ms: float
    total_ms: float


class TokenProvenanceAndWSDDTO(BaseModel):
    token_index: int
    raw_token: str
    normalized: str
    is_typo_corrected: bool
    typo_original_surface: str | None = None
    layer2_hypothesis_count: int = 0
    layer2_competing_chains: list[str] = Field(default_factory=list)
    cyk_assigned_categories: list[str] = Field(default_factory=list)
    raw_top_chain: str | None = None
    raw_top_head_role: str | None = None
    raw_top_sense_label: str | None = None
    raw_top_concept_id: str | None = None
    raw_top_prob: float | None = None
    cond_top_head_role: str | None = None
    cond_top_sense_label: str | None = None
    cond_top_concept_id: str | None = None
    cond_top_prob: float | None = None
    wsd_shifted: bool = False
    is_honorific_title: bool = False
    is_titled_person_member: bool = False
    is_toponym: bool = False
    final_phrase_role: str
    final_role_multiplier: float
    final_role_reason: str


class DecisionFactorDebugDTO(BaseModel):
    source_layer: Literal["L1_L2_MORPH", "L3A_CYK", "L3B_OPERATOR", "L3B_COHESION", "L4_TYPO"]
    kind: str
    delta: float
    span_text: str
    explanation_tr: str


class ExtractedSubtreePatternDebugDTO(BaseModel):
    start_token: int
    end_token: int
    raw_text: str
    cyk_rule: str
    cyk_rule_label_tr: str
    cyk_category: str
    is_root: bool
    parent_rule: str | None = None
    left_text: str
    right_text: str
    exact_signature: str
    canonical_pattern: str
    peeled_boundary_case: str | None = None
    operator: str
    operator_label_tr: str
    left_semantic_role_tr: str
    right_semantic_role_tr: str
    semantic_role_tr: str
    concept_ids: list[str] = Field(default_factory=list)
    head_lemma: str | None = None
    head_surface: str | None = None
    depth: int = 1


class UpstreamLayerHandoffDTO(BaseModel):
    token_count: int = 0
    ambiguous_morph_token_count: int = 0
    oov_token_count: int = 0
    typo_corrected_token_count: int = 0
    cyk_atomic_unit_count: int = 0
    cyk_strict_tree_count: int = 0
    cyk_total_trees_received: int = 0
    used_relaxed_grammar: bool = False
    handoff_note_tr: str = ""


class SemanticTreeNodeDebugDTO(BaseModel):
    category: str
    rule: str
    rule_label_tr: str
    start_token: int
    end_token: int
    raw_text: str
    operator: str
    operator_label_tr: str
    head_lemma: str | None = None
    head_behavior: str
    semantic_role_label_tr: str
    concept_ids: list[str] = Field(default_factory=list)
    suppressed_default_cid: str | None = None
    is_complete_venue: bool = False
    is_location_only: bool = False
    structural_prior: float
    local_bonus: float
    cumulative_bonus: float
    step_explanation: str
    supporting_chains: list[str] = Field(default_factory=list)
    left: SemanticTreeNodeDebugDTO | None = None
    right: SemanticTreeNodeDebugDTO | None = None


SemanticTreeNodeDebugDTO.model_rebuild()


class SubjectEntityDebugDTO(BaseModel):
    start_token: int
    end_token: int
    raw_text: str
    head_token_index: int | None = None
    head_lemma: str | None = None
    head_behavior: str
    composed_concept_ids: list[str] = Field(default_factory=list)
    suppressed_default_concept_id: str | None = None
    specializing_modifier_index: int | None = None
    specializing_modifier_lemma: str | None = None
    coordinated_modifier_indices: list[int] = Field(default_factory=list)
    composition_operator: str
    composition_operator_label_tr: str
    explanation: str = ""


class SpatialAdjunctDebugDTO(BaseModel):
    start_token: int
    end_token: int
    raw_text: str
    landmark_text: str
    landmark_concept_id: str | None = None
    relation_lemma: str
    relation_surface: str
    relator_token_index: int | None = None


class InstrumentalAdjunctDebugDTO(BaseModel):
    start_token: int
    end_token: int
    raw_text: str
    instrument_text: str


class CoordinatedPairDebugDTO(BaseModel):
    left_token_index: int
    right_token_index: int
    left_lemma: str
    right_lemma: str
    head_token_index: int
    head_lemma: str
    connector_surface: str


class TokenRoleOverrideDebugDTO(BaseModel):
    token_index: int
    raw_token: str
    phrase_role: str
    role_weight_multiplier: float
    role_explanation: str


class LeafMorphAssignmentDebugDTO(BaseModel):
    token_index: int
    raw_token: str
    annotated_chain: str
    lemma: str
    effective_pos: str
    effective_head_role: str
    has_agentive: bool
    has_possessive_3sg: bool
    concept_id: str | None = None
    word_prob: float
    is_alternative_reading: bool = False


class SemanticSlotDebugDTO(BaseModel):
    start_token: int
    end_token: int
    raw_text: str
    slot_kind: str
    slot_label_tr: str
    plausibility_note_tr: str = ""


class CascadeStageNoteDebugDTO(BaseModel):
    stage: Literal[
        "STAGE_1_LOGICAL_GATE",
        "STAGE_2_COMPOSITIONAL_ROLES",
        "STAGE_3_LEXICAL_CONCEPTUAL",
        "STAGE_4_PROBABILISTIC_RANKING",
    ]
    rule_code: str
    delta: float
    is_elimination: bool
    span_text: str
    explanation_tr: str


class EliminatedSemanticCandidateDebugDTO(BaseModel):
    brackets: str
    root_category: str
    root_rule: str
    structural_prior: float
    elimination_stage: Literal["STAGE_1_LOGICAL_GATE"]
    elimination_rule_code: str
    elimination_rule_label_tr: str
    elimination_reason_tr: str
    offending_span: str
    semantic_slots: list[SemanticSlotDebugDTO] = Field(default_factory=list)


class SemanticReadingGroupDebugDTO(BaseModel):
    group_rank: int
    slot_summary_tr: str
    semantic_slots: list[SemanticSlotDebugDTO] = Field(default_factory=list)
    combined_posterior_prob: float
    tree_count: int
    best_candidate_rank: int
    best_brackets: str
    plausibility_tier: Literal["high", "medium", "low_rare"]
    composed_concept_ids: list[str] = Field(default_factory=list)
    discovery_candidates: list[str] = Field(default_factory=list)


class CascadeFunnelSummaryDebugDTO(BaseModel):
    total_input_candidates: int = 0
    stage1_eliminated_count: int = 0
    stage1_surviving_count: int = 0
    stage1_fallback_bypassed: bool = False
    elimination_counts_by_rule: dict[str, int] = Field(default_factory=dict)
    distinct_semantic_readings_count: int = 0
    high_plausibility_count: int = 0
    medium_plausibility_count: int = 0
    low_rare_plausibility_count: int = 0


class SemanticCandidateDebugDTO(BaseModel):
    rank: int
    is_winner: bool
    brackets: str
    root_category: str
    root_rule: str
    root_rule_label_tr: str
    semantic_pattern_tr: str
    slot_summary_tr: str = ""
    plausibility_tier: Literal["high", "medium", "low_rare"] = "high"
    domain_root: str = "unseen"
    domain_root_label_tr: str = ""
    structural_prior: float
    semantic_bonus: float
    entity_cohesion_bonus: float
    conceptual_plausibility_bonus: float = 0.0
    morph_prior_adjustment: float = 0.0
    lexical_grounding_bonus: float = 0.0
    total_score: float
    posterior_prob: float
    is_location_only_reference: bool
    is_colloquial_fallback: bool
    decision_verdict_tr: str = ""
    decision_factors: list[DecisionFactorDebugDTO] = Field(default_factory=list)
    semantic_slots: list[SemanticSlotDebugDTO] = Field(default_factory=list)
    cascade_notes: list[CascadeStageNoteDebugDTO] = Field(default_factory=list)
    leaf_morph_assignments: list[LeafMorphAssignmentDebugDTO] = Field(default_factory=list)
    grammatical_subtrees: list[ExtractedSubtreePatternDebugDTO] = Field(default_factory=list)
    composed_concept_ids: list[str] = Field(default_factory=list)
    discovery_candidates: list[str] = Field(default_factory=list)
    cohesion_notes: list[str] = Field(default_factory=list)
    composition_trace: list[str] = Field(default_factory=list)
    subject_entities: list[SubjectEntityDebugDTO] = Field(default_factory=list)
    spatial_adjuncts: list[SpatialAdjunctDebugDTO] = Field(default_factory=list)
    instrumental_adjuncts: list[InstrumentalAdjunctDebugDTO] = Field(default_factory=list)
    coordinated_pairs: list[CoordinatedPairDebugDTO] = Field(default_factory=list)
    token_role_overrides: list[TokenRoleOverrideDebugDTO] = Field(default_factory=list)
    semantic_tree: SemanticTreeNodeDebugDTO


class LogicalPredicateDebugDTO(BaseModel):
    predicate: str
    args: list[str] = Field(default_factory=list)
    negated: bool = False
    notation: str
    explanation_tr: str = ""


class PropagatedTraitDebugDTO(BaseModel):
    axis: str
    axis_label_tr: str
    value: float
    source_span: str
    source_role: str
    transmission_alpha: float
    explanation_tr: str


class VenueHypothesisDebugDTO(BaseModel):
    concept_id: str
    label_tr: str
    probability: float
    prior_prob: float
    compatibility_delta: float
    is_dynamic_specialization: bool = False
    rationale_tr: str = ""


class WorldFactorDebugDTO(BaseModel):
    factor_code: str
    delta: float
    explanation_tr: str


class EliminatedSemanticWorldDebugDTO(BaseModel):
    world_label_tr: str
    source_brackets: str
    branch_kind: str
    rule_code: str
    reason_tr: str


class SemanticWorldDebugDTO(BaseModel):
    world_rank: int
    world_id: str
    source_candidate_rank: int
    source_brackets: str
    supporting_brackets: list[str] = Field(default_factory=list)
    source_root_rule: str
    branch_kind: str
    branch_label_tr: str
    has_proper_name: bool
    proper_name_text: str | None = None
    owner_entity_text: str | None = None
    specializing_subject: str | None = None
    head_label_tr: str
    construction_prior_id: str | None = None
    construction_sample_n: int = 0
    predicates: list[LogicalPredicateDebugDTO] = Field(default_factory=list)
    propagated_traits: list[PropagatedTraitDebugDTO] = Field(default_factory=list)
    venue_distribution: list[VenueHypothesisDebugDTO] = Field(default_factory=list)
    factors: list[WorldFactorDebugDTO] = Field(default_factory=list)
    world_log_score: float
    world_posterior: float
    gloss_tr: str
    plausibility_tier: Literal["high", "medium", "low_rare"]
    semantic_schema_signature: str = ""


class MarginalizedSemanticInferenceDebugDTO(BaseModel):
    total_worlds_generated: int = 0
    eliminated_worlds_count: int = 0
    surviving_worlds_count: int = 0
    named_venue_probability: float = 0.0
    unnamed_venue_probability: float = 0.0
    dominant_proper_name: str | None = None
    marginalized_venues: list[VenueHypothesisDebugDTO] = Field(default_factory=list)
    worlds: list[SemanticWorldDebugDTO] = Field(default_factory=list)
    eliminated_worlds: list[EliminatedSemanticWorldDebugDTO] = Field(default_factory=list)
    consensus_kind: Literal[
        "reinforcing_consensus", "competing_worlds", "single_dominant", "location_only"
    ] = "single_dominant"
    consensus_summary_tr: str = ""
    executive_interpretation_tr: str = ""


class SemanticsDebugResponse(BaseModel):
    raw_text: str
    grammar_mode_requested: Literal["auto", "strict", "relaxed"]
    active_grammar_used: Literal["strict", "relaxed"]
    used_relaxed_fallback: bool
    softmax_temperature: float
    clause_options: list[CYKClauseOptionDTO] = Field(default_factory=list)
    selected_clause_index: int = 0
    selected_clause_text: str = ""
    peeled_tail_tokens: list[str] = Field(default_factory=list)
    has_typo_corrected_tokens: bool = False
    wsd_shifted_count: int = 0
    total_cyk_trees_evaluated: int = 0
    operator_counts_winner: dict[str, int] = Field(default_factory=dict)
    upstream_summary: UpstreamLayerHandoffDTO = Field(default_factory=UpstreamLayerHandoffDTO)
    cascade_summary: CascadeFunnelSummaryDebugDTO = Field(
        default_factory=CascadeFunnelSummaryDebugDTO
    )
    semantic_reading_groups: list[SemanticReadingGroupDebugDTO] = Field(default_factory=list)
    eliminated_candidates: list[EliminatedSemanticCandidateDebugDTO] = Field(default_factory=list)
    world_inference: MarginalizedSemanticInferenceDebugDTO | None = None
    timings_ms: SemanticsDebugTimingsDTO
    token_provenance_and_wsd: list[TokenProvenanceAndWSDDTO] = Field(default_factory=list)
    candidates: list[SemanticCandidateDebugDTO] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 3 Batch DTOs: Multi-POI Pattern Induction & Semantic Specialization
# ---------------------------------------------------------------------------


class SemanticsBatchDebugRequest(BaseModel):
    """Multi-POI batch request for unsupervised grammatical-to-semantic pattern mining."""

    texts: list[str] = Field(
        default_factory=lambda: [
            "Hamsici Osman",
            "Lastikçi Fatih",
            "Hurdacı Hüseyin'in Mekanı",
        ],
        min_length=1,
        max_length=60,
    )
    grammar_mode: Literal["auto", "strict", "relaxed"] = "auto"
    max_candidate_trees: int = Field(default=12, ge=1, le=20)
    softmax_temperature: float = Field(default=0.25, ge=0.05, le=2.0)
    min_pattern_support: int = Field(default=2, ge=1, le=20)
    min_chain_support: int = Field(default=5, ge=2, le=50)


class BatchPOISummaryDTO(BaseModel):
    poi_index: int
    raw_text: str
    selected_clause_text: str
    active_grammar_used: Literal["strict", "relaxed"]
    used_relaxed_fallback: bool
    has_typo_corrected_tokens: bool
    candidate_count: int
    winner_brackets: str | None = None
    winner_posterior: float = 0.0
    winner_semantic_pattern_tr: str = ""
    winner_domain_root: str = "unseen"
    winner_domain_root_label_tr: str = ""
    winner_concept_ids: list[str] = Field(default_factory=list)
    is_location_only_reference: bool = False
    extracted_grammatical_patterns: list[str] = Field(default_factory=list)
    discovery_candidates: list[str] = Field(default_factory=list)
    world_count: int = 0
    consensus_kind: str = ""
    executive_interpretation_tr: str = ""
    top_world_schema: str = ""


class GrammaticalPatternInstanceDebugDTO(BaseModel):
    poi_index: int
    poi_text: str
    matched_span: str
    left_text: str
    right_text: str
    exact_signature: str
    cyk_rule: str
    cyk_rule_label_tr: str
    is_root: bool
    parent_rule: str | None = None
    peeled_boundary_case: str | None = None
    candidate_rank: int
    candidate_posterior: float
    operator: str
    operator_label_tr: str
    left_semantic_role_tr: str
    right_semantic_role_tr: str
    domain_root: str
    domain_root_label_tr: str
    concept_id: str | None = None
    concept_label_tr: str | None = None
    head_surface: str | None = None
    head_lemma: str | None = None


class SemanticSpecializationGroupDebugDTO(BaseModel):
    domain_root: str
    domain_root_label_tr: str
    concept_ids: list[str] = Field(default_factory=list)
    concept_labels_tr: list[str] = Field(default_factory=list)
    poi_count: int
    weighted_support: float
    example_spans: list[str] = Field(default_factory=list)
    example_pois: list[str] = Field(default_factory=list)
    head_terms: list[str] = Field(default_factory=list)


class InductiveConceptProposalDebugDTO(BaseModel):
    candidate_term: str
    source_poi: str
    matched_span: str
    shared_grammatical_pattern: str
    induced_semantic_frame_tr: str
    inferred_role_tr: str
    anchor_examples: list[str] = Field(default_factory=list)
    anchor_domains: list[str] = Field(default_factory=list)
    confidence: float
    rationale_tr: str


class MinedGrammaticalPatternDebugDTO(BaseModel):
    pattern_id: str
    canonical_pattern: str
    is_structurally_marked: bool = True
    exact_variants: list[str] = Field(default_factory=list)
    cyk_rules: list[str] = Field(default_factory=list)
    poi_support: int
    weighted_support: float
    root_match_count: int
    nested_match_count: int
    induced_semantic_frame_tr: str
    dominant_operators: list[str] = Field(default_factory=list)
    unique_domain_count: int
    semantic_divergence_entropy: float
    semantic_specialization_summary_tr: str
    specializations: list[SemanticSpecializationGroupDebugDTO] = Field(default_factory=list)
    instances: list[GrammaticalPatternInstanceDebugDTO] = Field(default_factory=list)
    inductive_proposals: list[InductiveConceptProposalDebugDTO] = Field(default_factory=list)


class WeightedConceptEmergenceDebugDTO(BaseModel):
    concept_text: str
    raw_poi_count: int
    winner_poi_count: int
    alt_only_poi_count: int
    weighted_support: float
    max_posterior: float
    status: Literal["strong_recurring", "emerging_candidate", "low_prob_alternative"]
    status_label_tr: str
    example_pois: list[str] = Field(default_factory=list)
    source_brackets: list[str] = Field(default_factory=list)


class SemanticWorldPatternInstanceDebugDTO(BaseModel):
    poi_index: int
    poi_text: str
    world_rank: int
    world_posterior: float
    branch_kind: str
    source_brackets: str
    gloss_tr: str
    predicates: list[str] = Field(default_factory=list)


class MinedSemanticWorldPatternDebugDTO(BaseModel):
    schema_id: str
    schema_signature: str
    poi_support: int
    weighted_support: float
    branch_kinds: list[str] = Field(default_factory=list)
    dominant_predicates: list[str] = Field(default_factory=list)
    dominant_venues: list[str] = Field(default_factory=list)
    summary_tr: str
    instances: list[SemanticWorldPatternInstanceDebugDTO] = Field(default_factory=list)


class AnchoredSlotMotifDebugDTO(BaseModel):
    motif_id: str
    motif_key: str
    slot_position: Literal["PREFIX_MODIFIER", "HEAD_CARRIER", "TITLE_PREFIX"]
    slot_position_label_tr: str
    lexical_anchor: str
    poi_support: int
    weighted_support: float
    status: Literal["recurring_motif", "observing"]
    status_label_tr: str
    example_spans: list[str] = Field(default_factory=list)
    example_pois: list[str] = Field(default_factory=list)
    rationale_tr: str


class CrossConstructionEvidenceDebugDTO(BaseModel):
    poi_text: str
    construction_type: str
    predicate_notation: str
    world_posterior: float
    source_brackets: str


class CrossConstructionConceptDebugDTO(BaseModel):
    concept_term: str
    concept_kind: Literal["PRODUCT_OR_DOMAIN", "OCCUPATION_SPECIALTY", "COMPOUND_CONCEPT"]
    concept_kind_label_tr: str
    poi_support: int
    weighted_support: float
    construction_types: list[str] = Field(default_factory=list)
    distinct_construction_count: int
    known_in_ontology: bool
    status: Literal["cross_construction_verified", "recurring_concept", "emerging_single"]
    status_label_tr: str
    example_pois: list[str] = Field(default_factory=list)
    evidence: list[CrossConstructionEvidenceDebugDTO] = Field(default_factory=list)
    rationale_tr: str


class ChainEntityCandidateDebugDTO(BaseModel):
    entity_text: str
    exact_poi_count: int
    weighted_support: float
    min_chain_support: int
    has_toponym_anchor: bool
    toponym_anchor_text: str | None = None
    decomposed_generic_concepts: list[str] = Field(default_factory=list)
    status: Literal[
        "chain_brand_candidate",
        "small_multi_branch_observing",
        "localized_instance_suppressed",
        "singleton_named_suppressed",
    ]
    status_label_tr: str
    example_pois: list[str] = Field(default_factory=list)
    rationale_tr: str


class SemanticsBatchDebugResponse(BaseModel):
    total_pois: int
    parsed_pois: int
    total_candidate_trees_evaluated: int
    total_subtrees_extracted: int
    recurring_pattern_count: int
    min_pattern_support: int
    min_chain_support: int = 5
    grammar_mode_requested: Literal["auto", "strict", "relaxed"]
    softmax_temperature: float
    total_ms: float
    poi_summaries: list[BatchPOISummaryDTO] = Field(default_factory=list)
    grammatical_patterns: list[MinedGrammaticalPatternDebugDTO] = Field(default_factory=list)
    inductive_proposals: list[InductiveConceptProposalDebugDTO] = Field(default_factory=list)
    weighted_concept_emergence: list[WeightedConceptEmergenceDebugDTO] = Field(default_factory=list)
    total_semantic_worlds_scanned: int = 0
    world_schema_patterns: list[MinedSemanticWorldPatternDebugDTO] = Field(default_factory=list)
    anchored_slot_motifs: list[AnchoredSlotMotifDebugDTO] = Field(default_factory=list)
    cross_construction_concepts: list[CrossConstructionConceptDebugDTO] = Field(default_factory=list)
    chain_brand_candidates: list[ChainEntityCandidateDebugDTO] = Field(default_factory=list)


class SemanticsCorpusSampleResponse(BaseModel):
    source: str
    total_available: int
    samples: list[str] = Field(default_factory=list)


def _serialize_semantic_tree(node: object) -> SemanticTreeNodeDebugDTO:
    from poi_classifier.domain.turkish_compositional_semantics import SemanticTreeNodeTrace

    assert isinstance(node, SemanticTreeNodeTrace)
    return SemanticTreeNodeDebugDTO(
        category=node.category,
        rule=node.rule,
        rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(node.rule, node.rule),  # type: ignore[arg-type]
        start_token=node.start_token,
        end_token=node.end_token,
        raw_text=node.raw_text,
        operator=node.operator,
        operator_label_tr=COMPOSITION_OPERATOR_LABELS_TR.get(
            node.operator, node.operator
        ),
        head_lemma=node.head_lemma,
        head_behavior=node.head_behavior,
        semantic_role_label_tr=node.semantic_role_label_tr,
        concept_ids=list(node.concept_ids),
        suppressed_default_cid=node.suppressed_default_cid,
        is_complete_venue=node.is_complete_venue,
        is_location_only=node.is_location_only,
        structural_prior=node.structural_prior,
        local_bonus=node.local_bonus,
        cumulative_bonus=node.cumulative_bonus,
        step_explanation=node.step_explanation,
        supporting_chains=list(node.supporting_chains),
        left=_serialize_semantic_tree(node.left) if node.left is not None else None,
        right=_serialize_semantic_tree(node.right) if node.right is not None else None,
    )


def _count_tree_operators(node: SemanticTreeNodeDebugDTO, counter: Counter[str]) -> None:
    counter[node.operator] += 1
    if node.left is not None:
        _count_tree_operators(node.left, counter)
    if node.right is not None:
        _count_tree_operators(node.right, counter)


def inspect_semantics_debug(payload: SemanticsDebugRequest) -> SemanticsDebugResponse:
    """Run deep Stage-3 developer trace: Layer-3B compositional semantics over ALL candidate CYK trees."""

    from poi_classifier.domain.pattern_induction import (
        DOMAIN_ROOT_LABELS_TR,
        build_candidate_decision_audit,
        extract_subtree_patterns_from_candidate,
    )
    from poi_classifier.domain.turkish_morphosyntax import _is_toponym_token

    t_start = perf_counter()
    inducer = _get_inducer()
    resolver = inducer.morphosyntax
    assert resolver is not None
    ont_roots = resolver.semantics_engine.ontology_root_by_id

    text = payload.text.strip()
    if not text:
        return SemanticsDebugResponse(
            raw_text="",
            grammar_mode_requested=payload.grammar_mode,
            active_grammar_used="strict" if payload.grammar_mode != "relaxed" else "relaxed",
            used_relaxed_fallback=False,
            softmax_temperature=payload.softmax_temperature,
            timings_ms=SemanticsDebugTimingsDTO(
                morphology_ms=0.0,
                cyk_ms=0.0,
                semantics_eval_ms=0.0,
                total_ms=round((perf_counter() - t_start) * 1000.0, 3),
            ),
        )

    t_morph = perf_counter()
    analysis = resolver.analyze_phrase(text)
    raw_tokens = [t.raw_token for t in analysis.tokens]
    norm_tokens = [t.normalized_token for t in analysis.tokens]
    raw_hyps_per_token = [
        resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
    ]
    selected_per_token = [t.selected_hypothesis for t in analysis.tokens]
    morph_ms = (perf_counter() - t_morph) * 1000.0

    if not raw_tokens:
        return SemanticsDebugResponse(
            raw_text=text,
            grammar_mode_requested=payload.grammar_mode,
            active_grammar_used="strict" if payload.grammar_mode != "relaxed" else "relaxed",
            used_relaxed_fallback=False,
            softmax_temperature=payload.softmax_temperature,
            timings_ms=SemanticsDebugTimingsDTO(
                morphology_ms=round(morph_ms, 3),
                cyk_ms=0.0,
                semantics_eval_ms=0.0,
                total_ms=round((perf_counter() - t_start) * 1000.0, 3),
            ),
        )

    clauses = analysis.clause_boundaries or ((0, len(raw_tokens)),)
    sel_clause_idx = (
        payload.clause_index
        if (payload.clause_index is not None and 0 <= payload.clause_index < len(clauses))
        else len(clauses) - 1
    )
    clause_options = [
        CYKClauseOptionDTO(
            clause_index=idx,
            start_token=cs,
            end_token=ce,
            raw_clause_text=" ".join(raw_tokens[cs:ce]),
            token_count=ce - cs,
            is_selected=(idx == sel_clause_idx),
        )
        for idx, (cs, ce) in enumerate(clauses)
    ]

    c_start, c_end = clauses[sel_clause_idx]
    eff_idx = c_end - 1
    while (
        eff_idx >= c_start
        and analysis.tokens[eff_idx].phrase_role == "PEELED_LEGAL_SHELL"
    ):
        eff_idx -= 1
    if eff_idx < c_start:
        eff_idx = c_end - 1

    peeled_tail = [
        analysis.tokens[k].raw_token
        for k in range(eff_idx + 1, c_end)
        if analysis.tokens[k].phrase_role == "PEELED_LEGAL_SHELL"
    ]

    # Strictly unidirectional handoff to Layer 3B (zero upstream legacy WSD leakage):
    # Use raw Layer 0-2(+4) hypotheses directly and pass candidate vs unconditional titles!
    raw_selected_per_token = [
        hyps[0] if hyps else None for hyps in raw_hyps_per_token
    ]
    title_indices, person_indices = resolver._identify_honorific_and_person_indices(
        c_start=c_start,
        eff_idx=eff_idx,
        c_end=c_end,
        norm_tokens=norm_tokens,
        selected_per_token=raw_selected_per_token,
        include_head_as_person=False,
        raw_text=text,
        raw_tokens=raw_tokens,
    )
    unconditional_title_indices = {
        idx
        for idx in title_indices
        if is_unconditional_honorific_title(norm_tokens[idx])
    }
    toponym_indices = {
        idx
        for idx in range(len(raw_tokens))
        if _is_toponym_token(norm_tokens[idx], raw_selected_per_token[idx])
    }

    # Run pure Layer-3A CYK to enumerate ALL candidate syntax trees
    t_cyk = perf_counter()
    units = _NP_CHART_PARSER.build_atomic_units(
        raw_text=text,
        raw_tokens=raw_tokens,
        raw_hyps_per_token=raw_hyps_per_token,
        c_start=c_start,
        eff_idx=eff_idx,
    )
    eval_pool_limit = max(payload.max_candidate_trees, 28)
    strict_trees = _NP_CHART_PARSER._run_cyk(
        units,
        binary_rules=_STRICT_BINARY_RULES_MULTI,
        max_trees_per_cell=20,
        is_fallback=False,
    )
    used_relaxed = False
    if payload.grammar_mode == "strict":
        active_grammar: Literal["strict", "relaxed"] = "strict"
        chosen_trees = strict_trees[:eval_pool_limit]
    elif payload.grammar_mode == "relaxed":
        active_grammar = "relaxed"
        relaxed_trees = _NP_CHART_PARSER._run_cyk(
            units,
            binary_rules=_RELAXED_BINARY_RULES_MULTI,
            max_trees_per_cell=20,
            is_fallback=True,
        )
        chosen_trees = relaxed_trees[:eval_pool_limit]
        used_relaxed = True
    else:
        if strict_trees:
            active_grammar = "strict"
            chosen_trees = strict_trees[:eval_pool_limit]
        else:
            active_grammar = "relaxed"
            relaxed_trees = _NP_CHART_PARSER._run_cyk(
                units,
                binary_rules=_RELAXED_BINARY_RULES_MULTI,
                max_trees_per_cell=20,
                is_fallback=True,
            )
            chosen_trees = relaxed_trees[:eval_pool_limit]
            used_relaxed = bool(relaxed_trees)
    cyk_ms = (perf_counter() - t_cyk) * 1000.0

    # Map token_index -> CYK assigned leaf categories for upstream transparency
    cyk_cats_by_tok: dict[int, list[str]] = {}
    for u in units:
        cats = list(u.categories)
        for k in range(u.start_token, u.end_token):
            cyk_cats_by_tok[k] = cats

    # Run Layer-3B 4-Stage Coarse-to-Fine Semantic Evaluation Cascade on PURE raw Layer 1-2 hyps:
    #   Stage 1: Hard logical gate (eliminates only unconditional impossibilities, transparently)
    #   Stage 2: Compositional semantic operators & functional slot decomposition
    #   Stage 3: Lexical, conceptual & collocational plausibility (soft probabilistic scoring)
    #   Stage 4: Softmax probabilistic ranking over ALL surviving trees
    t_sem = perf_counter()
    cascade = resolver.semantics_engine.evaluate_cascade(
        chosen_trees,
        clause_start=c_start,
        clause_end=c_end,
        raw_tokens=raw_tokens,
        norm_tokens=norm_tokens,
        selected_per_token=raw_selected_per_token,
        title_indices=title_indices,
        titled_person_indices=person_indices,
        toponym_indices=toponym_indices,
        hyps_per_token=raw_hyps_per_token,
        softmax_temperature=payload.softmax_temperature,
        unconditional_title_indices=unconditional_title_indices,
    )
    evaluated_all = list(cascade.surviving_candidates)
    # Keep top max_candidate_trees while preserving normalized posterior sum == 1.0
    evaluated = evaluated_all[: payload.max_candidate_trees]
    if len(evaluated_all) > len(evaluated) and evaluated:
        from dataclasses import replace as _dc_replace

        p_sum = sum(c.posterior_prob for c in evaluated) or 1.0
        evaluated = [
            _dc_replace(c, posterior_prob=round(c.posterior_prob / p_sum, 4))
            for c in evaluated
        ]
    sem_ms = (perf_counter() - t_sem) * 1000.0

    # Token-level Provenance, Upstream Layer 1-2/3A Handoff & WSD shift audit
    token_wsd_dtos: list[TokenProvenanceAndWSDDTO] = []
    has_any_typo = False
    typo_count = 0
    oov_count = 0
    ambiguous_morph_count = 0
    wsd_shifted_count = 0
    for idx in range(c_start, c_end):
        tok_an = analysis.tokens[idx]
        tok_hyps = raw_hyps_per_token[idx] if idx < len(raw_hyps_per_token) else ()
        if not tok_hyps:
            oov_count += 1
        elif len(tok_hyps) >= 2:
            ambiguous_morph_count += 1
        raw_top = tok_hyps[0] if tok_hyps else None
        cond_top = tok_an.selected_hypothesis
        is_typo = bool(
            (raw_top is not None and raw_top.segmentation.is_typo_corrected)
            or (cond_top is not None and cond_top.segmentation.is_typo_corrected)
        )
        if is_typo:
            has_any_typo = True
            typo_count += 1
        raw_cid = raw_top.sense.concept_id if (raw_top and raw_top.sense) else None
        cond_cid = cond_top.sense.concept_id if (cond_top and cond_top.sense) else None
        raw_lbl = raw_top.sense.label if (raw_top and raw_top.sense) else None
        cond_lbl = cond_top.sense.label if (cond_top and cond_top.sense) else None
        raw_p = raw_top.combined_word_prob if raw_top else None
        cond_p = cond_top.combined_word_prob if cond_top else None
        shifted = (
            raw_cid != cond_cid
            or raw_lbl != cond_lbl
            or (raw_p is not None and cond_p is not None and abs(raw_p - cond_p) >= 0.05)
        )
        if shifted:
            wsd_shifted_count += 1

        competing_chains = [
            f"{h.format_chain(include_functions=True)} ({h.combined_word_prob:.2f})"
            for h in tok_hyps[:4]
        ]

        token_wsd_dtos.append(
            TokenProvenanceAndWSDDTO(
                token_index=idx,
                raw_token=tok_an.raw_token,
                normalized=tok_an.normalized_token,
                is_typo_corrected=is_typo,
                typo_original_surface=(
                    raw_top.segmentation.original_surface
                    if (raw_top and raw_top.segmentation.is_typo_corrected)
                    else None
                ),
                layer2_hypothesis_count=len(tok_hyps),
                layer2_competing_chains=competing_chains,
                cyk_assigned_categories=cyk_cats_by_tok.get(idx, []),
                raw_top_chain=raw_top.format_chain(include_functions=True) if raw_top else None,
                raw_top_head_role=raw_top.effective_head_role if raw_top else None,
                raw_top_sense_label=raw_lbl,
                raw_top_concept_id=raw_cid,
                raw_top_prob=raw_p,
                cond_top_head_role=cond_top.effective_head_role if cond_top else None,
                cond_top_sense_label=cond_lbl,
                cond_top_concept_id=cond_cid,
                cond_top_prob=cond_p,
                wsd_shifted=shifted,
                is_honorific_title=(idx in title_indices),
                is_titled_person_member=(idx in person_indices),
                is_toponym=(idx in toponym_indices),
                final_phrase_role=tok_an.phrase_role,
                final_role_multiplier=tok_an.role_weight_multiplier,
                final_role_reason=tok_an.role_explanation,
            )
        )

    winner_eval = evaluated[0] if evaluated else None
    candidate_dtos: list[SemanticCandidateDebugDTO] = []
    for cand in evaluated:
        interp = cand.interpretation
        sem_tree_dto = _serialize_semantic_tree(cand.semantic_tree)
        all_cids: list[str] = []
        for s in interp.subject_entities:
            for cid in s.composed_concept_ids:
                if cid not in all_cids:
                    all_cids.append(cid)

        if interp.is_location_only_reference:
            dom_root = "location_only"
        elif all_cids:
            dom_root = ont_roots.get(all_cids[0], all_cids[0].split(".")[0])
        else:
            dom_root = "unseen"
        dom_root_lbl = DOMAIN_ROOT_LABELS_TR.get(dom_root, dom_root)

        assert winner_eval is not None
        decision_factors, verdict_tr = build_candidate_decision_audit(
            cand,
            winner_eval,
            used_relaxed=used_relaxed,
        )
        extracted_subs = extract_subtree_patterns_from_candidate(
            cand.semantic_tree,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            chosen_hyps_by_token=(
                dict(cand.chosen_hyps_by_token) if cand.chosen_hyps_by_token else None
            ),
        )

        candidate_dtos.append(
            SemanticCandidateDebugDTO(
                rank=cand.rank,
                is_winner=(cand.rank == 1),
                brackets=interp.winning_tree_brackets,
                root_category=interp.winning_root_category,
                root_rule=interp.winning_root_rule,
                root_rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(
                    interp.winning_root_rule, interp.winning_root_rule  # type: ignore[arg-type]
                ),
                semantic_pattern_tr=cand.semantic_pattern_tr,
                slot_summary_tr=cand.slot_summary_tr,
                plausibility_tier=cand.plausibility_tier,
                domain_root=dom_root,
                domain_root_label_tr=dom_root_lbl,
                structural_prior=cand.structural_prior,
                semantic_bonus=cand.semantic_bonus,
                entity_cohesion_bonus=cand.entity_cohesion_bonus,
                conceptual_plausibility_bonus=cand.conceptual_plausibility_bonus,
                morph_prior_adjustment=cand.morph_prior_adjustment,
                lexical_grounding_bonus=cand.lexical_grounding_bonus,
                total_score=cand.total_score,
                posterior_prob=cand.posterior_prob,
                is_location_only_reference=interp.is_location_only_reference,
                is_colloquial_fallback=cand.is_colloquial_fallback,
                decision_verdict_tr=verdict_tr,
                decision_factors=[
                    DecisionFactorDebugDTO(
                        source_layer=f.source_layer,
                        kind=f.kind,
                        delta=f.delta,
                        span_text=f.span_text,
                        explanation_tr=f.explanation_tr,
                    )
                    for f in decision_factors
                ],
                semantic_slots=[
                    SemanticSlotDebugDTO(
                        start_token=sl.start_token,
                        end_token=sl.end_token,
                        raw_text=sl.raw_text,
                        slot_kind=sl.slot_kind,
                        slot_label_tr=sl.slot_label_tr,
                        plausibility_note_tr=sl.plausibility_note_tr,
                    )
                    for sl in cand.semantic_slots
                ],
                cascade_notes=[
                    CascadeStageNoteDebugDTO(
                        stage=cn.stage,
                        rule_code=cn.rule_code,
                        delta=cn.delta,
                        is_elimination=cn.is_elimination,
                        span_text=cn.span_text,
                        explanation_tr=cn.explanation_tr,
                    )
                    for cn in cand.cascade_notes
                ],
                leaf_morph_assignments=[
                    LeafMorphAssignmentDebugDTO(
                        token_index=la.token_index,
                        raw_token=la.raw_token,
                        annotated_chain=la.annotated_chain,
                        lemma=la.lemma,
                        effective_pos=la.effective_pos,
                        effective_head_role=la.effective_head_role,
                        has_agentive=la.has_agentive,
                        has_possessive_3sg=la.has_possessive_3sg,
                        concept_id=la.concept_id,
                        word_prob=la.word_prob,
                        is_alternative_reading=la.is_alternative_reading,
                    )
                    for la in cand.leaf_morph_assignments
                ],
                grammatical_subtrees=[
                    ExtractedSubtreePatternDebugDTO(
                        start_token=sub.start_token,
                        end_token=sub.end_token,
                        raw_text=sub.raw_text,
                        cyk_rule=sub.cyk_rule,
                        cyk_rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(
                            sub.cyk_rule, sub.cyk_rule  # type: ignore[arg-type]
                        ),
                        cyk_category=sub.cyk_category,
                        is_root=sub.is_root,
                        parent_rule=sub.parent_rule,
                        left_text=sub.left_text,
                        right_text=sub.right_text,
                        exact_signature=sub.exact_signature,
                        canonical_pattern=sub.canonical_pattern,
                        peeled_boundary_case=sub.peeled_boundary_case,
                        operator=sub.operator,
                        operator_label_tr=COMPOSITION_OPERATOR_LABELS_TR.get(
                            sub.operator, sub.operator
                        ),
                        left_semantic_role_tr=sub.left_semantic_role_tr,
                        right_semantic_role_tr=sub.right_semantic_role_tr,
                        semantic_role_tr=sub.semantic_role_tr,
                        concept_ids=list(sub.concept_ids),
                        head_lemma=sub.head_lemma,
                        head_surface=sub.head_surface,
                        depth=sub.depth,
                    )
                    for sub in extracted_subs
                ],
                composed_concept_ids=all_cids,
                discovery_candidates=list(cand.discovery_candidates),
                cohesion_notes=list(cand.cohesion_notes),
                composition_trace=list(interp.composition_trace),
                subject_entities=[
                    SubjectEntityDebugDTO(
                        start_token=s.start_token,
                        end_token=s.end_token,
                        raw_text=s.raw_text,
                        head_token_index=s.head_token_index,
                        head_lemma=s.head_lemma,
                        head_behavior=s.head_behavior,
                        composed_concept_ids=list(s.composed_concept_ids),
                        suppressed_default_concept_id=s.suppressed_default_concept_id,
                        specializing_modifier_index=s.specializing_modifier_index,
                        specializing_modifier_lemma=s.specializing_modifier_lemma,
                        coordinated_modifier_indices=list(s.coordinated_modifier_indices),
                        composition_operator=s.composition_operator,
                        composition_operator_label_tr=COMPOSITION_OPERATOR_LABELS_TR.get(
                            s.composition_operator, s.composition_operator
                        ),
                        explanation=s.explanation,
                    )
                    for s in interp.subject_entities
                ],
                spatial_adjuncts=[
                    SpatialAdjunctDebugDTO(
                        start_token=a.start_token,
                        end_token=a.end_token,
                        raw_text=a.raw_text,
                        landmark_text=a.landmark_text,
                        landmark_concept_id=a.landmark_concept_id,
                        relation_lemma=a.relation_lemma,
                        relation_surface=a.relation_surface,
                        relator_token_index=a.relator_token_index,
                    )
                    for a in interp.spatial_adjuncts
                ],
                instrumental_adjuncts=[
                    InstrumentalAdjunctDebugDTO(
                        start_token=inst.start_token,
                        end_token=inst.end_token,
                        raw_text=inst.raw_text,
                        instrument_text=inst.instrument_text,
                    )
                    for inst in interp.instrumental_adjuncts
                ],
                coordinated_pairs=[
                    CoordinatedPairDebugDTO(
                        left_token_index=p.left_token_index,
                        right_token_index=p.right_token_index,
                        left_lemma=p.left_lemma,
                        right_lemma=p.right_lemma,
                        head_token_index=p.head_token_index,
                        head_lemma=p.head_lemma,
                        connector_surface=p.connector_surface,
                    )
                    for p in interp.coordinated_modifier_pairs
                ],
                token_role_overrides=[
                    TokenRoleOverrideDebugDTO(
                        token_index=ov.token_index,
                        raw_token=(
                            raw_tokens[ov.token_index]
                            if 0 <= ov.token_index < len(raw_tokens)
                            else ""
                        ),
                        phrase_role=ov.phrase_role,
                        role_weight_multiplier=ov.role_weight_multiplier,
                        role_explanation=ov.role_explanation,
                    )
                    for ov in interp.token_role_overrides
                ],
                semantic_tree=sem_tree_dto,
            )
        )

    op_counter: Counter[str] = Counter()
    if candidate_dtos:
        _count_tree_operators(candidate_dtos[0].semantic_tree, op_counter)

    # Group equivalent binary trees that yield the exact same semantic slot reading
    reading_groups_map: dict[str, list[SemanticCandidateDebugDTO]] = {}
    for c_dto in candidate_dtos:
        key = c_dto.slot_summary_tr or c_dto.semantic_pattern_tr
        reading_groups_map.setdefault(key, []).append(c_dto)

    reading_group_dtos: list[SemanticReadingGroupDebugDTO] = []
    for g_idx, (summary_key, members) in enumerate(
        sorted(
            reading_groups_map.items(),
            key=lambda kv: (-sum(m.posterior_prob for m in kv[1]), kv[1][0].rank),
        )
    ):
        rep = members[0]
        comb_prob = round(min(1.0, sum(m.posterior_prob for m in members)), 4)
        merged_cids = list(dict.fromkeys(cid for m in members for cid in m.composed_concept_ids))
        merged_disc = list(dict.fromkeys(dc for m in members for dc in m.discovery_candidates))
        reading_group_dtos.append(
            SemanticReadingGroupDebugDTO(
                group_rank=g_idx + 1,
                slot_summary_tr=summary_key,
                semantic_slots=rep.semantic_slots,
                combined_posterior_prob=comb_prob,
                tree_count=len(members),
                best_candidate_rank=rep.rank,
                best_brackets=rep.brackets,
                plausibility_tier=rep.plausibility_tier,
                composed_concept_ids=merged_cids,
                discovery_candidates=merged_disc[:4],
            )
        )

    elim_dtos = [
        EliminatedSemanticCandidateDebugDTO(
            brackets=e.brackets,
            root_category=e.root_category,
            root_rule=e.root_rule,
            structural_prior=e.structural_prior,
            elimination_stage=e.elimination_stage,
            elimination_rule_code=e.elimination_rule_code,
            elimination_rule_label_tr=e.elimination_rule_label_tr,
            elimination_reason_tr=e.elimination_reason_tr,
            offending_span=e.offending_span,
            semantic_slots=[
                SemanticSlotDebugDTO(
                    start_token=sl.start_token,
                    end_token=sl.end_token,
                    raw_text=sl.raw_text,
                    slot_kind=sl.slot_kind,
                    slot_label_tr=sl.slot_label_tr,
                    plausibility_note_tr=sl.plausibility_note_tr,
                )
                for sl in e.semantic_slots
            ],
        )
        for e in cascade.eliminated_candidates
    ]
    elim_rule_counts = Counter(e.elimination_rule_code for e in elim_dtos)
    cascade_summary = CascadeFunnelSummaryDebugDTO(
        total_input_candidates=cascade.total_input_candidates,
        stage1_eliminated_count=cascade.stage1_eliminated_count,
        stage1_surviving_count=len(candidate_dtos),
        stage1_fallback_bypassed=cascade.stage1_fallback_bypassed,
        elimination_counts_by_rule=dict(elim_rule_counts),
        distinct_semantic_readings_count=len(reading_group_dtos),
        high_plausibility_count=sum(1 for c in candidate_dtos if c.plausibility_tier == "high"),
        medium_plausibility_count=sum(
            1 for c in candidate_dtos if c.plausibility_tier == "medium"
        ),
        low_rare_plausibility_count=sum(
            1 for c in candidate_dtos if c.plausibility_tier == "low_rare"
        ),
    )

    handoff_note = (
        f"Katman 1-2: {c_end - c_start} belirteç ({ambiguous_morph_count} çoklu-kök/ek belirsizliği, "
        f"{oov_count} sözlük-dışı/özel ad, {typo_count} yazım onarımı) → "
        f"Katman 3A CYK: {len(units)} atomik birimden {len(chosen_trees)} ağaç ({active_grammar}) → "
        f"Katman 3B Kademe 1: {cascade.stage1_eliminated_count} mantıksal ihlal elendi, "
        f"{len(candidate_dtos)} geçerli dal ({len(reading_group_dtos)} anlamsal okuma) puanlandı."
    )
    upstream_summary = UpstreamLayerHandoffDTO(
        token_count=c_end - c_start,
        ambiguous_morph_token_count=ambiguous_morph_count,
        oov_token_count=oov_count,
        typo_corrected_token_count=typo_count,
        cyk_atomic_unit_count=len(units),
        cyk_strict_tree_count=len(strict_trees),
        cyk_total_trees_received=len(chosen_trees),
        used_relaxed_grammar=used_relaxed,
        handoff_note_tr=handoff_note,
    )

    # Stage 3B-Logic: 4-Stage Probabilistic Logical Reasoning & Semantic Worlds
    world_reasoner = ProbabilisticSemanticWorldReasoner()
    world_inf: MarginalizedSemanticInference = world_reasoner.reason(
        evaluated_all,
        raw_tokens=raw_tokens,
        norm_tokens=norm_tokens,
        raw_hyps_per_token=raw_hyps_per_token,
        candidate_title_indices=title_indices,
        unconditional_title_indices=unconditional_title_indices,
        candidate_toponym_indices=toponym_indices,
    )
    world_inf_dto = MarginalizedSemanticInferenceDebugDTO(
        total_worlds_generated=world_inf.total_worlds_generated,
        eliminated_worlds_count=world_inf.eliminated_worlds_count,
        surviving_worlds_count=world_inf.surviving_worlds_count,
        named_venue_probability=world_inf.named_venue_probability,
        unnamed_venue_probability=world_inf.unnamed_venue_probability,
        dominant_proper_name=world_inf.dominant_proper_name,
        marginalized_venues=[
            VenueHypothesisDebugDTO(
                concept_id=v.concept_id,
                label_tr=v.label_tr,
                probability=v.probability,
                prior_prob=v.prior_prob,
                compatibility_delta=v.compatibility_delta,
                is_dynamic_specialization=v.is_dynamic_specialization,
                rationale_tr=v.rationale_tr,
            )
            for v in world_inf.marginalized_venues
        ],
        worlds=[
            SemanticWorldDebugDTO(
                world_rank=w.world_rank,
                world_id=w.world_id,
                source_candidate_rank=w.source_candidate_rank,
                source_brackets=w.source_brackets,
                supporting_brackets=list(w.supporting_brackets),
                source_root_rule=w.source_root_rule,
                branch_kind=w.branch_kind,
                branch_label_tr=w.branch_label_tr,
                has_proper_name=w.has_proper_name,
                proper_name_text=w.proper_name_text,
                owner_entity_text=w.owner_entity_text,
                specializing_subject=w.specializing_subject,
                head_label_tr=w.head_label_tr,
                construction_prior_id=w.construction_prior_id,
                construction_sample_n=w.construction_sample_n,
                predicates=[
                    LogicalPredicateDebugDTO(
                        predicate=pr.predicate,
                        args=list(pr.args),
                        negated=pr.negated,
                        notation=pr.notation,
                        explanation_tr=pr.explanation_tr,
                    )
                    for pr in w.predicates
                ],
                propagated_traits=[
                    PropagatedTraitDebugDTO(
                        axis=tr.axis,
                        axis_label_tr=tr.axis_label_tr,
                        value=tr.value,
                        source_span=tr.source_span,
                        source_role=tr.source_role,
                        transmission_alpha=tr.transmission_alpha,
                        explanation_tr=tr.explanation_tr,
                    )
                    for tr in w.propagated_traits
                ],
                venue_distribution=[
                    VenueHypothesisDebugDTO(
                        concept_id=v.concept_id,
                        label_tr=v.label_tr,
                        probability=v.probability,
                        prior_prob=v.prior_prob,
                        compatibility_delta=v.compatibility_delta,
                        is_dynamic_specialization=v.is_dynamic_specialization,
                        rationale_tr=v.rationale_tr,
                    )
                    for v in w.venue_distribution
                ],
                factors=[
                    WorldFactorDebugDTO(
                        factor_code=f.factor_code,
                        delta=f.delta,
                        explanation_tr=f.explanation_tr,
                    )
                    for f in w.factors
                ],
                world_log_score=w.world_log_score,
                world_posterior=w.world_posterior,
                gloss_tr=w.gloss_tr,
                plausibility_tier=w.plausibility_tier,
                semantic_schema_signature=w.semantic_schema_signature,
            )
            for w in world_inf.worlds
        ],
        eliminated_worlds=[
            EliminatedSemanticWorldDebugDTO(
                world_label_tr=ew.world_label_tr,
                source_brackets=ew.source_brackets,
                branch_kind=ew.branch_kind,
                rule_code=ew.rule_code,
                reason_tr=ew.reason_tr,
            )
            for ew in world_inf.eliminated_worlds
        ],
        consensus_kind=world_inf.consensus_kind,
        consensus_summary_tr=world_inf.consensus_summary_tr,
        executive_interpretation_tr=world_inf.executive_interpretation_tr,
    )

    total_ms = (perf_counter() - t_start) * 1000.0
    return SemanticsDebugResponse(
        raw_text=text,
        grammar_mode_requested=payload.grammar_mode,
        active_grammar_used=active_grammar,
        used_relaxed_fallback=used_relaxed,
        softmax_temperature=payload.softmax_temperature,
        clause_options=clause_options,
        selected_clause_index=sel_clause_idx,
        selected_clause_text=" ".join(raw_tokens[c_start : eff_idx + 1]),
        peeled_tail_tokens=peeled_tail,
        has_typo_corrected_tokens=has_any_typo,
        wsd_shifted_count=wsd_shifted_count,
        total_cyk_trees_evaluated=len(candidate_dtos),
        operator_counts_winner=dict(op_counter.most_common()),
        upstream_summary=upstream_summary,
        cascade_summary=cascade_summary,
        semantic_reading_groups=reading_group_dtos,
        eliminated_candidates=elim_dtos,
        world_inference=world_inf_dto,
        timings_ms=SemanticsDebugTimingsDTO(
            morphology_ms=round(morph_ms, 3),
            cyk_ms=round(cyk_ms, 3),
            semantics_eval_ms=round(sem_ms, 3),
            total_ms=round(total_ms, 3),
        ),
        token_provenance_and_wsd=token_wsd_dtos,
        candidates=candidate_dtos,
    )


def inspect_semantics_batch_debug(
    payload: SemanticsBatchDebugRequest,
) -> SemanticsBatchDebugResponse:
    """Run Stage-3 multi-POI batch analysis + two-stage grammatical-to-semantic pattern induction."""

    from dataclasses import replace as _dc_replace

    from poi_classifier.domain.pattern_induction import (
        DOMAIN_ROOT_LABELS_TR,
        BatchPOIInput,
        extract_subtree_patterns_from_candidate,
        induce_batch_grammatical_and_semantic_patterns,
    )
    from poi_classifier.domain.semantic_world_reasoner import (
        ProbabilisticSemanticWorldReasoner,
    )
    from poi_classifier.domain.turkish_morphosyntax import _is_toponym_token
    from poi_classifier.text import normalize_label

    t_start = perf_counter()
    inducer = _get_inducer()
    resolver = inducer.morphosyntax
    assert resolver is not None
    ont_roots = resolver.semantics_engine.ontology_root_by_id
    ont_labels = {cid: spec.label for cid, spec in inducer.specs_by_id.items()}
    all_specs = list(inducer.specs_by_id.values())
    world_reasoner = ProbabilisticSemanticWorldReasoner(all_specs)

    known_ont_terms_set: set[str] = set()
    for spec in all_specs:
        lbl_n = normalize_label(spec.label)
        if lbl_n:
            known_ont_terms_set.add(lbl_n)
        for kw in (*spec.keywords, *spec.agentive_stems):
            kw_n = normalize_label(kw)
            if kw_n:
                known_ont_terms_set.add(kw_n)
    known_ont_terms = frozenset(known_ont_terms_set)

    clean_texts = [t.strip() for t in payload.texts if t and t.strip()]
    batch_inputs: list[BatchPOIInput] = []
    poi_summaries: list[BatchPOISummaryDTO] = []
    eval_pool_limit = max(payload.max_candidate_trees, 24)

    for poi_idx, text in enumerate(clean_texts):
        analysis = resolver.analyze_phrase(text)
        raw_tokens = [t.raw_token for t in analysis.tokens]
        norm_tokens = [t.normalized_token for t in analysis.tokens]
        raw_hyps_per_token = [
            resolver.wrapper.process_word_with_fallback(tok) for tok in raw_tokens
        ]
        selected_per_token = [t.selected_hypothesis for t in analysis.tokens]

        if not raw_tokens:
            continue

        clauses = analysis.clause_boundaries or ((0, len(raw_tokens)),)
        c_start, c_end = clauses[-1]
        eff_idx = c_end - 1
        while (
            eff_idx >= c_start
            and analysis.tokens[eff_idx].phrase_role == "PEELED_LEGAL_SHELL"
        ):
            eff_idx -= 1
        if eff_idx < c_start:
            eff_idx = c_end - 1

        raw_selected_per_token = [
            hyps[0] if hyps else None for hyps in raw_hyps_per_token
        ]
        title_indices, person_indices = resolver._identify_honorific_and_person_indices(
            c_start=c_start,
            eff_idx=eff_idx,
            c_end=c_end,
            norm_tokens=norm_tokens,
            selected_per_token=raw_selected_per_token,
            include_head_as_person=False,
            raw_text=text,
            raw_tokens=raw_tokens,
        )
        unconditional_title_indices = {
            idx
            for idx in title_indices
            if is_unconditional_honorific_title(norm_tokens[idx])
        }
        toponym_indices = {
            idx
            for idx in range(len(raw_tokens))
            if _is_toponym_token(norm_tokens[idx], raw_selected_per_token[idx])
        }

        units = _NP_CHART_PARSER.build_atomic_units(
            raw_text=text,
            raw_tokens=raw_tokens,
            raw_hyps_per_token=raw_hyps_per_token,
            c_start=c_start,
            eff_idx=eff_idx,
        )
        strict_trees = _NP_CHART_PARSER._run_cyk(
            units,
            binary_rules=_STRICT_BINARY_RULES_MULTI,
            max_trees_per_cell=20,
            is_fallback=False,
        )
        used_relaxed = False
        if payload.grammar_mode == "strict":
            active_grammar: Literal["strict", "relaxed"] = "strict"
            chosen_trees = strict_trees[:eval_pool_limit]
        elif payload.grammar_mode == "relaxed":
            active_grammar = "relaxed"
            relaxed_trees = _NP_CHART_PARSER._run_cyk(
                units,
                binary_rules=_RELAXED_BINARY_RULES_MULTI,
                max_trees_per_cell=20,
                is_fallback=True,
            )
            chosen_trees = relaxed_trees[:eval_pool_limit]
            used_relaxed = True
        else:
            if strict_trees:
                active_grammar = "strict"
                chosen_trees = strict_trees[:eval_pool_limit]
            else:
                active_grammar = "relaxed"
                relaxed_trees = _NP_CHART_PARSER._run_cyk(
                    units,
                    binary_rules=_RELAXED_BINARY_RULES_MULTI,
                    max_trees_per_cell=20,
                    is_fallback=True,
                )
                chosen_trees = relaxed_trees[:eval_pool_limit]
                used_relaxed = bool(relaxed_trees)

        evaluated_all = resolver.semantics_engine.evaluate_all_trees(
            chosen_trees,
            clause_start=c_start,
            clause_end=c_end,
            raw_tokens=raw_tokens,
            norm_tokens=norm_tokens,
            selected_per_token=raw_selected_per_token,
            title_indices=title_indices,
            titled_person_indices=person_indices,
            toponym_indices=toponym_indices,
            hyps_per_token=raw_hyps_per_token,
            softmax_temperature=payload.softmax_temperature,
            unconditional_title_indices=unconditional_title_indices,
        )
        evaluated = evaluated_all[: payload.max_candidate_trees]
        if len(evaluated_all) > len(evaluated) and evaluated:
            p_sum = sum(c.posterior_prob for c in evaluated) or 1.0
            evaluated = [
                _dc_replace(c, posterior_prob=round(c.posterior_prob / p_sum, 4))
                for c in evaluated
            ]

        has_typo = any(
            (raw_hyps_per_token[k] and raw_hyps_per_token[k][0].segmentation.is_typo_corrected)
            for k in range(c_start, c_end)
        )

        winner = evaluated[0] if evaluated else None
        winner_cids: list[str] = []
        winner_pats: list[str] = []
        if winner is not None:
            for s in winner.interpretation.subject_entities:
                for cid in s.composed_concept_ids:
                    if cid not in winner_cids:
                        winner_cids.append(cid)
            winner_subs = extract_subtree_patterns_from_candidate(
                winner.semantic_tree,
                raw_tokens=raw_tokens,
                raw_hyps_per_token=raw_hyps_per_token,
                chosen_hyps_by_token=(
                    dict(winner.chosen_hyps_by_token)
                    if winner.chosen_hyps_by_token
                    else None
                ),
            )
            winner_pats = list(dict.fromkeys(sub.canonical_pattern for sub in winner_subs))

        if winner is not None and winner.interpretation.is_location_only_reference:
            w_dom = "location_only"
        elif winner_cids:
            w_dom = ont_roots.get(winner_cids[0], winner_cids[0].split(".")[0])
        else:
            w_dom = "unseen"

        world_inf = (
            world_reasoner.reason(
                evaluated,
                raw_tokens=raw_tokens,
                norm_tokens=norm_tokens,
                raw_hyps_per_token=raw_hyps_per_token,
                candidate_title_indices=title_indices,
                unconditional_title_indices=unconditional_title_indices,
                candidate_toponym_indices=toponym_indices,
            )
            if evaluated
            else None
        )

        poi_summaries.append(
            BatchPOISummaryDTO(
                poi_index=poi_idx,
                raw_text=text,
                selected_clause_text=" ".join(raw_tokens[c_start : eff_idx + 1]),
                active_grammar_used=active_grammar,
                used_relaxed_fallback=used_relaxed,
                has_typo_corrected_tokens=has_typo,
                candidate_count=len(evaluated),
                winner_brackets=(
                    winner.interpretation.winning_tree_brackets if winner is not None else None
                ),
                winner_posterior=winner.posterior_prob if winner is not None else 0.0,
                winner_semantic_pattern_tr=(
                    winner.semantic_pattern_tr if winner is not None else ""
                ),
                winner_domain_root=w_dom,
                winner_domain_root_label_tr=DOMAIN_ROOT_LABELS_TR.get(w_dom, w_dom),
                winner_concept_ids=winner_cids,
                is_location_only_reference=(
                    winner.interpretation.is_location_only_reference
                    if winner is not None
                    else False
                ),
                extracted_grammatical_patterns=winner_pats,
                discovery_candidates=(
                    list(winner.discovery_candidates) if winner is not None else []
                ),
                world_count=world_inf.surviving_worlds_count if world_inf is not None else 0,
                consensus_kind=world_inf.consensus_kind if world_inf is not None else "",
                executive_interpretation_tr=(
                    world_inf.executive_interpretation_tr if world_inf is not None else ""
                ),
                top_world_schema=(
                    world_inf.worlds[0].semantic_schema_signature
                    if (world_inf is not None and world_inf.worlds)
                    else ""
                ),
            )
        )

        batch_inputs.append(
            BatchPOIInput(
                poi_index=poi_idx,
                poi_text=text,
                raw_tokens=raw_tokens,
                raw_hyps_per_token=raw_hyps_per_token,
                candidates=evaluated,
                clause_start=c_start,
                world_inference=world_inf,
                toponym_indices=frozenset(toponym_indices),
                title_indices=frozenset(title_indices),
            )
        )

    induction = induce_batch_grammatical_and_semantic_patterns(
        batch_inputs,
        ontology_root_by_id=ont_roots,
        ontology_label_by_id=ont_labels,
        min_pattern_support=payload.min_pattern_support,
        known_ontology_terms=known_ont_terms,
        min_chain_support=payload.min_chain_support,
    )

    def _ser_proposal(p: object) -> InductiveConceptProposalDebugDTO:
        from poi_classifier.domain.pattern_induction import InductiveConceptProposal

        assert isinstance(p, InductiveConceptProposal)
        return InductiveConceptProposalDebugDTO(
            candidate_term=p.candidate_term,
            source_poi=p.source_poi,
            matched_span=p.matched_span,
            shared_grammatical_pattern=p.shared_grammatical_pattern,
            induced_semantic_frame_tr=p.induced_semantic_frame_tr,
            inferred_role_tr=p.inferred_role_tr,
            anchor_examples=list(p.anchor_examples),
            anchor_domains=list(p.anchor_domains),
            confidence=p.confidence,
            rationale_tr=p.rationale_tr,
        )

    pat_dtos = [
        MinedGrammaticalPatternDebugDTO(
            pattern_id=pat.pattern_id,
            canonical_pattern=pat.canonical_pattern,
            is_structurally_marked=pat.is_structurally_marked,
            exact_variants=list(pat.exact_variants),
            cyk_rules=list(pat.cyk_rules),
            poi_support=pat.poi_support,
            weighted_support=pat.weighted_support,
            root_match_count=pat.root_match_count,
            nested_match_count=pat.nested_match_count,
            induced_semantic_frame_tr=pat.induced_semantic_frame_tr,
            dominant_operators=list(pat.dominant_operators),
            unique_domain_count=pat.unique_domain_count,
            semantic_divergence_entropy=pat.semantic_divergence_entropy,
            semantic_specialization_summary_tr=pat.semantic_specialization_summary_tr,
            specializations=[
                SemanticSpecializationGroupDebugDTO(
                    domain_root=sg.domain_root,
                    domain_root_label_tr=sg.domain_root_label_tr,
                    concept_ids=list(sg.concept_ids),
                    concept_labels_tr=list(sg.concept_labels_tr),
                    poi_count=sg.poi_count,
                    weighted_support=sg.weighted_support,
                    example_spans=list(sg.example_spans),
                    example_pois=list(sg.example_pois),
                    head_terms=list(sg.head_terms),
                )
                for sg in pat.specializations
            ],
            instances=[
                GrammaticalPatternInstanceDebugDTO(
                    poi_index=inst.poi_index,
                    poi_text=inst.poi_text,
                    matched_span=inst.matched_span,
                    left_text=inst.left_text,
                    right_text=inst.right_text,
                    exact_signature=inst.exact_signature,
                    cyk_rule=inst.cyk_rule,
                    cyk_rule_label_tr=GRAMMAR_RULE_LABELS_TR.get(
                        inst.cyk_rule, inst.cyk_rule  # type: ignore[arg-type]
                    ),
                    is_root=inst.is_root,
                    parent_rule=inst.parent_rule,
                    peeled_boundary_case=inst.peeled_boundary_case,
                    candidate_rank=inst.candidate_rank,
                    candidate_posterior=inst.candidate_posterior,
                    operator=inst.operator,
                    operator_label_tr=COMPOSITION_OPERATOR_LABELS_TR.get(
                        inst.operator, inst.operator
                    ),
                    left_semantic_role_tr=inst.left_semantic_role_tr,
                    right_semantic_role_tr=inst.right_semantic_role_tr,
                    domain_root=inst.domain_root,
                    domain_root_label_tr=inst.domain_root_label_tr,
                    concept_id=inst.concept_id,
                    concept_label_tr=inst.concept_label_tr,
                    head_surface=inst.head_surface,
                    head_lemma=inst.head_lemma,
                )
                for inst in pat.instances
            ],
            inductive_proposals=[_ser_proposal(p) for p in pat.inductive_proposals],
        )
        for pat in induction.grammatical_patterns
    ]

    parsed_count = sum(1 for s in poi_summaries if s.candidate_count > 0)
    total_ms = round((perf_counter() - t_start) * 1000.0, 3)

    return SemanticsBatchDebugResponse(
        total_pois=len(poi_summaries),
        parsed_pois=parsed_count,
        total_candidate_trees_evaluated=induction.total_candidate_trees_scanned,
        total_subtrees_extracted=induction.total_subtrees_extracted,
        recurring_pattern_count=induction.recurring_pattern_count,
        min_pattern_support=payload.min_pattern_support,
        min_chain_support=payload.min_chain_support,
        grammar_mode_requested=payload.grammar_mode,
        softmax_temperature=payload.softmax_temperature,
        total_ms=total_ms,
        poi_summaries=poi_summaries,
        grammatical_patterns=pat_dtos,
        inductive_proposals=[_ser_proposal(p) for p in induction.inductive_proposals],
        weighted_concept_emergence=[
            WeightedConceptEmergenceDebugDTO(
                concept_text=wc.concept_text,
                raw_poi_count=wc.raw_poi_count,
                winner_poi_count=wc.winner_poi_count,
                alt_only_poi_count=wc.alt_only_poi_count,
                weighted_support=wc.weighted_support,
                max_posterior=wc.max_posterior,
                status=wc.status,
                status_label_tr=wc.status_label_tr,
                example_pois=list(wc.example_pois),
                source_brackets=list(wc.source_brackets),
            )
            for wc in induction.weighted_concept_emergence
        ],
        total_semantic_worlds_scanned=induction.total_semantic_worlds_scanned,
        world_schema_patterns=[
            MinedSemanticWorldPatternDebugDTO(
                schema_id=ws.schema_id,
                schema_signature=ws.schema_signature,
                poi_support=ws.poi_support,
                weighted_support=ws.weighted_support,
                branch_kinds=list(ws.branch_kinds),
                dominant_predicates=list(ws.dominant_predicates),
                dominant_venues=list(ws.dominant_venues),
                summary_tr=ws.summary_tr,
                instances=[
                    SemanticWorldPatternInstanceDebugDTO(
                        poi_index=inst.poi_index,
                        poi_text=inst.poi_text,
                        world_rank=inst.world_rank,
                        world_posterior=inst.world_posterior,
                        branch_kind=inst.branch_kind,
                        source_brackets=inst.source_brackets,
                        gloss_tr=inst.gloss_tr,
                        predicates=list(inst.predicates),
                    )
                    for inst in ws.instances
                ],
            )
            for ws in induction.world_schema_patterns
        ],
        anchored_slot_motifs=[
            AnchoredSlotMotifDebugDTO(
                motif_id=am.motif_id,
                motif_key=am.motif_key,
                slot_position=am.slot_position,
                slot_position_label_tr=am.slot_position_label_tr,
                lexical_anchor=am.lexical_anchor,
                poi_support=am.poi_support,
                weighted_support=am.weighted_support,
                status=am.status,
                status_label_tr=am.status_label_tr,
                example_spans=list(am.example_spans),
                example_pois=list(am.example_pois),
                rationale_tr=am.rationale_tr,
            )
            for am in induction.anchored_slot_motifs
        ],
        cross_construction_concepts=[
            CrossConstructionConceptDebugDTO(
                concept_term=cc.concept_term,
                concept_kind=cc.concept_kind,
                concept_kind_label_tr=cc.concept_kind_label_tr,
                poi_support=cc.poi_support,
                weighted_support=cc.weighted_support,
                construction_types=list(cc.construction_types),
                distinct_construction_count=cc.distinct_construction_count,
                known_in_ontology=cc.known_in_ontology,
                status=cc.status,
                status_label_tr=cc.status_label_tr,
                example_pois=list(cc.example_pois),
                evidence=[
                    CrossConstructionEvidenceDebugDTO(
                        poi_text=ev.poi_text,
                        construction_type=ev.construction_type,
                        predicate_notation=ev.predicate_notation,
                        world_posterior=ev.world_posterior,
                        source_brackets=ev.source_brackets,
                    )
                    for ev in cc.evidence
                ],
                rationale_tr=cc.rationale_tr,
            )
            for cc in induction.cross_construction_concepts
        ],
        chain_brand_candidates=[
            ChainEntityCandidateDebugDTO(
                entity_text=ch.entity_text,
                exact_poi_count=ch.exact_poi_count,
                weighted_support=ch.weighted_support,
                min_chain_support=ch.min_chain_support,
                has_toponym_anchor=ch.has_toponym_anchor,
                toponym_anchor_text=ch.toponym_anchor_text,
                decomposed_generic_concepts=list(ch.decomposed_generic_concepts),
                status=ch.status,
                status_label_tr=ch.status_label_tr,
                example_pois=list(ch.example_pois),
                rationale_tr=ch.rationale_tr,
            )
            for ch in induction.chain_brand_candidates
        ],
    )


def get_semantics_corpus_sample(
    *,
    limit: int = 15,
    seed: int = 42,
) -> SemanticsCorpusSampleResponse:
    """Return a clean sample of real Turkish POI names from the local benchmark snapshot."""

    import json
    from pathlib import Path
    import random

    bounded = max(3, min(limit, 40))
    repo_root = Path(__file__).resolve().parents[3]
    sample_candidates = [
        repo_root / "data" / "interim" / "benchmark-gen-seed-2026-n-100" / "blind-sample-seed-2026-n-100-5ef5ef03.json",
        repo_root / "data" / "interim" / "benchmark" / "blind-sample-seed-2026-n-30-5ef5ef03.json",
    ]
    for path in sample_candidates:
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            raw_pois = payload.get("pois", []) if isinstance(payload, dict) else []
            names: list[str] = []
            seen: set[str] = set()
            for row in raw_pois:
                nm = str(row.get("name", "")).strip() if isinstance(row, dict) else ""
                if not nm or nm in seen or len(nm.split()) < 2 or len(nm) > 64:
                    continue
                seen.add(nm)
                names.append(nm)
            if names:
                rng = random.Random(seed)
                chosen = rng.sample(names, min(bounded, len(names)))
                return SemanticsCorpusSampleResponse(
                    source=path.name,
                    total_available=len(names),
                    samples=chosen,
                )
        except Exception:
            continue

    fallback = [
        "Hamsici Osman",
        "Lastikçi Fatih",
        "Hurdacı Hüseyin'in Mekanı",
        "Dr Behçet Uz Çocuk Hastanesi",
        "Prof. Dr. Ahmet Kaya Çocuk Hastanesi",
        "Yatağan devlet hastanesi karşısında medikal market",
        "Adliye karşısı avukatlık bürosu",
        "Belediye yanı oto yıkama",
        "Kemal'in Yeri",
        "Hasan'ın Yeri",
        "Döner ve İskender Salonu",
        "İş Bankası Müzesi",
    ]
    return SemanticsCorpusSampleResponse(
        source="curated-turkish-poi-fallback",
        total_available=len(fallback),
        samples=fallback[:bounded],
    )



# ---------------------------------------------------------------------------
# Stage 4: Evidence Descent, Cue-Grouped Noisy-OR & NMLNP Inspector
# ---------------------------------------------------------------------------

STOPPING_REASON_DEBUG_TR: dict[str, str] = {
    "reached_most_specific_concept": "En Özgül Yaprak Kavrama Ulaşıldı",
    "stopped_at_supported_ancestor": (
        "Alt Dallar Eşik Altında / Belirsiz — Desteklenen Üst Kategoride Güvenle Duruldu (NMLNP)"
    ),
    "semantic_fallback_match": "Anlamsal Geri Dönüş (Semantic Fallback) Eşleşmesi",
    "dynamic_corpus_specialist_subtype": "Derlem Uzmanlık Alt Türü",
    "unassigned": "Güvenli Çekinme (Abstain)",
}


class EvidenceDebugRequest(BaseModel):
    """Input payload for Stage 04 multi-source Noisy-OR fusion & NMLNP descent inspection."""

    text: str = Field(default="Hasan'ın Yeri", max_length=260)
    menu: str = Field(default="", max_length=800)
    reviews: str = Field(default="", max_length=800)
    website: str = Field(default="", max_length=260)
    brand: str = Field(default="", max_length=160)
    operator: str = Field(default="", max_length=180)
    enable_name: bool = True
    enable_menu: bool = True
    enable_reviews: bool = True
    enable_website: bool = True
    enable_brand: bool = True
    enable_operator: bool = True
    threshold_offset: float = Field(default=0.0, ge=-0.25, le=0.25)
    secondary_branch_ratio: float = Field(default=0.70, ge=0.30, le=1.0)
    sibling_ambiguity_ratio: float = Field(default=0.85, ge=0.50, le=0.99)
    softmax_temperature: float = Field(default=0.25, ge=0.05, le=1.50)
    include_legacy_comparison: bool = True


class ClauseWorldSummaryDebugDTO(BaseModel):
    clause_index: int
    clause_text: str
    start_token: int
    end_token: int
    used_relaxed_grammar: bool
    consensus_kind: str
    surviving_worlds_count: int
    named_venue_probability: float
    dominant_proper_name: str | None = None
    is_location_only: bool
    top_world_brackets: str
    top_world_gloss_tr: str
    subtype_chain: list[str] = Field(default_factory=list)
    clause_subtree_probs: dict[str, float] = Field(default_factory=dict)


class ChannelSignalDebugDTO(BaseModel):
    channel: str
    source: str
    matched_text: str
    raw_concept_id: str
    resolved_concept_id: str | None = None
    concept_path: list[str] = Field(default_factory=list)
    weight: float
    cue_group: str | None = None
    is_auxiliary: bool = False
    was_gated_out: bool = False
    reason: str


class CueGroupFusionDebugDTO(BaseModel):
    cue_group_key: str
    channel: str
    max_weight: float
    signal_count: int
    representative_text: str


class NodeNoisyOrDebugDTO(BaseModel):
    concept_id: str
    label: str
    depth: int
    category_path: list[str]
    p_name_direct: float
    p_name_subtree: float
    p_ext_direct: float
    p_ext_subtree: float
    combined_subtree_prob: float
    base_threshold: float
    effective_threshold: float
    passed_threshold: bool
    ext_cue_groups: list[CueGroupFusionDebugDTO] = Field(default_factory=list)
    formula_str: str


class SiblingCheckDebugDTO(BaseModel):
    concept_id: str
    label: str
    p_name_subtree: float
    p_ext_subtree: float
    combined_subtree_prob: float
    base_threshold: float
    effective_threshold: float
    passed_threshold: bool
    selected: bool
    is_conjunctive_peer: bool = False
    note_tr: str


class EvidenceDescentStepDebugDTO(BaseModel):
    depth: int
    concept_id: str
    label: str
    category_path: list[str]
    p_name_subtree: float
    p_ext_subtree: float
    combined_subtree_prob: float
    outcome: str
    outcome_label_tr: str
    margin_vs_runner_up: float | None = None
    children_evaluated: list[SiblingCheckDebugDTO] = Field(default_factory=list)


class DecisionSignalItemDebugDTO(BaseModel):
    field: str
    source: str | None = None
    matched_text: str
    concept_id: str
    weight: float
    reason: str


class EvidenceDecisionDebugDTO(BaseModel):
    category_id: str
    category_path: list[str]
    confidence: float
    stopping_reason: str
    stopping_reason_tr: str
    discovered_subtypes: list[str] = Field(default_factory=list)
    evidence: list[DecisionSignalItemDebugDTO] = Field(default_factory=list)


class LegacyComparisonDebugDTO(BaseModel):
    abstained: bool
    decisions: list[EvidenceDecisionDebugDTO] = Field(default_factory=list)
    agreement_status: Literal["identical", "refined_or_corrected", "diverged"]
    comparison_note_tr: str


class EvidenceDebugResponse(BaseModel):
    raw_text: str
    active_channels: list[str] = Field(default_factory=list)
    threshold_offset: float
    secondary_branch_ratio: float
    sibling_ambiguity_ratio: float
    softmax_temperature: float
    location_only_mass: float
    implicit_head_mass: float = 0.0
    unseen_specialty_mass: float
    unseen_specialty_terms: list[str] = Field(default_factory=list)
    discovered_subtypes: list[str] = Field(default_factory=list)
    gated_auxiliary_count: int
    abstained: bool
    abstain_reason_code: str
    abstain_explanation_tr: str
    clauses: list[ClauseWorldSummaryDebugDTO] = Field(default_factory=list)
    signals: list[ChannelSignalDebugDTO] = Field(default_factory=list)
    node_fusions: list[NodeNoisyOrDebugDTO] = Field(default_factory=list)
    root_checks: list[SiblingCheckDebugDTO] = Field(default_factory=list)
    descent_steps: list[EvidenceDescentStepDebugDTO] = Field(default_factory=list)
    decisions: list[EvidenceDecisionDebugDTO] = Field(default_factory=list)
    legacy_comparison: LegacyComparisonDebugDTO | None = None
    total_ms: float


def inspect_evidence_debug(payload: EvidenceDebugRequest) -> EvidenceDebugResponse:
    """Run live Stage-04 Noisy-OR evidence fusion & NMLNP descent over Stage-03 Semantic Worlds."""
    from poi_classifier.api.component_workbench import _build_poi
    from poi_classifier.api.phrase_analyzer import _get_inducer_without_morphosyntax
    from poi_classifier.hierarchy.layered_compositional_pipeline import (
        LayeredCompositionalPipeline,
    )

    t0 = perf_counter()
    shared_inducer = _get_inducer()
    specs = tuple(shared_inducer.specs_by_id.values())

    poi = _build_poi(
        name=payload.text if payload.enable_name else "",
        menu=payload.menu if payload.enable_menu else "",
        reviews=payload.reviews if payload.enable_reviews else "",
        website=payload.website if payload.enable_website else "",
        brand=payload.brand if payload.enable_brand else "",
        operator=payload.operator if payload.enable_operator else "",
        poi_id="debug-evidence-poi",
    )

    pipeline = LayeredCompositionalPipeline(
        specs=specs,
        secondary_branch_ratio=payload.secondary_branch_ratio,
        sibling_ambiguity_ratio=payload.sibling_ambiguity_ratio,
        threshold_offset=payload.threshold_offset,
        softmax_temperature=payload.softmax_temperature,
        use_external_observations=False,
        resolver=shared_inducer.morphosyntax,
    )
    # Reuse cached keyword/attribute helper so external observation extraction is instant
    pipeline._external_helper = _get_inducer_without_morphosyntax()

    analysis, _ = pipeline.analyze_and_classify_poi(
        poi,
        enable_name=payload.enable_name,
        threshold_offset=payload.threshold_offset,
        force_external_observations=True,
    )
    dt = analysis.descent_trace
    assert dt is not None

    decisions_dto = [
        EvidenceDecisionDebugDTO(
            category_id=dec.category_id,
            category_path=list(dec.category_path),
            confidence=dec.confidence,
            stopping_reason=dec.stopping_reason,
            stopping_reason_tr=STOPPING_REASON_DEBUG_TR.get(
                dec.stopping_reason, dec.stopping_reason
            ),
            discovered_subtypes=list(dt.discovered_subtypes),
            evidence=[
                DecisionSignalItemDebugDTO(
                    field=ev.field,
                    source=ev.source,
                    matched_text=ev.matched_text,
                    concept_id=ev.concept_id,
                    weight=round(ev.weight, 4),
                    reason=ev.reason,
                )
                for ev in dec.evidence
            ],
        )
        for dec in analysis.decisions
    ]

    legacy_dto: LegacyComparisonDebugDTO | None = None
    if payload.include_legacy_comparison:
        leg_decs = shared_inducer.classify_poi(poi)
        leg_dtos = [
            EvidenceDecisionDebugDTO(
                category_id=ld.category_id,
                category_path=list(ld.category_path),
                confidence=round(ld.confidence, 4),
                stopping_reason=ld.stopping_reason,
                stopping_reason_tr=STOPPING_REASON_DEBUG_TR.get(
                    ld.stopping_reason, ld.stopping_reason
                ),
                discovered_subtypes=[],
                evidence=[
                    DecisionSignalItemDebugDTO(
                        field=ev.field,
                        source=ev.source,
                        matched_text=ev.matched_text,
                        concept_id=ev.concept_id,
                        weight=round(ev.weight, 4),
                        reason=ev.reason,
                    )
                    for ev in ld.evidence[:5]
                ],
            )
            for ld in leg_decs
        ]
        new_cids = [d.category_id for d in analysis.decisions]
        old_cids = [d.category_id for d in leg_decs]
        if new_cids == old_cids:
            status: Literal["identical", "refined_or_corrected", "diverged"] = "identical"
            note = "Katmanlı Dünya + Noisy-OR motoru ile eski hibrit motor aynı kategori kararında uzlaştı."
        elif new_cids and old_cids and (
            new_cids[0].startswith(old_cids[0])
            or old_cids[0].startswith(new_cids[0])
            or new_cids[0].split(".")[0] == old_cids[0].split(".")[0]
        ):
            status = "refined_or_corrected"
            note = (
                f"Katmanlı motor Adım 03 anlamsal dünya marjinalleşmesiyle aynı üst alanda "
                f"daha kalibreli bir düğüm seçti ({' → '.join(decisions_dto[0].category_path)} "
                f"vs {' → '.join(leg_dtos[0].category_path)})."
            )
        else:
            status = "diverged"
            new_lbl = " → ".join(decisions_dto[0].category_path) if decisions_dto else "Çekinme (Abstain)"
            old_lbl = " → ".join(leg_dtos[0].category_path) if leg_dtos else "Çekinme (Abstain)"
            note = (
                f"İki motor ayrıştı: Katmanlı Dünya motoru '{new_lbl}', "
                f"eski hibrit motor '{old_lbl}' kararını üretti."
            )
        legacy_dto = LegacyComparisonDebugDTO(
            abstained=(len(leg_decs) == 0),
            decisions=leg_dtos,
            agreement_status=status,
            comparison_note_tr=note,
        )

    def _ser_sib(s: object) -> SiblingCheckDebugDTO:
        from poi_classifier.hierarchy.layered_compositional_pipeline import SiblingCheckTrace

        assert isinstance(s, SiblingCheckTrace)
        return SiblingCheckDebugDTO(
            concept_id=s.concept_id,
            label=s.label,
            p_name_subtree=s.p_name_subtree,
            p_ext_subtree=s.p_ext_subtree,
            combined_subtree_prob=s.combined_subtree_prob,
            base_threshold=s.base_threshold,
            effective_threshold=s.effective_threshold,
            passed_threshold=s.passed_threshold,
            selected=s.selected,
            is_conjunctive_peer=s.is_conjunctive_peer,
            note_tr=s.note_tr,
        )

    total_ms = round((perf_counter() - t0) * 1000.0, 2)
    return EvidenceDebugResponse(
        raw_text=payload.text,
        active_channels=list(dt.active_channels),
        threshold_offset=dt.threshold_offset,
        secondary_branch_ratio=dt.secondary_branch_ratio,
        sibling_ambiguity_ratio=dt.sibling_ambiguity_ratio,
        softmax_temperature=payload.softmax_temperature,
        location_only_mass=dt.location_only_mass,
        implicit_head_mass=dt.implicit_head_mass,
        unseen_specialty_mass=dt.unseen_specialty_mass,
        unseen_specialty_terms=list(dt.unseen_specialty_terms),
        discovered_subtypes=list(dt.discovered_subtypes),
        gated_auxiliary_count=dt.gated_auxiliary_count,
        abstained=dt.abstained,
        abstain_reason_code=dt.abstain_reason_code,
        abstain_explanation_tr=dt.abstain_explanation_tr,
        clauses=[
            ClauseWorldSummaryDebugDTO(
                clause_index=cl.clause_index,
                clause_text=cl.clause_text,
                start_token=cl.start_token,
                end_token=cl.end_token,
                used_relaxed_grammar=cl.used_relaxed_grammar,
                consensus_kind=cl.consensus_kind,
                surviving_worlds_count=cl.surviving_worlds_count,
                named_venue_probability=cl.named_venue_probability,
                dominant_proper_name=cl.dominant_proper_name,
                is_location_only=cl.is_location_only,
                top_world_brackets=cl.top_world_brackets,
                top_world_gloss_tr=cl.top_world_gloss_tr,
                subtype_chain=list(cl.subtype_chain),
                clause_subtree_probs=dict(cl.clause_subtree_probs),
            )
            for cl in dt.clauses
        ],
        signals=[
            ChannelSignalDebugDTO(
                channel=sg.channel,
                source=sg.source,
                matched_text=sg.matched_text,
                raw_concept_id=sg.raw_concept_id,
                resolved_concept_id=sg.resolved_concept_id,
                concept_path=list(sg.concept_path),
                weight=sg.weight,
                cue_group=sg.cue_group,
                is_auxiliary=sg.is_auxiliary,
                was_gated_out=sg.was_gated_out,
                reason=sg.reason,
            )
            for sg in dt.signals
        ],
        node_fusions=[
            NodeNoisyOrDebugDTO(
                concept_id=nf.concept_id,
                label=nf.label,
                depth=nf.depth,
                category_path=list(nf.category_path),
                p_name_direct=nf.p_name_direct,
                p_name_subtree=nf.p_name_subtree,
                p_ext_direct=nf.p_ext_direct,
                p_ext_subtree=nf.p_ext_subtree,
                combined_subtree_prob=nf.combined_subtree_prob,
                base_threshold=nf.base_threshold,
                effective_threshold=nf.effective_threshold,
                passed_threshold=nf.passed_threshold,
                ext_cue_groups=[
                    CueGroupFusionDebugDTO(
                        cue_group_key=cg.cue_group_key,
                        channel=cg.channel,
                        max_weight=cg.max_weight,
                        signal_count=cg.signal_count,
                        representative_text=cg.representative_text,
                    )
                    for cg in nf.ext_cue_groups
                ],
                formula_str=nf.formula_str,
            )
            for nf in dt.node_fusions
        ],
        root_checks=[_ser_sib(rc) for rc in dt.root_checks],
        descent_steps=[
            EvidenceDescentStepDebugDTO(
                depth=st.depth,
                concept_id=st.concept_id,
                label=st.label,
                category_path=list(st.category_path),
                p_name_subtree=st.p_name_subtree,
                p_ext_subtree=st.p_ext_subtree,
                combined_subtree_prob=st.combined_subtree_prob,
                outcome=st.outcome,
                outcome_label_tr=st.outcome_label_tr,
                margin_vs_runner_up=st.margin_vs_runner_up,
                children_evaluated=[_ser_sib(ch) for ch in st.children_evaluated],
            )
            for st in dt.descent_steps
        ],
        decisions=decisions_dto,
        legacy_comparison=legacy_dto,
        total_ms=total_ms,
    )
