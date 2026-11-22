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
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field

from poi_classifier.api.component_workbench import (
    HEAD_ROLE_LABELS_TR,
    SUFFIX_FUNCTION_LABELS_TR,
)
from poi_classifier.api.phrase_analyzer import _get_inducer
from poi_classifier.concept_extraction.phrase import TOKEN_PATTERN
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
    diagnose_suffix_phonology,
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
                econ_prior = math.exp(-economy_lambda * n_deriv)
                has_poss = any(a.function == "POSSESSIVE_3SG" for a in applied)
                has_agent = any(a.function == "AGENTIVE" for a in applied)

                eff_role: HeadRole = root.head_role
                if has_agent and eff_role == "DOMAIN_MODIFIER":
                    eff_role = "CONCRETE_HEAD"

                senses: tuple[SenseHypothesis | None, ...] = (
                    root.senses if root.senses else (None,)
                )
                for sense in senses:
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
