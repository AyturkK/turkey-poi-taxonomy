export interface MorphologyDebugRequest {
  text: string
  economy_lambda?: number
  enable_typo_recovery?: boolean
  typo_penalty?: number
  include_rejected_dfs?: boolean
  max_rejected_per_root?: number
  max_hypotheses_per_token?: number
}

export interface MorphologyDebugParams {
  economy_lambda: number
  enable_typo_recovery: boolean
  typo_penalty: number
  include_rejected_dfs: boolean
  max_rejected_per_root: number
  max_hypotheses_per_token: number
}

export interface LexiconStatsDebug {
  total_unique_surfaces: number
  typo_candidate_roots_count: number
  suffix_inventory_size: number
  loanword_map_size: number
}

export interface StageTimings {
  tokenization_ms: number
  layer0_ms: number
  layer1_ms: number
  layer2_ms: number
  layer4_ms: number
  total_ms: number
}

export interface ClauseSpanDebug {
  clause_index: number
  start_token: number
  end_token: number
  raw_clause_text: string
  token_count: number
}

export interface RootSenseDebug {
  sense_id: string
  label: string
  concept_id: string | null
  prior: number
  required_pos: string
  context_boost_keywords: string[]
}

export interface Layer0PrefixDebug {
  matched_prefix: string
  remaining_tail: string
  match_source: 'exact_trie' | 'ascii_fallback_trie'
  root_surface: string
  lemma: string
  pos: string
  head_role: string
  head_role_label_tr: string
  used_bound_allomorph: boolean
  bound_allomorphs: string[]
  harmony_stem: string
  bound_kind: string
  inverse_harmony: boolean
  allow_voicing: boolean | null
  allow_vowel_drop: boolean | null
  allow_doubling: boolean
  senses: RootSenseDebug[]
  status:
    | 'accepted_for_dfs'
    | 'exact_full_match'
    | 'skipped_bound_without_tail'
    | 'skipped_abbreviation_with_tail'
  status_reason_tr: string
}

export interface SurfaceSuffixDebug {
  surface: string
  canonical: string
  harmony_type: string
  buffer_consonant: string | null
  requires_vowel_final_stem: boolean
  subject_to_consonant_assimilation: boolean
  requires_preceding_possessive_surface: boolean
  is_bound_suffix: boolean
}

export interface Layer1AcceptedSegDebug {
  chain: string
  lemma: string
  matched_root_surface: string
  harmony_stem: string
  used_bound_allomorph: boolean
  bound_kind: string
  candidate_pos_list: string[]
  suffixes: SurfaceSuffixDebug[]
}

export interface Layer1RejectedAttempt {
  depth: number
  current_stem: string
  remaining_tail: string
  prefix_chain: string[]
  attempted_suffix_surface: string
  attempted_suffix_canonical: string
  rule_code: string
  rule_label_tr: string
  explanation_tr: string
  stem_last_vowel: string | null
  suffix_first_vowel: string | null
  expected_harmony_vowels: string[]
  prev_bound_kind: string
  prev_was_possessive_surface: boolean
}

export interface Layer1RootDfsTrace {
  lemma: string
  matched_prefix: string
  harmony_stem: string
  tail: string
  used_bound_allomorph: boolean
  bound_kind: string
  allow_standard_harmony: boolean
  allow_inverse_harmony: boolean
  candidate_pos_list: string[]
  accepted_chain_count: number
  nodes_visited: number
  phonology_checks: number
  dead_end_count: number
  rejected_phonology_count: number
  truncated_rejections: boolean
  rejected_attempts: Layer1RejectedAttempt[]
}

export interface Layer1DfsDebug {
  ascii_relaxed: boolean
  max_suffixes: number
  total_nodes_visited: number
  total_phonology_checks: number
  total_phonology_rejections: number
  total_dead_ends: number
  rejection_counts_by_rule: Record<string, number>
  accepted_segmentations: Layer1AcceptedSegDebug[]
  dfs_root_traces: Layer1RootDfsTrace[]
}

export interface Layer2TransitionStep {
  step_index: number
  suffix_surface: string
  suffix_canonical: string
  function: string
  function_label_tr: string
  is_derivational: boolean
  input_pos: string
  attaches_to_pos: string[]
  pos_compatible: boolean
  pos_penalty_mult: number
  resulting_pos: string
  pronominal_n_checked: boolean
  pronominal_n_ok: boolean
  pronominal_n_mult: number
  prev_function: string | null
  transition_prob: number
  transition_rule_code: string
  transition_rule_label_tr: string
  function_prior: number
  cumulative_morph_prob: number
}

export interface Layer2HypothesisDebug {
  rank: number
  chain: string
  annotated_chain: string
  lemma: string
  matched_root_surface: string
  root_pos: string
  effective_pos: string
  root_head_role: string
  effective_head_role: string
  effective_head_role_label_tr: string
  transitions: Layer2TransitionStep[]
  morphotactic_prob: number
  n_derivational_suffixes: number
  economy_prior: number
  sense_id: string | null
  sense_label: string | null
  concept_id: string | null
  sense_base_prior: number
  sense_pos_mismatch_applied: boolean
  sense_prior: number
  func_prior_product: number
  head_role_prior: number
  raw_score: number
  combined_word_prob: number
  passes_valid_morph_cutoff: boolean
  has_possessive_3sg: boolean
  has_agentive: boolean
  is_typo_corrected: boolean
  typo_source_candidate: string | null
  typo_penalty_applied: number | null
  formula_string: string
}

export interface Layer2AuditDebug {
  economy_lambda: number
  total_hypotheses_generated: number
  returned_hypotheses_count: number
  raw_score_normalizer_sum: number
  direct_valid_mass: number
  valid_mass_threshold: number
  valid_morph_prob_cutoff: number
  hypotheses: Layer2HypothesisDebug[]
}

export interface Layer4CandidateDebug {
  modified_word: string
  matched_root_surface: string
  tail: string
  match_kind: string
  match_kind_label_tr: string
  priority: number
  recovered_valid_hypotheses_count: number
  best_recovered_chain: string | null
  best_recovered_prob: number | null
}

export interface Layer4AuditDebug {
  enabled: boolean
  typo_penalty: number
  direct_valid_mass: number
  threshold: number
  needs_fallback: boolean
  triggered: boolean
  decision_code:
    | 'fast_path_skipped'
    | 'disabled_by_param'
    | 'skipped_numeric_or_empty'
    | 'recovered'
    | 'no_plausible_candidate'
  decision_explanation_tr: string
  loanword_hit: string | null
  candidates: Layer4CandidateDebug[]
  final_hypotheses: Layer2HypothesisDebug[]
}

export interface TokenMorphologyDebug {
  token_index: number
  clause_index: number
  raw_token: string
  char_start: number
  char_end: number
  normalized: string
  ascii_folded: string
  normalization_changed: boolean
  has_turkish_diacritics: boolean
  is_pure_ascii: boolean
  ascii_relaxed_mode: boolean
  is_numeric: boolean
  is_abbreviation_lemma: boolean
  is_known_toponym: boolean
  is_honorific_title: boolean
  status: 'resolved_direct' | 'resolved_typo' | 'unresolved_oov' | 'numeric'
  top_chain: string | null
  top_lemma: string | null
  top_pos: string | null
  top_head_role: string | null
  top_prob: number | null
  top_concept_id: string | null
  layer0_hit_count: number
  layer1_accepted_count: number
  layer1_rejected_count: number
  layer2_hypothesis_count: number
  layer4_triggered: boolean
  timings_ms: StageTimings
  layer0_hits: Layer0PrefixDebug[]
  layer1: Layer1DfsDebug
  layer2: Layer2AuditDebug
  layer4: Layer4AuditDebug
}

export interface MorphologyDebugResponse {
  raw_text: string
  normalized_text: string
  hard_separators_found: string[]
  clause_spans: ClauseSpanDebug[]
  parameters: MorphologyDebugParams
  lexicon_stats: LexiconStatsDebug
  timings_ms: StageTimings
  tokens: TokenMorphologyDebug[]
}

export async function runMorphologyDebug(
  payload: MorphologyDebugRequest,
  signal?: AbortSignal,
): Promise<MorphologyDebugResponse> {
  const response = await fetch('/api/debug/morphology', {
    method: 'POST',
    cache: 'no-store',
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
    signal,
  })
  if (!response.ok) {
    throw new Error(`Debug API hatası (HTTP ${response.status})`)
  }
  return (await response.json()) as MorphologyDebugResponse
}
