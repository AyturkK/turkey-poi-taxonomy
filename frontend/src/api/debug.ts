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

async function postDebugJson<T>(
  url: string,
  payload: unknown,
  externalSignal?: AbortSignal,
  timeoutMs = 15_000,
): Promise<T> {
  const controller = new AbortController()
  let timedOut = false
  const timer = window.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)

  const onExternalAbort = () => controller.abort()
  if (externalSignal) {
    if (externalSignal.aborted) {
      window.clearTimeout(timer)
      controller.abort()
    } else {
      externalSignal.addEventListener('abort', onExternalAbort, { once: true })
    }
  }

  try {
    const response = await fetch(url, {
      method: 'POST',
      cache: 'no-store',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
      signal: controller.signal,
    })
    if (!response.ok) {
      throw new Error(`Debug API hatası (HTTP ${response.status}) — ${url}`)
    }
    return (await response.json()) as T
  } catch (err) {
    if (timedOut) {
      throw new Error(
        `Backend sunucusu (127.0.0.1:8000) ${Math.round(timeoutMs / 1000)} sn içinde yanıt vermedi (${url}). ` +
          'Lütfen arka planda çakışan eski uvicorn süreçlerini veya sunucu durumunu kontrol edin.',
      )
    }
    throw err
  } finally {
    window.clearTimeout(timer)
    if (externalSignal) {
      externalSignal.removeEventListener('abort', onExternalAbort)
    }
  }
}

export function runMorphologyDebug(
  payload: MorphologyDebugRequest,
  signal?: AbortSignal,
): Promise<MorphologyDebugResponse> {
  return postDebugJson<MorphologyDebugResponse>('/api/debug/morphology', payload, signal)
}

// ---------------------------------------------------------------------------
// Stage 2: CYK Syntax Chart & Atomic Unit Debug (Layer 3A)
// ---------------------------------------------------------------------------

export type CYKGrammarMode = 'auto' | 'strict' | 'relaxed'

export interface CYKDebugRequest {
  text: string
  grammar_mode?: CYKGrammarMode
  clause_index?: number | null
  max_trees_per_cell?: number
  max_total_trees?: number
  include_rejected_combinations?: boolean
  max_rejected_per_cell?: number
}

export interface CYKDebugTimings {
  morphology_ms: number
  atomic_units_ms: number
  strict_cyk_ms: number
  relaxed_cyk_ms: number
  total_ms: number
}

export interface CYKClauseOption {
  clause_index: number
  start_token: number
  end_token: number
  raw_clause_text: string
  token_count: number
  is_selected: boolean
}

export interface LeafCategoryEvidence {
  source:
    | 'closed_class_conj'
    | 'closed_class_ile'
    | 'spatial_relator_rule'
    | 'layer2_hypothesis'
    | 'clause_initial_law'
    | 'oov_bare_fallback'
  annotated_chain: string | null
  morphotactic_prob: number | null
  combined_word_prob: number | null
  effective_pos: string | null
  applied_functions: string[]
  assigned_category: string | null
  status: 'licensed' | 'skipped_low_prob' | 'skipped_no_rule'
  reason_tr: string
}

export interface AtomicUnitDebug {
  unit_index: number
  start_token: number
  end_token: number
  raw_text: string
  fusion_kind:
    | 'standard_token'
    | 'titled_person_span'
    | 'proper_acronym_span'
    | 'apostrophe_genitive_fusion'
  fusion_reason_tr: string
  is_clause_initial: boolean
  is_adjective_only: boolean
  is_atomic_entity: boolean
  is_numeral: boolean
  categories: string[]
  lexical_rules: string[]
  evidence: LeafCategoryEvidence[]
}

export interface CYKDerivationDebug {
  category: string
  rule: string
  rule_label_tr: string
  brackets: string
  structural_prior: number
  rule_prior: number
  split: number | null
  left_category: string | null
  left_text: string | null
  left_prior: number | null
  right_category: string | null
  right_text: string | null
  right_prior: number | null
  is_colloquial_fallback: boolean
  is_num_adj_modifier: boolean
  status: 'kept' | 'beam_pruned'
  supporting_chains: string[]
  formula_string: string
}

export interface CYKCellCategoryDebug {
  category: string
  category_label_tr: string
  kept_count: number
  beam_pruned_count: number
  duplicate_bracket_count: number
  derivations: CYKDerivationDebug[]
}

export interface CYKRejectedComboDebug {
  split: number
  left_category: string
  left_text: string
  right_category: string
  right_text: string
  reason_code: 'no_cfg_rule' | 'adjective_head_guard' | 'duplicate_bracket'
  reason_label_tr: string
  explanation_tr: string
  available_in_relaxed: boolean
  relaxed_rule: string | null
}

export interface CYKCellDebug {
  i: number
  j: number
  span_len: number
  span_text: string
  total_kept_trees: number
  total_beam_pruned: number
  total_rejected_combos: number
  truncated_rejections: boolean
  categories: CYKCellCategoryDebug[]
  rejected_combinations: CYKRejectedComboDebug[]
}

export interface CYKRootPriorityStep {
  tier: number
  categories: string[]
  available_count: number
  selected: boolean
  reason_tr: string
}

export interface SyntaxTreeNodeDebug {
  category: string
  category_label_tr: string
  rule: string
  rule_label_tr: string
  start_token: number
  end_token: number
  raw_text: string
  structural_prior: number
  is_colloquial_fallback: boolean
  supporting_chains: string[]
  left: SyntaxTreeNodeDebug | null
  right: SyntaxTreeNodeDebug | null
}

export interface CYKCompleteTreeDebug {
  rank: number
  brackets: string
  root_category: string
  root_category_label_tr: string
  root_rule: string
  root_rule_label_tr: string
  structural_prior: number
  is_colloquial_fallback: boolean
  tree: SyntaxTreeNodeDebug
}

export interface CYKDebugResponse {
  raw_text: string
  grammar_mode_requested: CYKGrammarMode
  active_grammar_used: 'strict' | 'relaxed'
  used_relaxed_fallback: boolean
  clause_options: CYKClauseOption[]
  selected_clause_index: number
  selected_clause_text: string
  peeled_tail_tokens: string[]
  effective_beam_width: number
  truncated_long_span: boolean
  strict_root_count: number
  relaxed_root_count: number
  total_chart_cells: number
  populated_chart_cells: number
  total_derivations_kept: number
  total_beam_pruned: number
  total_rejected_combos: number
  rejected_counts_by_reason: Record<string, number>
  rule_firing_counts: Record<string, number>
  timings_ms: CYKDebugTimings
  atomic_units: AtomicUnitDebug[]
  chart_cells: CYKCellDebug[]
  root_priority_trace: CYKRootPriorityStep[]
  complete_trees: CYKCompleteTreeDebug[]
}

export function runCYKDebug(
  payload: CYKDebugRequest,
  signal?: AbortSignal,
): Promise<CYKDebugResponse> {
  return postDebugJson<CYKDebugResponse>('/api/debug/cyk', payload, signal)
}

// ---------------------------------------------------------------------------
// Stage 3: Compositional Semantics Tree & N-Best Distribution (Layer 3B)
// ---------------------------------------------------------------------------

export interface SemanticsDebugRequest {
  text: string
  grammar_mode?: CYKGrammarMode
  clause_index?: number | null
  max_candidate_trees?: number
  softmax_temperature?: number
}

export interface SemanticsDebugTimings {
  morphology_ms: number
  cyk_ms: number
  semantics_eval_ms: number
  total_ms: number
}

export interface TokenProvenanceAndWSD {
  token_index: number
  raw_token: string
  normalized: string
  is_typo_corrected: boolean
  typo_original_surface: string | null
  layer2_hypothesis_count: number
  layer2_competing_chains: string[]
  cyk_assigned_categories: string[]
  raw_top_chain: string | null
  raw_top_head_role: string | null
  raw_top_sense_label: string | null
  raw_top_concept_id: string | null
  raw_top_prob: number | null
  cond_top_head_role: string | null
  cond_top_sense_label: string | null
  cond_top_concept_id: string | null
  cond_top_prob: number | null
  wsd_shifted: boolean
  is_honorific_title: boolean
  is_titled_person_member: boolean
  is_toponym: boolean
  final_phrase_role: string
  final_role_multiplier: number
  final_role_reason: string
}

export interface DecisionFactorDebug {
  source_layer: 'L1_L2_MORPH' | 'L3A_CYK' | 'L3B_OPERATOR' | 'L3B_COHESION' | 'L4_TYPO'
  kind: string
  delta: number
  span_text: string
  explanation_tr: string
}

export interface ExtractedSubtreePatternDebug {
  start_token: number
  end_token: number
  raw_text: string
  cyk_rule: string
  cyk_rule_label_tr: string
  cyk_category: string
  is_root: boolean
  parent_rule: string | null
  left_text: string
  right_text: string
  exact_signature: string
  canonical_pattern: string
  peeled_boundary_case: string | null
  operator: string
  operator_label_tr: string
  left_semantic_role_tr: string
  right_semantic_role_tr: string
  semantic_role_tr: string
  concept_ids: string[]
  head_lemma: string | null
  head_surface: string | null
  depth: number
}

export interface UpstreamLayerHandoff {
  token_count: number
  ambiguous_morph_token_count: number
  oov_token_count: number
  typo_corrected_token_count: number
  cyk_atomic_unit_count: number
  cyk_strict_tree_count: number
  cyk_total_trees_received: number
  used_relaxed_grammar: boolean
  handoff_note_tr: string
}

export interface SemanticTreeNodeDebug {
  category: string
  rule: string
  rule_label_tr: string
  start_token: number
  end_token: number
  raw_text: string
  operator: string
  operator_label_tr: string
  head_lemma: string | null
  head_behavior: string
  semantic_role_label_tr: string
  concept_ids: string[]
  suppressed_default_cid: string | null
  is_complete_venue: boolean
  is_location_only: boolean
  structural_prior: number
  local_bonus: number
  cumulative_bonus: number
  step_explanation: string
  supporting_chains: string[]
  left: SemanticTreeNodeDebug | null
  right: SemanticTreeNodeDebug | null
}

export interface SubjectEntityDebug {
  start_token: number
  end_token: number
  raw_text: string
  head_token_index: number | null
  head_lemma: string | null
  head_behavior: string
  composed_concept_ids: string[]
  suppressed_default_concept_id: string | null
  specializing_modifier_index: number | null
  specializing_modifier_lemma: string | null
  coordinated_modifier_indices: number[]
  composition_operator: string
  composition_operator_label_tr: string
  explanation: string
}

export interface SpatialAdjunctDebug {
  start_token: number
  end_token: number
  raw_text: string
  landmark_text: string
  landmark_concept_id: string | null
  relation_lemma: string
  relation_surface: string
  relator_token_index: number | null
}

export interface InstrumentalAdjunctDebug {
  start_token: number
  end_token: number
  raw_text: string
  instrument_text: string
}

export interface CoordinatedPairDebug {
  left_token_index: number
  right_token_index: number
  left_lemma: string
  right_lemma: string
  head_token_index: number
  head_lemma: string
  connector_surface: string
}

export interface TokenRoleOverrideDebug {
  token_index: number
  raw_token: string
  phrase_role: string
  role_weight_multiplier: number
  role_explanation: string
}

export interface LeafMorphAssignmentDebug {
  token_index: number
  raw_token: string
  annotated_chain: string
  lemma: string
  effective_pos: string
  effective_head_role: string
  has_agentive: boolean
  has_possessive_3sg: boolean
  concept_id: string | null
  word_prob: number
  is_alternative_reading: boolean
}

export interface SemanticSlotDebug {
  start_token: number
  end_token: number
  raw_text: string
  slot_kind: string
  slot_label_tr: string
  plausibility_note_tr: string
}

export interface CascadeStageNoteDebug {
  stage:
    | 'STAGE_1_LOGICAL_GATE'
    | 'STAGE_2_COMPOSITIONAL_ROLES'
    | 'STAGE_3_LEXICAL_CONCEPTUAL'
    | 'STAGE_4_PROBABILISTIC_RANKING'
  rule_code: string
  delta: number
  is_elimination: boolean
  span_text: string
  explanation_tr: string
}

export interface EliminatedSemanticCandidateDebug {
  brackets: string
  root_category: string
  root_rule: string
  structural_prior: number
  elimination_stage: 'STAGE_1_LOGICAL_GATE'
  elimination_rule_code: string
  elimination_rule_label_tr: string
  elimination_reason_tr: string
  offending_span: string
  semantic_slots: SemanticSlotDebug[]
}

export interface SemanticReadingGroupDebug {
  group_rank: number
  slot_summary_tr: string
  semantic_slots: SemanticSlotDebug[]
  combined_posterior_prob: number
  tree_count: number
  best_candidate_rank: number
  best_brackets: string
  plausibility_tier: 'high' | 'medium' | 'low_rare'
  composed_concept_ids: string[]
  discovery_candidates: string[]
}

export interface CascadeFunnelSummaryDebug {
  total_input_candidates: number
  stage1_eliminated_count: number
  stage1_surviving_count: number
  stage1_fallback_bypassed: boolean
  elimination_counts_by_rule: Record<string, number>
  distinct_semantic_readings_count: number
  high_plausibility_count: number
  medium_plausibility_count: number
  low_rare_plausibility_count: number
}

export interface SemanticCandidateDebug {
  rank: number
  is_winner: boolean
  brackets: string
  root_category: string
  root_rule: string
  root_rule_label_tr: string
  semantic_pattern_tr: string
  slot_summary_tr: string
  plausibility_tier: 'high' | 'medium' | 'low_rare'
  domain_root: string
  domain_root_label_tr: string
  structural_prior: number
  semantic_bonus: number
  entity_cohesion_bonus: number
  conceptual_plausibility_bonus: number
  morph_prior_adjustment: number
  lexical_grounding_bonus: number
  total_score: number
  posterior_prob: number
  is_location_only_reference: boolean
  is_colloquial_fallback: boolean
  decision_verdict_tr: string
  decision_factors: DecisionFactorDebug[]
  semantic_slots: SemanticSlotDebug[]
  cascade_notes: CascadeStageNoteDebug[]
  leaf_morph_assignments: LeafMorphAssignmentDebug[]
  grammatical_subtrees: ExtractedSubtreePatternDebug[]
  composed_concept_ids: string[]
  discovery_candidates: string[]
  cohesion_notes: string[]
  composition_trace: string[]
  subject_entities: SubjectEntityDebug[]
  spatial_adjuncts: SpatialAdjunctDebug[]
  instrumental_adjuncts: InstrumentalAdjunctDebug[]
  coordinated_pairs: CoordinatedPairDebug[]
  token_role_overrides: TokenRoleOverrideDebug[]
  semantic_tree: SemanticTreeNodeDebug
}

export interface LogicalPredicateDebug {
  predicate: string
  args: string[]
  negated: boolean
  notation: string
  explanation_tr: string
}

export interface PropagatedTraitDebug {
  axis: string
  axis_label_tr: string
  value: number
  source_span: string
  source_role: string
  transmission_alpha: number
  explanation_tr: string
}

export interface VenueHypothesisDebug {
  concept_id: string
  label_tr: string
  probability: number
  prior_prob: number
  compatibility_delta: number
  is_dynamic_specialization: boolean
  rationale_tr: string
}

export interface WorldFactorDebug {
  factor_code: string
  delta: number
  explanation_tr: string
}

export interface EliminatedSemanticWorldDebug {
  world_label_tr: string
  source_brackets: string
  branch_kind: string
  rule_code: string
  reason_tr: string
}

export interface SemanticWorldDebug {
  world_rank: number
  world_id: string
  source_candidate_rank: number
  source_brackets: string
  source_root_rule: string
  branch_kind: string
  branch_label_tr: string
  has_proper_name: boolean
  proper_name_text: string | null
  owner_entity_text: string | null
  specializing_subject: string | null
  head_label_tr: string
  construction_prior_id: string | null
  construction_sample_n: number
  predicates: LogicalPredicateDebug[]
  propagated_traits: PropagatedTraitDebug[]
  venue_distribution: VenueHypothesisDebug[]
  factors: WorldFactorDebug[]
  world_log_score: number
  world_posterior: number
  gloss_tr: string
  plausibility_tier: 'high' | 'medium' | 'low_rare'
  semantic_schema_signature?: string
}

export interface MarginalizedSemanticInferenceDebug {
  total_worlds_generated: number
  eliminated_worlds_count: number
  surviving_worlds_count: number
  named_venue_probability: number
  unnamed_venue_probability: number
  dominant_proper_name: string | null
  marginalized_venues: VenueHypothesisDebug[]
  worlds: SemanticWorldDebug[]
  eliminated_worlds: EliminatedSemanticWorldDebug[]
  consensus_kind:
    | 'reinforcing_consensus'
    | 'competing_worlds'
    | 'single_dominant'
    | 'location_only'
  consensus_summary_tr: string
  executive_interpretation_tr: string
}

export interface SemanticsDebugResponse {
  raw_text: string
  grammar_mode_requested: CYKGrammarMode
  active_grammar_used: 'strict' | 'relaxed'
  used_relaxed_fallback: boolean
  softmax_temperature: number
  clause_options: CYKClauseOption[]
  selected_clause_index: number
  selected_clause_text: string
  peeled_tail_tokens: string[]
  has_typo_corrected_tokens: boolean
  wsd_shifted_count: number
  total_cyk_trees_evaluated: number
  operator_counts_winner: Record<string, number>
  upstream_summary: UpstreamLayerHandoff
  cascade_summary: CascadeFunnelSummaryDebug
  semantic_reading_groups: SemanticReadingGroupDebug[]
  eliminated_candidates: EliminatedSemanticCandidateDebug[]
  world_inference?: MarginalizedSemanticInferenceDebug | null
  timings_ms: SemanticsDebugTimings
  token_provenance_and_wsd: TokenProvenanceAndWSD[]
  candidates: SemanticCandidateDebug[]
}

export function runSemanticsDebug(
  payload: SemanticsDebugRequest,
  signal?: AbortSignal,
): Promise<SemanticsDebugResponse> {
  return postDebugJson<SemanticsDebugResponse>('/api/debug/semantics', payload, signal)
}

// ---------------------------------------------------------------------------
// Stage 3 Batch: Multi-POI Pattern Induction & Semantic Specialization
// ---------------------------------------------------------------------------

export interface SemanticsBatchDebugRequest {
  texts: string[]
  grammar_mode?: CYKGrammarMode
  max_candidate_trees?: number
  softmax_temperature?: number
  min_pattern_support?: number
  min_chain_support?: number
}

export interface BatchPOISummary {
  poi_index: number
  raw_text: string
  selected_clause_text: string
  active_grammar_used: 'strict' | 'relaxed'
  used_relaxed_fallback: boolean
  has_typo_corrected_tokens: boolean
  candidate_count: number
  winner_brackets: string | null
  winner_posterior: number
  winner_semantic_pattern_tr: string
  winner_domain_root: string
  winner_domain_root_label_tr: string
  winner_concept_ids: string[]
  is_location_only_reference: boolean
  extracted_grammatical_patterns: string[]
  discovery_candidates: string[]
  world_count?: number
  consensus_kind?: string
  executive_interpretation_tr?: string
  top_world_schema?: string
}

export interface GrammaticalPatternInstanceDebug {
  poi_index: number
  poi_text: string
  matched_span: string
  left_text: string
  right_text: string
  exact_signature: string
  cyk_rule: string
  cyk_rule_label_tr: string
  is_root: boolean
  parent_rule: string | null
  peeled_boundary_case: string | null
  candidate_rank: number
  candidate_posterior: number
  operator: string
  operator_label_tr: string
  left_semantic_role_tr: string
  right_semantic_role_tr: string
  domain_root: string
  domain_root_label_tr: string
  concept_id: string | null
  concept_label_tr: string | null
  head_surface: string | null
  head_lemma: string | null
}

export interface SemanticSpecializationGroupDebug {
  domain_root: string
  domain_root_label_tr: string
  concept_ids: string[]
  concept_labels_tr: string[]
  poi_count: number
  weighted_support: number
  example_spans: string[]
  example_pois: string[]
  head_terms: string[]
}

export interface InductiveConceptProposalDebug {
  candidate_term: string
  source_poi: string
  matched_span: string
  shared_grammatical_pattern: string
  induced_semantic_frame_tr: string
  inferred_role_tr: string
  anchor_examples: string[]
  anchor_domains: string[]
  confidence: number
  rationale_tr: string
}

export interface MinedGrammaticalPatternDebug {
  pattern_id: string
  canonical_pattern: string
  is_structurally_marked: boolean
  exact_variants: string[]
  cyk_rules: string[]
  poi_support: number
  weighted_support: number
  root_match_count: number
  nested_match_count: number
  induced_semantic_frame_tr: string
  dominant_operators: string[]
  unique_domain_count: number
  semantic_divergence_entropy: number
  semantic_specialization_summary_tr: string
  specializations: SemanticSpecializationGroupDebug[]
  instances: GrammaticalPatternInstanceDebug[]
  inductive_proposals: InductiveConceptProposalDebug[]
}

export interface WeightedConceptEmergenceDebug {
  concept_text: string
  raw_poi_count: number
  winner_poi_count: number
  alt_only_poi_count: number
  weighted_support: number
  max_posterior: number
  status: 'strong_recurring' | 'emerging_candidate' | 'low_prob_alternative'
  status_label_tr: string
  example_pois: string[]
  source_brackets: string[]
}

export interface SemanticWorldPatternInstanceDebug {
  poi_index: number
  poi_text: string
  world_rank: number
  world_posterior: number
  branch_kind: string
  source_brackets: string
  gloss_tr: string
  predicates: string[]
}

export interface MinedSemanticWorldPatternDebug {
  schema_id: string
  schema_signature: string
  poi_support: number
  weighted_support: number
  branch_kinds: string[]
  dominant_predicates: string[]
  dominant_venues: string[]
  summary_tr: string
  instances: SemanticWorldPatternInstanceDebug[]
}

export interface AnchoredSlotMotifDebug {
  motif_id: string
  motif_key: string
  slot_position: 'PREFIX_MODIFIER' | 'HEAD_CARRIER' | 'TITLE_PREFIX'
  slot_position_label_tr: string
  lexical_anchor: string
  poi_support: number
  weighted_support: number
  status: 'recurring_motif' | 'observing'
  status_label_tr: string
  example_spans: string[]
  example_pois: string[]
  rationale_tr: string
}

export interface CrossConstructionEvidenceDebug {
  poi_text: string
  construction_type: string
  predicate_notation: string
  world_posterior: number
  source_brackets: string
}

export interface CrossConstructionConceptDebug {
  concept_term: string
  concept_kind: 'PRODUCT_OR_DOMAIN' | 'OCCUPATION_SPECIALTY' | 'COMPOUND_CONCEPT'
  concept_kind_label_tr: string
  poi_support: number
  weighted_support: number
  construction_types: string[]
  distinct_construction_count: number
  known_in_ontology: boolean
  status: 'cross_construction_verified' | 'recurring_concept' | 'emerging_single'
  status_label_tr: string
  example_pois: string[]
  evidence: CrossConstructionEvidenceDebug[]
  rationale_tr: string
}

export interface ChainEntityCandidateDebug {
  entity_text: string
  exact_poi_count: number
  weighted_support: number
  min_chain_support: number
  has_toponym_anchor: boolean
  toponym_anchor_text: string | null
  decomposed_generic_concepts: string[]
  status:
    | 'chain_brand_candidate'
    | 'small_multi_branch_observing'
    | 'localized_instance_suppressed'
    | 'singleton_named_suppressed'
  status_label_tr: string
  example_pois: string[]
  rationale_tr: string
}

export interface SemanticsBatchDebugResponse {
  total_pois: number
  parsed_pois: number
  total_candidate_trees_evaluated: number
  total_subtrees_extracted: number
  recurring_pattern_count: number
  min_pattern_support: number
  min_chain_support?: number
  grammar_mode_requested: CYKGrammarMode
  softmax_temperature: number
  total_ms: number
  poi_summaries: BatchPOISummary[]
  grammatical_patterns: MinedGrammaticalPatternDebug[]
  inductive_proposals: InductiveConceptProposalDebug[]
  weighted_concept_emergence: WeightedConceptEmergenceDebug[]
  total_semantic_worlds_scanned?: number
  world_schema_patterns?: MinedSemanticWorldPatternDebug[]
  anchored_slot_motifs?: AnchoredSlotMotifDebug[]
  cross_construction_concepts?: CrossConstructionConceptDebug[]
  chain_brand_candidates?: ChainEntityCandidateDebug[]
}

export interface SemanticsCorpusSampleResponse {
  source: string
  total_available: number
  samples: string[]
}

export function runSemanticsBatchDebug(
  payload: SemanticsBatchDebugRequest,
  signal?: AbortSignal,
): Promise<SemanticsBatchDebugResponse> {
  return postDebugJson<SemanticsBatchDebugResponse>(
    '/api/debug/semantics/batch',
    payload,
    signal,
    25_000,
  )
}

export async function fetchSemanticsCorpusSample(
  limit = 15,
  seed = 42,
): Promise<SemanticsCorpusSampleResponse> {
  const resp = await fetch(
    `/api/debug/semantics/corpus-sample?limit=${encodeURIComponent(limit)}&seed=${encodeURIComponent(seed)}`,
    { cache: 'no-store' },
  )
  if (!resp.ok) {
    throw new Error(`Derlem örneği yüklenemedi (HTTP ${resp.status})`)
  }
  return (await resp.json()) as SemanticsCorpusSampleResponse
}


// ---------------------------------------------------------------------------
// Stage 4: Evidence Descent, Cue-Grouped Noisy-OR & NMLNP Inspector
// ---------------------------------------------------------------------------

export interface EvidenceDebugRequest {
  text: string
  menu?: string
  reviews?: string
  website?: string
  brand?: string
  operator?: string
  enable_name?: boolean
  enable_menu?: boolean
  enable_reviews?: boolean
  enable_website?: boolean
  enable_brand?: boolean
  enable_operator?: boolean
  threshold_offset?: number
  secondary_branch_ratio?: number
  sibling_ambiguity_ratio?: number
  softmax_temperature?: number
  include_legacy_comparison?: boolean
}

export interface ClauseWorldSummaryDebug {
  clause_index: number
  clause_text: string
  start_token: number
  end_token: number
  used_relaxed_grammar: boolean
  consensus_kind: string
  surviving_worlds_count: number
  named_venue_probability: number
  dominant_proper_name: string | null
  is_location_only: boolean
  top_world_brackets: string
  top_world_gloss_tr: string
  subtype_chain: string[]
  clause_subtree_probs: Record<string, number>
}

export interface ChannelSignalDebug {
  channel: string
  source: string
  matched_text: string
  raw_concept_id: string
  resolved_concept_id: string | null
  concept_path: string[]
  weight: number
  cue_group: string | null
  is_auxiliary: boolean
  was_gated_out: boolean
  reason: string
}

export interface CueGroupFusionDebug {
  cue_group_key: string
  channel: string
  max_weight: number
  signal_count: number
  representative_text: string
}

export interface NodeNoisyOrDebug {
  concept_id: string
  label: string
  depth: number
  category_path: string[]
  p_name_direct: number
  p_name_subtree: number
  p_ext_direct: number
  p_ext_subtree: number
  combined_subtree_prob: number
  base_threshold: number
  effective_threshold: number
  passed_threshold: boolean
  ext_cue_groups: CueGroupFusionDebug[]
  formula_str: string
}

export interface SiblingCheckDebug {
  concept_id: string
  label: string
  p_name_subtree: number
  p_ext_subtree: number
  combined_subtree_prob: number
  base_threshold: number
  effective_threshold: number
  passed_threshold: boolean
  selected: boolean
  is_conjunctive_peer: boolean
  note_tr: string
}

export interface EvidenceDescentStepDebug {
  depth: number
  concept_id: string
  label: string
  category_path: string[]
  p_name_subtree: number
  p_ext_subtree: number
  combined_subtree_prob: number
  outcome: string
  outcome_label_tr: string
  margin_vs_runner_up: number | null
  children_evaluated: SiblingCheckDebug[]
}

export interface DecisionSignalItemDebug {
  field: string
  source: string | null
  matched_text: string
  concept_id: string
  weight: number
  reason: string
}

export interface EvidenceDecisionDebug {
  category_id: string
  category_path: string[]
  confidence: number
  stopping_reason: string
  stopping_reason_tr: string
  discovered_subtypes: string[]
  evidence: DecisionSignalItemDebug[]
}

export interface LegacyComparisonDebug {
  abstained: boolean
  decisions: EvidenceDecisionDebug[]
  agreement_status: 'identical' | 'refined_or_corrected' | 'diverged'
  comparison_note_tr: string
}

export interface EvidenceDebugResponse {
  raw_text: string
  active_channels: string[]
  threshold_offset: number
  secondary_branch_ratio: number
  sibling_ambiguity_ratio: number
  softmax_temperature: number
  location_only_mass: number
  implicit_head_mass?: number
  unseen_specialty_mass: number
  unseen_specialty_terms: string[]
  discovered_subtypes: string[]
  gated_auxiliary_count: number
  abstained: boolean
  abstain_reason_code: string
  abstain_explanation_tr: string
  clauses: ClauseWorldSummaryDebug[]
  signals: ChannelSignalDebug[]
  node_fusions: NodeNoisyOrDebug[]
  root_checks: SiblingCheckDebug[]
  descent_steps: EvidenceDescentStepDebug[]
  decisions: EvidenceDecisionDebug[]
  legacy_comparison: LegacyComparisonDebug | null
  total_ms: number
}

export function runEvidenceDebug(
  payload: EvidenceDebugRequest,
  signal?: AbortSignal,
): Promise<EvidenceDebugResponse> {
  return postDebugJson<EvidenceDebugResponse>(
    '/api/debug/evidence',
    payload,
    signal,
    20_000,
  )
}
