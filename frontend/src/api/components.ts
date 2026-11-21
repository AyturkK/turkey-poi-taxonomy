import type {
  ConstituentTrace,
  DistributionalPatternProposal,
  InducedConceptCategoryProposal,
} from './analyzer'
import type { SignalTraceItem } from './lab'

// ---------------------------------------------------------------------------
// Module 1: Morphology, Morphotactics & Typo Recovery (Layers 0 -> 1 -> 2 -> 4)
// ---------------------------------------------------------------------------

export interface MorphologyLabRequest {
  word: string
  economy_lambda?: number
  enable_typo_recovery?: boolean
  typo_penalty?: number
}

export interface Layer0RootHit {
  matched_prefix: string
  root_surface: string
  lemma: string
  pos: string
  head_role: string
  head_role_label_tr: string
  used_bound_allomorph: boolean
  bound_allomorphs: string[]
  inverse_harmony: boolean
  senses: string[]
}

export interface SurfaceSuffix {
  surface: string
  canonical: string
  harmony_type: string
  buffer_consonant: string | null
  subject_to_consonant_assimilation: boolean
}

export interface Layer1Segmentation {
  chain: string
  matched_root_surface: string
  lemma: string
  candidate_pos_list: string[]
  suffixes: SurfaceSuffix[]
}

export interface AppliedSuffix {
  surface: string
  canonical: string
  function: string
  function_label_tr: string
  resulting_pos: string
  is_derivational: boolean
}

export interface Layer2ScoredHypothesis {
  rank: number
  chain: string
  annotated_chain: string
  lemma: string
  root_pos: string
  effective_pos: string
  effective_head_role: string
  effective_head_role_label_tr: string
  applied_suffixes: AppliedSuffix[]
  n_derivational_suffixes: number
  morphotactic_prob: number
  economy_prior: number
  sense_prior: number
  head_role_prior: number
  combined_word_prob: number
  has_possessive_3sg: boolean
  has_agentive: boolean
  sense_id: string | null
  sense_label: string | null
  concept_id: string | null
  is_typo_corrected: boolean
  formula_explanation: string
}

export interface MorphologyLabResponse {
  raw_word: string
  normalized_word: string
  economy_lambda: number
  enable_typo_recovery: boolean
  typo_penalty: number
  elapsed_ms: number
  layer0_root_hits: Layer0RootHit[]
  layer1_segmentations: Layer1Segmentation[]
  layer2_direct_hypotheses: Layer2ScoredHypothesis[]
  direct_valid_mass: number
  layer4_triggered: boolean
  layer4_trigger_reason: string
  layer4_distance1_candidates: string[]
  final_hypotheses: Layer2ScoredHypothesis[]
}

// ---------------------------------------------------------------------------
// Module 2: Turkish NP CFG / CYK Syntax Tree Lab (Layer 3A -> 3B)
// ---------------------------------------------------------------------------

export interface CYKSyntaxLabRequest {
  phrase: string
  grammar_mode?: 'auto' | 'strict' | 'relaxed'
}

export interface AtomicUnit {
  unit_index: number
  start_token: number
  end_token: number
  raw_text: string
  categories: string[]
  is_adjective_only: boolean
  is_atomic_entity: boolean
  is_numeral: boolean
}

export interface SyntaxTreeNode {
  category: string
  rule: string
  rule_label_tr: string
  raw_text: string
  structural_prior: number
  is_colloquial_fallback: boolean
  left: SyntaxTreeNode | null
  right: SyntaxTreeNode | null
}

export interface CYKTreeEntry {
  stage1_rank: number
  stage2_rank: number | null
  brackets: string
  root_category: string
  root_rule: string
  root_rule_label_tr: string
  structural_prior: number
  contextual_score: number | null
  is_primary_after_stage2: boolean
  is_colloquial_fallback: boolean
  tamlayan_text: string
  tamlanan_text: string
  candidate_patterns: string[]
  semantic_readings: string[]
  stage2_explanation: string
  tree: SyntaxTreeNode
}

export interface CYKSyntaxLabResponse {
  phrase: string
  grammar_mode: 'auto' | 'strict' | 'relaxed'
  elapsed_ms: number
  clause_span_text: string
  peeled_tail_tokens: string[]
  atomic_units: AtomicUnit[]
  strict_tree_count: number
  relaxed_tree_count: number
  used_relaxed_fallback: boolean
  active_grammar_laws: string[]
  trees: CYKTreeEntry[]
}

// ---------------------------------------------------------------------------
// Module 3: Contextual WSD & Right-Headed Role Dominance Ablation (Layer 3)
// ---------------------------------------------------------------------------

export interface ContextRolesLabRequest {
  phrase: string
}

export interface SenseProbabilityShift {
  sense_id: string
  sense_label: string
  concept_id: string | null
  chain: string
  before_prob: number
  after_prob: number
  delta: number
  matched_context_triggers: string[]
}

export interface TokenWSDComparison {
  token_index: number
  raw_token: string
  phrase_role: string
  phrase_role_label_tr: string
  role_weight_multiplier: number
  role_explanation: string
  selected_chain: string
  top_sense_before: string | null
  top_sense_after: string | null
  sense_changed: boolean
  is_polysemous: boolean
  sense_shifts: SenseProbabilityShift[]
}

export interface AblationDecision {
  category_id: string
  category_path: string[]
  confidence: number
  stopping_reason: string
  stopping_reason_tr: string
}

export interface AblationOutcome {
  decisions: AblationDecision[]
  signals: SignalTraceItem[]
}

export interface SpatialAdjunctInfo {
  raw_text: string
  landmark_text: string
  relation_surface: string
  landmark_concept_id: string | null
}

export interface SubjectEntityInfo {
  raw_text: string
  head_lemma: string | null
  head_behavior: string
  composed_concept_ids: string[]
  suppressed_default_concept_id: string | null
  composition_operator: string
  explanation: string
}

export interface ContextRolesLabResponse {
  phrase: string
  elapsed_ms: number
  effective_head_token: string | null
  constituents: ConstituentTrace[]
  token_comparisons: TokenWSDComparison[]
  with_layer3: AblationOutcome
  without_layer3: AblationOutcome
  ablation_changed_decision: boolean
  ablation_summary: string
  is_location_only_reference?: boolean
  spatial_adjuncts?: SpatialAdjunctInfo[]
  subject_entities?: SubjectEntityInfo[]
  composition_trace?: string[]
}

// ---------------------------------------------------------------------------
// Module 4: Multi-Source Evidence Fusion (Noisy-OR) & Top-Down Descent
// ---------------------------------------------------------------------------

export interface EvidenceDescentLabRequest {
  name: string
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
  use_morphosyntax_resolver?: boolean
  threshold_offset?: number
}

export interface SignalAuditItem {
  field: string
  source: string | null
  matched_text: string
  concept_id: string
  concept_path: string[]
  weight: number
  cue_group: string | null
  is_auxiliary: boolean
  was_gated_out: boolean
  reason: string
}

export interface ChildGateCheck {
  concept_id: string
  label: string
  subtree_prob: number
  base_threshold: number
  effective_threshold: number
  passed_threshold: boolean
  selected: boolean
  note: string
}

export interface DescentStep {
  depth: number
  concept_id: string
  label: string
  category_path: string[]
  subtree_prob: number
  direct_signal_count: number
  outcome:
    | 'descended'
    | 'reached_most_specific_concept'
    | 'stopped_at_supported_ancestor'
  outcome_label_tr: string
  children_evaluated: ChildGateCheck[]
}

export interface DescentDecision {
  category_id: string
  category_path: string[]
  confidence: number
  stopping_reason: string
  stopping_reason_tr: string
  evidence: SignalTraceItem[]
}

export interface EvidenceDescentLabResponse {
  name: string
  elapsed_ms: number
  use_morphosyntax_resolver: boolean
  threshold_offset: number
  active_sources: string[]
  raw_signal_count: number
  effective_signal_count: number
  gated_auxiliary_count: number
  signals: SignalAuditItem[]
  root_evaluations: ChildGateCheck[]
  descent_steps: DescentStep[]
  decisions: DescentDecision[]
  abstained: boolean
  abstain_explanation: string
}

// ---------------------------------------------------------------------------
// Module 5: Concept Discovery & Safety Gate Diagnostics
// ---------------------------------------------------------------------------

export interface DiscoveryGatesLabRequest {
  source?: 'manual' | 'anythingpoi'
  pois?: string[]
  partitions?: string[]
  per_partition?: number
  max_pois?: number
  seed?: number
  min_support?: number
  include_known?: boolean
}

export interface GateDiagnosticItem {
  candidate: string
  gate_name: string
  gate_name_tr: string
  outcome: 'blocked' | 'warned' | 'passed'
  observed_count: number
  explanation: string
  sample_pois: string[]
}

export interface ConstructionSchemaItem {
  schema_id: string
  grammatical_template: string
  grammatical_label_tr: string
  semantic_template: string
  semantic_meaning_tr: string
  support: number
  sample_pois: string[]
  extracted_concept_slots: string[]
  extracted_entity_slots: string[]
  extracted_head_slots: string[]
  inferred_domain_label: string
}

export interface MultiLevelSimilarityPair {
  poi_a: string
  poi_b: string
  surface_similarity: number
  grammatical_similarity: number
  semantic_schema_similarity: number
  shared_grammatical_pattern: string
  shared_semantic_schema: string
  explanation_tr: string
}

export interface DiscoveryGatesLabResponse {
  source: 'manual' | 'anythingpoi'
  selected_partitions: string[]
  poi_count: number
  sample_poi_names: string[]
  elapsed_ms: number
  accepted_paradigms: InducedConceptCategoryProposal[]
  accepted_patterns: DistributionalPatternProposal[]
  construction_schemas: ConstructionSchemaItem[]
  similarity_convergences: MultiLevelSimilarityPair[]
  gate_diagnostics: GateDiagnosticItem[]
  gate_summary_counts: Record<string, number>
}

export interface DiscoveryJobStatus {
  job_id: string
  status: 'queued' | 'running' | 'completed' | 'cancelled' | 'failed'
  stage: string
  stage_label_tr: string
  processed_pois: number
  total_pois: number
  progress_pct: number
  elapsed_ms: number
  estimated_remaining_ms: number | null
  cancel_requested: boolean
  result: DiscoveryGatesLabResponse | null
  error: string | null
}

// ---------------------------------------------------------------------------
// Fetch Wrappers
// ---------------------------------------------------------------------------

async function postJson<TReq, TRes>(url: string, body: TReq): Promise<TRes> {
  const response = await fetch(url, {
    method: 'POST',
    headers: {
      Accept: 'application/json',
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`)
  }
  return (await response.json()) as TRes
}

export function runMorphologyLab(
  payload: MorphologyLabRequest,
): Promise<MorphologyLabResponse> {
  return postJson('/api/components/morphology', payload)
}

export function runCYKSyntaxLab(
  payload: CYKSyntaxLabRequest,
): Promise<CYKSyntaxLabResponse> {
  return postJson('/api/components/cyk-syntax', payload)
}

export function runContextRolesLab(
  payload: ContextRolesLabRequest,
): Promise<ContextRolesLabResponse> {
  return postJson('/api/components/context-roles', payload)
}

export function runEvidenceDescentLab(
  payload: EvidenceDescentLabRequest,
): Promise<EvidenceDescentLabResponse> {
  return postJson('/api/components/evidence-descent', payload)
}

export function runDiscoveryGatesLab(
  payload: DiscoveryGatesLabRequest,
): Promise<DiscoveryGatesLabResponse> {
  return postJson('/api/components/discovery-gates', payload)
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  externalSignal?: AbortSignal,
): Promise<Response> {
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
    return await fetch(url, { ...init, signal: controller.signal })
  } catch (err) {
    if (timedOut) {
      throw new Error(
        'Backend sunucusu (127.0.0.1:8000) yanıt vermedi (zaman aşımı). ' +
          'Lütfen backend sürecinin çalıştığını kontrol edin veya yeniden başlatın.',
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

export function startDiscoveryGatesJob(
  payload: DiscoveryGatesLabRequest,
  signal?: AbortSignal,
): Promise<DiscoveryJobStatus> {
  return fetchWithTimeout(
    '/api/components/discovery-gates/jobs',
    {
      method: 'POST',
      cache: 'no-store',
      headers: {
        Accept: 'application/json',
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    },
    12_000,
    signal,
  ).then(async (response) => {
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`)
    }
    return (await response.json()) as DiscoveryJobStatus
  })
}

export async function pollDiscoveryGatesJob(
  jobId: string,
  signal?: AbortSignal,
): Promise<DiscoveryJobStatus> {
  const response = await fetchWithTimeout(
    `/api/components/discovery-gates/jobs/${encodeURIComponent(jobId)}`,
    {
      method: 'GET',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
    },
    10_000,
    signal,
  )
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`)
  }
  return (await response.json()) as DiscoveryJobStatus
}

export async function cancelDiscoveryGatesJob(
  jobId: string,
): Promise<DiscoveryJobStatus> {
  const response = await fetchWithTimeout(
    `/api/components/discovery-gates/jobs/${encodeURIComponent(jobId)}/cancel`,
    {
      method: 'POST',
      cache: 'no-store',
      headers: { Accept: 'application/json' },
    },
    8_000,
  )
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`)
  }
  return (await response.json()) as DiscoveryJobStatus
}
