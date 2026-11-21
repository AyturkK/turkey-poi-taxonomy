import type { SignalTraceItem } from './lab'

export interface PhraseAnalyzeRequest {
  text: string
  menu?: string
  reviews?: string
  website?: string
}

export interface WordHypothesis {
  chain: string
  annotated_chain: string
  lemma: string
  pos: string
  head_role: string
  morphotactic_prob: number
  economy_prior: number
  combined_word_prob: number
  sense_label: string | null
  concept_id: string | null
  is_typo_corrected: boolean
}

export interface TokenLayerInspection {
  token_index: number
  raw_token: string
  normalized_token: string
  layer1_segmentations: string[]
  layer2_hypotheses: WordHypothesis[]
  layer3_role: string
  layer3_role_label: string
  layer3_multiplier: number
  layer3_explanation: string
  layer4_typo_corrected: boolean
}

export interface ConstituentTrace {
  start_token_index: number
  end_token_index: number
  raw_text: string
  decomposition: string
  constituent_role: string
  role_label: string
  multiplier: number
  is_typo_corrected: boolean
  explanation: string
}

export type AlternativeStatus =
  | 'primary'
  | 'secondary_branch'
  | 'soft_alternative'
  | 'suppressed_candidate'

export interface AlternativeInterpretation {
  rank: number
  category_id: string
  category_path: string[]
  confidence: number
  status: AlternativeStatus
  status_label: string
  summary: string
  rationale: string
  evidence: SignalTraceItem[]
}

export interface PhraseInterpretation {
  status: 'empty' | 'resolved' | 'ambiguous' | 'abstain'
  entity_names: string[]
  location_qualifiers: string[]
  concept_heads: string[]
  suppressed_parts: string[]
  structure_formula: string
  holistic_meaning: string
  primary_category_path: string[]
  primary_confidence: number | null
  stopping_reason: string
}

export interface ParseBranch {
  branch_id: string
  rank: number
  branch_kind: string
  structural_label: string
  bracketed_formula: string
  constituents: ConstituentTrace[]
  candidate_patterns: string[]
  primary_pattern: string
  category_id: string | null
  category_path: string[]
  structural_prior: number
  contextual_score: number
  is_primary_branch: boolean
  explanation: string
  semantic_readings: string[]
  tamlayan_text: string
  tamlanan_text: string
  tree_brackets: string
  grammar_rule: string
}

export interface PhraseAnalyzeResponse {
  raw_text: string
  elapsed_ms: number
  interpretation: PhraseInterpretation
  constituents: ConstituentTrace[]
  parse_branches: ParseBranch[]
  alternatives: AlternativeInterpretation[]
  token_layers: TokenLayerInspection[]
  signals: SignalTraceItem[]
}

export type PatternDiscoveryRole =
  | 'venue_concept'
  | 'domain_modifier_pattern'
  | 'proper_entity_candidate'

export interface DistributionalPatternProposal {
  pattern_key: string
  canonical_label: string
  normalized_pattern: string
  role: PatternDiscoveryRole
  role_label_tr: string
  support: number
  left_accessor_variety: number
  right_accessor_variety: number
  left_contexts: string[]
  right_contexts: string[]
  sample_pois: string[]
  is_known_in_ontology: boolean
  is_common_dictionary_word: boolean
  requires_expert_review: boolean
  suggested_concept_id: string | null
  suggested_category_label: string | null
  possible_category_labels: string[]
  confidence: number
  rationale: string
  expert_review_note: string
}

export type TaxonomyAction =
  | 'create_new_subcategory'
  | 'reinforce_existing_category'
  | 'review_domain_concept'

export interface InducedConceptCategoryProposal {
  concept_lemma: string
  canonical_concept_label: string
  support: number
  paradigm_richness: number
  observed_frames: string[]
  observed_frame_labels_tr: string[]
  has_agentive_specialization: boolean
  agentive_surfaces: string[]
  focused_venue_heads: string[]
  compound_surfaces: string[]
  coordinated_siblings: string[]
  distinct_instance_count: number
  instance_contexts: string[]
  sample_pois: string[]
  taxonomy_action: TaxonomyAction
  taxonomy_action_label_tr: string
  proposed_concept_id: string
  proposed_category_label: string
  suggested_parent_id: string | null
  suggested_parent_label: string | null
  alternative_parent_labels: string[]
  existing_concept_id: string | null
  existing_category_label: string | null
  suggested_keywords: string[]
  suggested_agentive_stems: string[]
  confidence: number
  knowledge_summary: string
  granularity_rationale: string
  parent_induction_evidence: string[]
  expert_review_note: string
}

export type CorpusDiscoverySource = 'manual' | 'anythingpoi'

export interface CorpusDiscoveryRequest {
  source?: CorpusDiscoverySource
  pois?: string[]
  partitions?: string[]
  per_partition?: number
  max_pois?: number
  seed?: number
  min_support?: number
  include_known?: boolean
}

export interface CorpusDiscoveryResponse {
  source: CorpusDiscoverySource
  selected_partitions: string[]
  sample_poi_names: string[]
  poi_count: number
  elapsed_ms: number
  proposals: DistributionalPatternProposal[]
  concept_paradigms: InducedConceptCategoryProposal[]
}

export interface AnythingPOICatalogInfo {
  archive_available: boolean
  archive_name: string
  partitions: string[]
}

export async function analyzeTurkishPhrase(
  payload: PhraseAnalyzeRequest,
  signal?: AbortSignal,
): Promise<PhraseAnalyzeResponse> {
  const response = await fetch('/api/analyzer/parse', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Metin çözümlenemedi (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}

export async function discoverCorpusPatterns(
  payload: CorpusDiscoveryRequest,
  signal?: AbortSignal,
): Promise<CorpusDiscoveryResponse> {
  const response = await fetch('/api/analyzer/discover', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Korpus örüntü keşfi başarısız (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}

export interface ParentOption {
  id: string
  label: string
  path: string
}

export interface CustomConceptItem {
  concept_id: string
  label: string
  parent_id: string | null
  parent_label: string | null
  keywords: string[]
  agentive_stems: string[]
  sample_poi: string
}

export interface CustomConceptsState {
  count: number
  concepts: CustomConceptItem[]
  available_parents: ParentOption[]
}

export interface CustomConceptPayload {
  concept_id: string
  label: string
  parent_id: string | null
  keywords: string[]
  agentive_stems: string[]
  sample_poi?: string
}

export async function fetchCustomConcepts(
  signal?: AbortSignal,
): Promise<CustomConceptsState> {
  const response = await fetch('/api/analyzer/custom-concepts', { signal })
  if (!response.ok) {
    throw new Error(`Canlı kavram listesi alınamadı (HTTP ${response.status})`)
  }
  return response.json()
}

export async function promoteCustomConcept(
  payload: CustomConceptPayload,
): Promise<CustomConceptsState> {
  const response = await fetch('/api/analyzer/custom-concepts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Kavram ontolojiye eklenemedi (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}

export async function deleteCustomConcept(
  conceptId: string,
): Promise<CustomConceptsState> {
  const response = await fetch(
    `/api/analyzer/custom-concepts/${encodeURIComponent(conceptId)}`,
    { method: 'DELETE' },
  )
  if (!response.ok) {
    throw new Error(`Kavram kaldırılamadı (HTTP ${response.status})`)
  }
  return response.json()
}

export async function resetCustomConcepts(): Promise<CustomConceptsState> {
  const response = await fetch('/api/analyzer/custom-concepts', {
    method: 'DELETE',
  })
  if (!response.ok) {
    throw new Error(`Canlı kavramlar sıfırlanamadı (HTTP ${response.status})`)
  }
  return response.json()
}

export async function fetchAnythingPOICatalog(
  signal?: AbortSignal,
): Promise<AnythingPOICatalogInfo> {
  const response = await fetch('/api/lab/catalog', { signal })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`AnythingPOI katalog bilgisi alınamadı (HTTP ${response.status}): ${detail}`)
  }
  const data = await response.json()
  return {
    archive_available: Boolean(data.archive_available),
    archive_name: String(data.archive_name ?? 'anythingpoi_turkey_v0.1.zip'),
    partitions: Array.isArray(data.partitions) ? data.partitions : [],
  }
}
