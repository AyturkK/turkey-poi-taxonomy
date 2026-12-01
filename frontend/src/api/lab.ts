export type PipelineId =
  | 'turkiye-hybrid-engine'
  | 'layered-compositional-semantics'
  | '3-morph-lexical-hybrid'
  | '2-morph-subsumption'
  | '1-ngram-subsumption'

export type DatasetSource = 'anythingpoi' | 'curated_sample'

export interface StageInfo {
  stage: number
  key: string
  title: string
  description: string
}

export interface PipelineCatalogItem {
  id: PipelineId
  name: string
  paradigm: 'staged' | 'hybrid'
  summary: string
  stages: StageInfo[]
}

export interface DatasetPreset {
  id: string
  label: string
  description: string
  partitions: string[]
  per_partition: number
  seed: number
  use_external_observations: boolean
}

export interface LabCatalogResponse {
  archive_available: boolean
  archive_name: string
  partitions: string[]
  external_fields: string[]
  presets: DatasetPreset[]
  pipelines: PipelineCatalogItem[]
}

export interface CustomLabPOI {
  id: string
  name: string
  menu: string
  reviews: string
  website: string
  brand: string
  operator: string
  wikipedia: string
}

export interface LabRunRequest {
  source: DatasetSource
  partitions: string[]
  per_partition: number
  seed: number
  use_external_observations: boolean
  custom_pois: CustomLabPOI[]
  pipeline_id: PipelineId
  stop_after_stage: 1 | 2 | 3
  min_support: number
  min_subsumption: number
  calibrate_cues: boolean
  secondary_branch_ratio: number
}

export interface StageExecution {
  stage: number
  key: string
  title: string
  status: 'completed' | 'skipped_by_user'
  elapsed_ms: number
  headline: string
  explanation: string
}

export interface DatasetSummary {
  source: string
  total_pois: number
  custom_poi_count: number
  selected_partitions: string[]
  per_partition: number
  seed: number
  use_external_observations: boolean
  enriched_poi_count: number
  field_fill_counts: Record<string, number>
  sample_poi_names: string[]
  leakage_guard_note: string
}

export interface CandidateItem {
  id: string
  label: string
  support: number
  evidence_fields: string[]
  sample_pois: string[]
  explanation: string
}

export interface SignalTraceItem {
  field: string
  source: string | null
  matched_text: string
  concept_id: string
  weight: number
  reason: string
}

export interface MorphoToken {
  raw_token: string
  decomposition: string
  phrase_role: string
  multiplier: number
  is_typo_corrected: boolean
  explanation: string
}

export interface POISignalInspection {
  poi_id: string
  poi_name: string
  external_observations: string[]
  signals: SignalTraceItem[]
  morphosyntax_tokens?: MorphoToken[]
}

export interface RelationProposal {
  parent_id: string
  parent_label: string
  child_id: string
  child_label: string
  relation_type: string
  score: number
  parent_support: number
  child_support: number
  overlap_count: number
  explanation: string
}

export interface CalibratedCueItem {
  cue_id: string
  label: string
  support: number
  top_posteriors: Array<{
    concept_id: string
    prior: number
    posterior: number
    count: number
  }>
}

export interface DiscoveredCuePattern {
  pattern_id: string
  label: string
  pattern_type: string
  support: number
  suggested_concepts: Array<{
    concept_id: string
    score: number
  }>
  example_pois: string[]
}

export interface TaxonomyTreeNode {
  id: string
  label: string
  direct_count: number
  subtree_count: number
  sample_pois: string[]
  children: TaxonomyTreeNode[]
}

export interface QualityMetrics {
  covered_pois: number
  total_pois: number
  coverage_rate: number
  node_count: number
  root_count: number
  leaf_count: number
  edge_count: number
  max_depth: number
  mean_branching_factor: number
  intra_branch_coherence: number
  sibling_divergence: number
  structural_balance: number
  overall_quality_score: number
}

export interface POIBranchDecision {
  category_id: string
  category_path: string[]
  confidence: number | null
  stopping_reason: string
  decision_explanation: string
  is_primary: boolean
  evidence: SignalTraceItem[]
}

export interface POIDecisionInspection {
  poi_id: string
  poi_name: string
  status: 'assigned' | 'unassigned'
  category_id: string | null
  category_path: string[]
  all_paths: string[][]
  confidence: number | null
  stopping_reason: string
  decision_explanation: string
  external_observations: string[]
  evidence: SignalTraceItem[]
  branch_decisions?: POIBranchDecision[]
  morphosyntax_tokens?: MorphoToken[]
}

export interface LabRunResponse {
  run_hash: string
  pipeline: PipelineCatalogItem
  stop_after_stage: number
  total_elapsed_ms: number
  config: Record<string, unknown>
  dataset_summary: DatasetSummary
  stages: StageExecution[]
  stage1_candidates: CandidateItem[]
  stage1_evidence: POISignalInspection[]
  stage1_total_candidates: number
  stage1_pois_with_signals: number
  stage2_relations: RelationProposal[]
  stage2_calibrated_cues: CalibratedCueItem[]
  stage2_discovered_patterns: DiscoveredCuePattern[]
  stage2_total_relations: number
  stage3_metrics: QualityMetrics | null
  stage3_tree: TaxonomyTreeNode[]
  stage3_decisions: POIDecisionInspection[]
}

export interface SavedTaxonomyItem {
  save_id: string
  taxonomy_id: string
  title: string
  pipeline_id: string
  pipeline_name: string
  saved_at: string
  run_hash: string
  node_count: number
  edge_count: number
  assignment_count: number
  unique_poi_count: number
  source: string
  seed: number | null
  per_partition: number | null
  total_pois: number | null
  partitions: string[]
  use_external_observations: boolean
}

export interface SavedTaxonomyListResponse {
  items: SavedTaxonomyItem[]
}

export interface DeleteSavedTaxonomyResponse {
  deleted_save_id: string
  items: SavedTaxonomyItem[]
}

export async function fetchLabCatalog(): Promise<LabCatalogResponse> {
  const response = await fetch('/api/lab/catalog')
  if (!response.ok) {
    throw new Error(`Katalog yüklenemedi (HTTP ${response.status})`)
  }
  return response.json()
}

export async function runLabExperiment(
  payload: LabRunRequest,
): Promise<LabRunResponse> {
  const response = await fetch('/api/lab/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Deney çalıştırılamadı (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}

export async function fetchSavedLabTaxonomies(): Promise<SavedTaxonomyListResponse> {
  const response = await fetch('/api/lab/saved-taxonomies')
  if (!response.ok) {
    throw new Error(`Kayıtlı taksonomiler alınamadı (HTTP ${response.status})`)
  }
  return response.json()
}

export async function saveLabTaxonomy(payload: {
  title: string
  run_hash?: string
  request: LabRunRequest
}): Promise<SavedTaxonomyItem> {
  const response = await fetch('/api/lab/saved-taxonomies', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Taksonomi kaydedilemedi (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}

export async function renameSavedLabTaxonomy(
  saveId: string,
  title: string,
): Promise<SavedTaxonomyItem> {
  const response = await fetch(
    `/api/lab/saved-taxonomies/${encodeURIComponent(saveId)}`,
    {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title }),
    },
  )
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Kayıt güncellenemedi (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}

export async function deleteSavedLabTaxonomy(
  saveId: string,
): Promise<DeleteSavedTaxonomyResponse> {
  const response = await fetch(
    `/api/lab/saved-taxonomies/${encodeURIComponent(saveId)}`,
    {
      method: 'DELETE',
    },
  )
  if (!response.ok) {
    const detail = await response.text().catch(() => '')
    throw new Error(`Kayıt silinemedi (HTTP ${response.status}): ${detail}`)
  }
  return response.json()
}
