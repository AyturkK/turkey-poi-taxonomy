export interface OntologyConcept {
  id: string
  label: string
  parent_id: string | null
  depth: number
  keywords: string[]
  attribute_keywords: string[]
  agentive_stems: string[]
  min_descent_confidence: number
  default_min_descent_confidence: number
}

export interface CalibrationParams {
  min_dynamic_support: number | null
  secondary_branch_ratio: number
  prune_empty_branches: boolean
  allow_unverified_cuisine: boolean
  ngram_min_support: number
  concept_confidence_overrides: Record<string, number>
}

export interface CustomPOIInput {
  id: string
  name: string
  attributes: Record<string, string>
}

export interface EvidenceSignal {
  field: string
  source: string | null
  matched_text: string
  concept_id: string
  weight: number
  reason: string
}

export interface POIDecision {
  poi_id: string
  poi_name: string | null
  category_id: string
  category_path: string[]
  confidence: number
  stopping_reason: string
  is_dynamic_discovery: boolean
  attributes: Record<string, string>
  evidence: EvidenceSignal[]
}

export interface DynamicDiscovery {
  id: string
  label: string
  parent_id: string
  parent_label: string
  support_count: number
  supporting_pois: string[]
}

export interface AutoTermCandidate {
  id: string
  label: string
  support_count: number
  method: 'ngram' | 'morphological'
  sample_poi_names: string[]
}

export interface AutoRelationHypothesis {
  parent_label: string
  child_label: string
  relation_type: string
  score: number
  proposer: 'support_subsumption' | 'lexical_head'
}

export interface TaxonomyNodeSummary {
  id: string
  label: string
  parent_id: string | null
  origin: 'expert' | 'dynamic'
  assigned_poi_count: number
}

export interface SamplePOI {
  id: string
  name: string | null
  attributes: Record<string, string>
  origin: 'csv_sample' | 'calibration_probe' | 'custom'
}

export interface CalibrationSummary {
  expert_concept_count: number
  expert_root_count: number
  noise_token_count: number
  active_node_count: number
  dynamic_discovery_count: number
  auto_candidate_count: number
  auto_relation_count: number
  corpus_poi_count: number
  classified_poi_count: number
  unclassified_poi_count: number
  early_stopped_count: number
  leaf_descended_count: number
}

export interface CalibrationInspectionResponse {
  params: CalibrationParams
  summary: CalibrationSummary
  expert_concepts: OntologyConcept[]
  dynamic_discoveries: DynamicDiscovery[]
  auto_candidates: AutoTermCandidate[]
  auto_relations: AutoRelationHypothesis[]
  active_taxonomy_nodes: TaxonomyNodeSummary[]
  decisions: POIDecision[]
  corpus_pois: SamplePOI[]
}

export async function fetchCalibrationOverview(): Promise<CalibrationInspectionResponse> {
  const response = await fetch('/api/calibration/overview')
  if (!response.ok) {
    throw new Error(`Calibration overview request failed (${response.status})`)
  }
  return (await response.json()) as CalibrationInspectionResponse
}

export async function runCalibration(
  params: CalibrationParams,
  customPois: CustomPOIInput[] = [],
): Promise<CalibrationInspectionResponse> {
  const response = await fetch('/api/calibration/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      params,
      custom_pois: customPois,
    }),
  })
  if (!response.ok) {
    throw new Error(`Calibration run failed (${response.status})`)
  }
  return (await response.json()) as CalibrationInspectionResponse
}
