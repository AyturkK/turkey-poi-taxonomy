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
