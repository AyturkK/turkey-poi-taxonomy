import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  type CYKGrammarMode,
  type MinedGrammaticalPatternDebug,
  type SemanticCandidateDebug,
  type SemanticTreeNodeDebug,
  type SemanticsBatchDebugResponse,
  type SemanticsDebugResponse,
  fetchSemanticsCorpusSample,
  runSemanticsBatchDebug,
  runSemanticsDebug,
} from '../api/debug'

type SemStageMode = 'single' | 'batch'
type SingleInspectorTab = 'decisions' | 'tree' | 'upstream' | 'all' | 'json'
type BatchInspectorTab =
  | 'world_schemas'
  | 'cross_concepts'
  | 'patterns'
  | 'proposals'
  | 'concepts'
  | 'pois'
  | 'json'

const SEM_DEBUG_PRESETS: Array<{ label: string; text: string }> = [
  { label: 'Seyyar Midyeci Hüseyin (niteleyici + meslek + kişi)', text: 'Seyyar Midyeci Hüseyin' },
  { label: 'Özkanlar Midye Lokantası (marka + ürün + lokanta)', text: 'Özkanlar Midye Lokantası' },
  { label: 'Oyuncak Marketi (ürün satışı vs marka)', text: 'Oyuncak Marketi' },
  { label: 'Oyuncak Market (eksiz: ürün vs marka)', text: 'Oyuncak Market' },
  { label: "Hacı Hüseyin'in Yeri (ünvan vs özel ad + ton)", text: "Hacı Hüseyin'in Yeri" },
  { label: "Usta Mehmet'in Yeri (usta ünvanı + zanaat/mutfak)", text: "Usta Mehmet'in Yeri" },
  { label: 'Haşlamacı Hasan (açık sınıf özel ad)', text: 'Haşlamacı Hasan' },
  { label: 'Dr Behçet Uz Çocuk Hastanesi (çoklu aday + bütünlük)', text: 'Dr Behçet Uz Çocuk Hastanesi' },
  { label: 'Midyeci Ahmet (çoklu morfoloji dalı)', text: 'Midyeci Ahmet' },
  { label: "Hurdacı Hüseyin'in Mekanı (iç içe -CI + taşıyıcı)", text: "Hurdacı Hüseyin'in Mekanı" },
  { label: 'Geleceğe Adım Anaokulu (NP_DAT tamlama)', text: 'Geleceğe Adım Anaokulu' },
  {
    label: 'Hastane karşısında medikal market (WHERE + özelleşme)',
    text: 'Yatağan devlet hastanesi karşısında medikal market',
  },
  { label: 'Adalet Sarayı Karşısı (yalnız konum → çekinme)', text: 'Adalet Sarayı Karşısı' },
]

const BATCH_DEBUG_PRESETS: Array<{ label: string; description: string; lines: string[] }> = [
  {
    label: 'Tür Kavramı vs Zincir Marka (Ceza İnfaz & Köfteci Yusuf)',
    description:
      'İki katmanlı kanıt eşiği: Toponimli "Aydın Açık Ceza İnfaz Kurumu" → saf tür "açık ceza infaz kurumu"; tekil/az şubeli "Köfteci Hüseyin" bastırılırken 5+ şubeli "Köfteci Yusuf" zincir adayı olur, "köfteci/köfte" ise az örnekten bile kavram olarak çıkar.',
    lines: [
      'Aydın Açık Ceza İnfaz Kurumu',
      'İzmir Devlet Hastanesi',
      'Muğla Eğitim Araştırma Hastanesi',
      'Köfteci Yusuf',
      'Köfteci Yusuf',
      'Köfteci Yusuf',
      'Köfteci Yusuf',
      'Köfteci Yusuf',
      'Köfteci Mehmet',
      'Köfteci Mehmet',
      'Köfteci Hüseyin',
    ],
  },
  {
    label: 'Seyyar Midyeci & Çapraz-Yapı Kavram Keşfi',
    description:
      'Anlamsal dünyalardan çok-parçalı şema madenciliği ("seyyar" + <MESLEK(-CI)>), çapraz-yapı kavram birikimi ("midye" hem -CI kökünden hem "Midye Lokantası"ndan) ve tekrarlı yapısal işaretçiler.',
    lines: [
      'Seyyar Midyeci Hüseyin',
      'Özkanlar Midye Lokantası',
      'Seyyar Kokoreççi Ahmet',
      'Meşhur Midyeci Ali',
      'Seyyar Pilavcı Murat',
      'Haşlamacı Hasan',
      'Oyuncak Marketi',
      "Hacı Hüseyin'in Yeri",
    ],
  },
  {
    label: 'Uzmanlık (-CI) + Kişi Adı (Örüntü & Alan Ayrışması)',
    description:
      'Hamsici Osman, Lastikçi Fatih, Midyeci Ahmet ve Hurdacı Hüseyin\'in Mekanı üzerinden saf dilbilgisel birleşme ve anlamsal sektör ayrışması.',
    lines: [
      'Hamsici Osman',
      'Lastikçi Fatih',
      'Midyeci Ahmet',
      "Hurdacı Hüseyin'in Mekanı",
      'Kebapçı Mehmet',
    ],
  },
  {
    label: 'Ünvanlı Kişi + Çoklu Dal Kavram Birikimi',
    description:
      'Yinelenen "çocuk hastanesi" ile tekil alternatif dal "uz çocuk hastanesi" ağırlıklı birikim karşılaştırması.',
    lines: [
      'Dr Behçet Uz Çocuk Hastanesi',
      'Prof. Dr. Ahmet Kaya Çocuk Hastanesi',
      'Dr Selim Yılmaz Göz Hastanesi',
      'İzmir Devlet Hastanesi',
    ],
  },
  {
    label: 'İlgi Eki (+GEN) & Belirsiz Öbekler',
    description:
      'Kemal\'in Yeri, Hasan\'ın Yeri, Hurdacı Hüseyin\'in Mekanı ve belirsiz Kemal İn Yeri karşılaştırması.',
    lines: [
      "Kemal'in Yeri",
      "Hasan'ın Yeri",
      "Hurdacı Hüseyin'in Mekanı",
      'Kemal İn Yeri',
    ],
  },
  {
    label: 'Konum Eklentisi (WHERE) + Mekân (WHAT)',
    description:
      'Farklı mekân türlerinin ortak [NP] + [SPATIAL_REL] konum referansı örüntüsü altında birleşip sektöre ayrışması.',
    lines: [
      'Yatağan devlet hastanesi karşısında medikal market',
      'Adliye karşısı avukatlık bürosu',
      'Belediye yanı oto yıkama',
      'Adalet Sarayı Karşısı',
    ],
  },
]

const LAYER_LABELS_TR: Record<string, string> = {
  L1_L2_MORPH: 'Katman 1-2',
  L3A_CYK: 'Katman 3A · CYK',
  L3B_OPERATOR: 'Katman 3B · Op',
  L3B_COHESION: 'Katman 3B · Büt',
  L4_TYPO: 'Katman 4 · Yazım',
}

interface SemanticsDebugStageProps {
  sharedText: string
  onSharedTextChange: (next: string) => void
}

export function SemanticsDebugStage({
  sharedText,
  onSharedTextChange,
}: SemanticsDebugStageProps) {
  const [mode, setMode] = useState<SemStageMode>('single')
  const [grammarMode, setGrammarMode] = useState<CYKGrammarMode>('auto')
  const [softmaxTemp, setSoftmaxTemp] = useState<number>(0.25)

  // --- Single-phrase state ---
  const [clauseIndex, setClauseIndex] = useState<number | null>(null)
  const [data, setData] = useState<SemanticsDebugResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [singleTab, setSingleTab] = useState<SingleInspectorTab>('decisions')
  const [selectedRank, setSelectedRank] = useState<number>(1)
  const [selectedNode, setSelectedNode] = useState<SemanticTreeNodeDebug | null>(null)
  const [showEliminated, setShowEliminated] = useState<boolean>(true)
  const [jsonScope, setJsonScope] = useState<'candidate' | 'full'>('candidate')
  const [copiedJson, setCopiedJson] = useState<boolean>(false)
  const singleAbortRef = useRef<AbortController | null>(null)

  // --- Batch mode state ---
  const [batchText, setBatchText] = useState<string>(BATCH_DEBUG_PRESETS[0].lines.join('\n'))
  const [minSupport, setMinSupport] = useState<number>(2)
  const [minChainSupport, setMinChainSupport] = useState<number>(5)
  const [showSingletons, setShowSingletons] = useState<boolean>(false)
  const [batchData, setBatchData] = useState<SemanticsBatchDebugResponse | null>(null)
  const [batchLoading, setBatchLoading] = useState<boolean>(false)
  const [batchError, setBatchError] = useState<string | null>(null)
  const [batchTab, setBatchTab] = useState<BatchInspectorTab>('world_schemas')
  const [expandedPatIds, setExpandedPatIds] = useState<Record<string, boolean>>({})
  const [expandedSchemaIds, setExpandedSchemaIds] = useState<Record<string, boolean>>({})
  const [corpusSampleLoading, setCorpusSampleLoading] = useState<boolean>(false)
  const [corpusSourceLabel, setCorpusSourceLabel] = useState<string | null>(null)
  const [copiedBatchJson, setCopiedBatchJson] = useState<boolean>(false)
  const batchAbortRef = useRef<AbortController | null>(null)

  const executeSemantics = useCallback(
    async (overrides?: {
      text?: string
      grammar_mode?: CYKGrammarMode
      clause_index?: number | null
      softmax_temperature?: number
    }) => {
      singleAbortRef.current?.abort()
      const controller = new AbortController()
      singleAbortRef.current = controller

      setLoading(true)
      setError(null)
      try {
        const resp = await runSemanticsDebug(
          {
            text: overrides?.text ?? sharedText,
            grammar_mode: overrides?.grammar_mode ?? grammarMode,
            clause_index:
              overrides && 'clause_index' in overrides
                ? overrides.clause_index
                : clauseIndex,
            softmax_temperature: overrides?.softmax_temperature ?? softmaxTemp,
          },
          controller.signal,
        )
        if (singleAbortRef.current !== controller) return
        setData(resp)
        setSelectedRank(1)
        setSelectedNode(resp.candidates[0]?.semantic_tree ?? null)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (singleAbortRef.current === controller) {
          setError(err instanceof Error ? err.message : 'Anlambilim debug hatası.')
        }
      } finally {
        if (singleAbortRef.current === controller) {
          setLoading(false)
        }
      }
    },
    [sharedText, grammarMode, clauseIndex, softmaxTemp],
  )

  const executeBatch = useCallback(
    async (overrides?: {
      rawLinesText?: string
      grammar_mode?: CYKGrammarMode
      softmax_temperature?: number
      min_pattern_support?: number
      min_chain_support?: number
    }) => {
      const sourceText = overrides?.rawLinesText ?? batchText
      const lines = sourceText
        .split(/\r?\n/)
        .map((ln) => ln.trim())
        .filter((ln) => ln.length > 0)
        .slice(0, 60)

      if (lines.length === 0) {
        setBatchError('Lütfen her satırda bir POI olacak şekilde en az 1 ifade girin.')
        return
      }

      batchAbortRef.current?.abort()
      const controller = new AbortController()
      batchAbortRef.current = controller

      setBatchLoading(true)
      setBatchError(null)
      try {
        const resp = await runSemanticsBatchDebug(
          {
            texts: lines,
            grammar_mode: overrides?.grammar_mode ?? grammarMode,
            softmax_temperature: overrides?.softmax_temperature ?? softmaxTemp,
            min_pattern_support: overrides?.min_pattern_support ?? minSupport,
            min_chain_support: overrides?.min_chain_support ?? minChainSupport,
          },
          controller.signal,
        )
        if (batchAbortRef.current !== controller) return
        setBatchData(resp)
        // Auto-expand top recurring pattern & top semantic world schema for immediate inspection
        const initialExp: Record<string, boolean> = {}
        resp.grammatical_patterns.slice(0, 2).forEach((p) => {
          initialExp[p.pattern_id] = true
        })
        setExpandedPatIds(initialExp)
        const initialSchemas: Record<string, boolean> = {}
        ;(resp.world_schema_patterns ?? []).slice(0, 2).forEach((s) => {
          initialSchemas[s.schema_id] = true
        })
        setExpandedSchemaIds(initialSchemas)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (batchAbortRef.current === controller) {
          setBatchError(err instanceof Error ? err.message : 'Çoklu analiz hatası.')
        }
      } finally {
        if (batchAbortRef.current === controller) {
          setBatchLoading(false)
        }
      }
    },
    [batchText, grammarMode, softmaxTemp, minSupport, minChainSupport],
  )

  useEffect(() => {
    void executeSemantics()
    return () => {
      singleAbortRef.current?.abort()
      batchAbortRef.current?.abort()
    }
    // Auto-run single-phrase Stage 3 on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const handleModeSwitch = (nextMode: SemStageMode) => {
    setMode(nextMode)
    if (nextMode === 'batch' && !batchData && !batchLoading) {
      void executeBatch()
    }
  }

  const handleDrillDownSingle = (poiText: string) => {
    onSharedTextChange(poiText)
    setClauseIndex(null)
    setMode('single')
    setSingleTab('decisions')
    void executeSemantics({ text: poiText, clause_index: null })
  }

  const handleLoadCorpusSample = async () => {
    setCorpusSampleLoading(true)
    setBatchError(null)
    try {
      const seed = Math.floor(Math.random() * 9000) + 100
      const sample = await fetchSemanticsCorpusSample(15, seed)
      const joined = sample.samples.join('\n')
      setBatchText(joined)
      setCorpusSourceLabel(`${sample.source} (${sample.samples.length}/${sample.total_available})`)
      void executeBatch({ rawLinesText: joined })
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : 'Derlem örneği yüklenemedi.')
    } finally {
      setCorpusSampleLoading(false)
    }
  }

  const selectedCandidate: SemanticCandidateDebug | null = useMemo(() => {
    if (!data || data.candidates.length === 0) return null
    return data.candidates.find((c) => c.rank === selectedRank) ?? data.candidates[0]
  }, [data, selectedRank])

  const handleSelectCandidate = (cand: SemanticCandidateDebug) => {
    setSelectedRank(cand.rank)
    setSelectedNode(cand.semantic_tree)
  }

  const handleCopySingleJson = async () => {
    if (!data) return
    const target =
      jsonScope === 'candidate' && selectedCandidate ? selectedCandidate : data
    try {
      await navigator.clipboard.writeText(JSON.stringify(target, null, 2))
      setCopiedJson(true)
      window.setTimeout(() => setCopiedJson(false), 1800)
    } catch {
      setCopiedJson(false)
    }
  }

  const handleCopyBatchJson = async () => {
    if (!batchData) return
    try {
      await navigator.clipboard.writeText(JSON.stringify(batchData, null, 2))
      setCopiedBatchJson(true)
      window.setTimeout(() => setCopiedBatchJson(false), 1800)
    } catch {
      setCopiedBatchJson(false)
    }
  }

  const visibleBatchPatterns: MinedGrammaticalPatternDebug[] = useMemo(() => {
    if (!batchData) return []
    if (showSingletons) return batchData.grammatical_patterns
    const recurring = batchData.grammatical_patterns.filter(
      (p) => p.poi_support >= batchData.min_pattern_support,
    )
    return recurring.length > 0 ? recurring : batchData.grammatical_patterns
  }, [batchData, showSingletons])

  const visibleWorldSchemas = useMemo(() => {
    const all = batchData?.world_schema_patterns ?? []
    if (!batchData || showSingletons) return all
    const rec = all.filter((s) => s.poi_support >= batchData.min_pattern_support)
    return rec.length > 0 ? rec : all
  }, [batchData, showSingletons])

  const visibleAnchoredMotifs = useMemo(() => {
    const all = batchData?.anchored_slot_motifs ?? []
    if (!batchData || showSingletons) return all
    const rec = all.filter((m) => m.status === 'recurring_motif')
    return rec.length > 0 ? rec : all
  }, [batchData, showSingletons])

  const crossConcepts = useMemo(
    () => batchData?.cross_construction_concepts ?? [],
    [batchData],
  )

  const chainCandidates = useMemo(
    () => batchData?.chain_brand_candidates ?? [],
    [batchData],
  )

  const batchLineCount = useMemo(
    () =>
      batchText
        .split(/\r?\n/)
        .map((s) => s.trim())
        .filter(Boolean).length,
    [batchText],
  )

  return (
    <>
      {/* Top Control Panel with Clean Single vs Multi-POI Mode Switcher */}
      <div className="dbg-panel">
        <div className="dbg-mode-bar">
          <div className="dbg-mode-toggle" role="tablist" aria-label="Anlambilim çalışma modu">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'single'}
              className={`dbg-mode-btn ${mode === 'single' ? 'dbg-mode-btn--active' : ''}`}
              onClick={() => handleModeSwitch('single')}
            >
              Tekli İfade Analizi
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'batch'}
              className={`dbg-mode-btn ${mode === 'batch' ? 'dbg-mode-btn--active' : ''}`}
              onClick={() => handleModeSwitch('batch')}
            >
              Çoklu İfade · Örüntü Keşfi (Batch)
            </button>
          </div>

          <span className="dbg-mono" style={{ fontSize: 11.5, color: '#456658' }}>
            {mode === 'single'
              ? 'Katman 1-2 → 3A CYK → 3B olasılıksal anlam & karar gerekçesi'
              : 'Çoklu POI: Saf dilbilgisel alt-ağaç madenciliği → anlamsal kalıp & sektör ayrışması'}
          </span>
        </div>

        {/* ===================== SINGLE-PHRASE INPUT & PARAMS ===================== */}
        {mode === 'single' && (
          <>
            <form
              className="dbg-query-row"
              onSubmit={(e) => {
                e.preventDefault()
                setClauseIndex(null)
                void executeSemantics({ clause_index: null })
              }}
            >
              <input
                type="text"
                className="dbg-input dbg-mono"
                value={sharedText}
                onChange={(e) => onSharedTextChange(e.target.value)}
                placeholder="Bileşimsel anlambilim ağacı ve karar gerekçesi için Türkçe POI ifadesi girin"
                aria-label="Anlambilim debug ifadesi"
              />
              <button type="submit" className="dbg-run-btn" disabled={loading}>
                {loading ? 'Değerlendiriliyor…' : 'Anlambilim Ağacını Çözümle'}
              </button>
            </form>

            <div className="dbg-presets">
              <span className="dbg-presets-label">Test Vakaları:</span>
              {SEM_DEBUG_PRESETS.map((p) => (
                <button
                  key={p.text}
                  type="button"
                  className={`dbg-chip ${sharedText === p.text ? 'dbg-chip--active' : ''}`}
                  onClick={() => {
                    onSharedTextChange(p.text)
                    setClauseIndex(null)
                    void executeSemantics({ text: p.text, clause_index: null })
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="dbg-params-bar">
              <div className="dbg-param-item">
                <span>CYK Modu:</span>
                {(['auto', 'strict', 'relaxed'] as CYKGrammarMode[]).map((gm) => (
                  <button
                    key={gm}
                    type="button"
                    className={`dbg-chip ${grammarMode === gm ? 'dbg-chip--active' : ''}`}
                    onClick={() => {
                      setGrammarMode(gm)
                      void executeSemantics({ grammar_mode: gm })
                    }}
                  >
                    {gm === 'auto' ? 'Otomatik' : gm === 'strict' ? 'Katı' : 'Gevşetilmiş'}
                  </button>
                ))}
              </div>

              <label
                className="dbg-param-item"
                title="Düşük T = keskin kazanan, yüksek T = adaylar arası yumuşak olasılık dağılımı"
              >
                <span>Softmax Sıcaklığı (T):</span>
                <input
                  type="range"
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  value={softmaxTemp}
                  onChange={(e) => {
                    const next = Number(e.target.value)
                    setSoftmaxTemp(next)
                    void executeSemantics({ softmax_temperature: next })
                  }}
                />
                <span className="dbg-param-val dbg-mono">{softmaxTemp.toFixed(2)}</span>
              </label>
            </div>

            {error && <div className="dbg-error">{error}</div>}

            {data && (
              <>
                <div className="dbg-telemetry-strip dbg-mono">
                  <div className="dbg-timing-items">
                    <span className="dbg-timing-chip">
                      Morfoloji: <strong>{data.timings_ms.morphology_ms.toFixed(2)} ms</strong>
                    </span>
                    <span className="dbg-timing-chip">
                      CYK (3A): <strong>{data.timings_ms.cyk_ms.toFixed(2)} ms</strong>
                    </span>
                    <span className="dbg-timing-chip">
                      Anlambilim (3B):{' '}
                      <strong>{data.timings_ms.semantics_eval_ms.toFixed(2)} ms</strong>
                    </span>
                    <span className="dbg-timing-chip">
                      Toplam: <strong>{data.timings_ms.total_ms.toFixed(2)} ms</strong>
                    </span>
                  </div>
                  <div className="dbg-flag-row">
                    <span className="dbg-badge dbg-badge--ok">
                      {data.total_cyk_trees_evaluated} aday dal korundu
                    </span>
                    {data.has_typo_corrected_tokens && (
                      <span className="dbg-badge dbg-badge--warn">K4 Yazım Onarımı</span>
                    )}
                    {data.used_relaxed_fallback && (
                      <span className="dbg-badge dbg-badge--warn">Gevşetilmiş CYK</span>
                    )}
                    {data.peeled_tail_tokens.length > 0 && (
                      <span className="dbg-badge dbg-badge--muted">
                        Soyulan kabuk: {data.peeled_tail_tokens.join(' ')}
                      </span>
                    )}
                  </div>
                </div>

                {/* Upstream Handoff Bridge */}
                {data.upstream_summary && data.upstream_summary.handoff_note_tr && (
                  <div className="dbg-upstream-strip">
                    <div className="dbg-flag-row dbg-mono">
                      <span className="dbg-step-tag">ÖNCEKİ KATMANLARDAN GELEN GİRDİ</span>
                      <span className="dbg-badge dbg-badge--info">
                        K1-2: {data.upstream_summary.token_count} belirteç (
                        {data.upstream_summary.ambiguous_morph_token_count} çoklu-ek,{' '}
                        {data.upstream_summary.oov_token_count} OOV/özel ad)
                      </span>
                      <span className="dbg-badge dbg-badge--ok">
                        K3A CYK: {data.upstream_summary.cyk_atomic_unit_count} birim →{' '}
                        {data.upstream_summary.cyk_total_trees_received} ağaç
                      </span>
                      {data.wsd_shifted_count > 0 && (
                        <span className="dbg-badge dbg-badge--warn">
                          WSD Kayması: {data.wsd_shifted_count} belirteç
                        </span>
                      )}
                    </div>
                    <div className="dbg-upstream-note">{data.upstream_summary.handoff_note_tr}</div>
                  </div>
                )}

                {data.clause_options.length > 1 && (
                  <div className="dbg-presets">
                    <span className="dbg-presets-label">Tümce Seçimi:</span>
                    {data.clause_options.map((cl) => (
                      <button
                        key={cl.clause_index}
                        type="button"
                        className={`dbg-chip ${cl.is_selected ? 'dbg-chip--active' : ''}`}
                        onClick={() => {
                          setClauseIndex(cl.clause_index)
                          void executeSemantics({ clause_index: cl.clause_index })
                        }}
                      >
                        Tümce #{cl.clause_index}: &quot;{cl.raw_clause_text}&quot;
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}
          </>
        )}

        {/* ===================== BATCH-MODE INPUT & PARAMS ===================== */}
        {mode === 'batch' && (
          <>
            <div className="dbg-presets">
              <span className="dbg-presets-label">Hazır Örüntü Senaryoları:</span>
              {BATCH_DEBUG_PRESETS.map((bp) => {
                const joined = bp.lines.join('\n')
                return (
                  <button
                    key={bp.label}
                    type="button"
                    className={`dbg-chip ${batchText.trim() === joined ? 'dbg-chip--active' : ''}`}
                    title={bp.description}
                    onClick={() => {
                      setBatchText(joined)
                      setCorpusSourceLabel(null)
                      void executeBatch({ rawLinesText: joined })
                    }}
                  >
                    {bp.label}
                  </button>
                )
              })}
              <button
                type="button"
                className="dbg-mini-btn"
                disabled={corpusSampleLoading}
                onClick={() => void handleLoadCorpusSample()}
              >
                {corpusSampleLoading ? 'Yükleniyor…' : '↻ Derlemden 15 Gerçek POI Yükle'}
              </button>
            </div>

            <div>
              <textarea
                className="dbg-batch-textarea dbg-mono"
                value={batchText}
                onChange={(e) => {
                  setBatchText(e.target.value)
                  setCorpusSourceLabel(null)
                }}
                placeholder="Her satıra bir POI ifadesi yazın (en fazla 60 satır)…"
                aria-label="Çoklu POI analiz listesi"
              />
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 10,
                  flexWrap: 'wrap',
                  marginTop: 8,
                }}
              >
                <div className="dbg-flag-row dbg-mono" style={{ fontSize: 11.5, color: '#456658' }}>
                  <span>{batchLineCount} POI satırı hazır</span>
                  {corpusSourceLabel && (
                    <span className="dbg-badge dbg-badge--info">Kaynak: {corpusSourceLabel}</span>
                  )}
                </div>
                <button
                  type="button"
                  className="dbg-run-btn"
                  disabled={batchLoading}
                  onClick={() => void executeBatch()}
                >
                  {batchLoading
                    ? 'Örüntüler Çıkarılıyor…'
                    : `Tümünü Analiz Et & Örüntü Çıkar (${batchLineCount})`}
                </button>
              </div>
            </div>

            <div className="dbg-params-bar">
              <div className="dbg-param-item">
                <span>CYK Modu:</span>
                {(['auto', 'strict', 'relaxed'] as CYKGrammarMode[]).map((gm) => (
                  <button
                    key={gm}
                    type="button"
                    className={`dbg-chip ${grammarMode === gm ? 'dbg-chip--active' : ''}`}
                    onClick={() => {
                      setGrammarMode(gm)
                      void executeBatch({ grammar_mode: gm })
                    }}
                  >
                    {gm === 'auto' ? 'Otomatik' : gm === 'strict' ? 'Katı' : 'Gevşetilmiş'}
                  </button>
                ))}
              </div>

              <div className="dbg-param-item">
                <span>Min. Örüntü Desteği:</span>
                {[2, 3, 1].map((ms) => (
                  <button
                    key={ms}
                    type="button"
                    className={`dbg-chip ${minSupport === ms ? 'dbg-chip--active' : ''}`}
                    onClick={() => {
                      setMinSupport(ms)
                      void executeBatch({ min_pattern_support: ms })
                    }}
                  >
                    ≥ {ms} POI
                  </button>
                ))}
              </div>

              <div
                className="dbg-param-item"
                title="Özel işletme adının (örn. Köfteci Yusuf) zincir marka kavramı olarak önerilmesi için gereken en az şube/POI sayısı"
              >
                <span>Min. Zincir Eşiği:</span>
                {[3, 5, 10].map((mc) => (
                  <button
                    key={mc}
                    type="button"
                    className={`dbg-chip ${minChainSupport === mc ? 'dbg-chip--active' : ''}`}
                    onClick={() => {
                      setMinChainSupport(mc)
                      void executeBatch({ min_chain_support: mc })
                    }}
                  >
                    ≥ {mc} şube
                  </button>
                ))}
              </div>

              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={showSingletons}
                  onChange={(e) => setShowSingletons(e.target.checked)}
                />
                <span>Tekil (support=1) örüntüleri de göster</span>
              </label>
            </div>

            {batchError && <div className="dbg-error">{batchError}</div>}

            {batchData && (
              <div className="dbg-kpi-row">
                <div className="dbg-kpi">
                  <span>İşlenen POI</span>
                  <strong className="dbg-mono">
                    {batchData.parsed_pois} / {batchData.total_pois}
                  </strong>
                </div>
                <div className="dbg-kpi">
                  <span>Değerlendirilen Aday Ağaç</span>
                  <strong className="dbg-mono">{batchData.total_candidate_trees_evaluated}</strong>
                </div>
                <div className="dbg-kpi">
                  <span>Taranan İkili Alt-Ağaç</span>
                  <strong className="dbg-mono">{batchData.total_subtrees_extracted}</strong>
                </div>
                <div className="dbg-kpi">
                  <span>Taranan Anlamsal Dünya</span>
                  <strong className="dbg-mono">
                    {batchData.total_semantic_worlds_scanned ?? 0}
                  </strong>
                </div>
                <div className="dbg-kpi">
                  <span>Çapraz-Yapı Kavram</span>
                  <strong className="dbg-mono">{crossConcepts.length}</strong>
                </div>
                <div className="dbg-kpi">
                  <span>Yinelenen Dilbilgisel Kalıp</span>
                  <strong className="dbg-mono">{batchData.recurring_pattern_count}</strong>
                </div>
                <div className="dbg-kpi">
                  <span>Dağılımsal Çıkarım Önerisi</span>
                  <strong className="dbg-mono">{batchData.inductive_proposals.length}</strong>
                </div>
                <div className="dbg-kpi">
                  <span>Toplam Süre</span>
                  <strong className="dbg-mono">{batchData.total_ms.toFixed(1)} ms</strong>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* ===================== SINGLE-PHRASE INSPECTOR ===================== */}
      {mode === 'single' && data && (
        <div className="dbg-panel">
          <div className="dbg-subtabs" role="tablist">
            {(
              [
                [
                  'decisions',
                  `3.1 · Aday Dağılımı & Karar Gerekçesi (${data.candidates.length})`,
                ],
                ['tree', '3.2 · Anlambilim Ağacı, Çerçeveler & Alt-Ağaç Kalıpları'],
                [
                  'upstream',
                  `3.3 · Önceki Katman Girdileri & WSD (${data.token_provenance_and_wsd.length})`,
                ],
                ['all', 'Tümü (3.1 → 3.3)'],
                ['json', 'Ham JSON'],
              ] as Array<[SingleInspectorTab, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={singleTab === id}
                className={`dbg-subtab ${singleTab === id ? 'dbg-subtab--active' : ''}`}
                onClick={() => setSingleTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {/* 3.1 PROBABILISTIC LOGICAL REASONING (SEMANTIC WORLDS), 4-STAGE CASCADE & N-BEST */}
          {(singleTab === 'decisions' || singleTab === 'all') && (
            <div className="dbg-layer-card">
              {/* 3.1A: Probabilistic Logical Reasoning & Semantic Worlds */}
              {data.world_inference && data.world_inference.surviving_worlds_count > 0 && (
                <div className="dbg-worlds-section">
                  <div className="dbg-section-head">
                    <h3 className="dbg-section-title">
                      <span className="dbg-step-tag dbg-mono">MANTIKSAL MOTOR</span>
                      Anlamsal Yorum Dünyaları &amp; Birleşik Olasılıksal Çıkarım
                    </h3>
                    <div className="dbg-flag-row dbg-mono">
                      <span
                        className={`dbg-badge ${
                          data.world_inference.consensus_kind === 'reinforcing_consensus'
                            ? 'dbg-badge--ok'
                            : data.world_inference.consensus_kind === 'competing_worlds'
                              ? 'dbg-badge--warn'
                              : 'dbg-badge--info'
                        }`}
                      >
                        {data.world_inference.consensus_kind === 'reinforcing_consensus'
                          ? 'Uzlaşan Dünyalar (Birbirine Zıt Değil)'
                          : data.world_inference.consensus_kind === 'competing_worlds'
                            ? 'Yarışan Yorum Dünyaları'
                            : data.world_inference.consensus_kind === 'location_only'
                              ? 'Yalnızca Konum Referansı'
                              : 'Baskın Yorum Dünyası'}
                      </span>
                      <span className="dbg-badge dbg-badge--muted">
                        {data.world_inference.surviving_worlds_count} geçerli dünya
                        {data.world_inference.eliminated_worlds_count > 0
                          ? ` · ${data.world_inference.eliminated_worlds_count} çelişkili elendi`
                          : ''}
                      </span>
                    </div>
                  </div>

                  {/* Aggregated / Marginalized Cross-World Inference Banner */}
                  <div className="dbg-world-summary">
                    <div className="dbg-world-exec">{data.world_inference.executive_interpretation_tr}</div>
                    <div className="dbg-world-consensus">{data.world_inference.consensus_summary_tr}</div>

                    <div className="dbg-world-meta-grid">
                      {/* Identity Belief (Named vs Unnamed) */}
                      <div className="dbg-world-meta-box">
                        <div className="dbg-world-meta-title dbg-mono">
                          KİMLİK ÇIKARIMI (P(özel_isim | ifade))
                        </div>
                        <div className="dbg-world-id-row dbg-mono">
                          <span>
                            Özel İsim Belli:{' '}
                            <strong>
                              %{(data.world_inference.named_venue_probability * 100).toFixed(1)}
                            </strong>
                            {data.world_inference.dominant_proper_name
                              ? ` ("${data.world_inference.dominant_proper_name}")`
                              : ''}
                          </span>
                          <span>
                            Özel İsim Belirsiz:{' '}
                            <strong>
                              %{(data.world_inference.unnamed_venue_probability * 100).toFixed(1)}
                            </strong>
                          </span>
                        </div>
                        <div className="dbg-id-split-bar">
                          <div
                            className="dbg-id-split-named"
                            style={{
                              width: `${Math.round(data.world_inference.named_venue_probability * 100)}%`,
                            }}
                          />
                        </div>
                      </div>

                      {/* Marginalized Venue Distribution */}
                      {data.world_inference.marginalized_venues.length > 0 && (
                        <div className="dbg-world-meta-box">
                          <div className="dbg-world-meta-title dbg-mono">
                            BİRLEŞİK MEKÂN DAĞILIMI (Σ_W P(W) · P(V | W))
                          </div>
                          <div className="dbg-venue-bars">
                            {data.world_inference.marginalized_venues.slice(0, 6).map((v) => (
                              <div
                                key={`marg-${v.concept_id}`}
                                className="dbg-venue-bar-row dbg-mono"
                                title={v.rationale_tr}
                              >
                                <span className="dbg-venue-lbl">
                                  {v.label_tr}
                                  {v.is_dynamic_specialization ? ' *' : ''}
                                </span>
                                <div className="dbg-venue-track">
                                  <div
                                    className={`dbg-venue-fill ${
                                      v.compatibility_delta <= -0.35
                                        ? 'dbg-venue-fill--suppressed'
                                        : ''
                                    }`}
                                    style={{
                                      width: `${Math.max(2, Math.round(v.probability * 100))}%`,
                                    }}
                                  />
                                </div>
                                <span className="dbg-venue-pct">
                                  %{(v.probability * 100).toFixed(1)}
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Individual Semantic Worlds Cards */}
                  <div className="dbg-world-cards">
                    {data.world_inference.worlds.map((w) => (
                      <div
                        key={w.world_id}
                        className={`dbg-world-card ${
                          w.world_rank === 1 ? 'dbg-world-card--top' : ''
                        }`}
                      >
                        <div className="dbg-section-head">
                          <div className="dbg-flag-row dbg-mono">
                            <span className="dbg-step-tag">DÜNYA #{w.world_rank}</span>
                            <span className="dbg-badge dbg-badge--info">{w.branch_label_tr}</span>
                            <span className="dbg-badge dbg-badge--muted">{w.source_brackets}</span>
                            <span
                              className={`dbg-badge ${
                                w.has_proper_name ? 'dbg-badge--ok' : 'dbg-badge--warn'
                              }`}
                            >
                              {w.has_proper_name
                                ? `Özel İsim: "${w.proper_name_text ?? ''}"`
                                : 'Özel İsim Belirsiz'}
                            </span>
                          </div>
                          <strong className="dbg-mono" style={{ fontSize: 14, color: '#113a2e' }}>
                            %{(w.world_posterior * 100).toFixed(1)}
                          </strong>
                        </div>

                        <div className="dbg-world-gloss">{w.gloss_tr}</div>

                        {/* Logical Predicates */}
                        {w.predicates.length > 0 && (
                          <div className="dbg-pred-row dbg-mono">
                            {w.predicates.map((pr, pIdx) => (
                              <span
                                key={pIdx}
                                className={`dbg-pred-chip ${pr.negated ? 'dbg-pred-chip--neg' : ''}`}
                                title={pr.explanation_tr || pr.notation}
                              >
                                {pr.notation}
                              </span>
                            ))}
                          </div>
                        )}

                        {/* Propagated Trait Vector (α(role) attenuation) */}
                        {w.propagated_traits.length > 0 && (
                          <div className="dbg-trait-row dbg-mono">
                            <span className="dbg-trait-kicker">Yayılan Nitelikler:</span>
                            {w.propagated_traits.map((tr, tIdx) => (
                              <span
                                key={tIdx}
                                className="dbg-trait-chip"
                                title={tr.explanation_tr}
                              >
                                {tr.source_span} (α={tr.transmission_alpha.toFixed(2)}) →{' '}
                                <strong>
                                  {tr.axis}: {tr.value >= 0 ? '+' : ''}
                                  {tr.value.toFixed(2)}
                                </strong>
                              </span>
                            ))}
                          </div>
                        )}

                        {/* Per-World Venue Distribution P(V | W) */}
                        {w.venue_distribution.length > 0 && (
                          <div className="dbg-world-venues">
                            <div className="dbg-world-meta-title dbg-mono">
                              BU DÜNYADA MEKÂN DAĞILIMI P(V | W)
                              {w.construction_prior_id
                                ? ` · Öncül: ${w.construction_prior_id} (N=${w.construction_sample_n.toLocaleString('tr-TR')})`
                                : ''}
                            </div>
                            <div className="dbg-world-venue-pills dbg-mono">
                              {w.venue_distribution.slice(0, 7).map((v) => (
                                <span
                                  key={`${w.world_id}-${v.concept_id}`}
                                  className={`dbg-wvenue-pill ${
                                    v.compatibility_delta <= -0.45
                                      ? 'dbg-wvenue-pill--down'
                                      : v.compatibility_delta >= 0.25
                                        ? 'dbg-wvenue-pill--up'
                                        : ''
                                  }`}
                                  title={`Derlem öncülü: %${(v.prior_prob * 100).toFixed(1)} · Uyum Δ=${v.compatibility_delta.toFixed(2)} · ${v.rationale_tr}`}
                                >
                                  <span>{v.label_tr}:</span>{' '}
                                  <strong>%{(v.probability * 100).toFixed(1)}</strong>
                                  {Math.abs(v.compatibility_delta) >= 0.05 && (
                                    <span className="dbg-wvenue-delta">
                                      ({v.compatibility_delta >= 0 ? '+' : ''}
                                      {v.compatibility_delta.toFixed(2)})
                                    </span>
                                  )}
                                </span>
                              ))}
                              {/* Always surface sharply suppressed venues (e.g. Bar/Nightlife) even if ranked >7! */}
                              {w.venue_distribution
                                .slice(7)
                                .filter((v) => v.compatibility_delta <= -0.45)
                                .map((v) => (
                                  <span
                                    key={`${w.world_id}-supp-${v.concept_id}`}
                                    className="dbg-wvenue-pill dbg-wvenue-pill--down"
                                    title={`Derlem öncülü: %${(v.prior_prob * 100).toFixed(1)} → Sonsal: %${(v.probability * 100).toFixed(2)} · ${v.rationale_tr}`}
                                  >
                                    <span>{v.label_tr}:</span>{' '}
                                    <strong>
                                      %{(v.prior_prob * 100).toFixed(1)} → %
                                      {(v.probability * 100).toFixed(1)}
                                    </strong>
                                    <span className="dbg-wvenue-delta">
                                      ({v.compatibility_delta.toFixed(2)})
                                    </span>
                                  </span>
                                ))}
                            </div>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>

                  {/* World-Level Logical Contradiction Eliminations */}
                  {data.world_inference.eliminated_worlds.length > 0 && (
                    <div className="dbg-elim-box">
                      <div className="dbg-flag-row dbg-mono">
                        <span className="dbg-badge dbg-badge--err">
                          DÜNYA DÜZEYİNDE MANTIKSAL ÇELİŞKİ (
                          {data.world_inference.eliminated_worlds.length})
                        </span>
                        <span style={{ fontSize: 11.5, color: '#6b291d' }}>
                          Yalnızca çelişen rol dünyası elendi; aynı ağacın geçerli kardeş dünyası
                          korundu.
                        </span>
                      </div>
                      {data.world_inference.eliminated_worlds.map((ew, eIdx) => (
                        <div key={eIdx} style={{ fontSize: 11.5, color: '#5b261c' }}>
                          <strong className="dbg-mono">[{ew.rule_code}]</strong> {ew.world_label_tr}{' '}
                          — {ew.reason_tr}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="dbg-section-head" style={{ marginTop: 14 }}>
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 3.1</span>
                  Genelden Özele 4 Kademeli Anlambilim Süzgeci &amp; Olasılıksal Sıralama
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  Yalnızca mantıksal imkânsızlar elenir · Nadir yorumlar düşük olasılıkla korunur ·
                  T={data.softmax_temperature.toFixed(2)}
                </span>
              </div>

              {/* 4-Stage Coarse-to-Fine Funnel Strip */}
              {data.cascade_summary && data.cascade_summary.total_input_candidates > 0 && (
                <div className="dbg-funnel-grid">
                  <div className="dbg-funnel-step">
                    <span className="dbg-funnel-kicker dbg-mono">GİRDİ · K3A CYK × K2 MORF</span>
                    <span className="dbg-funnel-val dbg-mono">
                      {data.cascade_summary.total_input_candidates} aday dal
                    </span>
                    <span className="dbg-funnel-sub">
                      Dilbilgisi ve morfolojinin ürettiği tüm olası dallar
                    </span>
                  </div>
                  <div className="dbg-funnel-step dbg-funnel-step--gate">
                    <span className="dbg-funnel-kicker dbg-mono">KADEME 1 · MANTIKSAL KAPI</span>
                    <span className="dbg-funnel-val dbg-mono">
                      {data.cascade_summary.stage1_eliminated_count > 0
                        ? `-${data.cascade_summary.stage1_eliminated_count} elendi → ${data.cascade_summary.stage1_surviving_count} geçerli`
                        : `0 ihlal → ${data.cascade_summary.stage1_surviving_count} geçerli`}
                    </span>
                    <span className="dbg-funnel-sub">
                      Sahipsiz ünvan / kopuk sayısal niteleyici elemesi
                    </span>
                  </div>
                  <div className="dbg-funnel-step">
                    <span className="dbg-funnel-kicker dbg-mono">KADEME 2–3 · ROL &amp; KAVRAM</span>
                    <span className="dbg-funnel-val dbg-mono">
                      {data.cascade_summary.distinct_semantic_readings_count} farklı okuma
                    </span>
                    <span className="dbg-funnel-sub">
                      Yüksek: {data.cascade_summary.high_plausibility_count} · Orta:{' '}
                      {data.cascade_summary.medium_plausibility_count} · Nadir:{' '}
                      {data.cascade_summary.low_rare_plausibility_count}
                    </span>
                  </div>
                  <div className="dbg-funnel-step dbg-funnel-step--rank">
                    <span className="dbg-funnel-kicker dbg-mono">KADEME 4 · BASKIN OKUMA</span>
                    <span className="dbg-funnel-val dbg-mono">
                      {data.semantic_reading_groups[0]
                        ? `%${(data.semantic_reading_groups[0].combined_posterior_prob * 100).toFixed(1)}`
                        : '—'}
                    </span>
                    <span className="dbg-funnel-sub">
                      {data.semantic_reading_groups[0]
                        ? `${data.semantic_reading_groups[0].tree_count} eşdeğer ağaç toplamı`
                        : 'Aday bulunamadı'}
                    </span>
                  </div>
                </div>
              )}

              {/* Grouped Distinct Semantic Slot Readings */}
              {data.semantic_reading_groups && data.semantic_reading_groups.length > 0 && (
                <div>
                  <div className="dbg-section-head" style={{ marginBottom: 6 }}>
                    <span style={{ fontSize: 12.5, fontWeight: 700, color: '#184438' }}>
                      Anlamsal Okuma Grupları (Eşdeğer Parantezlemeler Birleştirilmiş)
                    </span>
                    <span className="dbg-mono" style={{ fontSize: 11, color: '#4c6d5f' }}>
                      İlgili aday ağaca atlamak için bir okuma kartına tıklayın
                    </span>
                  </div>
                  <div className="dbg-reading-groups">
                    {data.semantic_reading_groups.map((grp) => (
                      <button
                        key={`grp-${grp.group_rank}-${grp.slot_summary_tr}`}
                        type="button"
                        className={`dbg-reading-card ${
                          grp.group_rank === 1 ? 'dbg-reading-card--top' : ''
                        }`}
                        onClick={() => {
                          const target = data.candidates.find(
                            (c) => c.rank === grp.best_candidate_rank,
                          )
                          if (target) handleSelectCandidate(target)
                        }}
                      >
                        <div className="dbg-section-head">
                          <div className="dbg-slot-pill-row">
                            <span className="dbg-step-tag dbg-mono">#{grp.group_rank}</span>
                            {grp.semantic_slots.length > 0 ? (
                              grp.semantic_slots.map((sl, sIdx) => (
                                <span
                                  key={sIdx}
                                  className={`dbg-slot-pill ${
                                    sl.slot_kind === 'UNATTESTED_MODIFIER' ||
                                    sl.slot_kind === 'UNATTESTED_VENUE_EXT' ||
                                    sl.plausibility_note_tr
                                      ? 'dbg-slot-pill--warn'
                                      : ''
                                  }`}
                                  title={sl.plausibility_note_tr || sl.slot_label_tr}
                                >
                                  <strong>{sl.raw_text}</strong>
                                  <span className="dbg-slot-role dbg-mono">
                                    ({sl.slot_label_tr})
                                  </span>
                                </span>
                              ))
                            ) : (
                              <span className="dbg-mono" style={{ fontSize: 12 }}>
                                {grp.slot_summary_tr}
                              </span>
                            )}
                          </div>
                          <div className="dbg-flag-row dbg-mono">
                            <span
                              className={`dbg-badge ${
                                grp.plausibility_tier === 'high'
                                  ? 'dbg-badge--ok'
                                  : grp.plausibility_tier === 'medium'
                                    ? 'dbg-badge--warn'
                                    : 'dbg-badge--muted'
                              }`}
                            >
                              {grp.plausibility_tier === 'high'
                                ? 'Yüksek Uyum'
                                : grp.plausibility_tier === 'medium'
                                  ? 'Olası / Orta'
                                  : 'Düşük / Nadir'}
                            </span>
                            <span className="dbg-badge dbg-badge--info">
                              {grp.tree_count} ağaç
                            </span>
                            <strong style={{ fontSize: 13, color: '#113a2e' }}>
                              %{(grp.combined_posterior_prob * 100).toFixed(1)}
                            </strong>
                          </div>
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {data.candidates.length === 0 ? (
                <div className="dbg-empty">
                  Katman 3A bu ifade için değerlendirilecek sözdizimi ağacı üretemedi.
                </div>
              ) : (
                <>
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Parantezleme &amp; Yuva Okuması</th>
                          <th>Alan / Kavram &amp; Keşif Adayları</th>
                          <th>Skor Dökümü (CYK + Anl + Büt + Kav)</th>
                          <th>Sonsal Olasılık</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.candidates.map((cand) => {
                          const isSel = selectedCandidate?.rank === cand.rank
                          return (
                            <tr
                              key={`cand-${cand.rank}-${cand.brackets}`}
                              className={`dbg-row--clickable ${isSel ? 'dbg-row--expanded' : ''}`}
                              onClick={() => handleSelectCandidate(cand)}
                            >
                              <td className="dbg-mono">
                                <strong>#{cand.rank}</strong>
                                {cand.is_winner ? (
                                  <span
                                    className="dbg-badge dbg-badge--ok"
                                    style={{ display: 'block', marginTop: 4 }}
                                  >
                                    Baskın
                                  </span>
                                ) : (
                                  <span
                                    className={`dbg-badge ${
                                      cand.plausibility_tier === 'high'
                                        ? 'dbg-badge--ok'
                                        : cand.plausibility_tier === 'medium'
                                          ? 'dbg-badge--warn'
                                          : 'dbg-badge--muted'
                                    }`}
                                    style={{ display: 'block', marginTop: 4 }}
                                  >
                                    {cand.plausibility_tier === 'high'
                                      ? 'Yüksek'
                                      : cand.plausibility_tier === 'medium'
                                        ? 'Olası'
                                        : 'Nadir'}
                                  </span>
                                )}
                              </td>
                              <td>
                                <div className="dbg-mono" style={{ fontSize: 12 }}>
                                  <strong>{cand.brackets}</strong>
                                  {cand.is_colloquial_fallback && (
                                    <span
                                      className="dbg-badge dbg-badge--warn"
                                      style={{ marginLeft: 5 }}
                                    >
                                      relaxed
                                    </span>
                                  )}
                                </div>
                                <div style={{ fontSize: 11.5, color: '#1b5542', marginTop: 3 }}>
                                  {cand.slot_summary_tr || cand.semantic_pattern_tr}
                                </div>
                                {cand.leaf_morph_assignments.length > 0 && (
                                  <div className="dbg-flag-row dbg-mono" style={{ marginTop: 4 }}>
                                    {cand.leaf_morph_assignments.map((la) => (
                                      <span
                                        key={`${cand.rank}-la-${la.token_index}-${la.annotated_chain}`}
                                        className={`dbg-badge ${
                                          la.is_alternative_reading
                                            ? 'dbg-badge--info'
                                            : 'dbg-badge--muted'
                                        }`}
                                        title={`Katman-2 olasılığı: ${la.word_prob.toFixed(2)} · Baş rolü: ${la.effective_head_role}`}
                                      >
                                        {la.annotated_chain} ({la.word_prob.toFixed(2)})
                                        {la.is_alternative_reading ? ' · ALT' : ''}
                                      </span>
                                    ))}
                                  </div>
                                )}
                                {cand.cohesion_notes.map((n, nIdx) => (
                                  <div
                                    key={nIdx}
                                    style={{
                                      fontSize: 10.5,
                                      color:
                                        cand.entity_cohesion_bonus >= 0 ? '#186342' : '#9c3221',
                                      marginTop: 2,
                                    }}
                                  >
                                    {n}
                                  </div>
                                ))}
                              </td>
                              <td>
                                <div className="dbg-flag-row dbg-mono">
                                  {cand.is_location_only_reference ? (
                                    <span className="dbg-badge dbg-badge--warn">
                                      LOCATION_ONLY_REF
                                    </span>
                                  ) : cand.composed_concept_ids.length > 0 ? (
                                    <>
                                      <span className="dbg-badge dbg-badge--info">
                                        {cand.domain_root_label_tr || cand.domain_root}
                                      </span>
                                      {cand.composed_concept_ids.map((cid) => (
                                        <span key={cid} className="dbg-badge dbg-badge--ok">
                                          {cid}
                                        </span>
                                      ))}
                                    </>
                                  ) : (
                                    <span className="dbg-badge dbg-badge--warn">
                                      Ontoloji Dışı (Keşif Adayı)
                                    </span>
                                  )}
                                </div>
                                {cand.discovery_candidates.length > 0 && (
                                  <div
                                    className="dbg-mono"
                                    style={{ fontSize: 10.5, color: '#456859', marginTop: 4 }}
                                  >
                                    Keşif:{' '}
                                    {cand.discovery_candidates.map((c) => `"${c}"`).join(', ')}
                                  </div>
                                )}
                              </td>
                              <td className="dbg-mono" style={{ fontSize: 11 }}>
                                <div>
                                  CYK: {cand.structural_prior.toFixed(3)} + Anl:{' '}
                                  {cand.semantic_bonus >= 0 ? '+' : ''}
                                  {cand.semantic_bonus.toFixed(2)}
                                  {cand.entity_cohesion_bonus !== 0 && (
                                    <>
                                      {' '}
                                      + Büt: {cand.entity_cohesion_bonus >= 0 ? '+' : ''}
                                      {cand.entity_cohesion_bonus.toFixed(2)}
                                    </>
                                  )}
                                  {cand.conceptual_plausibility_bonus !== 0 && (
                                    <>
                                      {' '}
                                      + Kav: {cand.conceptual_plausibility_bonus >= 0 ? '+' : ''}
                                      {cand.conceptual_plausibility_bonus.toFixed(2)}
                                    </>
                                  )}
                                  {cand.morph_prior_adjustment !== 0 && (
                                    <>
                                      {' '}
                                      + Morf: {cand.morph_prior_adjustment >= 0 ? '+' : ''}
                                      {cand.morph_prior_adjustment.toFixed(3)}
                                    </>
                                  )}
                                  {cand.lexical_grounding_bonus !== 0 && (
                                    <>
                                      {' '}
                                      + Söz: +{cand.lexical_grounding_bonus.toFixed(2)}
                                    </>
                                  )}
                                </div>
                                <div style={{ color: '#13352f', fontWeight: 700, marginTop: 2 }}>
                                  Toplam = {cand.total_score.toFixed(4)}
                                </div>
                              </td>
                              <td className="dbg-mono">
                                <div className="dbg-prob-bar-wrap">
                                  <div className="dbg-prob-bar">
                                    <div
                                      className={`dbg-prob-fill ${
                                        cand.is_winner ? '' : 'dbg-prob-fill--warn'
                                      }`}
                                      style={{
                                        width: `${Math.min(100, Math.round(cand.posterior_prob * 100))}%`,
                                      }}
                                    />
                                  </div>
                                  <strong>{(cand.posterior_prob * 100).toFixed(1)}%</strong>
                                </div>
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>

                  {/* Stage 1 Hard Logical Gate Eliminations (Transparent Audit Drawer) */}
                  {data.eliminated_candidates && data.eliminated_candidates.length > 0 && (
                    <div className="dbg-elim-box">
                      <div className="dbg-section-head">
                        <div className="dbg-flag-row">
                          <span className="dbg-badge dbg-badge--err dbg-mono">
                            KADEME 1 · MANTIKSAL ELEME ({data.eliminated_candidates.length} dal ·
                            %0.0)
                          </span>
                          <span style={{ fontSize: 12, color: '#6b291d', fontWeight: 600 }}>
                            Gerçekten mantıksal olarak geçersiz olan dallar olasılık dağılımından
                            açık gerekçeyle çıkarıldı
                          </span>
                        </div>
                        <button
                          type="button"
                          className="dbg-mini-btn"
                          onClick={() => setShowEliminated((prev) => !prev)}
                        >
                          {showEliminated ? 'Gizle ▲' : 'Elenenleri Göster ▼'}
                        </button>
                      </div>
                      {showEliminated && (
                        <div className="dbg-table-wrap">
                          <table className="dbg-table">
                            <thead>
                              <tr>
                                <th>Elenen Parantezleme</th>
                                <th>Kural</th>
                                <th>Sorunlu Parça</th>
                                <th>Mantıksal Eleme Gerekçesi</th>
                              </tr>
                            </thead>
                            <tbody>
                              {data.eliminated_candidates.map((el, eIdx) => (
                                <tr key={`elim-${eIdx}-${el.brackets}`}>
                                  <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                                    <strong>{el.brackets}</strong>
                                    <div style={{ fontSize: 10.5, color: '#6d7f75' }}>
                                      CYK prior: {el.structural_prior.toFixed(3)}
                                    </div>
                                  </td>
                                  <td className="dbg-mono">
                                    <span className="dbg-badge dbg-badge--err">
                                      {el.elimination_rule_label_tr}
                                    </span>
                                    <div style={{ fontSize: 10, color: '#7a4439', marginTop: 2 }}>
                                      {el.elimination_rule_code}
                                    </div>
                                  </td>
                                  <td className="dbg-mono">
                                    <strong>&quot;{el.offending_span}&quot;</strong>
                                  </td>
                                  <td style={{ fontSize: 11.5, color: '#4d231b' }}>
                                    {el.elimination_reason_tr}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )}

                  {/* Selected Candidate Explicit Decision Audit ("Neden Bu Karar Verildi?") */}
                  {selectedCandidate && (
                    <div className="dbg-decision-card">
                      <div className="dbg-section-head">
                        <div className="dbg-flag-row">
                          <span className="dbg-step-tag dbg-mono">
                            KARAR GEREKÇESİ · ADAY #{selectedCandidate.rank}
                          </span>
                          <strong className="dbg-mono" style={{ fontSize: 12.5 }}>
                            {selectedCandidate.brackets}
                          </strong>
                        </div>
                        <span className="dbg-badge dbg-badge--ok dbg-mono">
                          Toplam {selectedCandidate.total_score.toFixed(4)} →{' '}
                          {(selectedCandidate.posterior_prob * 100).toFixed(1)}%
                        </span>
                      </div>

                      {selectedCandidate.decision_verdict_tr && (
                        <div className="dbg-decision-verdict">
                          {selectedCandidate.decision_verdict_tr}
                        </div>
                      )}

                      {selectedCandidate.decision_factors.length > 0 && (
                        <div className="dbg-factor-list">
                          {selectedCandidate.decision_factors.map((fac, fIdx) => (
                            <div key={fIdx} className="dbg-factor-row">
                              <div>
                                <span
                                  className={`dbg-badge dbg-mono ${
                                    fac.source_layer === 'L3A_CYK'
                                      ? 'dbg-badge--info'
                                      : fac.source_layer === 'L3B_COHESION'
                                        ? fac.delta >= 0
                                          ? 'dbg-badge--ok'
                                          : 'dbg-badge--err'
                                        : 'dbg-badge--ok'
                                  }`}
                                >
                                  {LAYER_LABELS_TR[fac.source_layer] ?? fac.source_layer}
                                </span>
                              </div>
                              <div
                                className={`dbg-factor-delta dbg-mono ${
                                  fac.delta >= 0
                                    ? 'dbg-factor-delta--pos'
                                    : 'dbg-factor-delta--neg'
                                }`}
                              >
                                {fac.delta >= 0 ? '+' : ''}
                                {fac.delta.toFixed(3)}
                              </div>
                              <div>
                                <div className="dbg-mono" style={{ fontWeight: 700, color: '#143830' }}>
                                  {fac.kind}{' '}
                                  <span style={{ fontWeight: 500, color: '#4c6d5f' }}>
                                    · &quot;{fac.span_text}&quot;
                                  </span>
                                </div>
                                <div style={{ color: '#2b4d41', marginTop: 2 }}>
                                  {fac.explanation_tr}
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* 3.2 SEMANTIC TREE, FRAMES & EXTRACTED GRAMMATICAL SUBTREES */}
          {(singleTab === 'tree' || singleTab === 'all') && selectedCandidate && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 3.2</span>
                  Aday #{selectedCandidate.rank} Bileşimsel Anlambilim Ağacı, Çerçeveler &amp;
                  Alt-Ağaç Kalıpları
                </h3>
                <span className="dbg-badge dbg-badge--ok dbg-mono">
                  Posterior: {(selectedCandidate.posterior_prob * 100).toFixed(1)}% ·{' '}
                  {selectedCandidate.brackets}
                </span>
              </div>

              {/* Interactive Bottom-Up Semantic Tree */}
              <div className="dbg-cyk-tree-stage">
                <div className="dbg-section-head" style={{ marginBottom: 10 }}>
                  <span
                    className="dbg-mono"
                    style={{ fontSize: 12, fontWeight: 700, color: '#13352f' }}
                  >
                    Aşağıdan Yukarı Bileşimsel Ağaç (Operatör detayını görmek için düğüme tıklayın)
                  </span>
                  <span className="dbg-badge dbg-badge--muted dbg-mono">
                    {selectedCandidate.semantic_pattern_tr}
                  </span>
                </div>
                <div className="dbg-cyk-tree-scroll">
                  <SemanticTreeNodeView
                    node={selectedCandidate.semantic_tree}
                    selectedNode={selectedNode}
                    onSelect={setSelectedNode}
                  />
                </div>

                {selectedNode && (
                  <div className="dbg-sem-node-inspector">
                    <div className="dbg-flag-row dbg-mono">
                      <span className="dbg-step-tag">{selectedNode.operator}</span>
                      <strong>&quot;{selectedNode.raw_text}&quot;</strong>
                      <span className="dbg-badge dbg-badge--info">
                        {selectedNode.semantic_role_label_tr}
                      </span>
                      <span className="dbg-badge dbg-badge--muted">
                        {selectedNode.category} / {selectedNode.rule}
                      </span>
                      <span className="dbg-badge dbg-badge--ok">
                        yerel: {selectedNode.local_bonus >= 0 ? '+' : ''}
                        {selectedNode.local_bonus.toFixed(3)} · birikimli:{' '}
                        {selectedNode.cumulative_bonus.toFixed(3)}
                      </span>
                    </div>
                    <div style={{ fontSize: 12, color: '#27473c', marginTop: 6 }}>
                      {selectedNode.step_explanation}
                    </div>
                    {selectedNode.supporting_chains.length > 0 && (
                      <div
                        className="dbg-mono"
                        style={{ fontSize: 11, color: '#185c3e', marginTop: 4 }}
                      >
                        Katman-2 kök-ek izi: {selectedNode.supporting_chains.join(' | ')}
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Extracted Semantic Frames: WHAT / WHERE / HOW / COORD */}
              <div className="dbg-sem-frames-grid">
                <div className="dbg-sem-frame-card">
                  <div className="dbg-sem-frame-title dbg-mono">
                    WHAT · Özne Mekân Çerçevesi (SubjectEntityFrame)
                  </div>
                  {selectedCandidate.is_location_only_reference ? (
                    <div className="dbg-empty">
                      <strong>Yalnızca Konum Referansı (LOCATION_ONLY_REF):</strong> Bağımsız bir
                      mekân türü belirtmediği için güvenli çekinme işaretlendi.
                    </div>
                  ) : selectedCandidate.subject_entities.length === 0 ? (
                    <div className="dbg-empty">Özne mekân çerçevesi çıkarılmadı.</div>
                  ) : (
                    selectedCandidate.subject_entities.map((s, sIdx) => (
                      <div key={sIdx} className="dbg-sem-frame-item">
                        <div className="dbg-flag-row dbg-mono">
                          <strong>&quot;{s.raw_text}&quot;</strong>
                          <span className="dbg-badge dbg-badge--info">
                            {s.composition_operator}
                          </span>
                          <span className="dbg-badge dbg-badge--muted">{s.head_behavior}</span>
                        </div>
                        <div className="dbg-flag-row dbg-mono" style={{ marginTop: 4 }}>
                          {s.composed_concept_ids.length > 0 ? (
                            s.composed_concept_ids.map((cid) => (
                              <span key={cid} className="dbg-badge dbg-badge--ok">
                                ✓ {cid}
                              </span>
                            ))
                          ) : (
                            <span className="dbg-badge dbg-badge--warn">
                              Ontoloji dışı (keşif adayı)
                            </span>
                          )}
                          {s.suppressed_default_concept_id && (
                            <span className="dbg-badge dbg-badge--err">
                              ✗ Bastırılan: {s.suppressed_default_concept_id}
                            </span>
                          )}
                        </div>
                        {s.explanation && (
                          <div style={{ fontSize: 11.5, color: '#3b594c', marginTop: 4 }}>
                            {s.explanation}
                          </div>
                        )}
                      </div>
                    ))
                  )}
                </div>

                <div className="dbg-sem-frame-card">
                  <div className="dbg-sem-frame-title dbg-mono">
                    WHERE / HOW / COORD · Ayrıştırılan Eklentiler
                  </div>
                  {selectedCandidate.spatial_adjuncts.length === 0 &&
                  selectedCandidate.instrumental_adjuncts.length === 0 &&
                  selectedCandidate.coordinated_pairs.length === 0 ? (
                    <div className="dbg-empty">
                      Bu adayda konum (WHERE), araç (HOW) veya ortak-baş eşgüdüm eklentisi yok.
                    </div>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      {selectedCandidate.spatial_adjuncts.map((sp, idx) => (
                        <div key={`sp-${idx}`} className="dbg-sem-frame-item">
                          <div className="dbg-flag-row dbg-mono">
                            <span className="dbg-badge dbg-badge--info">WHERE (×0.00)</span>
                            <strong>&quot;{sp.raw_text}&quot;</strong>
                          </div>
                          <div style={{ fontSize: 11.5, color: '#3b594c', marginTop: 3 }}>
                            Referans: <strong>{sp.landmark_text}</strong>
                            {sp.landmark_concept_id ? ` (${sp.landmark_concept_id})` : ''} · İlişki:{' '}
                            <code className="dbg-mono">
                              {sp.relation_lemma} ({sp.relation_surface})
                            </code>
                          </div>
                        </div>
                      ))}
                      {selectedCandidate.instrumental_adjuncts.map((inst, idx) => (
                        <div key={`inst-${idx}`} className="dbg-sem-frame-item">
                          <div className="dbg-flag-row dbg-mono">
                            <span className="dbg-badge dbg-badge--warn">HOW / WITH (×0.20)</span>
                            <strong>&quot;{inst.raw_text}&quot;</strong>
                          </div>
                        </div>
                      ))}
                      {selectedCandidate.coordinated_pairs.map((cp, idx) => (
                        <div key={`cp-${idx}`} className="dbg-sem-frame-item">
                          <div className="dbg-flag-row dbg-mono">
                            <span className="dbg-badge dbg-badge--ok">SHARED HEAD</span>
                            <strong>
                              {cp.left_lemma} {cp.connector_surface} {cp.right_lemma} →{' '}
                              {cp.head_lemma}
                            </strong>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Extracted Pure Grammatical Subtree Patterns from THIS Candidate Tree */}
              {selectedCandidate.grammatical_subtrees.length > 0 && (
                <div>
                  <div className="dbg-section-head" style={{ marginBottom: 6 }}>
                    <span style={{ fontSize: 12.5, fontWeight: 700, color: '#184438' }}>
                      Bu Aday Ağaçtan Çıkarılan Saf Dilbilgisel Alt-Ağaç Örüntüleri (K1-2 + K3A →
                      K3B)
                    </span>
                    <span className="dbg-mono" style={{ fontSize: 11, color: '#4c6d5f' }}>
                      Çoklu POI&apos;de aynı kalıpları yakalamak için dış durum soyutlanır
                    </span>
                  </div>
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>Alt-Öbek &amp; Konum</th>
                          <th>Kanonik Saf Dilbilgisel Kalıp</th>
                          <th>Tam Biçimbilimsel İmza</th>
                          <th>Katman-3B Anlamsal Yorumu</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedCandidate.grammatical_subtrees.map((sub, idx) => (
                          <tr key={`${sub.start_token}-${sub.end_token}-${idx}`}>
                            <td>
                              <strong className="dbg-mono">&quot;{sub.raw_text}&quot;</strong>
                              <div className="dbg-flag-row" style={{ marginTop: 3 }}>
                                <span
                                  className={`dbg-badge dbg-mono ${
                                    sub.is_root ? 'dbg-badge--ok' : 'dbg-badge--info'
                                  }`}
                                >
                                  {sub.is_root ? 'Kök Öbek' : 'İç Alt-Ağaç'}
                                </span>
                                <span className="dbg-badge dbg-badge--muted dbg-mono">
                                  {sub.cyk_rule}
                                </span>
                              </div>
                            </td>
                            <td className="dbg-mono">
                              <strong style={{ color: '#114234' }}>{sub.canonical_pattern}</strong>
                              {sub.peeled_boundary_case && (
                                <div style={{ fontSize: 10.5, color: '#844e06', marginTop: 3 }}>
                                  Dış bağlanma eki (+{sub.peeled_boundary_case}) üst{' '}
                                  {sub.parent_rule} kuralı için soyuldu
                                </div>
                              )}
                            </td>
                            <td className="dbg-mono" style={{ fontSize: 11, color: '#436054' }}>
                              {sub.exact_signature}
                              <div style={{ fontSize: 10.5, color: '#5f7b6e', marginTop: 2 }}>
                                &quot;{sub.left_text}&quot; + &quot;{sub.right_text}&quot;
                              </div>
                            </td>
                            <td>
                              <div className="dbg-flag-row dbg-mono">
                                <span className="dbg-badge dbg-badge--ok">{sub.operator}</span>
                                {sub.concept_ids.map((cid) => (
                                  <span key={cid} className="dbg-badge dbg-badge--info">
                                    {cid}
                                  </span>
                                ))}
                              </div>
                              <div style={{ fontSize: 11, color: '#2b4d41', marginTop: 3 }}>
                                [{sub.left_semantic_role_tr}] + [{sub.right_semantic_role_tr}]
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Step-by-Step Composition Trace */}
              {selectedCandidate.composition_trace.length > 0 && (
                <div>
                  <div
                    style={{
                      fontSize: 12,
                      fontWeight: 700,
                      color: '#184438',
                      marginBottom: 6,
                    }}
                  >
                    Aşağıdan Yukarı Operatör İz Günlüğü
                  </div>
                  <div className="dbg-formula-box dbg-mono">
                    {selectedCandidate.composition_trace.map((line, i) => (
                      <div key={i}>
                        [{i + 1}] {line}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 3.3 UPSTREAM TOKEN EVIDENCE (L1-L2 -> L3A -> L3B WSD & FINAL ROLE) */}
          {(singleTab === 'upstream' || singleTab === 'all') && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 3.3</span>
                  Önceki Katmanlardan Gelen Belirteç Girdileri (K1-2 Zincirleri → K3A CYK → K3B
                  WSD)
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  WSD kayması: {data.wsd_shifted_count} belirteç
                </span>
              </div>

              <div className="dbg-table-wrap">
                <table className="dbg-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Belirteç &amp; Bayraklar</th>
                      <th>Katman 1-2 Aday Kök-Ek Zincirleri</th>
                      <th>Katman 3A CYK</th>
                      <th>Katman 3B Bağlamsal WSD</th>
                      <th>Nihai Rol &amp; Çarpan</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.token_provenance_and_wsd.map((tok) => (
                      <tr
                        key={tok.token_index}
                        className={tok.wsd_shifted ? 'dbg-row--expanded' : ''}
                      >
                        <td className="dbg-mono">#{tok.token_index}</td>
                        <td>
                          <strong style={{ fontSize: 13 }}>{tok.raw_token}</strong>
                          <div className="dbg-flag-row" style={{ marginTop: 4 }}>
                            {tok.is_typo_corrected && (
                              <span className="dbg-badge dbg-badge--warn dbg-mono">
                                K4 Yazım Onarımı
                              </span>
                            )}
                            {tok.is_honorific_title && (
                              <span className="dbg-badge dbg-badge--info">Ünvan</span>
                            )}
                            {tok.is_titled_person_member && (
                              <span className="dbg-badge dbg-badge--info">Ünvanlı Kişi</span>
                            )}
                            {tok.is_toponym && (
                              <span className="dbg-badge dbg-badge--muted">Toponim</span>
                            )}
                          </div>
                        </td>
                        <td className="dbg-mono" style={{ fontSize: 11 }}>
                          {tok.layer2_competing_chains.length === 0 ? (
                            <span className="dbg-badge dbg-badge--muted">OOV / Sözlük Dışı</span>
                          ) : (
                            <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                              {tok.layer2_competing_chains.map((ch, idx) => (
                                <div
                                  key={idx}
                                  style={{
                                    fontWeight: idx === 0 ? 700 : 400,
                                    color: idx === 0 ? '#123d31' : '#587568',
                                  }}
                                >
                                  {ch}
                                </div>
                              ))}
                              {tok.raw_top_head_role && (
                                <div style={{ fontSize: 10, color: '#456a5b', marginTop: 2 }}>
                                  Baş rolü: {tok.raw_top_head_role}
                                </div>
                              )}
                            </div>
                          )}
                        </td>
                        <td className="dbg-mono">
                          <div className="dbg-flag-row">
                            {tok.cyk_assigned_categories.length > 0 ? (
                              tok.cyk_assigned_categories.map((cat) => (
                                <span key={cat} className="dbg-badge dbg-badge--info">
                                  {cat}
                                </span>
                              ))
                            ) : (
                              <span style={{ color: '#83948a', fontSize: 11 }}>—</span>
                            )}
                          </div>
                        </td>
                        <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                          {tok.cond_top_sense_label ? (
                            <>
                              <strong>{tok.cond_top_sense_label}</strong>{' '}
                              {tok.cond_top_prob !== null
                                ? `(${tok.cond_top_prob.toFixed(2)})`
                                : ''}
                              {tok.cond_top_concept_id && (
                                <div style={{ fontSize: 10.5, color: '#17593d' }}>
                                  → {tok.cond_top_concept_id}
                                </div>
                              )}
                            </>
                          ) : (
                            <span style={{ color: '#83948a' }}>—</span>
                          )}
                          {tok.wsd_shifted && (
                            <span className="dbg-badge dbg-badge--warn" style={{ marginTop: 3 }}>
                              WSD Kayması
                            </span>
                          )}
                        </td>
                        <td>
                          <div className="dbg-flag-row dbg-mono">
                            <span
                              className={`dbg-badge ${
                                tok.final_role_multiplier === 0
                                  ? 'dbg-badge--err'
                                  : tok.final_role_multiplier >= 1.0
                                    ? 'dbg-badge--ok'
                                    : 'dbg-badge--warn'
                              }`}
                            >
                              {tok.final_phrase_role} (×{tok.final_role_multiplier.toFixed(2)})
                            </span>
                          </div>
                          <div style={{ fontSize: 10.5, color: '#536c61', marginTop: 3 }}>
                            {tok.final_role_reason}
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* SINGLE JSON TAB */}
          {singleTab === 'json' && (
            <div className="dbg-layer-card dbg-json-wrap">
              <div className="dbg-section-head">
                <div className="dbg-flag-row">
                  {selectedCandidate && (
                    <button
                      type="button"
                      className={`dbg-chip ${jsonScope === 'candidate' ? 'dbg-chip--active' : ''}`}
                      onClick={() => setJsonScope('candidate')}
                    >
                      Seçili Aday (#{selectedCandidate.rank})
                    </button>
                  )}
                  <button
                    type="button"
                    className={`dbg-chip ${jsonScope === 'full' ? 'dbg-chip--active' : ''}`}
                    onClick={() => setJsonScope('full')}
                  >
                    Tüm Yanıt JSON ({data.candidates.length} aday)
                  </button>
                </div>
                <button type="button" className="dbg-mini-btn" onClick={handleCopySingleJson}>
                  {copiedJson ? '✓ Kopyalandı' : 'JSON Kopyala'}
                </button>
              </div>
              <pre className="dbg-json-pre dbg-mono">
                {JSON.stringify(
                  jsonScope === 'candidate' && selectedCandidate ? selectedCandidate : data,
                  null,
                  2,
                )}
              </pre>
            </div>
          )}
        </div>
      )}

      {/* ===================== MULTI-POI BATCH INSPECTOR ===================== */}
      {mode === 'batch' && batchData && (
        <div className="dbg-panel">
          <div className="dbg-subtabs" role="tablist">
            {(
              [
                [
                  'world_schemas',
                  `Anlamsal Dünya Şemaları & İşaretçiler (${visibleWorldSchemas.length})`,
                ],
                [
                  'cross_concepts',
                  `Çapraz-Yapı Kavram Keşfi (${crossConcepts.length})`,
                ],
                [
                  'patterns',
                  `Saf Dilbilgisel → Anlamsal Alt-Ağaç (${visibleBatchPatterns.length})`,
                ],
                [
                  'proposals',
                  `Yapısal Analoji Önerileri (${batchData.inductive_proposals.length})`,
                ],
                [
                  'concepts',
                  `Yüzey Dal Birikimi (${batchData.weighted_concept_emergence.length})`,
                ],
                ['pois', `POI Listesi & Özet (${batchData.poi_summaries.length})`],
                ['json', 'Ham JSON'],
              ] as Array<[BatchInspectorTab, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={batchTab === id}
                className={`dbg-subtab ${batchTab === id ? 'dbg-subtab--active' : ''}`}
                onClick={() => setBatchTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {/* BATCH TAB 0: WORLD-DRIVEN MULTI-PART SEMANTIC SCHEMAS & ANCHORED MOTIFS */}
          {batchTab === 'world_schemas' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="dbg-upstream-strip">
                <div className="dbg-upstream-note">
                  <strong>Anlamsal Dünya Tabanlı Örüntü Keşfi (Aşama C):</strong> Her ifadenin
                  hayatta kalan <strong>tüm Anlamsal Yorum Dünyaları</strong> (ör. hem{' '}
                  <code>[[Seyyar Midyeci] Hüseyin]</code> hem <code>[Seyyar [Midyeci Hüseyin]]</code>)
                  olasılık ağırlıklarıyla taranır; çok-parçalı anlamsal şemalar ve başa/sona gelen
                  tekrarlı yapısal işaretçiler (<code>&quot;seyyar&quot; + &lt;MESLEK(-CI)&gt;</code>)
                  otomatik olarak biriktirilir.
                </div>
              </div>

              {/* Recurring Semi-Lexicalized Anchored Slot Motifs */}
              <div className="dbg-layer-card">
                <div className="dbg-section-head">
                  <h3 className="dbg-section-title">
                    <span className="dbg-step-tag dbg-mono">YAPISAL İŞARETÇİLER</span>
                    Tekrarlı Yarı-Sözcüksel Kalıplar (Slot-Anchored Motifs)
                  </h3>
                  <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                    Tekil gözlemler hafızada tutulur; ≥{batchData.min_pattern_support} ifadede
                    yinelendikçe aday olarak öne çıkar
                  </span>
                </div>
                {visibleAnchoredMotifs.length === 0 ? (
                  <div className="dbg-empty">
                    Henüz bu kümede yapısal işaretçi motifi oluşmadı.
                  </div>
                ) : (
                  <div className="dbg-motif-grid">
                    {visibleAnchoredMotifs.map((am) => (
                      <div
                        key={am.motif_id}
                        className={`dbg-motif-card ${
                          am.status === 'recurring_motif' ? 'dbg-motif-card--recurring' : ''
                        }`}
                      >
                        <div className="dbg-flag-row dbg-mono">
                          <span className="dbg-step-tag">{am.motif_id}</span>
                          <span
                            className={`dbg-badge ${
                              am.status === 'recurring_motif' ? 'dbg-badge--ok' : 'dbg-badge--muted'
                            }`}
                          >
                            {am.status_label_tr}
                          </span>
                          <span className="dbg-badge dbg-badge--info">
                            {am.poi_support} POI · Σp={am.weighted_support.toFixed(2)}
                          </span>
                        </div>
                        <div className="dbg-pat-formula dbg-mono" style={{ marginTop: 4 }}>
                          {am.motif_key}
                        </div>
                        <div style={{ fontSize: 11.5, color: '#39574b', lineHeight: 1.45 }}>
                          {am.rationale_tr}
                        </div>
                        <div className="dbg-flag-row" style={{ marginTop: 4 }}>
                          {am.example_pois.map((ep) => (
                            <button
                              key={ep}
                              type="button"
                              className="dbg-chip"
                              style={{ padding: '2px 7px', fontSize: 11 }}
                              onClick={() => handleDrillDownSingle(ep)}
                            >
                              {ep}
                            </button>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Multi-Part Semantic World Schema Cards */}
              {visibleWorldSchemas.length === 0 ? (
                <div className="dbg-empty">
                  Seçilen destek eşiğinde anlamsal dünya şeması bulunamadı.
                </div>
              ) : (
                visibleWorldSchemas.map((ws) => {
                  const isRec = ws.poi_support >= batchData.min_pattern_support
                  const isExp = Boolean(expandedSchemaIds[ws.schema_id])
                  return (
                    <div
                      key={ws.schema_id}
                      className={`dbg-pat-card ${isRec ? 'dbg-pat-card--recurring' : ''}`}
                    >
                      <div className="dbg-pat-head">
                        <div className="dbg-flag-row">
                          <span className="dbg-step-tag dbg-mono">{ws.schema_id}</span>
                          <span className="dbg-pat-formula dbg-mono">{ws.schema_signature}</span>
                          <span
                            className={`dbg-badge dbg-mono ${
                              isRec ? 'dbg-badge--ok' : 'dbg-badge--muted'
                            }`}
                          >
                            {ws.poi_support} POI · ağırlıklı Σp={ws.weighted_support.toFixed(2)}
                          </span>
                        </div>
                        <button
                          type="button"
                          className="dbg-mini-btn"
                          onClick={() =>
                            setExpandedSchemaIds((prev) => ({
                              ...prev,
                              [ws.schema_id]: !prev[ws.schema_id],
                            }))
                          }
                        >
                          {isExp
                            ? 'Dünya Örneklerini Gizle ▲'
                            : `${ws.instances.length} Dünya Örneğini Gör ▼`}
                        </button>
                      </div>

                      <div style={{ fontSize: 12, color: '#27493e', lineHeight: 1.45 }}>
                        {ws.summary_tr}
                      </div>

                      <div className="dbg-flag-row dbg-mono">
                        {ws.dominant_predicates.map((pr) => (
                          <span key={pr} className="dbg-badge dbg-badge--info">
                            {pr}
                          </span>
                        ))}
                        {ws.dominant_venues.map((vn) => (
                          <span key={vn} className="dbg-badge dbg-badge--ok">
                            → {vn}
                          </span>
                        ))}
                      </div>

                      {isExp && (
                        <div className="dbg-table-wrap">
                          <table className="dbg-table">
                            <thead>
                              <tr>
                                <th>Kaynak POI</th>
                                <th>Dünya &amp; Olasılık</th>
                                <th>Sözdizimi Dalı</th>
                                <th>Mantıksal Yorum &amp; Yüklemler</th>
                                <th>İncele</th>
                              </tr>
                            </thead>
                            <tbody>
                              {ws.instances.map((inst, idx) => (
                                <tr key={`${ws.schema_id}-${inst.poi_index}-${idx}`}>
                                  <td>
                                    <strong>{inst.poi_text}</strong>
                                  </td>
                                  <td className="dbg-mono">
                                    <span className="dbg-badge dbg-badge--ok">
                                      W#{inst.world_rank} ({(inst.world_posterior * 100).toFixed(0)}%)
                                    </span>
                                  </td>
                                  <td className="dbg-mono" style={{ fontSize: 11 }}>
                                    {inst.source_brackets}
                                  </td>
                                  <td>
                                    <div style={{ fontSize: 12, color: '#18372e' }}>
                                      {inst.gloss_tr}
                                    </div>
                                    <div
                                      className="dbg-flag-row dbg-mono"
                                      style={{ marginTop: 4 }}
                                    >
                                      {inst.predicates.slice(0, 6).map((pn) => (
                                        <span key={pn} className="dbg-pred-chip">
                                          {pn}
                                        </span>
                                      ))}
                                    </div>
                                  </td>
                                  <td>
                                    <button
                                      type="button"
                                      className="dbg-mini-btn"
                                      onClick={() => handleDrillDownSingle(inst.poi_text)}
                                    >
                                      Tekli İncele →
                                    </button>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )
                })
              )}
            </div>
          )}

          {/* BATCH TAB 0B: PREDICATE-GROUNDED CROSS-CONSTRUCTION CONCEPT DISCOVERY + TWO-TIER CHAIN GATE */}
          {batchTab === 'cross_concepts' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
              <div className="dbg-layer-card">
                <div className="dbg-section-head">
                  <h3 className="dbg-section-title">
                    <span className="dbg-step-tag dbg-mono">KATMAN 1 · TÜR KAVRAMLARI</span>
                    Mantıksal Yüklemlerden (SATAR_SUNAR · UZMANLIK · BİRLEŞİK_KAVRAM) Biriken Saf Kavramlar
                  </h3>
                  <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                    Özel ad/toponim içermez → az sayıda örnekten bile mantıksal analizle önerilebilir
                  </span>
                </div>
                {crossConcepts.length === 0 ? (
                  <div className="dbg-empty">
                    Bu kümede mantıksal yüklemlerden çıkarılan kavram adayı bulunamadı.
                  </div>
                ) : (
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>Kavram &amp; Türü</th>
                          <th>Keşif Durumu &amp; Ontoloji</th>
                          <th>Destek &amp; Yapı Çeşitliliği</th>
                          <th>Çapraz Mantıksal Kanıtlar (Hangi İfade · Hangi Yapı · Hangi Yüklem)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {crossConcepts.map((cc) => (
                          <tr key={`${cc.concept_term}-${cc.concept_kind}`}>
                            <td>
                              <div className="dbg-mono" style={{ fontSize: 13.5, fontWeight: 700 }}>
                                {cc.concept_term}
                              </div>
                              <span className="dbg-badge dbg-badge--info" style={{ marginTop: 4 }}>
                                {cc.concept_kind_label_tr}
                              </span>
                            </td>
                            <td>
                              <div className="dbg-flag-row">
                                <span
                                  className={`dbg-badge ${
                                    cc.status === 'cross_construction_verified'
                                      ? 'dbg-badge--ok'
                                      : cc.status === 'recurring_concept'
                                        ? 'dbg-badge--info'
                                        : 'dbg-badge--muted'
                                  }`}
                                >
                                  {cc.status_label_tr}
                                </span>
                                <span
                                  className={`dbg-badge ${
                                    cc.known_in_ontology ? 'dbg-badge--muted' : 'dbg-badge--warn'
                                  }`}
                                >
                                  {cc.known_in_ontology
                                    ? 'Ontolojide Kayıtlı'
                                    : 'Yeni Kavram Adayı'}
                                </span>
                              </div>
                              <div style={{ fontSize: 11, color: '#3b584d', marginTop: 4 }}>
                                {cc.rationale_tr}
                              </div>
                            </td>
                            <td className="dbg-mono">
                              <div>
                                <strong>{cc.poi_support} POI</strong> · Σp={cc.weighted_support.toFixed(2)}
                              </div>
                              <div style={{ fontSize: 10.5, color: '#1b5e40', marginTop: 2 }}>
                                {cc.distinct_construction_count} farklı yapı:{' '}
                                {cc.construction_types.join(' + ')}
                              </div>
                            </td>
                            <td>
                              <div className="dbg-evidence-list">
                                {cc.evidence.map((ev, eIdx) => (
                                  <button
                                    key={`${ev.poi_text}-${ev.construction_type}-${eIdx}`}
                                    type="button"
                                    className="dbg-evidence-pill dbg-mono"
                                    title={`${ev.source_brackets} — Tekli analizde incele`}
                                    onClick={() => handleDrillDownSingle(ev.poi_text)}
                                  >
                                    <strong>{ev.poi_text}</strong>
                                    <span>{ev.construction_type}</span>
                                    <code>{ev.predicate_notation}</code>
                                    <span>({(ev.world_posterior * 100).toFixed(0)}%)</span>
                                  </button>
                                ))}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              {/* Tier 2: Named Business / Chain Brand Evidence Gate */}
              <div className="dbg-layer-card">
                <div className="dbg-section-head">
                  <h3 className="dbg-section-title">
                    <span className="dbg-step-tag dbg-mono">KATMAN 2 · ZİNCİR / ÖZEL İŞLETME KAPISI</span>
                    Özel Ad &amp; Toponim Taşıyan Bütün İfadeler (Zincir Eşiği: ≥
                    {batchData.min_chain_support ?? minChainSupport} POI)
                  </h3>
                  <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                    Tekil/az şubeli özel işletmeler önerilmez; yaygın zincirler yüksek tekrarla adaylaşır
                  </span>
                </div>
                {chainCandidates.length === 0 ? (
                  <div className="dbg-empty">
                    Bu kümede özel ad veya toponimle sabitlenen bütün işletme ifadesi yok.
                  </div>
                ) : (
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>Özel İşletme / Kurum Adı</th>
                          <th>İki Katmanlı Kapı Kararı</th>
                          <th>Tekrar (Şube)</th>
                          <th>Ayrıştırılan Saf Tür Kavramları &amp; Gerekçe</th>
                        </tr>
                      </thead>
                      <tbody>
                        {chainCandidates.map((ch) => (
                          <tr key={ch.entity_text}>
                            <td className="dbg-mono">
                              <strong style={{ fontSize: 13 }}>{ch.entity_text}</strong>
                              {ch.has_toponym_anchor && ch.toponym_anchor_text && (
                                <div style={{ marginTop: 3 }}>
                                  <span className="dbg-badge dbg-badge--muted">
                                    Toponim: {ch.toponym_anchor_text}
                                  </span>
                                </div>
                              )}
                            </td>
                            <td>
                              <span
                                className={`dbg-badge ${
                                  ch.status === 'chain_brand_candidate'
                                    ? 'dbg-badge--ok'
                                    : ch.status === 'small_multi_branch_observing'
                                      ? 'dbg-badge--info'
                                      : 'dbg-badge--warn'
                                }`}
                              >
                                {ch.status_label_tr}
                              </span>
                            </td>
                            <td className="dbg-mono">
                              <strong>
                                {ch.exact_poi_count} / {ch.min_chain_support}
                              </strong>
                              <div style={{ fontSize: 10.5, color: '#4c695d' }}>
                                Σp={ch.weighted_support.toFixed(2)}
                              </div>
                            </td>
                            <td>
                              <div style={{ fontSize: 11.5, color: '#27463c', lineHeight: 1.45 }}>
                                {ch.rationale_tr}
                              </div>
                              {ch.decomposed_generic_concepts.length > 0 && (
                                <div className="dbg-flag-row dbg-mono" style={{ marginTop: 4 }}>
                                  {ch.decomposed_generic_concepts.map((dc) => (
                                    <span key={dc} className="dbg-pred-chip">
                                      → {dc}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* BATCH TAB 1: TWO-STAGE GRAMMATICAL -> SEMANTIC PATTERN CARDS */}
          {batchTab === 'patterns' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="dbg-upstream-strip">
                <div className="dbg-upstream-note">
                  <strong>İki Aşamalı Örüntü Keşfi:</strong> Önce <strong>Aşama A</strong>, tüm
                  POI&apos;lerin CYK ağaçlarından (iç içe alt-ağaçlar dahil) saf dilbilgisel
                  örüntüleri çıkarır; ardından <strong>Aşama B (Anlambilim Beyni)</strong> aynı
                  dilbilgisel kalıba uyan örnekleri sözlük/ontoloji bilgisiyle soyut bir anlamsal
                  çerçeveye bağlar ve sektörlere ayrıştırır.
                </div>
              </div>

              {visibleBatchPatterns.length === 0 ? (
                <div className="dbg-empty">
                  Seçilen minimum destek ({batchData.min_pattern_support} POI) ile yinelenen
                  dilbilgisel alt-ağaç örüntüsü bulunamadı. Tekil örüntüleri görmek için üstteki
                  kutucuğu işaretleyin.
                </div>
              ) : (
                visibleBatchPatterns.map((pat) => {
                  const isRecurring = pat.poi_support >= batchData.min_pattern_support
                  const isExpanded = Boolean(expandedPatIds[pat.pattern_id])
                  return (
                    <div
                      key={pat.pattern_id}
                      className={`dbg-pat-card ${isRecurring ? 'dbg-pat-card--recurring' : ''}`}
                    >
                      <div className="dbg-pat-head">
                        <div className="dbg-flag-row">
                          <span className="dbg-step-tag dbg-mono">{pat.pattern_id}</span>
                          <span className="dbg-pat-formula dbg-mono">{pat.canonical_pattern}</span>
                          <span
                            className={`dbg-badge dbg-mono ${
                              isRecurring ? 'dbg-badge--ok' : 'dbg-badge--muted'
                            }`}
                          >
                            {pat.poi_support} POI · ağırlıklı destek {pat.weighted_support.toFixed(2)}
                          </span>
                          {pat.nested_match_count > 0 && (
                            <span className="dbg-badge dbg-badge--info dbg-mono">
                              {pat.root_match_count} kök + {pat.nested_match_count} iç alt-ağaç
                            </span>
                          )}
                          {!pat.is_structurally_marked && (
                            <span className="dbg-badge dbg-badge--muted dbg-mono">
                              İşaretsiz yalın çift (analoji kapalı)
                            </span>
                          )}
                        </div>
                        <button
                          type="button"
                          className="dbg-mini-btn"
                          onClick={() =>
                            setExpandedPatIds((prev) => ({
                              ...prev,
                              [pat.pattern_id]: !prev[pat.pattern_id],
                            }))
                          }
                        >
                          {isExpanded
                            ? 'Eşleşen Örnekleri Gizle ▲'
                            : `Eşleşen ${pat.instances.length} Örneği Gör ▼`}
                        </button>
                      </div>

                      {/* Stage A (Pure Grammar) vs Stage B (Semantic Frame) Bridge */}
                      <div className="dbg-pat-bridge">
                        <div className="dbg-pat-stage-box">
                          <div className="dbg-sem-frame-title dbg-mono">
                            AŞAMA A · SAF DİLBİLGİSEL ÖRÜNTÜ (K1-2 + K3A)
                          </div>
                          <div className="dbg-mono" style={{ fontSize: 11.5, color: '#214539' }}>
                            CYK Kuralları: <strong>{pat.cyk_rules.join(', ')}</strong>
                          </div>
                          <div className="dbg-mono" style={{ fontSize: 11, color: '#4d6b5e' }}>
                            Tam biçimbilimsel varyantlar: {pat.exact_variants.join('  |  ')}
                          </div>
                        </div>

                        <div className="dbg-pat-stage-box dbg-pat-stage-box--sem">
                          <div className="dbg-sem-frame-title dbg-mono">
                            AŞAMA B · ANLAMSAL KALIP &amp; SEKTÖR AYRIŞMASI (K3B)
                          </div>
                          <div style={{ fontSize: 12.5, fontWeight: 700, color: '#133a55' }}>
                            {pat.induced_semantic_frame_tr}
                          </div>
                          <div style={{ fontSize: 11.5, color: '#294c5f', lineHeight: 1.45 }}>
                            {pat.semantic_specialization_summary_tr}
                          </div>
                        </div>
                      </div>

                      {/* Semantic Domain Specialization / Divergence Grid */}
                      <div className="dbg-spec-grid">
                        {pat.specializations.map((sg) => (
                          <div
                            key={`${pat.pattern_id}-${sg.domain_root}`}
                            className={`dbg-spec-card ${
                              sg.domain_root === 'unseen' ? 'dbg-spec-card--unseen' : ''
                            }`}
                          >
                            <div className="dbg-flag-row dbg-mono">
                              <span
                                className={`dbg-badge ${
                                  sg.domain_root === 'unseen'
                                    ? 'dbg-badge--warn'
                                    : sg.domain_root === 'location_only'
                                      ? 'dbg-badge--muted'
                                      : 'dbg-badge--ok'
                                }`}
                              >
                                {sg.domain_root_label_tr}
                              </span>
                              <span style={{ fontSize: 11, color: '#4a685b' }}>
                                {sg.poi_count} POI
                              </span>
                            </div>
                            {sg.concept_ids.length > 0 && (
                              <div className="dbg-mono" style={{ fontSize: 10.5, color: '#17593d' }}>
                                {sg.concept_ids.join(', ')}
                              </div>
                            )}
                            <div style={{ fontSize: 11.5, color: '#1d3c34' }}>
                              Öbekler: <strong>{sg.example_spans.join(' · ')}</strong>
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Inline Distributional Analogical Proposals */}
                      {pat.inductive_proposals.map((prop, pIdx) => (
                        <div key={pIdx} className="dbg-proposal-banner">
                          <div className="dbg-flag-row dbg-mono">
                            <span className="dbg-badge dbg-badge--warn">
                              DAĞILIMSAL ÇIKARIM ÖNERİSİ
                            </span>
                            <strong>&quot;{prop.candidate_term}&quot;</strong>
                            <span className="dbg-badge dbg-badge--ok">
                              {prop.inferred_role_tr}
                            </span>
                            <span className="dbg-badge dbg-badge--info">
                              güven {(prop.confidence * 100).toFixed(0)}%
                            </span>
                          </div>
                          <div style={{ fontSize: 12, color: '#3b371e', lineHeight: 1.45 }}>
                            {prop.rationale_tr}
                          </div>
                        </div>
                      ))}

                      {/* Expandable Matched Instances Table */}
                      {isExpanded && (
                        <div className="dbg-table-wrap">
                          <table className="dbg-table">
                            <thead>
                              <tr>
                                <th>Kaynak POI</th>
                                <th>Eşleşen Alt-Öbek &amp; Konum</th>
                                <th>Tam Biçimbilimsel İmza</th>
                                <th>Anlamsal Alan / Kavram</th>
                                <th>Olasılık</th>
                                <th>İncele</th>
                              </tr>
                            </thead>
                            <tbody>
                              {pat.instances.map((inst, iIdx) => (
                                <tr key={`${inst.poi_index}-${inst.matched_span}-${iIdx}`}>
                                  <td>
                                    <strong>{inst.poi_text}</strong>
                                  </td>
                                  <td>
                                    <span className="dbg-mono" style={{ fontWeight: 700 }}>
                                      [{inst.left_text}] + [{inst.right_text}]
                                    </span>
                                    <div className="dbg-flag-row" style={{ marginTop: 3 }}>
                                      <span
                                        className={`dbg-badge dbg-mono ${
                                          inst.is_root ? 'dbg-badge--ok' : 'dbg-badge--info'
                                        }`}
                                      >
                                        {inst.is_root ? 'Kök' : `İç alt-ağaç (${inst.parent_rule})`}
                                      </span>
                                      {inst.peeled_boundary_case && (
                                        <span className="dbg-badge dbg-badge--warn dbg-mono">
                                          dış +{inst.peeled_boundary_case} soyuldu
                                        </span>
                                      )}
                                    </div>
                                  </td>
                                  <td className="dbg-mono" style={{ fontSize: 11 }}>
                                    {inst.exact_signature}
                                  </td>
                                  <td className="dbg-mono" style={{ fontSize: 11 }}>
                                    <span
                                      className={`dbg-badge ${
                                        inst.domain_root === 'unseen'
                                          ? 'dbg-badge--warn'
                                          : 'dbg-badge--ok'
                                      }`}
                                    >
                                      {inst.domain_root_label_tr}
                                    </span>
                                    {inst.concept_id && (
                                      <div style={{ fontSize: 10.5, color: '#17593d', marginTop: 2 }}>
                                        {inst.concept_id}
                                      </div>
                                    )}
                                  </td>
                                  <td className="dbg-mono">
                                    {(inst.candidate_posterior * 100).toFixed(0)}%
                                  </td>
                                  <td>
                                    <button
                                      type="button"
                                      className="dbg-mini-btn"
                                      onClick={() => handleDrillDownSingle(inst.poi_text)}
                                    >
                                      Tekli İncele →
                                    </button>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )
                })
              )}
            </div>
          )}

          {/* BATCH TAB 2: DISTRIBUTIONAL ANALOGICAL PROPOSALS */}
          {batchTab === 'proposals' && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">YAPISAL ANALOJİ</span>
                  Ortak Dilbilgisel Örüntülerden Önerilen Yeni Kavram / Uzmanlık Adayları
                </h3>
              </div>
              {batchData.inductive_proposals.length === 0 ? (
                <div className="dbg-empty">
                  Bu grupta bilinen örneklerle aynı yinelenen dilbilgisel kalıbı paylaşan
                  ontoloji-dışı bir aday terim çıkmadı (ör. &quot;Uzmanlık (-CI) + Kişi Adı&quot;
                  senaryosunu deneyebilirsiniz).
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {batchData.inductive_proposals.map((prop, idx) => (
                    <div key={idx} className="dbg-proposal-banner">
                      <div className="dbg-section-head">
                        <div className="dbg-flag-row dbg-mono">
                          <span className="dbg-step-tag">&quot;{prop.candidate_term}&quot;</span>
                          <span className="dbg-badge dbg-badge--ok">{prop.inferred_role_tr}</span>
                          <span className="dbg-badge dbg-badge--info">
                            {prop.shared_grammatical_pattern}
                          </span>
                          <span className="dbg-badge dbg-badge--warn">
                            Güven: {(prop.confidence * 100).toFixed(0)}%
                          </span>
                        </div>
                        <button
                          type="button"
                          className="dbg-mini-btn"
                          onClick={() => handleDrillDownSingle(prop.source_poi)}
                        >
                          &quot;{prop.source_poi}&quot; Tekli İncele →
                        </button>
                      </div>
                      <div style={{ fontSize: 12.5, color: '#2b361f', lineHeight: 1.5 }}>
                        {prop.rationale_tr}
                      </div>
                      <div className="dbg-mono" style={{ fontSize: 11, color: '#456152' }}>
                        Çapa örnekler: {prop.anchor_examples.join('  ·  ')}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* BATCH TAB 3: WEIGHTED CROSS-POI MULTI-BRANCH CONCEPT EMERGENCE */}
          {batchTab === 'concepts' && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ÇOKLU DAL BİRİKİMİ</span>
                  Tüm Aday Ağaçlar Üzerinden Ağırlıklı Kavram Ortaya Çıkışı (Posterior Toplamı)
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  Düşük olasılıklı alternatif dallar da veriyle güçlenmek üzere izlenir
                </span>
              </div>

              <div className="dbg-table-wrap">
                <table className="dbg-table">
                  <thead>
                    <tr>
                      <th>Aday Kavram</th>
                      <th>Durum</th>
                      <th>POI Sayısı (Baskın / Yalnız Alt.)</th>
                      <th>Ağırlıklı Destek (Σp)</th>
                      <th>Örnek POI&apos;ler</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchData.weighted_concept_emergence.map((wc) => (
                      <tr key={wc.concept_text}>
                        <td className="dbg-mono">
                          <strong>{wc.concept_text}</strong>
                        </td>
                        <td>
                          <span
                            className={`dbg-badge ${
                              wc.status === 'strong_recurring'
                                ? 'dbg-badge--ok'
                                : wc.status === 'emerging_candidate'
                                  ? 'dbg-badge--info'
                                  : 'dbg-badge--warn'
                            }`}
                          >
                            {wc.status_label_tr}
                          </span>
                        </td>
                        <td className="dbg-mono">
                          <strong>{wc.raw_poi_count}</strong> ({wc.winner_poi_count} baskın /{' '}
                          {wc.alt_only_poi_count} yalnız alt.)
                        </td>
                        <td className="dbg-mono">
                          <strong>{wc.weighted_support.toFixed(3)}</strong>{' '}
                          <span style={{ fontSize: 10.5, color: '#587568' }}>
                            (maks {(wc.max_posterior * 100).toFixed(0)}%)
                          </span>
                        </td>
                        <td style={{ fontSize: 11.5 }}>
                          {wc.example_pois.map((ep, idx) => (
                            <span key={ep}>
                              {idx > 0 && ' · '}
                              <button
                                type="button"
                                className="dbg-chip"
                                style={{ padding: '2px 7px', fontSize: 11 }}
                                onClick={() => handleDrillDownSingle(ep)}
                              >
                                {ep}
                              </button>
                            </span>
                          ))}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* BATCH TAB 4: PER-POI SUMMARY WITH 1-CLICK DRILLDOWN */}
          {batchTab === 'pois' && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">POI ÖZET TABLOSU</span>
                  Her İfadenin Baskın Yorumu, Dilbilgisel Kalıpları &amp; Tekli İnceleme Geçişi
                </h3>
              </div>

              <div className="dbg-table-wrap">
                <table className="dbg-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>POI İfadesi</th>
                      <th>Baskın Parantezleme &amp; Adaylar</th>
                      <th>Anlamsal Alan &amp; Kavram</th>
                      <th>Çıkarılan Dilbilgisel Kalıplar</th>
                      <th>Detay</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchData.poi_summaries.map((ps) => (
                      <tr key={`${ps.poi_index}-${ps.raw_text}`}>
                        <td className="dbg-mono">#{ps.poi_index + 1}</td>
                        <td>
                          <strong>{ps.raw_text}</strong>
                          <div className="dbg-flag-row" style={{ marginTop: 3 }}>
                            <span className="dbg-badge dbg-badge--muted dbg-mono">
                              {ps.candidate_count} dal
                            </span>
                            {ps.used_relaxed_fallback && (
                              <span className="dbg-badge dbg-badge--warn dbg-mono">relaxed</span>
                            )}
                            {ps.has_typo_corrected_tokens && (
                              <span className="dbg-badge dbg-badge--warn dbg-mono">K4 typo</span>
                            )}
                          </div>
                        </td>
                        <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                          <div>
                            <strong>{ps.winner_brackets ?? '—'}</strong>{' '}
                            <span style={{ color: '#456a5b' }}>
                              ({(ps.winner_posterior * 100).toFixed(0)}%)
                            </span>
                          </div>
                          <div style={{ fontSize: 11, color: '#215644', marginTop: 2 }}>
                            {ps.winner_semantic_pattern_tr}
                          </div>
                        </td>
                        <td className="dbg-mono" style={{ fontSize: 11 }}>
                          <span
                            className={`dbg-badge ${
                              ps.winner_domain_root === 'unseen'
                                ? 'dbg-badge--warn'
                                : ps.winner_domain_root === 'location_only'
                                  ? 'dbg-badge--muted'
                                  : 'dbg-badge--ok'
                            }`}
                          >
                            {ps.winner_domain_root_label_tr}
                          </span>
                          {ps.winner_concept_ids.length > 0 && (
                            <div style={{ fontSize: 10.5, color: '#17593d', marginTop: 2 }}>
                              {ps.winner_concept_ids.join(', ')}
                            </div>
                          )}
                        </td>
                        <td className="dbg-mono" style={{ fontSize: 10.5 }}>
                          <div className="dbg-flag-row">
                            {ps.extracted_grammatical_patterns.map((gp) => (
                              <span key={gp} className="dbg-badge dbg-badge--info">
                                {gp}
                              </span>
                            ))}
                          </div>
                        </td>
                        <td>
                          <button
                            type="button"
                            className="dbg-mini-btn"
                            onClick={() => handleDrillDownSingle(ps.raw_text)}
                          >
                            Tekli İncele →
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* BATCH TAB 5: RAW JSON */}
          {batchTab === 'json' && (
            <div className="dbg-layer-card dbg-json-wrap">
              <div className="dbg-section-head">
                <span className="dbg-mono" style={{ fontSize: 12, color: '#395a4c' }}>
                  Çoklu POI Batch Yanıtı ({batchData.total_pois} POI,{' '}
                  {batchData.grammatical_patterns.length} örüntü)
                </span>
                <button type="button" className="dbg-mini-btn" onClick={handleCopyBatchJson}>
                  {copiedBatchJson ? '✓ Kopyalandı' : 'JSON Kopyala'}
                </button>
              </div>
              <pre className="dbg-json-pre dbg-mono">{JSON.stringify(batchData, null, 2)}</pre>
            </div>
          )}
        </div>
      )}
    </>
  )
}

function SemanticTreeNodeView({
  node,
  selectedNode,
  onSelect,
}: {
  node: SemanticTreeNodeDebug
  selectedNode: SemanticTreeNodeDebug | null
  onSelect: (node: SemanticTreeNodeDebug) => void
}) {
  const isLeaf = !node.left && !node.right
  const isSel =
    selectedNode !== null &&
    selectedNode.start_token === node.start_token &&
    selectedNode.end_token === node.end_token &&
    selectedNode.operator === node.operator &&
    selectedNode.raw_text === node.raw_text

  return (
    <div className={`dbg-tree-node ${isLeaf ? 'dbg-tree-node--leaf' : ''}`}>
      <button
        type="button"
        className={`dbg-tree-box dbg-sem-node-btn ${
          isSel ? 'dbg-sem-node-btn--selected' : ''
        } ${
          node.operator === 'ATTACH_SPATIAL' || node.operator === 'LOCATION_ONLY_REF'
            ? 'dbg-tree-box--spatial'
            : node.operator === 'SPECIALIZE_POLYMORPHIC' ||
                node.operator === 'COMPOUND_TEMPLATE' ||
                node.operator === 'APPOSITIVE_PROFESSION_NAME'
              ? 'dbg-sem-node-btn--spec'
              : node.operator.includes('COORDINATION')
                ? 'dbg-tree-box--coord'
                : ''
        }`}
        onClick={() => onSelect(node)}
      >
        <div className="dbg-tree-box-top dbg-mono">
          <strong>{node.operator}</strong>
          <span>
            {node.local_bonus >= 0 ? `+${node.local_bonus.toFixed(2)}` : node.local_bonus.toFixed(2)}
          </span>
        </div>
        <div className="dbg-tree-box-text">{node.raw_text}</div>
        <div className="dbg-sem-role-tag">{node.semantic_role_label_tr}</div>
        {node.concept_ids.length > 0 && (
          <div className="dbg-tree-box-morph dbg-mono" title={node.concept_ids.join(', ')}>
            {node.concept_ids[0]}
          </div>
        )}
        {node.suppressed_default_cid && (
          <div className="dbg-sem-suppressed dbg-mono">
            ✗ {node.suppressed_default_cid}
          </div>
        )}
      </button>

      {!isLeaf && (
        <div className="dbg-tree-children">
          {node.left && (
            <Fragment>
              <SemanticTreeNodeView
                node={node.left}
                selectedNode={selectedNode}
                onSelect={onSelect}
              />
            </Fragment>
          )}
          {node.right && (
            <Fragment>
              <SemanticTreeNodeView
                node={node.right}
                selectedNode={selectedNode}
                onSelect={onSelect}
              />
            </Fragment>
          )}
        </div>
      )}
    </div>
  )
}
