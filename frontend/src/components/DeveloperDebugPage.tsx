import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  type Layer2HypothesisDebug,
  type MorphologyDebugResponse,
  type TokenMorphologyDebug,
  runMorphologyDebug,
} from '../api/debug'
import './DeveloperDebugPage.css'

type DebugStageId = 'morphology' | 'cyk' | 'semantics' | 'evidence' | 'discovery'
type TokenInspectorTab = 'all' | 'layer0' | 'layer1' | 'layer2' | 'layer4' | 'json'

interface StageMeta {
  id: DebugStageId
  num: string
  title: string
  layerTag: string
  status: 'live' | 'next' | 'planned'
  statusLabel: string
  summary: string
  plannedItems?: string[]
}

const DEBUG_STAGES: StageMeta[] = [
  {
    id: 'morphology',
    num: 'ADIM 01',
    title: 'Biçimbilim & Sözlük Kafesi',
    layerTag: 'Katman 0 → 1 → 2 → 4',
    status: 'live',
    statusLabel: 'AKTİF',
    summary:
      'Tokenization, Prefix-Trie kök taraması, DFS sesbilim red kayıtları, morfotaktik skor matematiği ve yazım kurtarma.',
  },
  {
    id: 'cyk',
    num: 'ADIM 02',
    title: 'CYK Sözdizimi Çizelgesi',
    layerTag: 'Katman 3A · CFG Chart',
    status: 'next',
    statusLabel: 'SIRADAKİ',
    summary:
      'Atomik öbek birleştirme, üçgen CYK dinamik programlama tablosu, katı/gevşetilmiş kural ateşlemeleri.',
    plannedItems: [
      'Atomik birim sınırları ve terminal kategori atamaları (N_SPATIAL_REL, CONJ, POSTP_INST, NP_POSS, ADJ_MOD)',
      'Hücre bazlı CYK tablo matrisi chart[i][j] ve elenen/kabul edilen tüm ikili türetimler',
      'Katı (strict) vs. gevşetilmiş (relaxed) CFG kural karşılaştırması ve yapısal önsel dökümü',
    ],
  },
  {
    id: 'semantics',
    num: 'ADIM 03',
    title: 'Bileşimsel Anlambilim Ağacı',
    layerTag: 'Katman 3B · 5 Operatör',
    status: 'planned',
    statusLabel: 'PLANLANDI',
    summary:
      'Aşağıdan yukarı (bottom-up) anlam bileşimi, bağlamsal WSD kayması, SubjectEntityFrame ve SpatialAdjunct.',
    plannedItems: [
      'Her sözdizimi düğümünde tetiklenen operatör (ATTACH_SPATIAL, SPECIALIZE_POLYMORPHIC, GOVERN_CONTAINER, SUBTYPE_OR_SPONSOR, COMPOSE_COORDINATION)',
      'Çok-biçimli başların (market, salon, merkez) soldaki niteleyiciye göre canlı özelleşme izi',
      'Çıkarılan SubjectEntityFrame (WHAT) ve SpatialAdjunct (WHERE) yapılarının JSON dökümü',
    ],
  },
  {
    id: 'evidence',
    num: 'ADIM 04',
    title: 'Kanıt İnişi & Noisy-OR',
    layerTag: 'Hiyerarşik Sınıflandırıcı',
    status: 'planned',
    statusLabel: 'PLANLANDI',
    summary:
      'İsim + menü + nitelik kanıt vektörleri, Noisy-OR birleşim matematiği ve ağaç inişi durma marjları.',
    plannedItems: [
      'Her kanıt kanalının (morfolojik baş, bileşimsel çerçeve, menü, marka/nitelik) düğüm bazlı katkısı',
      'Kardeş düğüm baskılama (damping) ve derinlik bazlı Noisy-OR olasılık adımları',
      'Karar durma eşiği, ikincil aday farkı (margin) ve çekinme (abstain) nedeni denetimi',
    ],
  },
  {
    id: 'discovery',
    num: 'ADIM 05',
    title: 'Keşif & Güvenlik Kapıları',
    layerTag: 'Paradigma + 6 Kapı',
    status: 'planned',
    statusLabel: 'PLANLANDI',
    summary:
      'Derlem çapında kavram kümeleme, diyakritik birleştirme ve 6 dilbilgisel güvenlik kapısı elenme kayıtları.',
    plannedItems: [
      'Aday kavram başına destekleyen POI örnekleri ve sol-sınır genişletme izi',
      'Baskın -CI oranı, isim-fiil, tamlama, marka ve durum eki güvenlik kapılarının tek tek kararları',
      'Bağlam doğrulamalı diyakritik birleştirme ve çekim paradigması birleşim tablosu',
    ],
  },
]

const DEBUG_PRESETS: Array<{ label: string; text: string }> = [
  {
    label: 'Hastane karşısında medikal market',
    text: 'Yatağan devlet hastanesi karşısında medikal market',
  },
  { label: 'kliniği (k→ğ yumuşama)', text: 'kliniği' },
  { label: 'kırmızının (2. tekil iyelik -n)', text: 'kırmızının' },
  { label: 'yapmamalı (çoklu ek işlevi)', text: 'yapmamalı' },
  { label: 'dondurmacı (ekonomi λ)', text: 'dondurmacı' },
  { label: 'Bsnkası (K4 klavye hatası)', text: 'Bsnkası' },
  { label: 'şehrinde (ünlü düşmesi + adıl-n)', text: 'şehrinde' },
  { label: 'unlu mamulleri (ters ünlü uyumu)', text: 'unlu mamulleri' },
  { label: 'odun ateşiyle (vasıta -(y)lA)', text: 'odun ateşiyle' },
  { label: 'hakkında (ünsüz türemesi)', text: 'hakkında' },
  { label: 'restorant & kafe (tümce + yabancı)', text: 'restorant & kafe' },
]

const STATUS_LABELS_TR: Record<TokenMorphologyDebug['status'], string> = {
  resolved_direct: 'Doğrudan Çözüldü',
  resolved_typo: 'Katman 4 Onarımı',
  unresolved_oov: 'Sözlük Dışı (OOV)',
  numeric: 'Sayısal',
}

function fmtNum(val: number, digits = 4): string {
  return Number.isFinite(val) ? val.toFixed(digits) : '—'
}

export function DeveloperDebugPage() {
  const [activeStage, setActiveStage] = useState<DebugStageId>('morphology')

  // Stage 1 Controls
  const [inputText, setInputText] = useState<string>(
    'Yatağan devlet hastanesi karşısında medikal market',
  )
  const [economyLambda, setEconomyLambda] = useState<number>(0.35)
  const [enableTypo, setEnableTypo] = useState<boolean>(true)
  const [typoPenalty, setTypoPenalty] = useState<number>(0.8)
  const [includeRejectedDfs, setIncludeRejectedDfs] = useState<boolean>(true)
  const [showLowProbHyps, setShowLowProbHyps] = useState<boolean>(false)

  // Stage 1 Data & Selection
  const [data, setData] = useState<MorphologyDebugResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number>(0)
  const [inspectorTab, setInspectorTab] = useState<TokenInspectorTab>('all')
  const [expandedHypRanks, setExpandedHypRanks] = useState<Record<number, boolean>>({
    1: true,
  })
  const [expandedDfsRoots, setExpandedDfsRoots] = useState<Record<string, boolean>>({})
  const [ruleFilter, setRuleFilter] = useState<string | null>(null)
  const [jsonScope, setJsonScope] = useState<'token' | 'full'>('token')
  const [copiedJson, setCopiedJson] = useState<boolean>(false)

  const abortRef = useRef<AbortController | null>(null)

  const executeDebug = useCallback(
    async (overrides?: {
      text?: string
      economy_lambda?: number
      enable_typo_recovery?: boolean
      typo_penalty?: number
      include_rejected_dfs?: boolean
    }) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller

      setLoading(true)
      setError(null)
      try {
        const resp = await runMorphologyDebug(
          {
            text: overrides?.text ?? inputText,
            economy_lambda: overrides?.economy_lambda ?? economyLambda,
            enable_typo_recovery: overrides?.enable_typo_recovery ?? enableTypo,
            typo_penalty: overrides?.typo_penalty ?? typoPenalty,
            include_rejected_dfs:
              overrides?.include_rejected_dfs ?? includeRejectedDfs,
          },
          controller.signal,
        )
        setData(resp)
        setSelectedTokenIdx((prev) =>
          resp.tokens.length === 0 ? 0 : Math.min(prev, resp.tokens.length - 1),
        )
        setExpandedHypRanks({ 1: true })
        setRuleFilter(null)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return
        }
        setError(err instanceof Error ? err.message : 'Bilinmeyen hata oluştu.')
      } finally {
        setLoading(false)
      }
    },
    [inputText, economyLambda, enableTypo, typoPenalty, includeRejectedDfs],
  )

  useEffect(() => {
    void executeDebug()
    return () => {
      abortRef.current?.abort()
    }
    // Initial auto-run on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const selectedToken: TokenMorphologyDebug | null = useMemo(() => {
    if (!data || data.tokens.length === 0) return null
    return data.tokens[selectedTokenIdx] ?? data.tokens[0]
  }, [data, selectedTokenIdx])

  const handleSelectToken = (idx: number) => {
    setSelectedTokenIdx(idx)
    setExpandedHypRanks({ 1: true })
    setExpandedDfsRoots({})
    setRuleFilter(null)
  }

  const toggleHypExpand = (rank: number) => {
    setExpandedHypRanks((prev) => ({ ...prev, [rank]: !prev[rank] }))
  }

  const toggleDfsRoot = (key: string) => {
    setExpandedDfsRoots((prev) => ({ ...prev, [key]: !prev[key] }))
  }

  const handleCopyJson = async () => {
    if (!data) return
    const payload =
      jsonScope === 'token' && selectedToken ? selectedToken : data
    try {
      await navigator.clipboard.writeText(JSON.stringify(payload, null, 2))
      setCopiedJson(true)
      window.setTimeout(() => setCopiedJson(false), 1800)
    } catch {
      setCopiedJson(false)
    }
  }

  const activeStageMeta =
    DEBUG_STAGES.find((s) => s.id === activeStage) ?? DEBUG_STAGES[0]

  const filteredLayer2Hyps = useMemo(() => {
    if (!selectedToken) return []
    const hyps = selectedToken.layer2.hypotheses
    if (showLowProbHyps) return hyps
    const kept = hyps.filter((h) => h.combined_word_prob >= 0.005 || h.rank <= 3)
    return kept.length > 0 ? kept : hyps
  }, [selectedToken, showLowProbHyps])

  const hiddenLowProbCount = selectedToken
    ? selectedToken.layer2.hypotheses.length - filteredLayer2Hyps.length
    : 0

  return (
    <section className="dbg-page">
      {/* Top Developer Header & Extensible Stage Rail */}
      <header className="dbg-header">
        <div className="dbg-header-top">
          <div>
            <span className="dbg-kicker">
              <span className="dbg-kicker-dot" aria-hidden="true" />
              GELİŞTİRİCİ DEBUG KONSOLU · ADIM ADIM MOTOR İZİ
            </span>
            <h1 className="dbg-title">NLP Pipeline Geliştirici İnceleme Sayfası</h1>
            <p className="dbg-lead">
              Her katmanın gerçek üretim motorundaki iç durumunu — elenen sesbilim dallarını,
              Trie kaynaklarını, morfotaktik geçiş çarpımlarını ve geri dönüş karar eşiklerini —
              ham verisiyle adım adım denetleyin.
            </p>
          </div>

          {data && (
            <div className="dbg-engine-badges dbg-mono">
              <span className="dbg-engine-pill">
                Sözlük: {data.lexicon_stats.total_unique_surfaces.toLocaleString('tr-TR')} kök
              </span>
              <span className="dbg-engine-pill">
                Ek envanteri: {data.lexicon_stats.suffix_inventory_size} yüzey
              </span>
              <span className="dbg-engine-pill">
                Toplam: {data.timings_ms.total_ms.toFixed(2)} ms
              </span>
            </div>
          )}
        </div>

        <div className="dbg-stage-rail" role="tablist" aria-label="Debug pipeline aşamaları">
          {DEBUG_STAGES.map((stage) => (
            <button
              key={stage.id}
              type="button"
              role="tab"
              aria-selected={activeStage === stage.id}
              className={`dbg-stage-card ${
                activeStage === stage.id ? 'dbg-stage-card--active' : ''
              } ${stage.status !== 'live' ? 'dbg-stage-card--planned' : ''}`}
              onClick={() => setActiveStage(stage.id)}
            >
              <div className="dbg-stage-card-top">
                <span className="dbg-stage-num dbg-mono">{stage.num}</span>
                <span className={`dbg-stage-badge dbg-stage-badge--${stage.status}`}>
                  {stage.statusLabel}
                </span>
              </div>
              <strong>{stage.title}</strong>
              <span className="dbg-stage-sub">{stage.layerTag}</span>
            </button>
          ))}
        </div>
      </header>

      {/* Planned Stage Preview Slot (Ready for Incremental Expansion) */}
      {activeStage !== 'morphology' ? (
        <div className="dbg-planned-panel">
          <div className="dbg-flag-row">
            <span className="dbg-step-tag dbg-mono">{activeStageMeta.num}</span>
            <span className="dbg-badge dbg-badge--warn">{activeStageMeta.statusLabel}</span>
            <span className="dbg-badge dbg-badge--muted">{activeStageMeta.layerTag}</span>
          </div>
          <h3>{activeStageMeta.title}</h3>
          <p>{activeStageMeta.summary}</p>
          {activeStageMeta.plannedItems && (
            <ul className="dbg-planned-list">
              {activeStageMeta.plannedItems.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          )}
          <div>
            <button
              type="button"
              className="dbg-mini-btn"
              onClick={() => setActiveStage('morphology')}
            >
              ← Aktif Adım 01: Biçimbilim &amp; Sözlük Kafesi&apos;ne Dön
            </button>
          </div>
        </div>
      ) : (
        <>
          {/* Input, Presets & Live Engine Parameters */}
          <div className="dbg-panel">
            <form
              className="dbg-query-row"
              onSubmit={(e) => {
                e.preventDefault()
                void executeDebug()
              }}
            >
              <input
                type="text"
                className="dbg-input dbg-mono"
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Tek sözcük veya tam Türkçe POI ifadesi girin (ör. Yatağan devlet hastanesi karşısında medikal market)"
                aria-label="Debug edilecek Türkçe metin"
              />
              <button type="submit" className="dbg-run-btn" disabled={loading}>
                {loading ? 'İz Çıkarılıyor…' : 'Adım Adım Çözümle'}
              </button>
            </form>

            <div className="dbg-presets">
              <span className="dbg-presets-label">Hızlı Test Vakaları:</span>
              {DEBUG_PRESETS.map((p) => (
                <button
                  key={p.text}
                  type="button"
                  className={`dbg-chip ${inputText === p.text ? 'dbg-chip--active' : ''}`}
                  onClick={() => {
                    setInputText(p.text)
                    setSelectedTokenIdx(0)
                    void executeDebug({ text: p.text })
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="dbg-params-bar">
              <label className="dbg-param-item">
                <span>Ekonomi λ:</span>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={economyLambda}
                  onChange={(e) => {
                    const next = Number(e.target.value)
                    setEconomyLambda(next)
                    void executeDebug({ economy_lambda: next })
                  }}
                />
                <span className="dbg-param-val dbg-mono">{economyLambda.toFixed(2)}</span>
              </label>

              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={enableTypo}
                  onChange={(e) => {
                    const next = e.target.checked
                    setEnableTypo(next)
                    void executeDebug({ enable_typo_recovery: next })
                  }}
                />
                <span>Katman 4 Yazım Kurtarma</span>
              </label>

              <label className="dbg-param-item">
                <span>Yazım Cezası:</span>
                <input
                  type="range"
                  min={0.3}
                  max={1.0}
                  step={0.05}
                  value={typoPenalty}
                  disabled={!enableTypo}
                  onChange={(e) => {
                    const next = Number(e.target.value)
                    setTypoPenalty(next)
                    void executeDebug({ typo_penalty: next })
                  }}
                />
                <span className="dbg-param-val dbg-mono">×{typoPenalty.toFixed(2)}</span>
              </label>

              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={includeRejectedDfs}
                  onChange={(e) => {
                    const next = e.target.checked
                    setIncludeRejectedDfs(next)
                    void executeDebug({ include_rejected_dfs: next })
                  }}
                />
                <span>Reddedilen DFS Sesbilim Dallarını Kaydet</span>
              </label>

              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={showLowProbHyps}
                  onChange={(e) => setShowLowProbHyps(e.target.checked)}
                />
                <span>Düşük Olasılıklı (&lt;0.005) Hipotezleri Göster</span>
              </label>
            </div>

            {error && <div className="dbg-error">{error}</div>}

            {/* Timing Telemetry */}
            {data && (
              <div className="dbg-telemetry-strip dbg-mono">
                <div className="dbg-timing-items">
                  <span className="dbg-timing-chip">
                    Token: <strong>{data.timings_ms.tokenization_ms.toFixed(3)} ms</strong>
                  </span>
                  <span className="dbg-timing-chip">
                    K0 Trie: <strong>{data.timings_ms.layer0_ms.toFixed(3)} ms</strong>
                  </span>
                  <span className="dbg-timing-chip">
                    K1 DFS: <strong>{data.timings_ms.layer1_ms.toFixed(3)} ms</strong>
                  </span>
                  <span className="dbg-timing-chip">
                    K2 Skor: <strong>{data.timings_ms.layer2_ms.toFixed(3)} ms</strong>
                  </span>
                  <span className="dbg-timing-chip">
                    K4 Yazım: <strong>{data.timings_ms.layer4_ms.toFixed(3)} ms</strong>
                  </span>
                  <span className="dbg-timing-chip">
                    Toplam: <strong>{data.timings_ms.total_ms.toFixed(3)} ms</strong>
                  </span>
                </div>
                <div className="dbg-flag-row">
                  <span className="dbg-badge dbg-badge--muted">
                    {data.tokens.length} belirteç · {data.clause_spans.length} tümce
                  </span>
                  {data.hard_separators_found.length > 0 && (
                    <span className="dbg-badge dbg-badge--info">
                      Sert ayraçlar: {data.hard_separators_found.join(', ')}
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Step 0: Tokenization & Clause Strip */}
          {data && (
            <div className="dbg-panel">
              <div className="dbg-section-head">
                <h2 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 00</span>
                  Tokenization, Normalizasyon &amp; Tümce Sınırları
                </h2>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4c685c' }}>
                  normalize_label → &quot;{data.normalized_text}&quot;
                </span>
              </div>

              {data.tokens.length === 0 ? (
                <div className="dbg-empty">
                  Girdi metninde çözümlenecek belirteç bulunamadı.
                </div>
              ) : (
                <div className="dbg-clause-row">
                  {data.clause_spans.map((clause) => {
                    const clauseTokens = data.tokens.filter(
                      (t) =>
                        t.token_index >= clause.start_token &&
                        t.token_index < clause.end_token,
                    )
                    return (
                      <div key={clause.clause_index} className="dbg-clause-box">
                        <div className="dbg-clause-label dbg-mono">
                          <span>TÜMCE #{clause.clause_index}</span>
                          <span>
                            [{clause.start_token}..{clause.end_token - 1}] ({clause.token_count}{' '}
                            token)
                          </span>
                        </div>
                        <div className="dbg-token-strip">
                          {clauseTokens.map((tok) => {
                            const isSel = tok.token_index === selectedTokenIdx
                            return (
                              <button
                                key={tok.token_index}
                                type="button"
                                className={`dbg-token-card ${
                                  isSel ? 'dbg-token-card--selected' : ''
                                }`}
                                onClick={() => handleSelectToken(tok.token_index)}
                              >
                                <div className="dbg-token-card-head dbg-mono">
                                  <span>
                                    #{tok.token_index} [{tok.char_start}:{tok.char_end}]
                                  </span>
                                  <span
                                    className={`dbg-status-dot dbg-status-dot--${tok.status}`}
                                    title={STATUS_LABELS_TR[tok.status]}
                                  />
                                </div>
                                <div className="dbg-token-raw">{tok.raw_token}</div>
                                {tok.normalization_changed && (
                                  <div className="dbg-token-norm-diff dbg-mono">
                                    → {tok.normalized}
                                  </div>
                                )}
                                <div className="dbg-token-summary-chain dbg-mono">
                                  {tok.top_chain
                                    ? `${tok.top_chain} (${fmtNum(tok.top_prob ?? 0, 2)})`
                                    : STATUS_LABELS_TR[tok.status]}
                                </div>
                                <div className="dbg-token-counts dbg-mono">
                                  <span>K0:{tok.layer0_hit_count}</span>
                                  <span>
                                    K1:+{tok.layer1_accepted_count}/-{tok.layer1_rejected_count}
                                  </span>
                                  <span>K2:{tok.layer2_hypothesis_count}</span>
                                  {tok.layer4_triggered && (
                                    <span style={{ color: '#b46205', fontWeight: 700 }}>K4!</span>
                                  )}
                                </div>
                              </button>
                            )
                          })}
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}

          {/* Deep Single-Token Step-by-Step Inspector */}
          {data && selectedToken && (
            <div className="dbg-panel">
              {/* Active Token Banner */}
              <div className="dbg-inspector-header">
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  <div className="dbg-flag-row">
                    <span className="dbg-step-tag dbg-mono">
                      TOKEN #{selectedToken.token_index}
                    </span>
                    <strong style={{ fontSize: 17, color: '#12332d' }}>
                      {selectedToken.raw_token}
                    </strong>
                    <span className="dbg-mono" style={{ fontSize: 12.5, color: '#3b6152' }}>
                      norm=&quot;{selectedToken.normalized}&quot; · ascii=&quot;
                      {selectedToken.ascii_folded}&quot; · span=[{selectedToken.char_start}:
                      {selectedToken.char_end}]
                    </span>
                  </div>
                  <div className="dbg-flag-row">
                    <span
                      className={`dbg-badge ${
                        selectedToken.status === 'resolved_direct'
                          ? 'dbg-badge--ok'
                          : selectedToken.status === 'resolved_typo'
                            ? 'dbg-badge--warn'
                            : selectedToken.status === 'numeric'
                              ? 'dbg-badge--info'
                              : 'dbg-badge--err'
                      }`}
                    >
                      {STATUS_LABELS_TR[selectedToken.status]}
                    </span>
                    <span
                      className={`dbg-badge ${
                        selectedToken.ascii_relaxed_mode ? 'dbg-badge--info' : 'dbg-badge--muted'
                      }`}
                    >
                      {selectedToken.ascii_relaxed_mode
                        ? 'ASCII-Relaxed Mod AÇIK'
                        : 'Tam Türkçe Diyakritik Modu'}
                    </span>
                    {selectedToken.is_known_toponym && (
                      <span className="dbg-badge dbg-badge--info">Bilinen Toponim</span>
                    )}
                    {selectedToken.is_honorific_title && (
                      <span className="dbg-badge dbg-badge--info">Ünvan Sözcüğü</span>
                    )}
                    {selectedToken.is_abbreviation_lemma && (
                      <span className="dbg-badge dbg-badge--warn">Kısaltma Kökü</span>
                    )}
                    <span className="dbg-badge dbg-badge--muted dbg-mono">
                      {selectedToken.timings_ms.total_ms.toFixed(3)} ms
                    </span>
                  </div>
                </div>

                <div className="dbg-token-nav">
                  <button
                    type="button"
                    className="dbg-mini-btn"
                    disabled={selectedTokenIdx <= 0}
                    onClick={() => handleSelectToken(selectedTokenIdx - 1)}
                  >
                    ← Önceki Token
                  </button>
                  <button
                    type="button"
                    className="dbg-mini-btn"
                    disabled={selectedTokenIdx >= data.tokens.length - 1}
                    onClick={() => handleSelectToken(selectedTokenIdx + 1)}
                  >
                    Sonraki Token →
                  </button>
                </div>
              </div>

              {/* Sub-view Selector */}
              <div className="dbg-subtabs" role="tablist">
                {(
                  [
                    ['all', 'Tümü (K0 → K1 → K2 → K4)'],
                    ['layer0', `K0 · Trie Kökler (${selectedToken.layer0_hits.length})`],
                    [
                      'layer1',
                      `K1 · DFS Sesbilim (+${selectedToken.layer1.accepted_segmentations.length} / -${selectedToken.layer1.total_phonology_rejections})`,
                    ],
                    [
                      'layer2',
                      `K2 · Morfotaktik & Matematik (${selectedToken.layer2.total_hypotheses_generated})`,
                    ],
                    [
                      'layer4',
                      `K4 · Yazım Kurtarma (${selectedToken.layer4.triggered ? 'TETİKLENDİ' : 'Hızlı'})`,
                    ],
                    ['json', 'JSON · Ham İz'],
                  ] as Array<[TokenInspectorTab, string]>
                ).map(([tabId, label]) => (
                  <button
                    key={tabId}
                    type="button"
                    role="tab"
                    aria-selected={inspectorTab === tabId}
                    className={`dbg-subtab ${
                      inspectorTab === tabId ? 'dbg-subtab--active' : ''
                    }`}
                    onClick={() => setInspectorTab(tabId)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {/* LAYER 0: Prefix-Trie Scan */}
              {(inspectorTab === 'all' || inspectorTab === 'layer0') && (
                <div className="dbg-layer-card">
                  <div className="dbg-section-head">
                    <h3 className="dbg-section-title">
                      <span className="dbg-step-tag dbg-mono">KATMAN 0</span>
                      Prefix-Trie Kök Taraması &amp; Bağlı Gövde Çözümlemesi
                    </h3>
                    <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                      {selectedToken.timings_ms.layer0_ms.toFixed(3)} ms ·{' '}
                      {selectedToken.layer0_hits.length} ön-ek eşleşmesi
                    </span>
                  </div>

                  {selectedToken.layer0_hits.length === 0 ? (
                    <div className="dbg-empty">
                      Prefix-Trie üzerinde &quot;{selectedToken.normalized}&quot; için hiçbir kök
                      ön-eki eşleşmedi. Sözcük Katman 4 yazım kurtarma veya OOV yoluna yönlendirilir.
                    </div>
                  ) : (
                    <div className="dbg-table-wrap">
                      <table className="dbg-table">
                        <thead>
                          <tr>
                            <th>Ön-Ek + Kuyruk</th>
                            <th>Trie Kaynağı</th>
                            <th>Lemma [POS]</th>
                            <th>Baş Rolü</th>
                            <th>Uyum Gövdesi / Bağlı Tür</th>
                            <th>Sesbilim Bayrakları</th>
                            <th>Sözlük Anlamları</th>
                            <th>Durum</th>
                          </tr>
                        </thead>
                        <tbody>
                          {selectedToken.layer0_hits.map((hit, idx) => {
                            const skipped = hit.status.startsWith('skipped_')
                            return (
                              <tr
                                key={`${hit.lemma}-${hit.pos}-${hit.matched_prefix}-${hit.used_bound_allomorph}-${idx}`}
                                className={skipped ? 'dbg-row--skipped' : ''}
                              >
                                <td className="dbg-mono">
                                  <strong>{hit.matched_prefix}</strong>
                                  {hit.remaining_tail ? (
                                    <span style={{ color: '#2b6f54' }}>
                                      +{hit.remaining_tail}
                                    </span>
                                  ) : (
                                    <span style={{ color: '#7a8c82' }}> (tam)</span>
                                  )}
                                </td>
                                <td>
                                  <span
                                    className={`dbg-badge dbg-mono ${
                                      hit.match_source === 'exact_trie'
                                        ? 'dbg-badge--ok'
                                        : 'dbg-badge--info'
                                    }`}
                                  >
                                    {hit.match_source === 'exact_trie'
                                      ? 'exact_trie'
                                      : 'ascii_fallback'}
                                  </span>
                                </td>
                                <td className="dbg-mono">
                                  <strong>{hit.lemma}</strong>{' '}
                                  <span className="dbg-badge dbg-badge--muted">{hit.pos}</span>
                                </td>
                                <td>
                                  <div className="dbg-mono" style={{ fontSize: 11 }}>
                                    {hit.head_role}
                                  </div>
                                  <div style={{ fontSize: 10.5, color: '#5b7569' }}>
                                    {hit.head_role_label_tr}
                                  </div>
                                </td>
                                <td className="dbg-mono">
                                  <div>
                                    gövde: <strong>{hit.harmony_stem}</strong>
                                  </div>
                                  <div style={{ fontSize: 10.5, color: '#546e62' }}>
                                    {hit.used_bound_allomorph ? `bağlı (${hit.bound_kind})` : 'serbest (free)'}
                                  </div>
                                </td>
                                <td>
                                  <div className="dbg-flag-row">
                                    {hit.inverse_harmony && (
                                      <span className="dbg-badge dbg-badge--warn">
                                        ters ünlü uyumu
                                      </span>
                                    )}
                                    {hit.allow_voicing && (
                                      <span className="dbg-badge dbg-badge--muted">yumuşama</span>
                                    )}
                                    {hit.allow_vowel_drop && (
                                      <span className="dbg-badge dbg-badge--muted">ünlü düşmesi</span>
                                    )}
                                    {hit.allow_doubling && (
                                      <span className="dbg-badge dbg-badge--muted">ünsüz türemesi</span>
                                    )}
                                    {!hit.inverse_harmony &&
                                      !hit.allow_voicing &&
                                      !hit.allow_vowel_drop &&
                                      !hit.allow_doubling && (
                                        <span style={{ color: '#83948a', fontSize: 11 }}>standart</span>
                                      )}
                                  </div>
                                </td>
                                <td>
                                  {hit.senses.length === 0 ? (
                                    <span style={{ color: '#83948a', fontSize: 11 }}>—</span>
                                  ) : (
                                    <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                                      {hit.senses.map((s) => (
                                        <div key={s.sense_id} style={{ fontSize: 11 }}>
                                          <strong>{s.label}</strong>{' '}
                                          <span className="dbg-mono" style={{ color: '#456a5a' }}>
                                            (p={s.prior.toFixed(2)})
                                          </span>
                                          {s.concept_id && (
                                            <span
                                              className="dbg-mono"
                                              style={{ color: '#1b5e4a', display: 'block', fontSize: 10.5 }}
                                            >
                                              → {s.concept_id}
                                            </span>
                                          )}
                                        </div>
                                      ))}
                                    </div>
                                  )}
                                </td>
                                <td>
                                  <span
                                    className={`dbg-badge ${
                                      hit.status === 'exact_full_match' ||
                                      hit.status === 'accepted_for_dfs'
                                        ? 'dbg-badge--ok'
                                        : 'dbg-badge--err'
                                    }`}
                                    title={hit.status_reason_tr}
                                  >
                                    {hit.status === 'exact_full_match'
                                      ? 'Tam Kök'
                                      : hit.status === 'accepted_for_dfs'
                                        ? 'DFS Aktif'
                                        : 'Elendi'}
                                  </span>
                                  <div style={{ fontSize: 10.5, color: '#5f766b', marginTop: 3 }}>
                                    {hit.status_reason_tr}
                                  </div>
                                </td>
                              </tr>
                            )
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              {/* LAYER 1: Surface Suffix DFS + Phonological Pruning Log */}
              {(inspectorTab === 'all' || inspectorTab === 'layer1') && (
                <div className="dbg-layer-card">
                  <div className="dbg-section-head">
                    <h3 className="dbg-section-title">
                      <span className="dbg-step-tag dbg-mono">KATMAN 1</span>
                      Yüzeysel Ek DFS Taraması (Kabul Edilen &amp; Sesbilimle Reddedilen Dallar)
                    </h3>
                    <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                      {selectedToken.timings_ms.layer1_ms.toFixed(3)} ms · maks derinlik ={' '}
                      {selectedToken.layer1.max_suffixes}
                    </span>
                  </div>

                  <div className="dbg-kpi-row">
                    <div className="dbg-kpi">
                      <span>Kabul Edilen Zincir</span>
                      <strong className="dbg-mono">
                        {selectedToken.layer1.accepted_segmentations.length}
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>DFS Düğüm Ziyareti</span>
                      <strong className="dbg-mono">
                        {selectedToken.layer1.total_nodes_visited}
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>Sesbilim Kontrolü</span>
                      <strong className="dbg-mono">
                        {selectedToken.layer1.total_phonology_checks}
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>Sesbilim Reddi</span>
                      <strong className="dbg-mono" style={{ color: '#9c3221' }}>
                        {selectedToken.layer1.total_phonology_rejections}
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>Çıkmaz Dal (Dead-end)</span>
                      <strong className="dbg-mono">{selectedToken.layer1.total_dead_ends}</strong>
                    </div>
                  </div>

                  {/* Accepted Segmentations */}
                  <div>
                    <div
                      style={{
                        fontSize: 12,
                        fontWeight: 700,
                        color: '#184438',
                        marginBottom: 7,
                      }}
                    >
                      Kabul Edilen Yüzeysel Ayrıştırmalar (POS-Bağımsız)
                    </div>
                    {selectedToken.layer1.accepted_segmentations.length === 0 ? (
                      <div className="dbg-empty">
                        Katman 1 bu belirteç için geçerli kök + ek zinciri üretemedi.
                      </div>
                    ) : (
                      <div className="dbg-table-wrap">
                        <table className="dbg-table">
                          <thead>
                            <tr>
                              <th>Zincir</th>
                              <th>Eşleşen Kök → Gövde</th>
                              <th>Aday POS</th>
                              <th>Yüzey Ek Özellikleri (Uyum / Kaynaştırma / Benzeşme)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedToken.layer1.accepted_segmentations.map((seg, idx) => (
                              <tr key={`${seg.chain}-${idx}`}>
                                <td className="dbg-mono">
                                  <strong>{seg.chain}</strong>
                                </td>
                                <td className="dbg-mono">
                                  {seg.matched_root_surface} → <strong>{seg.harmony_stem}</strong>
                                  {seg.used_bound_allomorph && (
                                    <span
                                      className="dbg-badge dbg-badge--warn"
                                      style={{ marginLeft: 6 }}
                                    >
                                      {seg.bound_kind}
                                    </span>
                                  )}
                                </td>
                                <td className="dbg-mono">{seg.candidate_pos_list.join(', ')}</td>
                                <td>
                                  {seg.suffixes.length === 0 ? (
                                    <span style={{ color: '#7a8c82' }}>Eksiz kök</span>
                                  ) : (
                                    <div className="dbg-flag-row">
                                      {seg.suffixes.map((sfx, sIdx) => (
                                        <span
                                          key={`${sfx.surface}-${sIdx}`}
                                          className="dbg-badge dbg-badge--ok dbg-mono"
                                          title={`uyum=${sfx.harmony_type}, kaynaştırma=${sfx.buffer_consonant ?? 'yok'}, benzeşme=${sfx.subject_to_consonant_assimilation ? 'evet' : 'hayır'}`}
                                        >
                                          -{sfx.surface} ({sfx.canonical}
                                          {sfx.buffer_consonant
                                            ? `, buf:${sfx.buffer_consonant}`
                                            : ''}
                                          {sfx.requires_vowel_final_stem ? ', ünlü-gövde' : ''}
                                          {sfx.subject_to_consonant_assimilation ? ', FŞ' : ''})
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

                  {/* Rejected Phonology Rules Summary & Per-Root DFS Traces */}
                  {Object.keys(selectedToken.layer1.rejection_counts_by_rule).length > 0 && (
                    <div className="dbg-rule-bar">
                      <span style={{ fontSize: 11.5, fontWeight: 700, color: '#6b2a1e' }}>
                        Sesbilim Red Dağılımı (filtrelemek için tıklayın):
                      </span>
                      <button
                        type="button"
                        className={`dbg-rule-pill ${ruleFilter === null ? 'dbg-rule-pill--active' : ''}`}
                        onClick={() => setRuleFilter(null)}
                      >
                        Tümü ({selectedToken.layer1.total_phonology_rejections})
                      </button>
                      {Object.entries(selectedToken.layer1.rejection_counts_by_rule).map(
                        ([code, count]) => (
                          <button
                            key={code}
                            type="button"
                            className={`dbg-rule-pill dbg-mono ${
                              ruleFilter === code ? 'dbg-rule-pill--active' : ''
                            }`}
                            onClick={() => setRuleFilter((prev) => (prev === code ? null : code))}
                          >
                            {code}: {count}
                          </button>
                        ),
                      )}
                    </div>
                  )}

                  {selectedToken.layer1.dfs_root_traces.length > 0 && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      <div style={{ fontSize: 12, fontWeight: 700, color: '#184438' }}>
                        Kök Bazlı DFS Arama &amp; Sesbilim Red Günlüğü
                      </div>
                      {selectedToken.layer1.dfs_root_traces.map((trace, tIdx) => {
                        const rootKey = `${trace.lemma}-${trace.matched_prefix}-${trace.harmony_stem}-${tIdx}`
                        const filteredRejections = ruleFilter
                          ? trace.rejected_attempts.filter((r) => r.rule_code === ruleFilter)
                          : trace.rejected_attempts
                        const isOpen =
                          expandedDfsRoots[rootKey] ??
                          (trace.rejected_attempts.length > 0 && tIdx === 0)
                        return (
                          <div key={rootKey} className="dbg-dfs-root-box">
                            <button
                              type="button"
                              className="dbg-dfs-root-head"
                              onClick={() => toggleDfsRoot(rootKey)}
                            >
                              <div className="dbg-flag-row dbg-mono">
                                <span>{isOpen ? '▾' : '▸'}</span>
                                <strong>{trace.lemma}</strong>
                                <span>
                                  (gövde=&quot;{trace.harmony_stem}&quot;, kuyruk=&quot;
                                  {trace.tail || '∅'}&quot;)
                                </span>
                                {trace.allow_inverse_harmony && (
                                  <span className="dbg-badge dbg-badge--warn">ters-uyum</span>
                                )}
                              </div>
                              <div className="dbg-flag-row dbg-mono">
                                <span className="dbg-badge dbg-badge--ok">
                                  kabul: {trace.accepted_chain_count}
                                </span>
                                <span className="dbg-badge dbg-badge--err">
                                  red: {trace.rejected_phonology_count}
                                </span>
                                <span className="dbg-badge dbg-badge--muted">
                                  düğüm: {trace.nodes_visited} · çıkmaz: {trace.dead_end_count}
                                </span>
                              </div>
                            </button>

                            {isOpen && (
                              <div style={{ padding: '10px 12px' }}>
                                {!includeRejectedDfs ? (
                                  <div className="dbg-empty">
                                    Reddedilen DFS dallarını kaydetme seçeneği kapalı. Üst çubuktan
                                    etkinleştirebilirsiniz.
                                  </div>
                                ) : filteredRejections.length === 0 ? (
                                  <div className="dbg-empty">
                                    Bu kök grubunda{' '}
                                    {ruleFilter
                                      ? `'${ruleFilter}' kuralıyla`
                                      : 'sesbilim kurallarıyla'}{' '}
                                    reddedilen ek adayı yok.
                                  </div>
                                ) : (
                                  <div className="dbg-table-wrap">
                                    <table className="dbg-table">
                                      <thead>
                                        <tr>
                                          <th>Derinlik</th>
                                          <th>Mevcut Gövde (+önceki ekler)</th>
                                          <th>Denenen Ek</th>
                                          <th>Ünlü Bilgisi</th>
                                          <th>Red Kuralı</th>
                                          <th>Açıklama</th>
                                        </tr>
                                      </thead>
                                      <tbody>
                                        {filteredRejections.map((rej, rIdx) => (
                                          <tr key={`${rej.current_stem}-${rej.attempted_suffix_surface}-${rIdx}`}>
                                            <td className="dbg-mono">d={rej.depth}</td>
                                            <td className="dbg-mono">
                                              <strong>{rej.current_stem}</strong>
                                              {rej.prefix_chain.length > 0 && (
                                                <div style={{ fontSize: 10.5, color: '#536d61' }}>
                                                  [{rej.prefix_chain.join(' ')}]
                                                </div>
                                              )}
                                            </td>
                                            <td className="dbg-mono">
                                              <strong>-{rej.attempted_suffix_surface}</strong>{' '}
                                              <span style={{ color: '#617a6e' }}>
                                                ({rej.attempted_suffix_canonical})
                                              </span>
                                            </td>
                                            <td className="dbg-mono" style={{ fontSize: 11 }}>
                                              son:{rej.stem_last_vowel ?? '—'} → ek:
                                              {rej.suffix_first_vowel ?? '—'}
                                              {rej.expected_harmony_vowels.length > 0 && (
                                                <div style={{ color: '#2b6a52' }}>
                                                  beklenen: {rej.expected_harmony_vowels.join('/')}
                                                </div>
                                              )}
                                            </td>
                                            <td>
                                              <span className="dbg-badge dbg-badge--err dbg-mono">
                                                {rej.rule_code}
                                              </span>
                                            </td>
                                            <td style={{ fontSize: 11.5 }}>{rej.explanation_tr}</td>
                                          </tr>
                                        ))}
                                      </tbody>
                                    </table>
                                  </div>
                                )}
                                {trace.truncated_rejections && (
                                  <div style={{ fontSize: 11, color: '#7a5718', marginTop: 6 }}>
                                    Not: Bu kök için ilk {trace.rejected_attempts.length} sesbilim
                                    reddi gösteriliyor (toplam {trace.rejected_phonology_count}).
                                  </div>
                                )}
                              </div>
                            )}
                          </div>
                        )
                      })}
                    </div>
                  )}
                </div>
              )}

              {/* LAYER 2: Morphotactic Transitions & Exact Multiplicative Score Math */}
              {(inspectorTab === 'all' || inspectorTab === 'layer2') && (
                <div className="dbg-layer-card">
                  <div className="dbg-section-head">
                    <h3 className="dbg-section-title">
                      <span className="dbg-step-tag dbg-mono">KATMAN 2</span>
                      Morfotaktik Geçiş Matrisi &amp; Çarpımsal Skor Matematiği
                    </h3>
                    <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                      {selectedToken.timings_ms.layer2_ms.toFixed(3)} ms ·{' '}
                      {selectedToken.layer2.total_hypotheses_generated} toplam hipotez
                    </span>
                  </div>

                  <div className="dbg-kpi-row">
                    <div className="dbg-kpi">
                      <span>Normalizasyon Toplamı Σ(raw)</span>
                      <strong className="dbg-mono">
                        {selectedToken.layer2.raw_score_normalizer_sum.toFixed(6)}
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>Geçerli Kütle (P_morph ≥ 0.40)</span>
                      <strong
                        className="dbg-mono"
                        style={{
                          color:
                            selectedToken.layer2.direct_valid_mass >= 0.5
                              ? '#166642'
                              : '#b46205',
                        }}
                      >
                        {selectedToken.layer2.direct_valid_mass.toFixed(4)} / 0.50
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>Ekonomi Cezası λ</span>
                      <strong className="dbg-mono">
                        {selectedToken.layer2.economy_lambda.toFixed(2)}
                      </strong>
                    </div>
                    <div className="dbg-kpi">
                      <span>Üretilen / Gösterilen</span>
                      <strong className="dbg-mono">
                        {selectedToken.layer2.total_hypotheses_generated} /{' '}
                        {filteredLayer2Hyps.length}
                      </strong>
                    </div>
                  </div>

                  {filteredLayer2Hyps.length === 0 ? (
                    <div className="dbg-empty">
                      Katman 2 doğrudan hipotez üretemedi (Katman 1 ayrıştırması boş).
                    </div>
                  ) : (
                    <>
                      <div className="dbg-table-wrap">
                        <table className="dbg-table">
                          <thead>
                            <tr>
                              <th>#</th>
                              <th>İşlevli Zincir (Tıkla → Adım Adım Geçiş)</th>
                              <th>POS Geçişi &amp; Baş Rolü</th>
                              <th>P_morph</th>
                              <th>Ekonomi</th>
                              <th>P_anlam</th>
                              <th>P_işlev</th>
                              <th>BaşÖnseli</th>
                              <th>raw_score</th>
                              <th>Olasılık P</th>
                            </tr>
                          </thead>
                          <tbody>
                            {filteredLayer2Hyps.map((hyp) => {
                              const isExp = Boolean(expandedHypRanks[hyp.rank])
                              return (
                                <Fragment key={`hyp-${hyp.rank}-${hyp.annotated_chain}-${hyp.sense_id ?? 'none'}`}>
                                  <tr
                                    className={`dbg-row--clickable ${
                                      isExp ? 'dbg-row--expanded' : ''
                                    }`}
                                    onClick={() => toggleHypExpand(hyp.rank)}
                                  >
                                    <td className="dbg-mono">
                                      <strong>{isExp ? '▾' : '▸'} #{hyp.rank}</strong>
                                    </td>
                                    <td className="dbg-mono">
                                      <div>
                                        <strong>{hyp.annotated_chain}</strong>
                                      </div>
                                      {hyp.sense_label && (
                                        <div style={{ fontSize: 10.5, color: '#3b6454' }}>
                                          Anlam: {hyp.sense_label}
                                          {hyp.concept_id ? ` → ${hyp.concept_id}` : ''}
                                        </div>
                                      )}
                                    </td>
                                    <td className="dbg-mono" style={{ fontSize: 11 }}>
                                      <div>
                                        {hyp.root_pos} → <strong>{hyp.effective_pos}</strong>
                                      </div>
                                      <div style={{ fontSize: 10.5, color: '#516c60' }}>
                                        {hyp.effective_head_role}
                                      </div>
                                    </td>
                                    <td className="dbg-mono">
                                      <span
                                        className={`dbg-badge ${
                                          hyp.passes_valid_morph_cutoff
                                            ? 'dbg-badge--ok'
                                            : 'dbg-badge--err'
                                        }`}
                                      >
                                        {hyp.morphotactic_prob.toFixed(4)}
                                      </span>
                                    </td>
                                    <td className="dbg-mono">
                                      {hyp.economy_prior.toFixed(4)}
                                      <div style={{ fontSize: 10, color: '#617a6e' }}>
                                        n_yapım={hyp.n_derivational_suffixes}
                                      </div>
                                    </td>
                                    <td className="dbg-mono">
                                      {hyp.sense_prior.toFixed(3)}
                                      {hyp.sense_pos_mismatch_applied && (
                                        <div style={{ fontSize: 10, color: '#9c3221' }}>×0.05 POS</div>
                                      )}
                                    </td>
                                    <td className="dbg-mono">{hyp.func_prior_product.toFixed(3)}</td>
                                    <td className="dbg-mono">{hyp.head_role_prior.toFixed(2)}</td>
                                    <td className="dbg-mono">{hyp.raw_score.toFixed(6)}</td>
                                    <td className="dbg-mono">
                                      <div className="dbg-prob-bar-wrap">
                                        <div className="dbg-prob-bar">
                                          <div
                                            className="dbg-prob-fill"
                                            style={{
                                              width: `${Math.min(100, Math.round(hyp.combined_word_prob * 100))}%`,
                                            }}
                                          />
                                        </div>
                                        <strong>{hyp.combined_word_prob.toFixed(4)}</strong>
                                      </div>
                                    </td>
                                  </tr>
                                  {isExp && (
                                    <tr>
                                      <td colSpan={10} style={{ padding: 0 }}>
                                        <HypothesisMathDrilldown hyp={hyp} />
                                      </td>
                                    </tr>
                                  )}
                                </Fragment>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>

                      {hiddenLowProbCount > 0 && (
                        <div style={{ fontSize: 11.5, color: '#566f63' }}>
                          {hiddenLowProbCount} adet düşük olasılıklı (&lt;0.005) hipotez gizlendi.
                          Tamamını görmek için yukarıdaki &quot;Düşük Olasılıklı Hipotezleri
                          Göster&quot; kutucuğunu işaretleyin.
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}

              {/* LAYER 4: Typo & Loanword Fallback Audit */}
              {(inspectorTab === 'all' || inspectorTab === 'layer4') && (
                <div className="dbg-layer-card">
                  <div className="dbg-section-head">
                    <h3 className="dbg-section-title">
                      <span className="dbg-step-tag dbg-mono">KATMAN 4</span>
                      Yazım Hatası &amp; Yabancı Sözcük Geri Dönüş Denetimi
                    </h3>
                    <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                      {selectedToken.timings_ms.layer4_ms.toFixed(3)} ms
                    </span>
                  </div>

                  <div className="dbg-gate-bar">
                    <div className="dbg-section-head">
                      <div className="dbg-flag-row">
                        <span
                          className={`dbg-badge ${
                            selectedToken.layer4.decision_code === 'fast_path_skipped'
                              ? 'dbg-badge--ok'
                              : selectedToken.layer4.decision_code === 'recovered'
                                ? 'dbg-badge--warn'
                                : 'dbg-badge--muted'
                          }`}
                        >
                          {selectedToken.layer4.decision_code}
                        </span>
                        <span className="dbg-mono" style={{ fontSize: 12 }}>
                          doğrudan kütle ={' '}
                          <strong>{selectedToken.layer4.direct_valid_mass.toFixed(4)}</strong> ·
                          eşik = <strong>{selectedToken.layer4.threshold.toFixed(2)}</strong>
                        </span>
                      </div>
                      {selectedToken.layer4.loanword_hit && (
                        <span className="dbg-badge dbg-badge--info dbg-mono">
                          Yabancı sözlük: → {selectedToken.layer4.loanword_hit}
                        </span>
                      )}
                    </div>
                    <div className="dbg-meter-track" aria-hidden="true">
                      <div
                        className={`dbg-meter-fill ${
                          selectedToken.layer4.direct_valid_mass < 0.5
                            ? 'dbg-meter-fill--low'
                            : ''
                        }`}
                        style={{
                          width: `${Math.min(100, Math.round(selectedToken.layer4.direct_valid_mass * 100))}%`,
                        }}
                      />
                      <div className="dbg-meter-threshold" title="Tetikleme eşiği: 0.50" />
                    </div>
                    <div style={{ fontSize: 12.5, color: '#2b4a3f' }}>
                      {selectedToken.layer4.decision_explanation_tr}
                    </div>
                  </div>

                  {selectedToken.layer4.candidates.length > 0 && (
                    <div>
                      <div
                        style={{
                          fontSize: 12,
                          fontWeight: 700,
                          color: '#184438',
                          marginBottom: 7,
                        }}
                      >
                        Değerlendirilen Mesafe-1 / Yabancı Sözcük Adayları
                      </div>
                      <div className="dbg-table-wrap">
                        <table className="dbg-table">
                          <thead>
                            <tr>
                              <th>Önerilen Sözcük</th>
                              <th>Kök + Kuyruk</th>
                              <th>Eşleşme Mekanizması</th>
                              <th>Öncelik</th>
                              <th>Geçerli Hipotez</th>
                              <th>En İyi Kurtarılan Zincir</th>
                            </tr>
                          </thead>
                          <tbody>
                            {selectedToken.layer4.candidates.map((cand) => (
                              <tr key={`${cand.modified_word}-${cand.match_kind}`}>
                                <td className="dbg-mono">
                                  <strong>{cand.modified_word}</strong>
                                </td>
                                <td className="dbg-mono">
                                  {cand.matched_root_surface}
                                  {cand.tail ? `+${cand.tail}` : ''}
                                </td>
                                <td>
                                  <span className="dbg-badge dbg-badge--info dbg-mono">
                                    {cand.match_kind}
                                  </span>
                                  <div style={{ fontSize: 10.5, color: '#536c61', marginTop: 2 }}>
                                    {cand.match_kind_label_tr}
                                  </div>
                                </td>
                                <td className="dbg-mono">{cand.priority}</td>
                                <td className="dbg-mono">
                                  <span
                                    className={`dbg-badge ${
                                      cand.recovered_valid_hypotheses_count > 0
                                        ? 'dbg-badge--ok'
                                        : 'dbg-badge--muted'
                                    }`}
                                  >
                                    {cand.recovered_valid_hypotheses_count}
                                  </span>
                                </td>
                                <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                                  {cand.best_recovered_chain ? (
                                    <>
                                      {cand.best_recovered_chain}{' '}
                                      <strong>
                                        ({fmtNum(cand.best_recovered_prob ?? 0, 4)})
                                      </strong>
                                    </>
                                  ) : (
                                    <span style={{ color: '#83948a' }}>—</span>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {selectedToken.layer4.triggered &&
                    selectedToken.layer4.final_hypotheses.length > 0 && (
                      <div>
                        <div
                          style={{
                            fontSize: 12,
                            fontWeight: 700,
                            color: '#844e06',
                            marginBottom: 7,
                          }}
                        >
                          Katman 4 Nihai Kurtarılan Hipotezler (×
                          {selectedToken.layer4.typo_penalty.toFixed(2)} Yazım Cezası Uygulandı)
                        </div>
                        <div className="dbg-table-wrap">
                          <table className="dbg-table">
                            <thead>
                              <tr>
                                <th>#</th>
                                <th>Kaynak Aday</th>
                                <th>Kurtarılan İşlevli Zincir</th>
                                <th>P_morph</th>
                                <th>Nihai Olasılık</th>
                              </tr>
                            </thead>
                            <tbody>
                              {selectedToken.layer4.final_hypotheses.slice(0, 10).map((hyp) => (
                                <tr key={`rec-${hyp.rank}-${hyp.annotated_chain}`}>
                                  <td className="dbg-mono">#{hyp.rank}</td>
                                  <td className="dbg-mono">
                                    <span className="dbg-badge dbg-badge--warn">
                                      {hyp.typo_source_candidate}
                                    </span>
                                  </td>
                                  <td className="dbg-mono">
                                    <strong>{hyp.annotated_chain}</strong>
                                    <div style={{ fontSize: 10.5, color: '#546e62' }}>
                                      {hyp.formula_string}
                                    </div>
                                  </td>
                                  <td className="dbg-mono">{hyp.morphotactic_prob.toFixed(4)}</td>
                                  <td className="dbg-mono">
                                    <div className="dbg-prob-bar-wrap">
                                      <div className="dbg-prob-bar">
                                        <div
                                          className="dbg-prob-fill dbg-prob-fill--warn"
                                          style={{
                                            width: `${Math.min(100, Math.round(hyp.combined_word_prob * 100))}%`,
                                          }}
                                        />
                                      </div>
                                      <strong>{hyp.combined_word_prob.toFixed(4)}</strong>
                                    </div>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                </div>
              )}

              {/* RAW JSON INSPECTOR */}
              {inspectorTab === 'json' && (
                <div className="dbg-layer-card dbg-json-wrap">
                  <div className="dbg-section-head">
                    <div className="dbg-flag-row">
                      <button
                        type="button"
                        className={`dbg-chip ${jsonScope === 'token' ? 'dbg-chip--active' : ''}`}
                        onClick={() => setJsonScope('token')}
                      >
                        Seçili Token (#{selectedToken.token_index}: {selectedToken.raw_token})
                      </button>
                      <button
                        type="button"
                        className={`dbg-chip ${jsonScope === 'full' ? 'dbg-chip--active' : ''}`}
                        onClick={() => setJsonScope('full')}
                      >
                        Tüm Yanıt JSON ({data.tokens.length} token)
                      </button>
                    </div>
                    <button type="button" className="dbg-mini-btn" onClick={handleCopyJson}>
                      {copiedJson ? '✓ Kopyalandı' : 'JSON Kopyala'}
                    </button>
                  </div>
                  <pre className="dbg-json-pre dbg-mono">
                    {JSON.stringify(jsonScope === 'token' ? selectedToken : data, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}
        </>
      )}
    </section>
  )
}

function HypothesisMathDrilldown({ hyp }: { hyp: Layer2HypothesisDebug }) {
  return (
    <div className="dbg-hyp-detail">
      <div className="dbg-formula-box dbg-mono">{hyp.formula_string}</div>

      <div className="dbg-flag-row">
        <span className="dbg-badge dbg-badge--muted dbg-mono">
          kök: {hyp.lemma}[{hyp.root_pos}] ({hyp.root_head_role})
        </span>
        <span className="dbg-badge dbg-badge--info dbg-mono">
          etkin rol: {hyp.effective_head_role} ({hyp.effective_head_role_label_tr})
        </span>
        {hyp.has_possessive_3sg && (
          <span className="dbg-badge dbg-badge--ok">3. Tekil İyelik (Tamlanan)</span>
        )}
        {hyp.has_agentive && (
          <span className="dbg-badge dbg-badge--ok">Meslek / Uzmanlık (-CI)</span>
        )}
      </div>

      {hyp.transitions.length === 0 ? (
        <div style={{ fontSize: 12, color: '#4d6a5e' }}>
          Eksiz kök hipotezi (ek geçiş adımı yok, P_morph = 1.0000).
        </div>
      ) : (
        <div className="dbg-table-wrap">
          <table className="dbg-table">
            <thead>
              <tr>
                <th>Adım</th>
                <th>Ek</th>
                <th>Atanan İşlev</th>
                <th>POS Uyumu</th>
                <th>Adıl-n</th>
                <th>Geçiş Olasılığı &amp; Kural</th>
                <th>İşlev Önseli</th>
                <th>Kümülatif P_morph</th>
              </tr>
            </thead>
            <tbody>
              {hyp.transitions.map((tr) => (
                <tr key={`step-${tr.step_index}-${tr.suffix_surface}-${tr.function}`}>
                  <td className="dbg-mono">#{tr.step_index + 1}</td>
                  <td className="dbg-mono">
                    <strong>-{tr.suffix_surface}</strong>{' '}
                    <span style={{ color: '#617a6e' }}>({tr.suffix_canonical})</span>
                  </td>
                  <td>
                    <span
                      className={`dbg-badge dbg-mono ${
                        tr.is_derivational ? 'dbg-badge--warn' : 'dbg-badge--info'
                      }`}
                    >
                      {tr.function}
                    </span>
                    <div style={{ fontSize: 10.5, color: '#536c61', marginTop: 2 }}>
                      {tr.function_label_tr} ({tr.is_derivational ? 'yapım' : 'çekim'})
                    </div>
                  </td>
                  <td className="dbg-mono" style={{ fontSize: 11 }}>
                    <span
                      className={`dbg-badge ${
                        tr.pos_compatible ? 'dbg-badge--ok' : 'dbg-badge--err'
                      }`}
                    >
                      {tr.pos_compatible ? '✓' : '✗ ×0.001'} {tr.input_pos} → {tr.resulting_pos}
                    </span>
                    <div style={{ fontSize: 10, color: '#60786c', marginTop: 2 }}>
                      izinli: {tr.attaches_to_pos.join(', ')}
                    </div>
                  </td>
                  <td className="dbg-mono">
                    {!tr.pronominal_n_checked ? (
                      <span style={{ color: '#83948a' }}>—</span>
                    ) : tr.pronominal_n_ok ? (
                      <span className="dbg-badge dbg-badge--ok">✓ iyelik+n</span>
                    ) : (
                      <span className="dbg-badge dbg-badge--err">✗ ×0.001</span>
                    )}
                  </td>
                  <td>
                    <div className="dbg-mono" style={{ fontSize: 11.5 }}>
                      {tr.prev_function ? `${tr.prev_function} → ${tr.function}` : 'KÖK → İLK EK'}:{' '}
                      <strong>×{tr.transition_prob.toFixed(3)}</strong>
                    </div>
                    <div style={{ fontSize: 10.5, color: '#536c61' }}>
                      {tr.transition_rule_label_tr}
                    </div>
                  </td>
                  <td className="dbg-mono">×{tr.function_prior.toFixed(2)}</td>
                  <td className="dbg-mono">
                    <strong>{tr.cumulative_morph_prob.toFixed(5)}</strong>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}
