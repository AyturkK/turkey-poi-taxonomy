import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  type AtomicUnitDebug,
  type CYKCellDebug,
  type CYKDebugResponse,
  type CYKGrammarMode,
  type SyntaxTreeNodeDebug,
  runCYKDebug,
} from '../api/debug'

type CYKInspectorTab = 'all' | 'units' | 'chart' | 'trees' | 'json'

const CYK_DEBUG_PRESETS: Array<{ label: string; text: string; mode?: CYKGrammarMode }> = [
  {
    label: 'Hastane karşısında medikal market (PP_SPATIAL)',
    text: 'Yatağan devlet hastanesi karşısında medikal market',
  },
  { label: 'Adliye karşısı avukatlık bürosu', text: 'Adliye karşısı avukatlık bürosu' },
  { label: 'Belediye Yanı (yalnız konum)', text: 'Belediye Yanı' },
  { label: 'Döner ve İskender Salonu (eşgüdüm)', text: 'Döner ve İskender Salonu' },
  { label: 'Kültür ile Sanat Merkezi (ile çift rol)', text: 'Kültür ile Sanat Merkezi' },
  { label: 'Odun ateşiyle pide salonu (-(y)lA)', text: 'Odun ateşiyle pide salonu' },
  { label: 'Akköy Park Çay Bahçesi (zincirleme)', text: 'Akköy Park Çay Bahçesi' },
  { label: 'Kadıköy Belediyesi Cafe (strict→relaxed)', text: 'Kadıköy Belediyesi Cafe' },
  { label: '5 Boyutlu Sinema (sayı+sıfat kuralı)', text: '5 Boyutlu Sinema' },
  { label: "Hasan'ın Yeri (apostrof -In)", text: "Hasan'ın Yeri" },
  {
    label: 'Dr Behçet Uz Çocuk Hastanesi Ltd. Şti.',
    text: 'Dr Behçet Uz Çocuk Hastanesi Ltd. Şti.',
  },
  { label: 'Kazakistan kımızı (iyelik ayrımı)', text: 'Kazakistan kımızı' },
  { label: 'kımızı al (belirtme + eylem)', text: 'kımızı al' },
  { label: 'Evden eve nakliyat (-DAn -A)', text: 'Evden eve nakliyat' },
]

const FUSION_LABELS_TR: Record<AtomicUnitDebug['fusion_kind'], string> = {
  standard_token: 'Standart Belirteç',
  titled_person_span: 'Ünvanlı Kişi Öbeği',
  proper_acronym_span: 'Noktalı Kısaltma',
  apostrophe_genitive_fusion: 'Apostrof İlgi Eki Birleşimi',
}

interface CYKDebugStageProps {
  sharedText: string
  onSharedTextChange: (next: string) => void
}

export function CYKDebugStage({ sharedText, onSharedTextChange }: CYKDebugStageProps) {
  const [grammarMode, setGrammarMode] = useState<CYKGrammarMode>('auto')
  const [maxTreesPerCell, setMaxTreesPerCell] = useState<number>(20)
  const [includeRejected, setIncludeRejected] = useState<boolean>(true)
  const [clauseIndex, setClauseIndex] = useState<number | null>(null)

  const [data, setData] = useState<CYKDebugResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const [activeTab, setActiveTab] = useState<CYKInspectorTab>('all')
  const [selectedUnitIdx, setSelectedUnitIdx] = useState<number>(0)
  const [selectedCellKey, setSelectedCellKey] = useState<string | null>(null)
  const [selectedTreeRank, setSelectedTreeRank] = useState<number>(1)
  const [rejFilter, setRejFilter] = useState<string | null>(null)
  const [jsonScope, setJsonScope] = useState<'cell' | 'full'>('full')
  const [copiedJson, setCopiedJson] = useState<boolean>(false)

  const abortRef = useRef<AbortController | null>(null)

  const executeCYK = useCallback(
    async (overrides?: {
      text?: string
      grammar_mode?: CYKGrammarMode
      clause_index?: number | null
      max_trees_per_cell?: number
      include_rejected_combinations?: boolean
    }) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller

      setLoading(true)
      setError(null)
      try {
        const resp = await runCYKDebug(
          {
            text: overrides?.text ?? sharedText,
            grammar_mode: overrides?.grammar_mode ?? grammarMode,
            clause_index:
              overrides && 'clause_index' in overrides
                ? overrides.clause_index
                : clauseIndex,
            max_trees_per_cell: overrides?.max_trees_per_cell ?? maxTreesPerCell,
            include_rejected_combinations:
              overrides?.include_rejected_combinations ?? includeRejected,
          },
          controller.signal,
        )
        setData(resp)
        setSelectedUnitIdx(0)
        setSelectedTreeRank(1)
        setRejFilter(null)
        const n = resp.atomic_units.length
        setSelectedCellKey(n > 0 ? `0:${n}` : null)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (abortRef.current === controller) {
          setError(err instanceof Error ? err.message : 'Bilinmeyen CYK debug hatası.')
        }
      } finally {
        if (abortRef.current === controller) {
          setLoading(false)
        }
      }
    },
    [sharedText, grammarMode, clauseIndex, maxTreesPerCell, includeRejected],
  )

  useEffect(() => {
    void executeCYK()
    return () => {
      abortRef.current?.abort()
    }
    // Auto-run when Stage 2 mounts
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const cellByKey = useMemo(() => {
    const map = new Map<string, CYKCellDebug>()
    if (!data) return map
    for (const c of data.chart_cells) {
      map.set(`${c.i}:${c.j}`, c)
    }
    return map
  }, [data])

  const selectedCell: CYKCellDebug | null = useMemo(() => {
    if (!data || data.chart_cells.length === 0) return null
    if (selectedCellKey && cellByKey.has(selectedCellKey)) {
      return cellByKey.get(selectedCellKey) ?? null
    }
    const n = data.atomic_units.length
    return cellByKey.get(`0:${n}`) ?? data.chart_cells[data.chart_cells.length - 1]
  }, [data, selectedCellKey, cellByKey])

  const selectedUnit: AtomicUnitDebug | null = useMemo(() => {
    if (!data || data.atomic_units.length === 0) return null
    return data.atomic_units[selectedUnitIdx] ?? data.atomic_units[0]
  }, [data, selectedUnitIdx])

  const selectedTree = useMemo(() => {
    if (!data || data.complete_trees.length === 0) return null
    return (
      data.complete_trees.find((t) => t.rank === selectedTreeRank) ??
      data.complete_trees[0]
    )
  }, [data, selectedTreeRank])

  const handleCopyJson = async () => {
    if (!data) return
    const target = jsonScope === 'cell' && selectedCell ? selectedCell : data
    try {
      await navigator.clipboard.writeText(JSON.stringify(target, null, 2))
      setCopiedJson(true)
      window.setTimeout(() => setCopiedJson(false), 1800)
    } catch {
      setCopiedJson(false)
    }
  }

  const nUnits = data?.atomic_units.length ?? 0

  return (
    <>
      {/* Input, Presets & CYK Controls */}
      <div className="dbg-panel">
        <form
          className="dbg-query-row"
          onSubmit={(e) => {
            e.preventDefault()
            setClauseIndex(null)
            void executeCYK({ clause_index: null })
          }}
        >
          <input
            type="text"
            className="dbg-input dbg-mono"
            value={sharedText}
            onChange={(e) => onSharedTextChange(e.target.value)}
            placeholder="CYK sözdizimi çizelgesini incelemek için Türkçe POI ifadesi girin"
            aria-label="CYK için Türkçe ifade"
          />
          <button type="submit" className="dbg-run-btn" disabled={loading}>
            {loading ? 'Çizelge Kuruluyor…' : 'CYK Çizelgesini Çözümle'}
          </button>
        </form>

        <div className="dbg-presets">
          <span className="dbg-presets-label">CYK Test Vakaları:</span>
          {CYK_DEBUG_PRESETS.map((p) => (
            <button
              key={p.text}
              type="button"
              className={`dbg-chip ${sharedText === p.text ? 'dbg-chip--active' : ''}`}
              onClick={() => {
                onSharedTextChange(p.text)
                setClauseIndex(null)
                void executeCYK({
                  text: p.text,
                  clause_index: null,
                  grammar_mode: p.mode ?? grammarMode,
                })
              }}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="dbg-params-bar">
          <div className="dbg-param-item">
            <span>Dilbilgisi Modu:</span>
            {(['auto', 'strict', 'relaxed'] as CYKGrammarMode[]).map((mode) => (
              <button
                key={mode}
                type="button"
                className={`dbg-chip ${grammarMode === mode ? 'dbg-chip--active' : ''}`}
                onClick={() => {
                  setGrammarMode(mode)
                  void executeCYK({ grammar_mode: mode })
                }}
              >
                {mode === 'auto'
                  ? 'Otomatik (strict→relaxed)'
                  : mode === 'strict'
                    ? 'Yalnızca Katı (strict)'
                    : 'Gevşetilmiş (relaxed)'}
              </button>
            ))}
          </div>

          <label className="dbg-param-item">
            <span>Hücre Beam:</span>
            <input
              type="range"
              min={4}
              max={40}
              step={2}
              value={maxTreesPerCell}
              onChange={(e) => {
                const next = Number(e.target.value)
                setMaxTreesPerCell(next)
                void executeCYK({ max_trees_per_cell: next })
              }}
            />
            <span className="dbg-param-val dbg-mono">{maxTreesPerCell}</span>
          </label>

          <label className="dbg-toggle-label">
            <input
              type="checkbox"
              checked={includeRejected}
              onChange={(e) => {
                const next = e.target.checked
                setIncludeRejected(next)
                void executeCYK({ include_rejected_combinations: next })
              }}
            />
            <span>Reddedilen Hücre Birleşimlerini Kaydet</span>
          </label>
        </div>

        {error && <div className="dbg-error">{error}</div>}

        {/* Telemetry & Clause Selector */}
        {data && (
          <div className="dbg-telemetry-strip dbg-mono">
            <div className="dbg-timing-items">
              <span className="dbg-timing-chip">
                Morfoloji: <strong>{data.timings_ms.morphology_ms.toFixed(2)} ms</strong>
              </span>
              <span className="dbg-timing-chip">
                Atomik: <strong>{data.timings_ms.atomic_units_ms.toFixed(2)} ms</strong>
              </span>
              <span className="dbg-timing-chip">
                Katı CYK: <strong>{data.timings_ms.strict_cyk_ms.toFixed(2)} ms</strong>
              </span>
              <span className="dbg-timing-chip">
                Gevşetilmiş: <strong>{data.timings_ms.relaxed_cyk_ms.toFixed(2)} ms</strong>
              </span>
              <span className="dbg-timing-chip">
                Toplam: <strong>{data.timings_ms.total_ms.toFixed(2)} ms</strong>
              </span>
            </div>

            <div className="dbg-flag-row">
              <span
                className={`dbg-badge ${
                  data.active_grammar_used === 'strict' ? 'dbg-badge--ok' : 'dbg-badge--warn'
                }`}
              >
                Aktif: {data.active_grammar_used === 'strict' ? 'Katı (strict)' : 'Gevşetilmiş (relaxed)'}
              </span>
              <span className="dbg-badge dbg-badge--muted">
                Katı: {data.strict_root_count} · Gevşetilmiş: {data.relaxed_root_count}
              </span>
              <span className="dbg-badge dbg-badge--info">
                Etkin Beam: {data.effective_beam_width}
              </span>
              {data.peeled_tail_tokens.length > 0 && (
                <span className="dbg-badge dbg-badge--warn">
                  Soyulan kabuk: {data.peeled_tail_tokens.join(' ')}
                </span>
              )}
            </div>
          </div>
        )}

        {data && data.clause_options.length > 1 && (
          <div className="dbg-presets">
            <span className="dbg-presets-label">Tümce Seçimi:</span>
            {data.clause_options.map((cl) => (
              <button
                key={cl.clause_index}
                type="button"
                className={`dbg-chip ${cl.is_selected ? 'dbg-chip--active' : ''}`}
                onClick={() => {
                  setClauseIndex(cl.clause_index)
                  void executeCYK({ clause_index: cl.clause_index })
                }}
              >
                Tümce #{cl.clause_index}: &quot;{cl.raw_clause_text}&quot; ({cl.token_count})
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Main CYK Inspector */}
      {data && (
        <div className="dbg-panel">
          {/* KPI Summary Row */}
          <div className="dbg-kpi-row">
            <div className="dbg-kpi">
              <span>Atomik Yaprak Birimi (n)</span>
              <strong className="dbg-mono">{data.atomic_units.length}</strong>
            </div>
            <div className="dbg-kpi">
              <span>Dolu / Toplam Hücre</span>
              <strong className="dbg-mono">
                {data.populated_chart_cells} / {data.total_chart_cells}
              </strong>
            </div>
            <div className="dbg-kpi">
              <span>Tutulan Türetim</span>
              <strong className="dbg-mono" style={{ color: '#166642' }}>
                {data.total_derivations_kept}
              </strong>
            </div>
            <div className="dbg-kpi">
              <span>Reddedilen Birleşim</span>
              <strong className="dbg-mono" style={{ color: '#9c3221' }}>
                {data.total_rejected_combos}
              </strong>
            </div>
            <div className="dbg-kpi">
              <span>Beam Budanan</span>
              <strong className="dbg-mono">{data.total_beam_pruned}</strong>
            </div>
            <div className="dbg-kpi">
              <span>Tam Kök Ağacı</span>
              <strong className="dbg-mono" style={{ color: '#1b5e4a' }}>
                {data.complete_trees.length}
              </strong>
            </div>
          </div>

          {/* Sub-tabs */}
          <div className="dbg-subtabs" role="tablist">
            {(
              [
                ['all', 'Tümü (2.1 → 2.2 → 2.3)'],
                ['units', `2.1 · Atomik Birimler (${data.atomic_units.length})`],
                [
                  'chart',
                  `2.2 · Üçgen CYK Tablosu (${data.populated_chart_cells}/${data.total_chart_cells})`,
                ],
                ['trees', `2.3 · Tam Ağaçlar & Kök Önceliği (${data.complete_trees.length})`],
                ['json', 'JSON · Ham İz'],
              ] as Array<[CYKInspectorTab, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={activeTab === id}
                className={`dbg-subtab ${activeTab === id ? 'dbg-subtab--active' : ''}`}
                onClick={() => setActiveTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          {/* 2.1 ATOMIC UNITS & LEAF CATEGORY BRIDGE */}
          {(activeTab === 'all' || activeTab === 'units') && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 2.1</span>
                  Atomik Birimler &amp; Katman 2 → Katman 3A Yaprak Kategori Köprüsü
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  Tümce: &quot;{data.selected_clause_text}&quot;
                </span>
              </div>

              {data.atomic_units.length === 0 ? (
                <div className="dbg-empty">Atomik birim üretilemedi.</div>
              ) : (
                <>
                  <div className="dbg-token-strip">
                    {data.atomic_units.map((u) => {
                      const isSel = u.unit_index === selectedUnitIdx
                      return (
                        <button
                          key={u.unit_index}
                          type="button"
                          className={`dbg-token-card ${
                            isSel ? 'dbg-token-card--selected' : ''
                          }`}
                          onClick={() => setSelectedUnitIdx(u.unit_index)}
                        >
                          <div className="dbg-token-card-head dbg-mono">
                            <span>
                              U{u.unit_index} [tok {u.start_token}..{u.end_token - 1}]
                            </span>
                            {u.is_clause_initial && (
                              <span className="dbg-badge dbg-badge--info">i=0</span>
                            )}
                          </div>
                          <div className="dbg-token-raw">{u.raw_text}</div>
                          <div className="dbg-flag-row">
                            {u.categories.map((cat) => (
                              <span key={cat} className="dbg-badge dbg-badge--ok dbg-mono">
                                {cat}
                              </span>
                            ))}
                          </div>
                          <div className="dbg-flag-row">
                            {u.fusion_kind !== 'standard_token' && (
                              <span className="dbg-badge dbg-badge--warn">
                                {FUSION_LABELS_TR[u.fusion_kind]}
                              </span>
                            )}
                            {u.is_adjective_only && (
                              <span className="dbg-badge dbg-badge--err">Sadece Sıfat</span>
                            )}
                            {u.is_numeral && (
                              <span className="dbg-badge dbg-badge--info">Sayısal</span>
                            )}
                          </div>
                        </button>
                      )
                    })}
                  </div>

                  {selectedUnit && (
                    <div className="dbg-dfs-root-box">
                      <div className="dbg-dfs-root-head" style={{ cursor: 'default' }}>
                        <div className="dbg-flag-row dbg-mono">
                          <strong>
                            U{selectedUnit.unit_index}: &quot;{selectedUnit.raw_text}&quot;
                          </strong>
                          <span className="dbg-badge dbg-badge--muted">
                            {FUSION_LABELS_TR[selectedUnit.fusion_kind]}
                          </span>
                          <span className="dbg-badge dbg-badge--ok">
                            Kategoriler: {selectedUnit.categories.join(', ')}
                          </span>
                        </div>
                        <span className="dbg-mono" style={{ fontSize: 11, color: '#4d6a5e' }}>
                          Yaprak kuralları: {selectedUnit.lexical_rules.join(', ')}
                        </span>
                      </div>
                      <div style={{ padding: '10px 12px' }}>
                        <div style={{ fontSize: 12, color: '#39574b', marginBottom: 8 }}>
                          {selectedUnit.fusion_reason_tr}
                        </div>
                        <div className="dbg-table-wrap">
                          <table className="dbg-table">
                            <thead>
                              <tr>
                                <th>Kaynak</th>
                                <th>Katman-2 Zinciri / Hipotezi</th>
                                <th>P_morph / P</th>
                                <th>Atanan Kategori</th>
                                <th>Karar</th>
                                <th>Gerekçe</th>
                              </tr>
                            </thead>
                            <tbody>
                              {selectedUnit.evidence.map((ev, idx) => (
                                <tr
                                  key={`${ev.source}-${ev.annotated_chain ?? idx}-${idx}`}
                                  className={ev.status !== 'licensed' ? 'dbg-row--skipped' : ''}
                                >
                                  <td className="dbg-mono" style={{ fontSize: 11 }}>
                                    {ev.source}
                                  </td>
                                  <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                                    {ev.annotated_chain ?? '—'}
                                  </td>
                                  <td className="dbg-mono" style={{ fontSize: 11 }}>
                                    {ev.morphotactic_prob !== null
                                      ? `${ev.morphotactic_prob.toFixed(3)} / ${(ev.combined_word_prob ?? 0).toFixed(3)}`
                                      : '—'}
                                  </td>
                                  <td className="dbg-mono">
                                    {ev.assigned_category ? (
                                      <span className="dbg-badge dbg-badge--ok">
                                        {ev.assigned_category}
                                      </span>
                                    ) : (
                                      <span style={{ color: '#83948a' }}>—</span>
                                    )}
                                  </td>
                                  <td>
                                    <span
                                      className={`dbg-badge ${
                                        ev.status === 'licensed'
                                          ? 'dbg-badge--ok'
                                          : ev.status === 'skipped_low_prob'
                                            ? 'dbg-badge--err'
                                            : 'dbg-badge--muted'
                                      }`}
                                    >
                                      {ev.status === 'licensed'
                                        ? 'Lisanslandı'
                                        : ev.status === 'skipped_low_prob'
                                          ? 'Düşük Olasılık'
                                          : 'Kural Dışı'}
                                    </span>
                                  </td>
                                  <td style={{ fontSize: 11.5 }}>{ev.reason_tr}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* 2.2 INTERACTIVE TRIANGULAR CYK CHART */}
          {(activeTab === 'all' || activeTab === 'chart') && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 2.2</span>
                  Üçgen CYK Dinamik Programlama Çizelgesi chart[i][j] (İncelemek için hücreye tıklayın)
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  Yukarıdan aşağı: span uzunluğu L = {nUnits} → 1
                </span>
              </div>

              {nUnits === 0 ? (
                <div className="dbg-empty">Boş çizelge.</div>
              ) : (
                <>
                  <div className="dbg-cyk-chart-wrap">
                    <table className="dbg-cyk-grid">
                      <tbody>
                        {Array.from({ length: nUnits }, (_, rIdx) => {
                          const spanLen = nUnits - rIdx
                          return (
                            <tr key={`row-len-${spanLen}`}>
                              <th className="dbg-cyk-row-head dbg-mono">L={spanLen}</th>
                              {Array.from({ length: nUnits - spanLen + 1 }, (__, i) => {
                                const j = i + spanLen
                                const key = `${i}:${j}`
                                const cell = cellByKey.get(key)
                                const isSel = selectedCell?.i === i && selectedCell?.j === j
                                const isTop = i === 0 && j === nUnits
                                const hasTrees = (cell?.total_kept_trees ?? 0) > 0
                                return (
                                  <td key={key} className="dbg-cyk-td">
                                    <button
                                      type="button"
                                      className={`dbg-cyk-cell ${
                                        isSel ? 'dbg-cyk-cell--selected' : ''
                                      } ${isTop ? 'dbg-cyk-cell--top' : ''} ${
                                        !hasTrees ? 'dbg-cyk-cell--empty' : ''
                                      }`}
                                      onClick={() => {
                                        setSelectedCellKey(key)
                                        setRejFilter(null)
                                      }}
                                    >
                                      <div className="dbg-cyk-cell-head dbg-mono">
                                        <span>
                                          [{i},{j})
                                        </span>
                                        {(cell?.total_rejected_combos ?? 0) > 0 && (
                                          <span className="dbg-cyk-rej-mini">
                                            -{cell?.total_rejected_combos}
                                          </span>
                                        )}
                                      </div>
                                      <div className="dbg-cyk-cell-span" title={cell?.span_text}>
                                        {cell?.span_text}
                                      </div>
                                      <div className="dbg-cyk-cell-cats dbg-mono">
                                        {cell && cell.categories.length > 0 ? (
                                          cell.categories.map((cat) => (
                                            <span
                                              key={cat.category}
                                              className={`dbg-cyk-cat-pill ${
                                                cat.category === 'POI_PHRASE' ||
                                                cat.category === 'PP_SPATIAL'
                                                  ? 'dbg-cyk-cat-pill--spatial'
                                                  : cat.category.includes('COORD') ||
                                                      cat.category === 'CONJ'
                                                    ? 'dbg-cyk-cat-pill--coord'
                                                    : cat.category === 'PP_INST' ||
                                                        cat.category === 'POSTP_INST'
                                                      ? 'dbg-cyk-cat-pill--inst'
                                                      : ''
                                              }`}
                                            >
                                              {cat.category}
                                              {cat.kept_count > 1 ? `×${cat.kept_count}` : ''}
                                            </span>
                                          ))
                                        ) : (
                                          <span className="dbg-cyk-empty-sym">∅</span>
                                        )}
                                      </div>
                                    </button>
                                  </td>
                                )
                              })}
                              {spanLen > 1 && (
                                <td
                                  colSpan={spanLen - 1}
                                  className="dbg-cyk-spacer"
                                  aria-hidden="true"
                                />
                              )}
                            </tr>
                          )
                        })}
                        {/* Bottom Leaf Index Footer */}
                        <tr>
                          <th className="dbg-cyk-row-head dbg-mono">Birim</th>
                          {data.atomic_units.map((u) => (
                            <th key={`foot-${u.unit_index}`} className="dbg-cyk-col-head dbg-mono">
                              U{u.unit_index}: {u.raw_text}
                            </th>
                          ))}
                        </tr>
                      </tbody>
                    </table>
                  </div>

                  {/* Selected Cell Inspector Drawer */}
                  {selectedCell && (
                    <div className="dbg-cyk-drawer">
                      <div className="dbg-section-head">
                        <div className="dbg-flag-row dbg-mono">
                          <span className="dbg-step-tag">
                            chart[{selectedCell.i}][{selectedCell.j}]
                          </span>
                          <strong style={{ fontSize: 14, color: '#13352f' }}>
                            &quot;{selectedCell.span_text}&quot;
                          </strong>
                          <span className="dbg-badge dbg-badge--muted">
                            uzunluk L={selectedCell.span_len}
                          </span>
                          <span className="dbg-badge dbg-badge--ok">
                            tutulan: {selectedCell.total_kept_trees}
                          </span>
                          {selectedCell.total_beam_pruned > 0 && (
                            <span className="dbg-badge dbg-badge--warn">
                              beam budanan: {selectedCell.total_beam_pruned}
                            </span>
                          )}
                          <span className="dbg-badge dbg-badge--err">
                            reddedilen: {selectedCell.total_rejected_combos}
                          </span>
                        </div>
                      </div>

                      {/* Kept & Beam-Pruned Derivations */}
                      <div>
                        <div
                          style={{
                            fontSize: 12,
                            fontWeight: 700,
                            color: '#184438',
                            marginBottom: 6,
                          }}
                        >
                          Hücrede Üretilen Türetimler
                        </div>
                        {selectedCell.categories.length === 0 ? (
                          <div className="dbg-empty">
                            Bu hücrede (chart[{selectedCell.i}][{selectedCell.j}]) aktif dilbilgisi
                            kurallarıyla hiçbir kategori üretilemedi. Aşağıdaki reddedilen birleşim
                            kayıtlarından nedenini inceleyebilirsiniz.
                          </div>
                        ) : (
                          <div className="dbg-table-wrap">
                            <table className="dbg-table">
                              <thead>
                                <tr>
                                  <th>Sonuç Kategori</th>
                                  <th>Kural</th>
                                  <th>Bölünme (split k)</th>
                                  <th>Parantezleme</th>
                                  <th>Skor Matematiği</th>
                                  <th>Durum</th>
                                </tr>
                              </thead>
                              <tbody>
                                {selectedCell.categories.flatMap((cat) =>
                                  cat.derivations.map((d, dIdx) => (
                                    <tr
                                      key={`${cat.category}-${d.brackets}-${dIdx}`}
                                      className={
                                        d.status === 'beam_pruned' ? 'dbg-row--skipped' : ''
                                      }
                                    >
                                      <td className="dbg-mono">
                                        <span className="dbg-badge dbg-badge--ok">
                                          {d.category}
                                        </span>
                                      </td>
                                      <td>
                                        <div className="dbg-mono" style={{ fontSize: 11.5 }}>
                                          <strong>{d.rule}</strong>
                                          {d.is_colloquial_fallback && (
                                            <span
                                              className="dbg-badge dbg-badge--warn"
                                              style={{ marginLeft: 5 }}
                                            >
                                              relaxed
                                            </span>
                                          )}
                                          {d.is_num_adj_modifier && (
                                            <span
                                              className="dbg-badge dbg-badge--info"
                                              style={{ marginLeft: 5 }}
                                            >
                                              sayı+sıfat
                                            </span>
                                          )}
                                        </div>
                                        <div style={{ fontSize: 10.5, color: '#516c60' }}>
                                          {d.rule_label_tr}
                                        </div>
                                      </td>
                                      <td className="dbg-mono" style={{ fontSize: 11 }}>
                                        {d.split !== null ? (
                                          <>
                                            k={d.split}
                                            <div style={{ color: '#4d6a5e' }}>
                                              {d.left_category} + {d.right_category}
                                            </div>
                                          </>
                                        ) : (
                                          'yaprak'
                                        )}
                                      </td>
                                      <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                                        <strong>{d.brackets}</strong>
                                      </td>
                                      <td className="dbg-mono" style={{ fontSize: 11 }}>
                                        {d.formula_string}
                                      </td>
                                      <td>
                                        <span
                                          className={`dbg-badge ${
                                            d.status === 'kept'
                                              ? 'dbg-badge--ok'
                                              : 'dbg-badge--warn'
                                          }`}
                                        >
                                          {d.status === 'kept' ? 'Tutuldu' : 'Beam Budandı'}
                                        </span>
                                      </td>
                                    </tr>
                                  )),
                                )}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>

                      {/* Rejected Combinations in Selected Cell */}
                      {selectedCell.span_len >= 2 && (
                        <div>
                          <div className="dbg-section-head" style={{ marginBottom: 6 }}>
                            <span style={{ fontSize: 12, fontWeight: 700, color: '#7a2c1e' }}>
                              Hücrede Reddedilen İkili Birleşimler (
                              {selectedCell.total_rejected_combos})
                            </span>
                            {selectedCell.rejected_combinations.length > 0 && (
                              <div className="dbg-rule-bar">
                                <button
                                  type="button"
                                  className={`dbg-rule-pill ${
                                    rejFilter === null ? 'dbg-rule-pill--active' : ''
                                  }`}
                                  onClick={() => setRejFilter(null)}
                                >
                                  Tümü
                                </button>
                                {(
                                  [
                                    'no_cfg_rule',
                                    'adjective_head_guard',
                                    'duplicate_bracket',
                                  ] as const
                                ).map((code) => {
                                  const cnt = selectedCell.rejected_combinations.filter(
                                    (r) => r.reason_code === code,
                                  ).length
                                  if (cnt === 0) return null
                                  return (
                                    <button
                                      key={code}
                                      type="button"
                                      className={`dbg-rule-pill dbg-mono ${
                                        rejFilter === code ? 'dbg-rule-pill--active' : ''
                                      }`}
                                      onClick={() =>
                                        setRejFilter((prev) => (prev === code ? null : code))
                                      }
                                    >
                                      {code}: {cnt}
                                    </button>
                                  )
                                })}
                              </div>
                            )}
                          </div>

                          {!includeRejected ? (
                            <div className="dbg-empty">
                              Reddedilen birleşimleri kaydetme seçeneği kapalı.
                            </div>
                          ) : selectedCell.rejected_combinations.length === 0 ? (
                            <div className="dbg-empty">
                              Bu hücrede reddedilen birleşim kaydı yok.
                            </div>
                          ) : (
                            <div className="dbg-table-wrap">
                              <table className="dbg-table">
                                <thead>
                                  <tr>
                                    <th>split k</th>
                                    <th>Sol Hücre</th>
                                    <th>Sağ Hücre</th>
                                    <th>Red Kodu</th>
                                    <th>Açıklama</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {selectedCell.rejected_combinations
                                    .filter((r) => !rejFilter || r.reason_code === rejFilter)
                                    .map((rej, rIdx) => (
                                      <tr
                                        key={`${rej.split}-${rej.left_category}-${rej.right_category}-${rIdx}`}
                                      >
                                        <td className="dbg-mono">k={rej.split}</td>
                                        <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                                          <strong>{rej.left_category}</strong>{' '}
                                          <span style={{ color: '#536c61' }}>
                                            (&quot;{rej.left_text}&quot;)
                                          </span>
                                        </td>
                                        <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                                          <strong>{rej.right_category}</strong>{' '}
                                          <span style={{ color: '#536c61' }}>
                                            (&quot;{rej.right_text}&quot;)
                                          </span>
                                        </td>
                                        <td>
                                          <span className="dbg-badge dbg-badge--err dbg-mono">
                                            {rej.reason_code}
                                          </span>
                                          {rej.available_in_relaxed && (
                                            <span
                                              className="dbg-badge dbg-badge--warn"
                                              style={{ marginLeft: 5 }}
                                            >
                                              Gevşetilmişte var!
                                            </span>
                                          )}
                                        </td>
                                        <td style={{ fontSize: 11.5 }}>{rej.explanation_tr}</td>
                                      </tr>
                                    ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                          {selectedCell.truncated_rejections && (
                            <div style={{ fontSize: 11, color: '#7a5718', marginTop: 6 }}>
                              Not: Bu hücrede ilk {selectedCell.rejected_combinations.length} red
                              kaydı gösteriliyor (toplam {selectedCell.total_rejected_combos}).
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* 2.3 COMPLETE TREES, RULE FIRING & 7-TIER ROOT PRIORITY */}
          {(activeTab === 'all' || activeTab === 'trees') && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 2.3</span>
                  Kök Öncelik Şelalesi (chart[0][{nUnits}]) &amp; Üretilen İkili Sözdizimi Ağaçları
                </h3>
              </div>

              {/* Rule Firing Distribution */}
              {Object.keys(data.rule_firing_counts).length > 0 && (
                <div className="dbg-flag-row">
                  <span style={{ fontSize: 11.5, fontWeight: 700, color: '#345245' }}>
                    Ateşlenen CFG Kuralları:
                  </span>
                  {Object.entries(data.rule_firing_counts).map(([rule, count]) => (
                    <span key={rule} className="dbg-badge dbg-badge--muted dbg-mono">
                      {rule}: {count}
                    </span>
                  ))}
                </div>
              )}

              {/* 7-Tier Root Priority Waterfall */}
              <div className="dbg-table-wrap">
                <table className="dbg-table">
                  <thead>
                    <tr>
                      <th>Öncelik</th>
                      <th>Kök Kategorileri</th>
                      <th>chart[0][{nUnits}] Aday</th>
                      <th>Durum</th>
                      <th>Açıklama</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.root_priority_trace.map((tier) => (
                      <tr
                        key={tier.tier}
                        className={tier.selected ? 'dbg-row--expanded' : 'dbg-row--skipped'}
                      >
                        <td className="dbg-mono">
                          <strong>Kademe #{tier.tier}</strong>
                        </td>
                        <td className="dbg-mono">{tier.categories.join(' + ')}</td>
                        <td className="dbg-mono">{tier.available_count}</td>
                        <td>
                          <span
                            className={`dbg-badge ${
                              tier.selected ? 'dbg-badge--ok' : 'dbg-badge--muted'
                            }`}
                          >
                            {tier.selected ? 'SEÇİLDİ' : 'Atlandı'}
                          </span>
                        </td>
                        <td style={{ fontSize: 11.5 }}>{tier.reason_tr}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Complete Trees Selector + Recursive Binary Tree Visualization */}
              {data.complete_trees.length === 0 ? (
                <div className="dbg-empty">
                  Aktif dilbilgisi modunda ({data.active_grammar_used}) tam kapsayan sözdizimi ağacı
                  üretilemedi.{' '}
                  {data.active_grammar_used === 'strict' && data.relaxed_root_count > 0 && (
                    <>
                      Gevşetilmiş (relaxed) modda{' '}
                      <strong>{data.relaxed_root_count}</strong> ağaç mevcut — yukarıdan
                      &quot;Otomatik&quot; veya &quot;Gevşetilmiş&quot; modunu seçerek
                      inceleyebilirsiniz.
                    </>
                  )}
                </div>
              ) : (
                <>
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>#</th>
                          <th>Parantezleme</th>
                          <th>Kök Kategori</th>
                          <th>Kök Kural</th>
                          <th>Yapısal Önsel</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.complete_trees.map((t) => {
                          const isSel = selectedTree?.rank === t.rank
                          return (
                            <tr
                              key={`tree-${t.rank}-${t.brackets}`}
                              className={`dbg-row--clickable ${
                                isSel ? 'dbg-row--expanded' : ''
                              }`}
                              onClick={() => setSelectedTreeRank(t.rank)}
                            >
                              <td className="dbg-mono">
                                <strong>#{t.rank}</strong>
                              </td>
                              <td className="dbg-mono">
                                <strong>{t.brackets}</strong>
                              </td>
                              <td className="dbg-mono">
                                <span className="dbg-badge dbg-badge--ok">{t.root_category}</span>
                              </td>
                              <td>
                                <span className="dbg-mono" style={{ fontSize: 11.5 }}>
                                  {t.root_rule}
                                </span>
                                {t.is_colloquial_fallback && (
                                  <span
                                    className="dbg-badge dbg-badge--warn"
                                    style={{ marginLeft: 5 }}
                                  >
                                    relaxed
                                  </span>
                                )}
                                <div style={{ fontSize: 10.5, color: '#516c60' }}>
                                  {t.root_rule_label_tr}
                                </div>
                              </td>
                              <td className="dbg-mono">
                                <strong>{t.structural_prior.toFixed(4)}</strong>
                              </td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  </div>

                  {selectedTree && (
                    <div className="dbg-cyk-tree-stage">
                      <div className="dbg-section-head" style={{ marginBottom: 10 }}>
                        <span className="dbg-mono" style={{ fontSize: 12, fontWeight: 700, color: '#13352f' }}>
                          Ağaç #{selectedTree.rank} Özyinelemeli İkili Yapı: {selectedTree.brackets}
                        </span>
                        <span className="dbg-badge dbg-badge--ok dbg-mono">
                          prior = {selectedTree.structural_prior.toFixed(4)}
                        </span>
                      </div>
                      <div className="dbg-cyk-tree-scroll">
                        <CYKTreeNodeView node={selectedTree.tree} />
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          )}

          {/* RAW JSON */}
          {activeTab === 'json' && (
            <div className="dbg-layer-card dbg-json-wrap">
              <div className="dbg-section-head">
                <div className="dbg-flag-row">
                  <button
                    type="button"
                    className={`dbg-chip ${jsonScope === 'full' ? 'dbg-chip--active' : ''}`}
                    onClick={() => setJsonScope('full')}
                  >
                    Tüm CYK Yanıtı JSON
                  </button>
                  {selectedCell && (
                    <button
                      type="button"
                      className={`dbg-chip ${jsonScope === 'cell' ? 'dbg-chip--active' : ''}`}
                      onClick={() => setJsonScope('cell')}
                    >
                      Seçili Hücre chart[{selectedCell.i}][{selectedCell.j}]
                    </button>
                  )}
                </div>
                <button type="button" className="dbg-mini-btn" onClick={handleCopyJson}>
                  {copiedJson ? '✓ Kopyalandı' : 'JSON Kopyala'}
                </button>
              </div>
              <pre className="dbg-json-pre dbg-mono">
                {JSON.stringify(
                  jsonScope === 'cell' && selectedCell ? selectedCell : data,
                  null,
                  2,
                )}
              </pre>
            </div>
          )}
        </div>
      )}
    </>
  )
}

function CYKTreeNodeView({ node }: { node: SyntaxTreeNodeDebug }) {
  const isLeaf = !node.left && !node.right
  return (
    <div className={`dbg-tree-node ${isLeaf ? 'dbg-tree-node--leaf' : ''}`}>
      <div
        className={`dbg-tree-box ${
          node.category === 'POI_PHRASE' || node.category === 'PP_SPATIAL'
            ? 'dbg-tree-box--spatial'
            : node.category.includes('COORD') || node.category === 'CONJ'
              ? 'dbg-tree-box--coord'
              : node.is_colloquial_fallback
                ? 'dbg-tree-box--relaxed'
                : ''
        }`}
      >
        <div className="dbg-tree-box-top dbg-mono">
          <strong>{node.category}</strong>
          <span>{node.structural_prior.toFixed(3)}</span>
        </div>
        <div className="dbg-tree-box-text">{node.raw_text}</div>
        <div className="dbg-tree-box-rule dbg-mono" title={node.rule_label_tr}>
          {node.rule}
        </div>
        {isLeaf && node.supporting_chains.length > 0 && (
          <div
            className="dbg-tree-box-morph dbg-mono"
            title={node.supporting_chains.join(' | ')}
          >
            {node.supporting_chains[0]}
          </div>
        )}
      </div>

      {!isLeaf && (
        <div className="dbg-tree-children">
          {node.left && (
            <Fragment>
              <CYKTreeNodeView node={node.left} />
            </Fragment>
          )}
          {node.right && (
            <Fragment>
              <CYKTreeNodeView node={node.right} />
            </Fragment>
          )}
        </div>
      )}
    </div>
  )
}
