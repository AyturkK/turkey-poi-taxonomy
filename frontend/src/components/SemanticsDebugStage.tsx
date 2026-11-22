import { Fragment, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  type CYKGrammarMode,
  type SemanticCandidateDebug,
  type SemanticTreeNodeDebug,
  type SemanticsDebugResponse,
  runSemanticsDebug,
} from '../api/debug'

type SemInspectorTab = 'all' | 'wsd' | 'candidates' | 'tree' | 'json'

const SEM_DEBUG_PRESETS: Array<{ label: string; text: string }> = [
  { label: 'Dr Behçet Uz Çocuk Hastanesi (çoklu aday + bütünlük)', text: 'Dr Behçet Uz Çocuk Hastanesi' },
  {
    label: 'Hastane karşısında medikal market (WHERE + özelleşme)',
    text: 'Yatağan devlet hastanesi karşısında medikal market',
  },
  { label: 'Kemal İn Yeri (belirsiz öbek adayları)', text: 'Kemal İn Yeri' },
  { label: "Kemal'in Yeri (apostrof + taşıyıcı baş)", text: "Kemal'in Yeri" },
  { label: 'Adalet Sarayı Karşısı (yalnız konum → çekinme)', text: 'Adalet Sarayı Karşısı' },
  { label: 'İş Bankası Müzesi (WSD + sponsor)', text: 'İş Bankası Müzesi' },
  { label: 'Döner ve İskender Salonu (ortak baş eşgüdüm)', text: 'Döner ve İskender Salonu' },
  { label: 'Kafe ve Oyun Salonu (çoklu mekân)', text: 'Kafe ve Oyun Salonu' },
  { label: 'Odun ateşiyle pide salonu (vasıta eklentisi)', text: 'Odun ateşiyle pide salonu' },
  { label: 'Bsnkası Müzesi (K4 yazım onarımı izi)', text: 'Bsnkası Müzesi' },
]

interface SemanticsDebugStageProps {
  sharedText: string
  onSharedTextChange: (next: string) => void
}

export function SemanticsDebugStage({
  sharedText,
  onSharedTextChange,
}: SemanticsDebugStageProps) {
  const [grammarMode, setGrammarMode] = useState<CYKGrammarMode>('auto')
  const [softmaxTemp, setSoftmaxTemp] = useState<number>(0.25)
  const [clauseIndex, setClauseIndex] = useState<number | null>(null)

  const [data, setData] = useState<SemanticsDebugResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const [activeTab, setActiveTab] = useState<SemInspectorTab>('all')
  const [selectedRank, setSelectedRank] = useState<number>(1)
  const [selectedNode, setSelectedNode] = useState<SemanticTreeNodeDebug | null>(null)
  const [jsonScope, setJsonScope] = useState<'candidate' | 'full'>('candidate')
  const [copiedJson, setCopiedJson] = useState<boolean>(false)

  const abortRef = useRef<AbortController | null>(null)

  const executeSemantics = useCallback(
    async (overrides?: {
      text?: string
      grammar_mode?: CYKGrammarMode
      clause_index?: number | null
      softmax_temperature?: number
    }) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller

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
        setData(resp)
        setSelectedRank(1)
        setSelectedNode(resp.candidates[0]?.semantic_tree ?? null)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (abortRef.current === controller) {
          setError(err instanceof Error ? err.message : 'Anlambilim debug hatası.')
        }
      } finally {
        if (abortRef.current === controller) {
          setLoading(false)
        }
      }
    },
    [sharedText, grammarMode, clauseIndex, softmaxTemp],
  )

  useEffect(() => {
    void executeSemantics()
    return () => {
      abortRef.current?.abort()
    }
    // Auto-run when Stage 3 mounts
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const selectedCandidate: SemanticCandidateDebug | null = useMemo(() => {
    if (!data || data.candidates.length === 0) return null
    return (
      data.candidates.find((c) => c.rank === selectedRank) ?? data.candidates[0]
    )
  }, [data, selectedRank])

  const handleSelectCandidate = (cand: SemanticCandidateDebug) => {
    setSelectedRank(cand.rank)
    setSelectedNode(cand.semantic_tree)
  }

  const handleCopyJson = async () => {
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

  return (
    <>
      {/* Input, Presets & Parameters */}
      <div className="dbg-panel">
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
            placeholder="Bileşimsel anlambilim ağacı ve çoklu aday dağılımı için Türkçe ifade girin"
            aria-label="Anlambilim debug ifadesi"
          />
          <button type="submit" className="dbg-run-btn" disabled={loading}>
            {loading ? 'Değerlendiriliyor…' : 'Anlambilim Ağacını Çözümle'}
          </button>
        </form>

        <div className="dbg-presets">
          <span className="dbg-presets-label">Anlambilim Test Vakaları:</span>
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
            {(['auto', 'strict', 'relaxed'] as CYKGrammarMode[]).map((mode) => (
              <button
                key={mode}
                type="button"
                className={`dbg-chip ${grammarMode === mode ? 'dbg-chip--active' : ''}`}
                onClick={() => {
                  setGrammarMode(mode)
                  void executeSemantics({ grammar_mode: mode })
                }}
              >
                {mode === 'auto' ? 'Otomatik' : mode === 'strict' ? 'Katı' : 'Gevşetilmiş'}
              </button>
            ))}
          </div>

          <label className="dbg-param-item" title="Düşük T = keskin kazanan, yüksek T = adaylar arası yumuşak olasılık dağılımı">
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
                {data.total_cyk_trees_evaluated} aday ağaç korundu &amp; puanlandı
              </span>
              {data.has_typo_corrected_tokens && (
                <span className="dbg-badge dbg-badge--warn">
                  Katman 4 Yazım Onarımı Mevcut!
                </span>
              )}
              {data.used_relaxed_fallback && (
                <span className="dbg-badge dbg-badge--warn">Gevşetilmiş CYK Kullanıldı</span>
              )}
              {data.peeled_tail_tokens.length > 0 && (
                <span className="dbg-badge dbg-badge--muted">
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
                  void executeSemantics({ clause_index: cl.clause_index })
                }}
              >
                Tümce #{cl.clause_index}: &quot;{cl.raw_clause_text}&quot;
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Main Inspector */}
      {data && (
        <div className="dbg-panel">
          <div className="dbg-subtabs" role="tablist">
            {(
              [
                ['all', 'Tümü (3.1 → 3.2 → 3.3)'],
                [
                  'wsd',
                  `3.1 · Köken & Bağlamsal WSD (${data.token_provenance_and_wsd.length})`,
                ],
                [
                  'candidates',
                  `3.2 · Olasılıksal Aday Dağılımı (${data.candidates.length})`,
                ],
                ['tree', '3.3 · Aşağıdan Yukarı Anlambilim Ağacı & Çerçeveler'],
                ['json', 'JSON · Ham İz'],
              ] as Array<[SemInspectorTab, string]>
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

          {/* 3.1 PROVENANCE & CONTEXTUAL WSD SHIFTS */}
          {(activeTab === 'all' || activeTab === 'wsd') && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 3.1</span>
                  Belirteç Köken İzleri (Yazım Onarımı / NER) &amp; Bağlamsal Anlam Kayması (WSD)
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  WSD kayması görülen belirteç: {data.wsd_shifted_count}
                </span>
              </div>

              <div className="dbg-table-wrap">
                <table className="dbg-table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Belirteç &amp; Köken Bayrakları</th>
                      <th>Katman-2 Ham Okuma (Bağlamsız)</th>
                      <th>Katman-3 Bağlamsal Anlam (WSD)</th>
                      <th>Nihai Rol &amp; Ağırlık</th>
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
                        <td className="dbg-mono" style={{ fontSize: 11.5 }}>
                          <div>{tok.raw_top_chain ?? 'OOV'}</div>
                          {tok.raw_top_sense_label && (
                            <div style={{ fontSize: 10.5, color: '#4a695b' }}>
                              {tok.raw_top_sense_label}{' '}
                              {tok.raw_top_prob !== null ? `(${tok.raw_top_prob.toFixed(2)})` : ''}
                              {tok.raw_top_concept_id ? ` → ${tok.raw_top_concept_id}` : ''}
                            </div>
                          )}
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
                            <span
                              className="dbg-badge dbg-badge--warn"
                              style={{ marginTop: 3 }}
                            >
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

          {/* 3.2 N-BEST COMPETING INTERPRETATIONS (POSTERIOR DISTRIBUTION) */}
          {(activeTab === 'all' || activeTab === 'candidates') && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 3.2</span>
                  Tüm Aday Ağaçların Anlamsal Olasılık Dağılımı (İncelemek için bir adaya tıklayın)
                </h3>
                <span className="dbg-mono" style={{ fontSize: 11.5, color: '#4d6a5e' }}>
                  Hiçbir dal erken silinmez · T={data.softmax_temperature.toFixed(2)}
                </span>
              </div>

              {data.candidates.length === 0 ? (
                <div className="dbg-empty">
                  Katman 3A bu ifade için değerlendirilecek sözdizimi ağacı üretemedi.
                </div>
              ) : (
                <div className="dbg-table-wrap">
                  <table className="dbg-table">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Parantezleme &amp; Anlamsal Örüntü</th>
                        <th>Bileşik Kavram / Keşif Adayları</th>
                        <th>Skor Dökümü (CYK + Anlam + Bütünlük)</th>
                        <th>Sonsal Olasılık (Posterior)</th>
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
                              {cand.is_winner && (
                                <span
                                  className="dbg-badge dbg-badge--ok"
                                  style={{ display: 'block', marginTop: 4 }}
                                >
                                  Baskın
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
                                {cand.semantic_pattern_tr}
                              </div>
                              {cand.cohesion_notes.map((n, nIdx) => (
                                <div
                                  key={nIdx}
                                  style={{
                                    fontSize: 10.5,
                                    color: cand.entity_cohesion_bonus >= 0 ? '#186342' : '#9c3221',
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
                                    LOCATION_ONLY_REF (Çekinme)
                                  </span>
                                ) : cand.composed_concept_ids.length > 0 ? (
                                  cand.composed_concept_ids.map((cid) => (
                                    <span key={cid} className="dbg-badge dbg-badge--ok">
                                      {cid}
                                    </span>
                                  ))
                                ) : (
                                  <span className="dbg-badge dbg-badge--muted">Ontoloji Dışı</span>
                                )}
                              </div>
                              {cand.discovery_candidates.length > 0 && (
                                <div
                                  className="dbg-mono"
                                  style={{ fontSize: 10.5, color: '#456859', marginTop: 4 }}
                                >
                                  Keşif adayı:{' '}
                                  {cand.discovery_candidates
                                    .map((c) => `"${c}"`)
                                    .join(', ')}
                                </div>
                              )}
                            </td>
                            <td className="dbg-mono" style={{ fontSize: 11 }}>
                              <div>
                                CYK: {cand.structural_prior.toFixed(3)} + Anl:{' '}
                                {cand.semantic_bonus >= 0 ? '+' : ''}
                                {cand.semantic_bonus.toFixed(3)}
                                {cand.entity_cohesion_bonus !== 0 && (
                                  <>
                                    {' '}
                                    + Büt: {cand.entity_cohesion_bonus >= 0 ? '+' : ''}
                                    {cand.entity_cohesion_bonus.toFixed(2)}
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
              )}
            </div>
          )}

          {/* 3.3 BOTTOM-UP SEMANTIC TREE & EXTRACTED FRAMES FOR SELECTED CANDIDATE */}
          {(activeTab === 'all' || activeTab === 'tree') && selectedCandidate && (
            <div className="dbg-layer-card">
              <div className="dbg-section-head">
                <h3 className="dbg-section-title">
                  <span className="dbg-step-tag dbg-mono">ADIM 3.3</span>
                  Aday #{selectedCandidate.rank} Aşağıdan Yukarı Bileşimsel Anlambilim Ağacı &amp;
                  Çerçeveler
                </h3>
                <span className="dbg-badge dbg-badge--ok dbg-mono">
                  Posterior: {(selectedCandidate.posterior_prob * 100).toFixed(1)}% ·{' '}
                  {selectedCandidate.brackets}
                </span>
              </div>

              {/* Extracted Semantic Frames: WHAT / WHERE / HOW / COORD */}
              <div className="dbg-sem-frames-grid">
                {/* WHAT: Subject Entities */}
                <div className="dbg-sem-frame-card">
                  <div className="dbg-sem-frame-title dbg-mono">
                    WHAT · Özne Mekân Çerçevesi (SubjectEntityFrame)
                  </div>
                  {selectedCandidate.is_location_only_reference ? (
                    <div className="dbg-empty">
                      <strong>Yalnızca Konum Referansı (LOCATION_ONLY_REF):</strong> Bu ifade
                      bağımsız bir mekân türü belirtmediği için güvenli çekinme (abstain)
                      işaretlendi.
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
                            <span className="dbg-badge dbg-badge--muted">
                              Kavram atanmadı (keşif adayı)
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

                {/* WHERE / HOW / COORD */}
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

              {/* Interactive Bottom-Up Semantic Tree */}
              <div className="dbg-cyk-tree-stage">
                <div className="dbg-section-head" style={{ marginBottom: 10 }}>
                  <span
                    className="dbg-mono"
                    style={{ fontSize: 12, fontWeight: 700, color: '#13352f' }}
                  >
                    Bileşimsel Anlambilim Ağacı (Operatör detayını görmek için düğüme tıklayın)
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
                        yerel bonus: {selectedNode.local_bonus >= 0 ? '+' : ''}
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

              {/* Step-by-Step Composition Trace & Token Role Overrides */}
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

              {selectedCandidate.token_role_overrides.length > 0 && (
                <div>
                  <div
                    style={{
                      fontSize: 12,
                      fontWeight: 700,
                      color: '#184438',
                      marginBottom: 6,
                    }}
                  >
                    Bu Aday Ağacın Ürettiği Belirteç Rol Güncellemeleri
                  </div>
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>Token</th>
                          <th>Yeni Rol</th>
                          <th>Ağırlık Çarpanı</th>
                          <th>Açıklama</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedCandidate.token_role_overrides.map((ov) => (
                          <tr key={`${ov.token_index}-${ov.phrase_role}`}>
                            <td className="dbg-mono">
                              #{ov.token_index} <strong>{ov.raw_token}</strong>
                            </td>
                            <td className="dbg-mono">
                              <span className="dbg-badge dbg-badge--info">{ov.phrase_role}</span>
                            </td>
                            <td className="dbg-mono">×{ov.role_weight_multiplier.toFixed(2)}</td>
                            <td style={{ fontSize: 11.5 }}>{ov.role_explanation}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* JSON TAB */}
          {activeTab === 'json' && (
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
                <button type="button" className="dbg-mini-btn" onClick={handleCopyJson}>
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
                node.operator === 'COMPOUND_TEMPLATE'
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
