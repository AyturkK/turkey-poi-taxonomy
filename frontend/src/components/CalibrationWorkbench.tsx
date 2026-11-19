import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  fetchCalibrationOverview,
  runCalibration,
  type CalibrationInspectionResponse,
  type CalibrationParams,
  type CustomPOIInput,
  type OntologyConcept,
  type POIDecision,
} from '../api/calibration'
import './CalibrationWorkbench.css'

type InspectorTab = 'expert' | 'discoveries' | 'calibration'
type DecisionFilter = 'all' | 'early_stopped' | 'leaf' | 'dynamic' | 'unclassified'

const STOPPING_REASON_LABELS: Record<string, { label: string; tone: 'sage' | 'amber' | 'forest' }> = {
  reached_most_specific_concept: {
    label: 'En özgül kavrama indi',
    tone: 'sage',
  },
  stopped_at_supported_ancestor: {
    label: 'Kalibrasyon eşiğinde güvenli duruş',
    tone: 'amber',
  },
  dynamic_corpus_specialist_subtype: {
    label: 'Dinamik keşifle atandı',
    tone: 'forest',
  },
}

const DEFAULT_PARAMS: CalibrationParams = {
  min_dynamic_support: 3,
  secondary_branch_ratio: 0.72,
  prune_empty_branches: true,
  allow_unverified_cuisine: false,
  ngram_min_support: 2,
  concept_confidence_overrides: {},
}

export function CalibrationWorkbench() {
  const [data, setData] = useState<CalibrationInspectionResponse | null>(null)
  const [draftParams, setDraftParams] = useState<CalibrationParams>(DEFAULT_PARAMS)
  const [customPois, setCustomPois] = useState<CustomPOIInput[]>([])
  const [loading, setLoading] = useState<boolean>(true)
  const [running, setRunning] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const [activeTab, setActiveTab] = useState<InspectorTab>('expert')
  const [conceptQuery, setConceptQuery] = useState<string>('')
  const [selectedConceptId, setSelectedConceptId] = useState<string>('food.restaurants')
  const [decisionFilter, setDecisionFilter] = useState<DecisionFilter>('all')
  const [selectedPoiId, setSelectedPoiId] = useState<string>('CAL_01')

  // Custom POI quick-test form state
  const [customName, setCustomName] = useState<string>('')
  const [customMenu, setCustomMenu] = useState<string>('')
  const [customCuisine, setCustomCuisine] = useState<string>('')

  const loadOverview = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const result = await fetchCalibrationOverview()
      setData(result)
      setDraftParams(result.params)
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Kalibrasyon verisi yüklenirken bir hata oluştu.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let isMounted = true

    fetchCalibrationOverview()
      .then((result) => {
        if (!isMounted) return
        setData(result)
        setDraftParams(result.params)
      })
      .catch((err) => {
        if (!isMounted) return
        setError(
          err instanceof Error
            ? err.message
            : 'Kalibrasyon verisi yüklenirken bir hata oluştu.',
        )
      })
      .finally(() => {
        if (isMounted) setLoading(false)
      })

    return () => {
      isMounted = false
    }
  }, [])

  const executeCalibration = useCallback(
    async (nextParams: CalibrationParams, nextCustomPois: CustomPOIInput[]) => {
      setRunning(true)
      setError(null)
      try {
        const result = await runCalibration(nextParams, nextCustomPois)
        setData(result)
        setDraftParams(result.params)
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : 'Kalibrasyon çalıştırılırken bir hata oluştu.',
        )
      } finally {
        setRunning(false)
      }
    },
    [],
  )

  const handleResetParams = () => {
    setCustomPois([])
    void executeCalibration(DEFAULT_PARAMS, [])
  }

  const handleAddCustomPoi = (event: React.FormEvent) => {
    event.preventDefault()
    const trimmedName = customName.trim()
    if (!trimmedName) return

    const attrs: Record<string, string> = {}
    if (customMenu.trim()) attrs.menu = customMenu.trim()
    if (customCuisine.trim()) attrs.cuisine = customCuisine.trim()

    const newPoi: CustomPOIInput = {
      id: `CUSTOM_${Date.now().toString().slice(-4)}`,
      name: trimmedName,
      attributes: attrs,
    }
    const nextCustomPois = [...customPois, newPoi]
    setCustomPois(nextCustomPois)
    setCustomName('')
    setCustomMenu('')
    setCustomCuisine('')
    setSelectedPoiId(newPoi.id)
    setActiveTab('calibration')
    void executeCalibration(draftParams, nextCustomPois)
  }

  const activeNodeIds = useMemo(() => {
    if (!data) return new Set<string>()
    return new Set(data.active_taxonomy_nodes.map((node) => node.id))
  }, [data])

  const assignedCountByNode = useMemo(() => {
    const map = new Map<string, number>()
    if (!data) return map
    for (const node of data.active_taxonomy_nodes) {
      map.set(node.id, node.assigned_poi_count)
    }
    return map
  }, [data])

  const filteredConcepts = useMemo(() => {
    if (!data) return []
    const q = conceptQuery.trim().toLocaleLowerCase('tr-TR')
    if (!q) return data.expert_concepts
    return data.expert_concepts.filter((concept) => {
      return (
        concept.label.toLocaleLowerCase('tr-TR').includes(q) ||
        concept.id.toLocaleLowerCase('tr-TR').includes(q) ||
        concept.keywords.some((kw) => kw.toLocaleLowerCase('tr-TR').includes(q)) ||
        concept.attribute_keywords.some((kw) => kw.toLocaleLowerCase('tr-TR').includes(q))
      )
    })
  }, [data, conceptQuery])

  const selectedConcept: OntologyConcept | undefined = useMemo(() => {
    if (!data) return undefined
    return (
      data.expert_concepts.find((c) => c.id === selectedConceptId) ??
      data.expert_concepts[0]
    )
  }, [data, selectedConceptId])

  const decisionsByPoi = useMemo(() => {
    const map = new Map<string, POIDecision[]>()
    if (!data) return map
    for (const dec of data.decisions) {
      const list = map.get(dec.poi_id) ?? []
      list.push(dec)
      map.set(dec.poi_id, list)
    }
    return map
  }, [data])

  const filteredCorpusPois = useMemo(() => {
    if (!data) return []
    return data.corpus_pois.filter((poi) => {
      const decs = decisionsByPoi.get(poi.id) ?? []
      if (decisionFilter === 'all') return true
      if (decisionFilter === 'unclassified') return decs.length === 0
      if (decisionFilter === 'early_stopped') {
        return decs.some((d) => d.stopping_reason === 'stopped_at_supported_ancestor')
      }
      if (decisionFilter === 'leaf') {
        return decs.some((d) => d.stopping_reason === 'reached_most_specific_concept')
      }
      if (decisionFilter === 'dynamic') {
        return decs.some((d) => d.is_dynamic_discovery)
      }
      return true
    })
  }, [data, decisionsByPoi, decisionFilter])

  const selectedPoi = useMemo(() => {
    if (!data) return undefined
    return (
      data.corpus_pois.find((p) => p.id === selectedPoiId) ??
      filteredCorpusPois[0] ??
      data.corpus_pois[0]
    )
  }, [data, filteredCorpusPois, selectedPoiId])

  const selectedPoiDecisions = useMemo(() => {
    if (!selectedPoi) return []
    return decisionsByPoi.get(selectedPoi.id) ?? []
  }, [decisionsByPoi, selectedPoi])

  const overrideCount = Object.keys(draftParams.concept_confidence_overrides).length

  const updateConceptThreshold = (conceptId: string, value: number) => {
    const nextOverrides = {
      ...draftParams.concept_confidence_overrides,
      [conceptId]: Number(value.toFixed(2)),
    }
    const nextParams = { ...draftParams, concept_confidence_overrides: nextOverrides }
    setDraftParams(nextParams)
  }

  const clearConceptOverride = (conceptId: string) => {
    const nextOverrides = { ...draftParams.concept_confidence_overrides }
    delete nextOverrides[conceptId]
    const nextParams = { ...draftParams, concept_confidence_overrides: nextOverrides }
    setDraftParams(nextParams)
    void executeCalibration(nextParams, customPois)
  }

  if (loading && !data) {
    return (
      <section className="cal-state-box" aria-live="polite">
        <span className="cal-spinner" aria-hidden="true" />
        <p>Uzman ontolojisi, keşif motoru ve kalibrasyon verileri yükleniyor…</p>
      </section>
    )
  }

  if (error && !data) {
    return (
      <section className="cal-state-box cal-state-box--error" role="alert">
        <h2>Backend verisine ulaşılamadı</h2>
        <p>{error}</p>
        <p className="cal-hint">
          Python API sunucusunu <code>python -m uvicorn poi_classifier.api.app:app --reload</code> ile
          başlatıp tekrar deneyin.
        </p>
        <button type="button" className="cal-btn cal-btn--primary" onClick={() => void loadOverview()}>
          Tekrar Dene
        </button>
      </section>
    )
  }

  if (!data) return null

  return (
    <div className="cal-workbench">
      <section className="cal-header">
        <div>
          <p className="eyebrow">BAŞLANGIÇ · KEŞİF · KALİBRASYON</p>
          <h1 className="cal-title">Uzman Girdileri ve Kalibrasyon Masası</h1>
          <p className="cal-subtitle">
            Başlangıç aşamasındaki Türkiye omurga ontolojisini, sistemin corpus üzerinden tam otomatik
            keşfettiği alt türleri ve güven eşiği kalibrasyonlarının POI kararlarına etkisini tek
            yerden inceleyin.
          </p>
        </div>

        <div className="cal-summary-grid" aria-label="Özet metrikler">
          <article className="cal-metric-card">
            <span className="cal-metric-label">UZMAN ONTOLOJİSİ</span>
            <strong className="cal-metric-value">{data.summary.expert_concept_count}</strong>
            <span className="cal-metric-meta">
              {data.summary.expert_root_count} kök alan · {data.summary.noise_token_count} gürültü kuralı
            </span>
          </article>
          <article className="cal-metric-card">
            <span className="cal-metric-label">OTOMATİK KEŞİF</span>
            <strong className="cal-metric-value">
              {data.summary.dynamic_discovery_count} + {data.summary.auto_candidate_count}
            </strong>
            <span className="cal-metric-meta">
              {data.summary.dynamic_discovery_count} dinamik alt tür · {data.summary.auto_candidate_count} terim adayı
            </span>
          </article>
          <article className="cal-metric-card">
            <span className="cal-metric-label">KALİBRASYON DENGESİ</span>
            <strong className="cal-metric-value">
              {data.summary.leaf_descended_count} / {data.summary.early_stopped_count}
            </strong>
            <span className="cal-metric-meta">alt türe iniş / güvenli üst duruş</span>
          </article>
          <article className="cal-metric-card">
            <span className="cal-metric-label">CORPUS KAPSAMA</span>
            <strong className="cal-metric-value">
              {data.summary.classified_poi_count}/{data.summary.corpus_poi_count}
            </strong>
            <span className="cal-metric-meta">
              {data.summary.active_node_count} aktif düğüm · {data.summary.unclassified_poi_count} atanmamış
            </span>
          </article>
        </div>
      </section>

      {error ? (
        <div className="cal-inline-alert" role="alert">
          <span>{error}</span>
          <button type="button" className="cal-link-btn" onClick={() => setError(null)}>
            Kapat
          </button>
        </div>
      ) : null}

      <section className="cal-controls-bar" aria-label="Kalibrasyon parametreleri">
        <div className="cal-controls-header">
          <div>
            <h2>Kalibrasyon Parametreleri</h2>
            <p>
              Eşik ve keşif parametrelerini değiştirip sistemi yeniden çalıştırarak uzman girdileri ile
              otomatik keşif arasındaki dengeyi gözlemleyin.
            </p>
          </div>
          <div className="cal-controls-actions">
            {overrideCount > 0 ? (
              <span className="cal-pill cal-pill--amber">
                {overrideCount} kavram eşiği özelleştirildi
              </span>
            ) : null}
            <button
              type="button"
              className="cal-btn cal-btn--ghost"
              onClick={handleResetParams}
              disabled={running}
            >
              Varsayılana Sıfırla
            </button>
            <button
              type="button"
              className="cal-btn cal-btn--primary"
              onClick={() => void executeCalibration(draftParams, customPois)}
              disabled={running}
            >
              {running ? 'Çalıştırılıyor…' : 'Kalibrasyonu Uygula'}
            </button>
          </div>
        </div>

        <div className="cal-controls-grid">
          <label className="cal-control-item">
            <span className="cal-control-title">
              Dinamik alt tür desteği (<code>min_dynamic_support</code>)
            </span>
            <select
              value={draftParams.min_dynamic_support === null ? 'off' : String(draftParams.min_dynamic_support)}
              onChange={(e) => {
                const val = e.target.value === 'off' ? null : Number(e.target.value)
                setDraftParams({ ...draftParams, min_dynamic_support: val })
              }}
            >
              <option value="off">Kapalı (yalnızca uzman ontolojisi)</option>
              <option value="2">2 POI (agresif keşif)</option>
              <option value="3">3 POI (varsayılan)</option>
              <option value="4">4 POI (muhafazakâr)</option>
              <option value="5">5 POI (yüksek kanıt)</option>
            </select>
          </label>

          <label className="cal-control-item">
            <span className="cal-control-title">
              İkincil dal oranı (<code>secondary_branch_ratio</code>):{' '}
              <strong>{draftParams.secondary_branch_ratio.toFixed(2)}</strong>
            </span>
            <input
              type="range"
              min="0.40"
              max="1.00"
              step="0.02"
              value={draftParams.secondary_branch_ratio}
              onChange={(e) =>
                setDraftParams({
                  ...draftParams,
                  secondary_branch_ratio: Number(e.target.value),
                })
              }
            />
          </label>

          <label className="cal-control-item">
            <span className="cal-control-title">
              Otomatik aday eşiği (<code>ngram_min_support</code>)
            </span>
            <select
              value={String(draftParams.ngram_min_support)}
              onChange={(e) =>
                setDraftParams({ ...draftParams, ngram_min_support: Number(e.target.value) })
              }
            >
              <option value="2">2 POI</option>
              <option value="3">3 POI</option>
              <option value="4">4 POI</option>
            </select>
          </label>

          <div className="cal-control-toggles">
            <label className="cal-checkbox">
              <input
                type="checkbox"
                checked={draftParams.allow_unverified_cuisine}
                onChange={(e) =>
                  setDraftParams({ ...draftParams, allow_unverified_cuisine: e.target.checked })
                }
              />
              <span>
                Doğrulanmamış <code>cuisine</code> alanına izin ver
              </span>
            </label>

            <label className="cal-checkbox">
              <input
                type="checkbox"
                checked={draftParams.prune_empty_branches}
                onChange={(e) =>
                  setDraftParams({ ...draftParams, prune_empty_branches: e.target.checked })
                }
              />
              <span>
                Boş dalları buda (<code>prune_empty_branches</code>)
              </span>
            </label>
          </div>
        </div>
      </section>

      <nav className="cal-tabs" aria-label="İnceleme görünümleri">
        <button
          type="button"
          className={`cal-tab ${activeTab === 'expert' ? 'cal-tab--active' : ''}`}
          onClick={() => setActiveTab('expert')}
        >
          <span>01 · Uzman Girdileri</span>
          <span className="cal-tab-count">{data.summary.expert_concept_count}</span>
        </button>
        <button
          type="button"
          className={`cal-tab ${activeTab === 'discoveries' ? 'cal-tab--active' : ''}`}
          onClick={() => setActiveTab('discoveries')}
        >
          <span>02 · Tam Otomatik Keşifler</span>
          <span className="cal-tab-count">
            {data.summary.dynamic_discovery_count + data.summary.auto_candidate_count}
          </span>
        </button>
        <button
          type="button"
          className={`cal-tab ${activeTab === 'calibration' ? 'cal-tab--active' : ''}`}
          onClick={() => setActiveTab('calibration')}
        >
          <span>03 · Kalibrasyon & POI Karar İzleme</span>
          <span className="cal-tab-count">{data.decisions.length}</span>
        </button>
      </nav>

      {activeTab === 'expert' ? (
        <section className="cal-split-panel" aria-label="Uzman ontolojisi inceleyicisi">
          <div className="cal-list-pane">
            <div className="cal-pane-header">
              <h3>Türkiye Omurga Ontolojisi</h3>
              <input
                type="search"
                className="cal-search"
                placeholder="Kavram, ID veya anahtar kelime ara…"
                value={conceptQuery}
                onChange={(e) => setConceptQuery(e.target.value)}
              />
            </div>
            <ul className="cal-concept-list">
              {filteredConcepts.map((concept) => {
                const isSelected = selectedConcept?.id === concept.id
                const isActive = activeNodeIds.has(concept.id)
                const assignedCount = assignedCountByNode.get(concept.id) ?? 0
                const isOverridden =
                  draftParams.concept_confidence_overrides[concept.id] !== undefined
                return (
                  <li key={concept.id}>
                    <button
                      type="button"
                      className={`cal-concept-row ${isSelected ? 'cal-concept-row--selected' : ''}`}
                      style={{ paddingLeft: `${12 + (concept.depth - 1) * 16}px` }}
                      onClick={() => setSelectedConceptId(concept.id)}
                    >
                      <span className="cal-concept-row-main">
                        <span className="cal-concept-label">{concept.label}</span>
                        <span className="cal-concept-id">{concept.id}</span>
                      </span>
                      <span className="cal-concept-badges">
                        {assignedCount > 0 ? (
                          <span className="cal-pill cal-pill--forest">{assignedCount} POI</span>
                        ) : isActive ? (
                          <span className="cal-pill cal-pill--sage">Aktif</span>
                        ) : null}
                        <span className={`cal-pill ${isOverridden ? 'cal-pill--amber' : ''}`}>
                          ≥ {concept.min_descent_confidence.toFixed(2)}
                        </span>
                      </span>
                    </button>
                  </li>
                )
              })}
            </ul>
          </div>

          <div className="cal-detail-pane">
            {selectedConcept ? (
              <div className="cal-detail-content">
                <div className="cal-detail-top">
                  <div>
                    <span className="cal-eyebrow-sm">
                      DERİNLİK {selectedConcept.depth} · {selectedConcept.parent_id ?? 'KÖK ALAN'}
                    </span>
                    <h3>{selectedConcept.label}</h3>
                    <code className="cal-code-id">{selectedConcept.id}</code>
                  </div>
                  <div className="cal-threshold-box">
                    <div className="cal-threshold-row">
                      <span>İniş güven eşiği (<code>min_descent_confidence</code>)</span>
                      <strong>
                        {(
                          draftParams.concept_confidence_overrides[selectedConcept.id] ??
                          selectedConcept.min_descent_confidence
                        ).toFixed(2)}
                      </strong>
                    </div>
                    <input
                      type="range"
                      min="0.20"
                      max="0.95"
                      step="0.05"
                      value={
                        draftParams.concept_confidence_overrides[selectedConcept.id] ??
                        selectedConcept.min_descent_confidence
                      }
                      onChange={(e) =>
                        updateConceptThreshold(selectedConcept.id, Number(e.target.value))
                      }
                    />
                    <div className="cal-threshold-actions">
                      <span className="cal-hint">
                        Varsayılan: {selectedConcept.default_min_descent_confidence.toFixed(2)}
                      </span>
                      <div className="cal-threshold-btns">
                        {draftParams.concept_confidence_overrides[selectedConcept.id] !==
                        undefined ? (
                          <button
                            type="button"
                            className="cal-link-btn"
                            onClick={() => clearConceptOverride(selectedConcept.id)}
                          >
                            Sıfırla
                          </button>
                        ) : null}
                        <button
                          type="button"
                          className="cal-btn cal-btn--small"
                          onClick={() => void executeCalibration(draftParams, customPois)}
                          disabled={running}
                        >
                          Eşiği Uygula
                        </button>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="cal-token-section">
                  <h4>Ad Anahtar Kelimeleri ({selectedConcept.keywords.length})</h4>
                  {selectedConcept.keywords.length > 0 ? (
                    <div className="cal-chip-wrap">
                      {selectedConcept.keywords.map((kw) => (
                        <span key={kw} className="cal-chip">
                          {kw}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="cal-empty-note">Kök düğüm; doğrudan ad eşleşmesi yerine alt dalları toplar.</p>
                  )}
                </div>

                <div className="cal-token-section">
                  <h4>Öznitelik / Menü Anahtar Kelimeleri ({selectedConcept.attribute_keywords.length})</h4>
                  {selectedConcept.attribute_keywords.length > 0 ? (
                    <div className="cal-chip-wrap">
                      {selectedConcept.attribute_keywords.map((kw) => (
                        <span key={kw} className="cal-chip cal-chip--attr">
                          {kw}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="cal-empty-note">Tanımlı öznitelik anahtar kelimesi yok.</p>
                  )}
                </div>

                <div className="cal-token-section">
                  <h4>Uzmanlık Ek Kökleri ({selectedConcept.agentive_stems.length})</h4>
                  {selectedConcept.agentive_stems.length > 0 ? (
                    <div className="cal-chip-wrap">
                      {selectedConcept.agentive_stems.map((stem) => (
                        <span key={stem} className="cal-chip cal-chip--stem">
                          {stem} + -ci/-cı
                        </span>
                      ))}
                    </div>
                  ) : (
                    <p className="cal-empty-note">Bu düğüm için özel yapım eki kökü tanımlanmamış.</p>
                  )}
                </div>
              </div>
            ) : null}
          </div>
        </section>
      ) : null}

      {activeTab === 'discoveries' ? (
        <section className="cal-discoveries-layout" aria-label="Tam otomatik keşifler">
          <article className="cal-panel">
            <div className="cal-panel-header">
              <div>
                <span className="cal-eyebrow-sm">HİBRİT İNDÜKSİYON · _induce_dynamic_subtypes</span>
                <h3>Dinamik Olarak Keşfedilen Uzmanlık Alt Türleri</h3>
              </div>
              <span className="cal-pill cal-pill--forest">
                {data.dynamic_discoveries.length} yeni dal
              </span>
            </div>
            <p className="cal-panel-desc">
              Uzman ontolojisinde bulunmayan ancak corpus içinde en az{' '}
              <code>min_dynamic_support</code> POI tarafından desteklenen <code>-ci/-cı</code>{' '}
              uzmanlık biçimleri otomatik olarak ilgili uzman üst düğümün altına eklenir.
            </p>

            {data.dynamic_discoveries.length > 0 ? (
              <div className="cal-discovery-cards">
                {data.dynamic_discoveries.map((disc) => (
                  <div key={disc.id} className="cal-discovery-card">
                    <div className="cal-discovery-top">
                      <div>
                        <span className="cal-discovery-parent">
                          Üst Düğüm: {disc.parent_label} (<code>{disc.parent_id}</code>)
                        </span>
                        <h4>{disc.label}</h4>
                      </div>
                      <span className="cal-pill cal-pill--forest">{disc.support_count} POI desteği</span>
                    </div>
                    <code className="cal-code-id">{disc.id}</code>
                    <div className="cal-chip-wrap">
                      {disc.supporting_pois.map((poiName) => (
                        <span key={poiName} className="cal-chip">
                          {poiName}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="cal-empty-card">
                Mevcut <code>min_dynamic_support</code> ayarında otomatik alt tür terfi ettirilmedi.
                Destek eşiğini düşürerek (ör. 2 veya 3) dinamik keşfi gözlemleyebilirsiniz.
              </div>
            )}
          </article>

          <article className="cal-panel">
            <div className="cal-panel-header">
              <div>
                <span className="cal-eyebrow-sm">ONTOLOJİ-DIŞI KEŞİF · N-GRAM & MORFOLOJİ</span>
                <h3>Otomatik Terim Adayları</h3>
              </div>
              <span className="cal-pill">{data.auto_candidates.length} aday</span>
            </div>
            <p className="cal-panel-desc">
              Hiçbir uzman ontolojisi kullanılmadan yalnızca POI adlarından çıkarılan tekrarlayan
              ifade ve kök adayları.
            </p>
            <div className="cal-table-wrap">
              <table className="cal-table">
                <thead>
                  <tr>
                    <th>Aday Terim</th>
                    <th>Yöntem</th>
                    <th>Destek</th>
                    <th>Örnek POI Kayıtları</th>
                  </tr>
                </thead>
                <tbody>
                  {data.auto_candidates.map((cand) => (
                    <tr key={`${cand.method}-${cand.id}`}>
                      <td>
                        <strong>{cand.label}</strong>
                      </td>
                      <td>
                        <span
                          className={`cal-pill ${
                            cand.method === 'morphological' ? 'cal-pill--forest' : 'cal-pill--sage'
                          }`}
                        >
                          {cand.method === 'morphological' ? 'Morfolojik' : 'N-gram'}
                        </span>
                      </td>
                      <td>{cand.support_count}</td>
                      <td className="cal-muted-cell">{cand.sample_poi_names.join(', ')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </article>

          {data.auto_relations.length > 0 ? (
            <article className="cal-panel">
              <div className="cal-panel-header">
                <div>
                  <span className="cal-eyebrow-sm">GÖZETİMSİZ İLİŞKİ ÖNERİLERİ</span>
                  <h3>Otomatik Üst-Alt İlişki Hipotezleri</h3>
                </div>
                <span className="cal-pill">{data.auto_relations.length} öneri</span>
              </div>
              <div className="cal-table-wrap">
                <table className="cal-table">
                  <thead>
                    <tr>
                      <th>Üst Kavram</th>
                      <th>Alt Kavram</th>
                      <th>Önerici</th>
                      <th>P(Üst | Alt)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.auto_relations.map((rel, idx) => (
                      <tr key={`${rel.parent_label}-${rel.child_label}-${idx}`}>
                        <td>{rel.parent_label}</td>
                        <td>{rel.child_label}</td>
                        <td>
                          <code>{rel.proposer}</code>
                        </td>
                        <td>{rel.score.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </article>
          ) : null}
        </section>
      ) : null}

      {activeTab === 'calibration' ? (
        <section className="cal-calibration-stack" aria-label="Kalibrasyon ve POI karar izleme">
          <form className="cal-custom-poi-form" onSubmit={handleAddCustomPoi}>
            <div className="cal-custom-poi-title">
              <h3>Canlı POI Kalibrasyon Testi</h3>
              <p>Kendi POI örneğinizi ekleyip sistemin hangi kanıtla nerede durduğunu görün.</p>
            </div>
            <div className="cal-custom-poi-fields">
              <input
                type="text"
                placeholder="Mekân adı (ör. Boğaz Mantıcı Restoran)"
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                required
              />
              <input
                type="text"
                placeholder="Menü / açıklama (isteğe bağlı)"
                value={customMenu}
                onChange={(e) => setCustomMenu(e.target.value)}
              />
              <input
                type="text"
                placeholder="Ham cuisine (ör. turkish_restaurant)"
                value={customCuisine}
                onChange={(e) => setCustomCuisine(e.target.value)}
              />
              <button type="submit" className="cal-btn cal-btn--primary" disabled={running}>
                Ekle & Test Et
              </button>
            </div>
          </form>

          <div className="cal-split-panel">
            <div className="cal-list-pane">
              <div className="cal-pane-header">
                <h3>İnceleme Corpusu ({filteredCorpusPois.length})</h3>
                <div className="cal-filter-row">
                  {(
                    [
                      ['all', 'Tümü'],
                      ['early_stopped', 'Erken Duruş'],
                      ['leaf', 'Alt Tür'],
                      ['dynamic', 'Dinamik'],
                      ['unclassified', 'Atanmadı'],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      className={`cal-filter-chip ${
                        decisionFilter === key ? 'cal-filter-chip--active' : ''
                      }`}
                      onClick={() => setDecisionFilter(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <ul className="cal-concept-list">
                {filteredCorpusPois.map((poi) => {
                  const decs = decisionsByPoi.get(poi.id) ?? []
                  const primary = decs[0]
                  const isSelected = selectedPoi?.id === poi.id
                  return (
                    <li key={poi.id}>
                      <button
                        type="button"
                        className={`cal-concept-row ${
                          isSelected ? 'cal-concept-row--selected' : ''
                        }`}
                        onClick={() => setSelectedPoiId(poi.id)}
                      >
                        <span className="cal-concept-row-main">
                          <span className="cal-concept-label">{poi.name ?? poi.id}</span>
                          <span className="cal-concept-id">
                            {primary
                              ? primary.category_path.join(' › ')
                              : 'Sınıflandırılamadı'}
                          </span>
                        </span>
                        <span className="cal-concept-badges">
                          {primary ? (
                            <span
                              className={`cal-pill ${
                                primary.is_dynamic_discovery
                                  ? 'cal-pill--forest'
                                  : primary.stopping_reason === 'stopped_at_supported_ancestor'
                                    ? 'cal-pill--amber'
                                    : 'cal-pill--sage'
                              }`}
                            >
                              {Math.round(primary.confidence * 100)}%
                            </span>
                          ) : (
                            <span className="cal-pill cal-pill--muted">—</span>
                          )}
                        </span>
                      </button>
                    </li>
                  )
                })}
              </ul>
            </div>

            <div className="cal-detail-pane">
              {selectedPoi ? (
                <div className="cal-detail-content">
                  <div className="cal-poi-header">
                    <div>
                      <span className="cal-eyebrow-sm">
                        {selectedPoi.id} ·{' '}
                        {selectedPoi.origin === 'csv_sample'
                          ? 'ÖRNEK CSV'
                          : selectedPoi.origin === 'custom'
                            ? 'CANLI TEST'
                            : 'KALİBRASYON PROBU'}
                      </span>
                      <h3>{selectedPoi.name ?? selectedPoi.id}</h3>
                    </div>
                  </div>

                  <div className="cal-token-section">
                    <h4>Ham Öznitelik Girdileri</h4>
                    {Object.keys(selectedPoi.attributes).length > 0 ? (
                      <dl className="cal-attr-list">
                        {Object.entries(selectedPoi.attributes).map(([k, v]) => (
                          <div key={k} className="cal-attr-row">
                            <dt>
                              <code>{k}</code>
                            </dt>
                            <dd>{v}</dd>
                          </div>
                        ))}
                      </dl>
                    ) : (
                      <p className="cal-empty-note">
                        Yalnızca mekân adı mevcut; ek öznitelik veya menü verisi yok.
                      </p>
                    )}
                  </div>

                  {selectedPoiDecisions.length > 0 ? (
                    selectedPoiDecisions.map((dec) => {
                      const stopInfo = STOPPING_REASON_LABELS[dec.stopping_reason] ?? {
                        label: dec.stopping_reason,
                        tone: 'sage' as const,
                      }
                      return (
                        <div key={`${dec.poi_id}-${dec.category_id}`} className="cal-decision-card">
                          <div className="cal-decision-top">
                            <div>
                              <span className={`cal-pill cal-pill--${stopInfo.tone}`}>
                                {stopInfo.label}
                              </span>
                              <p className="cal-breadcrumb">{dec.category_path.join(' › ')}</p>
                              <code className="cal-code-id">
                                {dec.category_id} · {dec.stopping_reason}
                              </code>
                            </div>
                            <div className="cal-confidence-box">
                              <span>Güven</span>
                              <strong>{Math.round(dec.confidence * 100)}%</strong>
                            </div>
                          </div>

                          <div className="cal-evidence-list">
                            <h5>İzlenebilir Kanıt Sinyalleri ({dec.evidence.length})</h5>
                            {dec.evidence.map((ev, idx) => (
                              <div
                                key={`${ev.concept_id}-${ev.matched_text}-${idx}`}
                                className="cal-evidence-row"
                              >
                                <div className="cal-evidence-main">
                                  <span className="cal-pill">{ev.field}</span>
                                  <strong>“{ev.matched_text}”</strong>
                                  <span className="cal-muted-cell">→ {ev.concept_id}</span>
                                </div>
                                <div className="cal-evidence-meta">
                                  <span className="cal-muted-cell">{ev.reason}</span>
                                  <strong>{ev.weight.toFixed(2)}</strong>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      )
                    })
                  ) : (
                    <div className="cal-empty-card">
                      Bu POI için mevcut kalibrasyon eşiklerinde yeterli kanıt bulunamadı.
                      Örneğin yalnızca doğrulanmamış <code>cuisine</code> alanına sahipse ve{' '}
                      <code>allow_unverified_cuisine</code> kapalıysa sistem güvenli biçimde atama
                      yapmaz.
                    </div>
                  )}
                </div>
              ) : null}
            </div>
          </div>
        </section>
      ) : null}
    </div>
  )
}
