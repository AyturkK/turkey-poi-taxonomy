import { useCallback, useEffect, useRef, useState } from 'react'
import {
  type EvidenceDebugResponse,
  type SiblingCheckDebug,
  runEvidenceDebug,
} from '../api/debug'

type EvidenceInspectorTab = 'descent' | 'noisyor' | 'handoff' | 'json'

interface EvidencePreset {
  id: string
  label: string
  text: string
  menu?: string
  reviews?: string
  website?: string
  brand?: string
  operator?: string
}

const EVIDENCE_PRESETS: EvidencePreset[] = [
  {
    id: 'hasan_hamsi',
    label: "Hasan'ın Yeri + Hamsi Menüsü (Yaprağa İniş)",
    text: "Hasan'ın Yeri",
    menu: 'Karadeniz tava hamsi, ızgara hamsi, hamsi kuşu, hamsili pilav, mısır ekmeği',
  },
  {
    id: 'hasan_sparse',
    label: "Hasan'ın Yeri — Yalnız İsim (Restoranlar'da Duruş)",
    text: "Hasan'ın Yeri",
  },
  {
    id: 'oyuncak_marketi',
    label: 'Oyuncak Marketi (Mağazalar vs Süpermarket)',
    text: 'Oyuncak Marketi',
  },
  {
    id: 'yildiz_market',
    label: 'Yıldız Market (Süpermarket İnişi)',
    text: 'Yıldız Market',
  },
  {
    id: 'demir_dograma',
    label: 'Demir Doğrama Atölyesi (MOD_ATOLYESI)',
    text: 'Demir Doğrama Atölyesi',
  },
  {
    id: 'sahil_belediye',
    label: 'Sahil Balık Restoranı + Belediye İşletmecisi (Yardımcı Kapı)',
    text: 'Sahil Balık Restoranı',
    operator: 'Kadıköy Belediyesi',
  },
  {
    id: 'msu_hava',
    label: 'MSÜ Hava Harp Okulu (BAĞLI_KURUM + ALT_TÜR)',
    text: 'MSÜ Hava Harp Okulu',
    website: 'https://hho.msu.edu.tr',
  },
  {
    id: 'bahoz_multi',
    label: 'Bahoz Cafe & Oyun Salonu (Çoklu Tümce)',
    text: 'Bahoz Cafe & Oyun Salonu',
  },
  {
    id: 'ahmet_manav_rest',
    label: 'Ahmet Manav ve Restoran (AND Çoklu Mekân)',
    text: 'Ahmet Manav ve Restoran',
  },
  {
    id: 'mc_donalds_name',
    label: 'Mc Donalds — Yalnız İsim (Örtük Baş → Çekinme)',
    text: 'Mc Donalds',
  },
  {
    id: 'mc_donalds_menu',
    label: 'Mc Donalds + Fast Food Menüsü (Dış Kanıtla İniş)',
    text: 'Mc Donalds',
    menu: 'cheeseburger, hamburger, tavuk burger, patates kızartması',
  },
  {
    id: 'adalet_loc',
    label: 'Adalet Sarayı Karşısı (Konum → Güvenli Çekinme)',
    text: 'Adalet Sarayı Karşısı',
  },
]

const CHANNEL_LABELS_TR: Record<string, string> = {
  name: 'İsim (Adım 03 Dünya Marjinalleşmesi)',
  menu: 'Menü',
  reviews: 'Yorumlar',
  website: 'Web Sitesi',
  brand: 'Marka',
  operator: 'İşletmeci (Yardımcı)',
}

function pct(val: number, digits = 1): string {
  return `%${(val * 100).toFixed(digits)}`
}

interface EvidenceDebugStageProps {
  sharedText: string
  onSharedTextChange: (next: string) => void
}

export function EvidenceDebugStage({
  sharedText,
  onSharedTextChange,
}: EvidenceDebugStageProps) {
  const [menuText, setMenuText] = useState<string>('')
  const [reviewsText, setReviewsText] = useState<string>('')
  const [websiteText, setWebsiteText] = useState<string>('')
  const [brandText, setBrandText] = useState<string>('')
  const [operatorText, setOperatorText] = useState<string>('')

  const [enableName, setEnableName] = useState<boolean>(true)
  const [enableMenu, setEnableMenu] = useState<boolean>(true)
  const [enableReviews, setEnableReviews] = useState<boolean>(true)
  const [enableWebsite, setEnableWebsite] = useState<boolean>(true)
  const [enableBrand, setEnableBrand] = useState<boolean>(true)
  const [enableOperator, setEnableOperator] = useState<boolean>(true)

  const [thresholdOffset, setThresholdOffset] = useState<number>(0.0)
  const [secondaryRatio, setSecondaryRatio] = useState<number>(0.7)
  const [siblingRatio, setSiblingRatio] = useState<number>(0.85)
  const [showChannelsDrawer, setShowChannelsDrawer] = useState<boolean>(true)

  const [data, setData] = useState<EvidenceDebugResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [activeTab, setActiveTab] = useState<EvidenceInspectorTab>('descent')
  const [copiedJson, setCopiedJson] = useState<boolean>(false)

  const abortRef = useRef<AbortController | null>(null)

  const executeEvidence = useCallback(
    async (overrides?: {
      text?: string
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
      threshold_offset?: number
      secondary_branch_ratio?: number
      sibling_ambiguity_ratio?: number
    }) => {
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller

      setLoading(true)
      setError(null)
      try {
        const resp = await runEvidenceDebug(
          {
            text: overrides?.text ?? sharedText,
            menu: overrides?.menu ?? menuText,
            reviews: overrides?.reviews ?? reviewsText,
            website: overrides?.website ?? websiteText,
            brand: overrides?.brand ?? brandText,
            operator: overrides?.operator ?? operatorText,
            enable_name: overrides?.enable_name ?? enableName,
            enable_menu: overrides?.enable_menu ?? enableMenu,
            enable_reviews: overrides?.enable_reviews ?? enableReviews,
            enable_website: overrides?.enable_website ?? enableWebsite,
            enable_brand: overrides?.enable_brand ?? enableBrand,
            enable_operator: overrides?.enable_operator ?? enableOperator,
            threshold_offset: overrides?.threshold_offset ?? thresholdOffset,
            secondary_branch_ratio:
              overrides?.secondary_branch_ratio ?? secondaryRatio,
            sibling_ambiguity_ratio:
              overrides?.sibling_ambiguity_ratio ?? siblingRatio,
            include_legacy_comparison: true,
          },
          controller.signal,
        )
        setData(resp)
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return
        }
        if (abortRef.current === controller) {
          setError(err instanceof Error ? err.message : 'Bilinmeyen hata oluştu.')
        }
      } finally {
        if (abortRef.current === controller) {
          setLoading(false)
        }
      }
    },
    [
      sharedText,
      menuText,
      reviewsText,
      websiteText,
      brandText,
      operatorText,
      enableName,
      enableMenu,
      enableReviews,
      enableWebsite,
      enableBrand,
      enableOperator,
      thresholdOffset,
      secondaryRatio,
      siblingRatio,
    ],
  )

  useEffect(() => {
    void executeEvidence()
    return () => {
      abortRef.current?.abort()
    }
    // Run on initial mount of Stage 04
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const applyPreset = (p: EvidencePreset) => {
    const m = p.menu ?? ''
    const r = p.reviews ?? ''
    const w = p.website ?? ''
    const b = p.brand ?? ''
    const o = p.operator ?? ''
    onSharedTextChange(p.text)
    setMenuText(m)
    setReviewsText(r)
    setWebsiteText(w)
    setBrandText(b)
    setOperatorText(o)
    setEnableName(true)
    setEnableMenu(true)
    setEnableReviews(true)
    setEnableWebsite(true)
    setEnableBrand(true)
    setEnableOperator(true)
    void executeEvidence({
      text: p.text,
      menu: m,
      reviews: r,
      website: w,
      brand: b,
      operator: o,
      enable_name: true,
      enable_menu: true,
      enable_reviews: true,
      enable_website: true,
      enable_brand: true,
      enable_operator: true,
    })
  }

  const handleCopyJson = async () => {
    if (!data) return
    try {
      await navigator.clipboard.writeText(JSON.stringify(data, null, 2))
      setCopiedJson(true)
      window.setTimeout(() => setCopiedJson(false), 1800)
    } catch {
      setCopiedJson(false)
    }
  }

  const renderSiblingRow = (sib: SiblingCheckDebug) => {
    const fillPct = Math.min(100, Math.max(0, sib.combined_subtree_prob * 100))
    const thPct = Math.min(100, Math.max(0, sib.effective_threshold * 100))
    return (
      <div
        key={sib.concept_id}
        className={`dbg-ev-sib-row ${
          sib.selected
            ? 'dbg-ev-sib-row--selected'
            : sib.passed_threshold
              ? 'dbg-ev-sib-row--passed'
              : 'dbg-ev-sib-row--below'
        }`}
      >
        <div className="dbg-ev-sib-top">
          <div className="dbg-flag-row">
            <strong>{sib.label}</strong>
            <code className="dbg-mono dbg-ev-cid">{sib.concept_id}</code>
            {sib.selected && (
              <span className="dbg-badge dbg-badge--ok">
                {sib.is_conjunctive_peer ? 'EŞGÜDÜMLÜ SEÇİLDİ' : 'SEÇİLDİ'}
              </span>
            )}
            {!sib.selected && sib.passed_threshold && (
              <span className="dbg-badge dbg-badge--info">EŞİĞİ GEÇTİ</span>
            )}
            {!sib.passed_threshold && (
              <span className="dbg-badge dbg-badge--muted">EŞİK ALTI</span>
            )}
          </div>
          <div className="dbg-flag-row dbg-mono">
            <span className="dbg-ev-subprob">
              P_isim={sib.p_name_subtree.toFixed(3)}
            </span>
            <span className="dbg-ev-subprob">
              P_dış={sib.p_ext_subtree.toFixed(3)}
            </span>
            <strong>Birleşik: {pct(sib.combined_subtree_prob)}</strong>
            <span className="dbg-badge dbg-badge--muted">
              τ={pct(sib.effective_threshold, 0)}
            </span>
          </div>
        </div>
        <div className="dbg-ev-bar-track" title={sib.note_tr}>
          <div
            className={`dbg-ev-bar-fill ${
              sib.selected
                ? 'dbg-ev-bar-fill--ok'
                : sib.passed_threshold
                  ? 'dbg-ev-bar-fill--mid'
                  : 'dbg-ev-bar-fill--low'
            }`}
            style={{ width: `${fillPct}%` }}
          />
          <div
            className="dbg-ev-thresh-line"
            style={{ left: `${thPct}%` }}
            title={`Eşik τ = ${sib.effective_threshold.toFixed(2)}`}
          />
        </div>
        <div className="dbg-ev-sib-note">{sib.note_tr}</div>
      </div>
    )
  }

  return (
    <>
      {/* Input, Multi-Source Evidence Channels & Ablation Parameters */}
      <div className="dbg-panel">
        <div className="dbg-section-head">
          <h2 className="dbg-section-title">
            <span className="dbg-step-tag dbg-mono">ADIM 04</span>
            Çok-Kaynaklı Cue-Grouped Noisy-OR &amp; NMLNP Hiyerarşik İniş Denetçisi
          </h2>
          <button
            type="button"
            className="dbg-mini-btn"
            onClick={() => setShowChannelsDrawer((prev) => !prev)}
          >
            {showChannelsDrawer
              ? '▲ Dış Kanıt Kanallarını Daralt'
              : '▼ Dış Kanıt Kanallarını Aç (Menü / Yorum / Web / İşletmeci)'}
          </button>
        </div>

        <form
          className="dbg-query-row"
          onSubmit={(e) => {
            e.preventDefault()
            void executeEvidence()
          }}
        >
          <input
            type="text"
            className="dbg-input dbg-mono"
            value={sharedText}
            onChange={(e) => onSharedTextChange(e.target.value)}
            placeholder="POI adını girin (ör. Hasan'ın Yeri, Oyuncak Marketi, Demir Doğrama Atölyesi)"
            aria-label="POI adı"
          />
          <label className="dbg-toggle-label">
            <input
              type="checkbox"
              checked={enableName}
              onChange={(e) => {
                const next = e.target.checked
                setEnableName(next)
                void executeEvidence({ enable_name: next })
              }}
            />
            <span>İsim Kanalı Aktif</span>
          </label>
          <button type="submit" className="dbg-run-btn" disabled={loading}>
            {loading ? 'Hesaplanıyor…' : 'Kanıt İnişini Çalıştır'}
          </button>
        </form>

        <div className="dbg-presets">
          <span className="dbg-presets-label">Akademik Senaryolar:</span>
          {EVIDENCE_PRESETS.map((p) => {
            const isActive =
              sharedText === p.text &&
              menuText === (p.menu ?? '') &&
              operatorText === (p.operator ?? '')
            return (
              <button
                key={p.id}
                type="button"
                className={`dbg-chip ${isActive ? 'dbg-chip--active' : ''}`}
                onClick={() => applyPreset(p)}
              >
                {p.label}
              </button>
            )
          })}
        </div>

        {showChannelsDrawer && (
          <div className="dbg-ev-channels-grid">
            <div className="dbg-ev-channel-box">
              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={enableMenu}
                  onChange={(e) => {
                    const next = e.target.checked
                    setEnableMenu(next)
                    void executeEvidence({ enable_menu: next })
                  }}
                />
                <span>Menü Gözlemi (w=0.88)</span>
              </label>
              <input
                type="text"
                className="dbg-ev-subinput"
                value={menuText}
                onChange={(e) => setMenuText(e.target.value)}
                placeholder="Ör: Karadeniz tava hamsi, ızgara hamsi, hamsili pilav"
              />
            </div>

            <div className="dbg-ev-channel-box">
              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={enableReviews}
                  onChange={(e) => {
                    const next = e.target.checked
                    setEnableReviews(next)
                    void executeEvidence({ enable_reviews: next })
                  }}
                />
                <span>Müşteri Yorumları (w=0.72)</span>
              </label>
              <input
                type="text"
                className="dbg-ev-subinput"
                value={reviewsText}
                onChange={(e) => setReviewsText(e.target.value)}
                placeholder="Ör: esnaf lokantası sulu yemekler ve mercimek çorbası"
              />
            </div>

            <div className="dbg-ev-channel-box">
              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={enableWebsite}
                  onChange={(e) => {
                    const next = e.target.checked
                    setEnableWebsite(next)
                    void executeEvidence({ enable_website: next })
                  }}
                />
                <span>Web Sitesi / TLD (.edu.tr, .k12.tr, .bel.tr)</span>
              </label>
              <input
                type="text"
                className="dbg-ev-subinput dbg-mono"
                value={websiteText}
                onChange={(e) => setWebsiteText(e.target.value)}
                placeholder="Ör: https://hho.msu.edu.tr"
              />
            </div>

            <div className="dbg-ev-channel-box">
              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={enableBrand}
                  onChange={(e) => {
                    const next = e.target.checked
                    setEnableBrand(next)
                    void executeEvidence({ enable_brand: next })
                  }}
                />
                <span>Marka / Zincir Bilgisi (w=0.84)</span>
              </label>
              <input
                type="text"
                className="dbg-ev-subinput"
                value={brandText}
                onChange={(e) => setBrandText(e.target.value)}
                placeholder="Ör: Köfteci Yusuf"
              />
            </div>

            <div className="dbg-ev-channel-box">
              <label className="dbg-toggle-label">
                <input
                  type="checkbox"
                  checked={enableOperator}
                  onChange={(e) => {
                    const next = e.target.checked
                    setEnableOperator(next)
                    void executeEvidence({ enable_operator: next })
                  }}
                />
                <span>İşletmeci / Kurum (Yardımcı Kapılı)</span>
              </label>
              <input
                type="text"
                className="dbg-ev-subinput"
                value={operatorText}
                onChange={(e) => setOperatorText(e.target.value)}
                placeholder="Ör: Kadıköy Belediyesi"
              />
            </div>
          </div>
        )}

        <div className="dbg-params-bar">
          <label className="dbg-param-item">
            <span>Eşik Kaydırma Δτ:</span>
            <input
              type="range"
              min={-0.2}
              max={0.2}
              step={0.02}
              value={thresholdOffset}
              onChange={(e) => {
                const next = Number(e.target.value)
                setThresholdOffset(next)
                void executeEvidence({ threshold_offset: next })
              }}
            />
            <span className="dbg-param-val dbg-mono">
              {thresholdOffset >= 0 ? `+${thresholdOffset.toFixed(2)}` : thresholdOffset.toFixed(2)}
            </span>
          </label>

          <label className="dbg-param-item">
            <span>İkincil Kök Oranı:</span>
            <input
              type="range"
              min={0.4}
              max={1.0}
              step={0.05}
              value={secondaryRatio}
              onChange={(e) => {
                const next = Number(e.target.value)
                setSecondaryRatio(next)
                void executeEvidence({ secondary_branch_ratio: next })
              }}
            />
            <span className="dbg-param-val dbg-mono">{secondaryRatio.toFixed(2)}</span>
          </label>

          <label className="dbg-param-item">
            <span>Kardeş Belirsizlik Oranı:</span>
            <input
              type="range"
              min={0.65}
              max={0.98}
              step={0.02}
              value={siblingRatio}
              onChange={(e) => {
                const next = Number(e.target.value)
                setSiblingRatio(next)
                void executeEvidence({ sibling_ambiguity_ratio: next })
              }}
            />
            <span className="dbg-param-val dbg-mono">{siblingRatio.toFixed(2)}</span>
          </label>
        </div>

        {error && <div className="dbg-error">{error}</div>}
      </div>

      {data && (
        <>
          {/* Executive Classification Verdict & Legacy Comparison */}
          <div className="dbg-panel">
            <div className="dbg-telemetry-strip dbg-mono">
              <div className="dbg-timing-items">
                <span className="dbg-timing-chip">
                  Aktif Kanallar:{' '}
                  <strong>
                    {data.active_channels.length > 0
                      ? data.active_channels
                          .map((c) => CHANNEL_LABELS_TR[c] ?? c)
                          .join(' + ')
                      : 'Yok'}
                  </strong>
                </span>
                <span className="dbg-timing-chip">
                  Sinyal: <strong>{data.signals.length}</strong>
                </span>
                {data.gated_auxiliary_count > 0 && (
                  <span className="dbg-badge dbg-badge--warn">
                    {data.gated_auxiliary_count} yardımcı sinyal bastırıldı
                  </span>
                )}
              </div>
              <span className="dbg-timing-chip">
                Süre: <strong>{data.total_ms.toFixed(2)} ms</strong>
              </span>
            </div>

            {data.abstained ? (
              <div className="dbg-ev-verdict dbg-ev-verdict--abstain">
                <div className="dbg-flag-row">
                  <span className="dbg-badge dbg-badge--warn">
                    GÜVENLİ ÇEKİNME (SELECTIVE ABSTENTION)
                  </span>
                  <code className="dbg-mono">{data.abstain_reason_code}</code>
                </div>
                <p>{data.abstain_explanation_tr}</p>
              </div>
            ) : (
              <div className="dbg-ev-verdict dbg-ev-verdict--ok">
                {data.decisions.map((dec) => (
                  <div key={dec.category_id} className="dbg-ev-decision-block">
                    <div className="dbg-ev-decision-head">
                      <div className="dbg-flag-row">
                        <span className="dbg-badge dbg-badge--ok">
                          NİHAİ KATEGORİ KARARI
                        </span>
                        <strong className="dbg-ev-path">
                          {dec.category_path.join(' → ')}
                        </strong>
                        <code className="dbg-mono dbg-ev-cid">
                          ({dec.category_id})
                        </code>
                      </div>
                      <span className="dbg-badge dbg-badge--info dbg-mono">
                        Güven: {pct(dec.confidence)}
                      </span>
                    </div>
                    <div className="dbg-flag-row">
                      <span className="dbg-badge dbg-badge--muted">
                        Durma Kuralı: {dec.stopping_reason_tr}
                      </span>
                      {dec.discovered_subtypes.map((st) => (
                        <span key={st} className="dbg-badge dbg-badge--ok">
                          Adım 03 Alt Tür / Uzmanlık: {st}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {data.legacy_comparison && (
              <div className="dbg-ev-compare-box">
                <div className="dbg-flag-row">
                  <span className="dbg-step-tag dbg-mono">ABLASYON KARŞILAŞTIRMASI</span>
                  <span
                    className={`dbg-badge ${
                      data.legacy_comparison.agreement_status === 'identical'
                        ? 'dbg-badge--ok'
                        : data.legacy_comparison.agreement_status ===
                            'refined_or_corrected'
                          ? 'dbg-badge--info'
                          : 'dbg-badge--warn'
                    }`}
                  >
                    {data.legacy_comparison.agreement_status === 'identical'
                      ? 'TAM UZLAŞMA'
                      : data.legacy_comparison.agreement_status ===
                          'refined_or_corrected'
                        ? 'KALİBRE / DÜZELTİLMİŞ İNİŞ'
                        : 'FARKLI DAL KARARI'}
                  </span>
                  <span>{data.legacy_comparison.comparison_note_tr}</span>
                </div>
              </div>
            )}

            <div className="dbg-kpi-row">
              <div className="dbg-kpi">
                <span>Değerlendirilen Kök</span>
                <strong>{data.root_checks.length}</strong>
              </div>
              <div className="dbg-kpi">
                <span>İniş Adımı (Derinlik)</span>
                <strong>{data.descent_steps.length}</strong>
              </div>
              <div className="dbg-kpi">
                <span>Noisy-OR Düğüm Sayısı</span>
                <strong>{data.node_fusions.length}</strong>
              </div>
              <div className="dbg-kpi">
                <span>Konum Referansı Kütlesi</span>
                <strong>{pct(data.location_only_mass)}</strong>
              </div>
            </div>
          </div>

          {/* Deep Inspector Subtabs */}
          <div className="dbg-panel">
            <div className="dbg-inspector-header">
              <div className="dbg-subtabs" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'descent'}
                  className={`dbg-subtab ${
                    activeTab === 'descent' ? 'dbg-subtab--active' : ''
                  }`}
                  onClick={() => setActiveTab('descent')}
                >
                  Ağaç İnişi &amp; Kardeş Marjları ({data.descent_steps.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'noisyor'}
                  className={`dbg-subtab ${
                    activeTab === 'noisyor' ? 'dbg-subtab--active' : ''
                  }`}
                  onClick={() => setActiveTab('noisyor')}
                >
                  Noisy-OR Matematiği &amp; Sinyaller ({data.node_fusions.length})
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'handoff'}
                  className={`dbg-subtab ${
                    activeTab === 'handoff' ? 'dbg-subtab--active' : ''
                  }`}
                  onClick={() => setActiveTab('handoff')}
                >
                  Adım 03 → Adım 04 Devir ({data.clauses.length} tümce)
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeTab === 'json'}
                  className={`dbg-subtab ${
                    activeTab === 'json' ? 'dbg-subtab--active' : ''
                  }`}
                  onClick={() => setActiveTab('json')}
                >
                  Ham JSON
                </button>
              </div>
            </div>

            {activeTab === 'descent' && (
              <div className="dbg-ev-tab-body">
                <div className="dbg-layer-card">
                  <div className="dbg-section-head">
                    <h3 className="dbg-section-title">
                      <span className="dbg-step-tag dbg-mono">SEVİYE 0</span>
                      Üst Seviye Kök Kategorilerin Eşik Denetimi
                    </h3>
                  </div>
                  {data.root_checks.length === 0 ? (
                    <p className="dbg-ev-empty">
                      Kök düğümlere ulaşan sıfırdan büyük kanıt sinyali yok.
                    </p>
                  ) : (
                    <div className="dbg-ev-sib-list">
                      {data.root_checks.map(renderSiblingRow)}
                    </div>
                  )}
                </div>

                {data.descent_steps.map((step, idx) => (
                  <div
                    key={`${step.concept_id}-${idx}`}
                    className="dbg-layer-card"
                  >
                    <div className="dbg-section-head">
                      <h3 className="dbg-section-title">
                        <span className="dbg-step-tag dbg-mono">
                          DERİNLİK {step.depth}
                        </span>
                        {step.category_path.join(' → ')}
                      </h3>
                      <div className="dbg-flag-row">
                        <span className="dbg-badge dbg-badge--info dbg-mono">
                          P(T) = {pct(step.combined_subtree_prob)}
                        </span>
                        {step.margin_vs_runner_up !== null && (
                          <span className="dbg-badge dbg-badge--muted dbg-mono">
                            Lider Marjı: +{(step.margin_vs_runner_up * 100).toFixed(1)} puan
                          </span>
                        )}
                        <span
                          className={`dbg-badge ${
                            step.outcome === 'descended' ||
                            step.outcome === 'reached_most_specific_concept'
                              ? 'dbg-badge--ok'
                              : 'dbg-badge--warn'
                          }`}
                        >
                          {step.outcome_label_tr}
                        </span>
                      </div>
                    </div>

                    {step.children_evaluated.length > 0 ? (
                      <div className="dbg-ev-sib-list">
                        {step.children_evaluated.map(renderSiblingRow)}
                      </div>
                    ) : (
                      <div className="dbg-ev-leaf-note">
                        Alt dalda sinyal alan çocuk düğüm yok — karar bu düğümde sonlandı.
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {activeTab === 'noisyor' && (
              <div className="dbg-ev-tab-body">
                <div className="dbg-layer-card">
                  <h3 className="dbg-section-title">
                    <span className="dbg-step-tag dbg-mono">NOISY-OR</span>
                    Düğüm Bazlı İsim Marjinalleşmesi × Dış Kanıt Birleşim Tablosu
                  </h3>
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>Derinlik</th>
                          <th>Kategori Düğümü</th>
                          <th>P_isim(T(c))</th>
                          <th>P_dış(T(c))</th>
                          <th>Noisy-OR Formülü &amp; Birleşik P</th>
                          <th>Eşik τ</th>
                          <th>Durum</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.node_fusions.map((nf) => (
                          <tr key={nf.concept_id}>
                            <td className="dbg-mono">d={nf.depth}</td>
                            <td>
                              <strong>{nf.category_path.join(' → ')}</strong>
                              <div className="dbg-mono dbg-ev-cid">
                                {nf.concept_id}
                              </div>
                              {nf.ext_cue_groups.length > 0 && (
                                <div className="dbg-pred-row">
                                  {nf.ext_cue_groups.map((cg) => (
                                    <span
                                      key={cg.cue_group_key}
                                      className="dbg-pred-chip dbg-mono"
                                    >
                                      {cg.channel}:&quot;{cg.representative_text}&quot; max=
                                      {cg.max_weight.toFixed(3)}
                                      {cg.signal_count > 1 ? ` (×${cg.signal_count} tekilleştirildi)` : ''}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </td>
                            <td className="dbg-mono">{nf.p_name_subtree.toFixed(4)}</td>
                            <td className="dbg-mono">{nf.p_ext_subtree.toFixed(4)}</td>
                            <td className="dbg-mono">
                              <code>{nf.formula_str}</code>
                            </td>
                            <td className="dbg-mono">{nf.effective_threshold.toFixed(2)}</td>
                            <td>
                              <span
                                className={`dbg-badge ${
                                  nf.passed_threshold
                                    ? 'dbg-badge--ok'
                                    : 'dbg-badge--muted'
                                }`}
                              >
                                {nf.passed_threshold ? 'GEÇTİ' : 'EŞİK ALTI'}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="dbg-layer-card">
                  <h3 className="dbg-section-title">
                    <span className="dbg-step-tag dbg-mono">KANIT İZİ</span>
                    Kanallardan Çıkarılan Ham Sinyaller ve Yardımcı Kurum Kapısı
                  </h3>
                  <div className="dbg-table-wrap">
                    <table className="dbg-table">
                      <thead>
                        <tr>
                          <th>Kanal</th>
                          <th>Eşleşen İfade</th>
                          <th>Hedef Kavram</th>
                          <th>Ağırlık (w)</th>
                          <th>Cue Grubu</th>
                          <th>Kapı Durumu</th>
                          <th>Gerekçe</th>
                        </tr>
                      </thead>
                      <tbody>
                        {data.signals.map((sig, i) => (
                          <tr
                            key={`${sig.channel}-${sig.raw_concept_id}-${i}`}
                            className={sig.was_gated_out ? 'dbg-row--skipped' : ''}
                          >
                            <td>
                              <span className="dbg-badge dbg-badge--info">
                                {CHANNEL_LABELS_TR[sig.channel] ?? sig.channel}
                              </span>
                            </td>
                            <td className="dbg-mono">{sig.matched_text}</td>
                            <td>
                              {sig.concept_path.length > 0
                                ? sig.concept_path.join(' → ')
                                : sig.raw_concept_id}
                            </td>
                            <td className="dbg-mono">{sig.weight.toFixed(4)}</td>
                            <td className="dbg-mono">{sig.cue_group ?? '—'}</td>
                            <td>
                              {sig.was_gated_out ? (
                                <span className="dbg-badge dbg-badge--warn">
                                  YARDIMCI BASTIRILDI
                                </span>
                              ) : sig.is_auxiliary ? (
                                <span className="dbg-badge dbg-badge--muted">
                                  YARDIMCI AKTİF
                                </span>
                              ) : (
                                <span className="dbg-badge dbg-badge--ok">
                                  BİRİNCİL AKTİF
                                </span>
                              )}
                            </td>
                            <td>{sig.reason}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {activeTab === 'handoff' && (
              <div className="dbg-ev-tab-body">
                {data.clauses.map((cl) => (
                  <div key={cl.clause_index} className="dbg-layer-card">
                    <div className="dbg-section-head">
                      <h3 className="dbg-section-title">
                        <span className="dbg-step-tag dbg-mono">
                          TÜMCE #{cl.clause_index + 1}
                        </span>
                        &ldquo;{cl.clause_text}&rdquo;
                      </h3>
                      <div className="dbg-flag-row">
                        <span className="dbg-badge dbg-badge--info">
                          Uzlaşı: {cl.consensus_kind}
                        </span>
                        <span className="dbg-badge dbg-badge--muted">
                          {cl.surviving_worlds_count} yorum dünyası
                        </span>
                        <span className="dbg-badge dbg-badge--muted">
                          Özel Ad Olasılığı: {pct(cl.named_venue_probability)}
                        </span>
                        {cl.dominant_proper_name && (
                          <span className="dbg-badge dbg-badge--ok">
                            Özel Ad: {cl.dominant_proper_name}
                          </span>
                        )}
                      </div>
                    </div>

                    {cl.top_world_brackets && (
                      <div className="dbg-world-gloss">
                        <code className="dbg-mono">{cl.top_world_brackets}</code> —{' '}
                        {cl.top_world_gloss_tr}
                      </div>
                    )}

                    {cl.subtype_chain.length > 0 && (
                      <div className="dbg-pred-row">
                        {cl.subtype_chain.map((st) => (
                          <span key={st} className="dbg-pred-chip">
                            Bileşik Alt Tür / Uzmanlık: {st}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="dbg-world-venue-pills">
                      {Object.entries(cl.clause_subtree_probs).map(
                        ([cid, prob]) => (
                          <span
                            key={cid}
                            className="dbg-wvenue-pill dbg-mono"
                          >
                            {cid}: <strong>{pct(prob)}</strong>
                          </span>
                        ),
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {activeTab === 'json' && (
              <div className="dbg-layer-card">
                <div className="dbg-section-head">
                  <h3 className="dbg-section-title">
                    Adım 04 Tam Yanıt Verisi (JSON)
                  </h3>
                  <button
                    type="button"
                    className="dbg-mini-btn"
                    onClick={() => void handleCopyJson()}
                  >
                    {copiedJson ? '✓ Kopyalandı' : 'JSON Kopyala'}
                  </button>
                </div>
                <pre className="dbg-json-pre dbg-mono">
                  {JSON.stringify(data, null, 2)}
                </pre>
              </div>
            )}
          </div>
        </>
      )}
    </>
  )
}
