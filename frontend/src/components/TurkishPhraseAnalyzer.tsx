import { useEffect, useState } from 'react'
import {
  type CustomConceptPayload,
  type CustomConceptsState,
  type PhraseAnalyzeResponse,
  analyzeTurkishPhrase,
  deleteCustomConcept,
  fetchCustomConcepts,
  promoteCustomConcept,
  resetCustomConcepts,
} from '../api/analyzer'
import { CorpusPatternDiscoveryPanel } from './CorpusPatternDiscoveryPanel'
import './TurkishPhraseAnalyzer.css'

interface ExamplePreset {
  label: string
  text: string
  menu?: string
  note: string
}

const EXAMPLE_PRESETS: ExamplePreset[] = [
  {
    label: 'Osman Halı',
    text: 'Osman Halı',
    note: 'Özel ad + halı satış mekânı',
  },
  {
    label: 'Osman Halı Saha',
    text: 'Osman Halı Saha',
    note: 'Saha eklenince anlam spor sahasına döner',
  },
  {
    label: 'İş Bankası',
    text: 'İş Bankası',
    note: 'Doğrudan banka tamlaması',
  },
  {
    label: 'İş Bankası Müzesi',
    text: 'İş Bankası Müzesi',
    note: 'Sağ-baş Müze, sol banka tamlayanını bastırır',
  },
  {
    label: 'Akköy Park Çay Bahçesi',
    text: 'Akköy Park Çay Bahçesi',
    note: 'Park bastırılır, çay + bahçe + -si kazanır',
  },
  {
    label: 'Dr Behcet uz çocuk vakfı',
    text: 'Dr Behcet uz çocuk vakfı',
    note: 'Ünvanlı kişi + bileşik kavram başı',
  },
  {
    label: 'Radisson Blu Hotel Ankara Cankaya',
    text: 'Radisson Blu Hotel Ankara Cankaya',
    note: 'Marka + baş + son yer belirteci',
  },
  {
    label: 'Hamsici Hüseyin',
    text: 'Hamsici Hüseyin',
    note: 'Uzmanlık -ci türetimi + işletmeci adı',
  },
  {
    label: "Hasan'ın Yeri",
    text: "Hasan'ın Yeri",
    note: 'Birden fazla yerel yorum alternatifi',
  },
  {
    label: 'Dondurmacı',
    text: 'Dondurmacı',
    note: 'Tatlı vs endüstriyel anlam ayrımı',
  },
  {
    label: 'Hava Dondurma Tesisi',
    text: 'Hava Dondurma Tesisi',
    note: 'Aşama 1 çoklu yapısal dal ve örüntü ayrımı (sanayi vs yiyecek)',
  },
  {
    label: 'Soğuk Hava Dondurma Tesisi',
    text: 'Soğuk Hava Dondurma Tesisi',
    note: 'Bağlamla endüstriyel anlama kayış',
  },
  {
    label: 'Çaykur Çiftlik Fabrikası',
    text: 'Çaykur Çiftlik Fabrikası',
    note: 'Zincirleme isim tamlaması dalları: tamlayan / tamlanan ayrımı',
  },
  {
    label: 'Çaykur Çiftlik Çay Fabrikası',
    text: 'Çaykur Çiftlik Çay Fabrikası',
    note: '4 sözcüklü zincirleme tamlama + sektörler arası baş üstünlüğü',
  },
  {
    label: 'İş Bankası Kültür Merkezi',
    text: 'İş Bankası Kültür Merkezi',
    note: 'Çift tamlamalı zincirleme isim tamlaması (NP_POSS + NP_POSS)',
  },
  {
    label: 'Türk Dil Kurumu Sözlüğü',
    text: 'Türk Dil Kurumu Sözlüğü',
    note: '3 geçerli zincirleme sözdizim ağacı (CYK grameri)',
  },
  {
    label: 'E.M.L. Koleji',
    text: 'E.M.L. Koleji',
    note: 'Kısaltma öbeği + iyelikli baş',
  },
  {
    label: 'Türkiye İş Bsnkası',
    text: 'Türkiye İş Bsnkası',
    note: 'Katman-4 yazım hatası kurtarma',
  },
]

const STATUS_BADGE_MAP: Record<
  PhraseAnalyzeResponse['interpretation']['status'],
  { label: string; className: string }
> = {
  empty: { label: 'Giriş Bekleniyor', className: 'ana-status--idle' },
  resolved: { label: 'Net Çözümlendi', className: 'ana-status--resolved' },
  ambiguous: { label: 'Alternatifli / Çoklu', className: 'ana-status--ambiguous' },
  abstain: { label: 'Çekinildi (Abstain)', className: 'ana-status--abstain' },
}

interface TurkishPhraseAnalyzerProps {
  initialPhrase?: string
  initialMenu?: string
  initialMode?: 'single' | 'corpus'
  seedNonce?: number
}

export function TurkishPhraseAnalyzer({
  initialPhrase,
  initialMenu,
  initialMode,
  seedNonce = 0,
}: TurkishPhraseAnalyzerProps = {}) {
  const [mode, setMode] = useState<'single' | 'corpus'>(initialMode ?? 'single')
  const [text, setText] = useState(initialPhrase ?? 'Osman Halı Saha')
  const [menu, setMenu] = useState(initialMenu ?? '')
  const [reviews, setReviews] = useState('')
  const [website, setWebsite] = useState('')
  const [showContextFields, setShowContextFields] = useState(Boolean(initialMenu))
  const [showGuide, setShowGuide] = useState(false)

  useEffect(() => {
    if (seedNonce <= 0) return
    if (initialMode) setMode(initialMode)
    if (initialPhrase !== undefined) setText(initialPhrase)
    if (initialMenu !== undefined) {
      setMenu(initialMenu)
      if (initialMenu.trim()) setShowContextFields(true)
    }
  }, [seedNonce, initialPhrase, initialMenu, initialMode])

  const [result, setResult] = useState<PhraseAnalyzeResponse | null>(null)
  const [selectedBranchId, setSelectedBranchId] = useState<string | null>(null)
  const [isAnalyzing, setIsAnalyzing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showDeepLayers, setShowDeepLayers] = useState(true)
  const [customState, setCustomState] = useState<CustomConceptsState | null>(null)
  const [ontologyVersion, setOntologyVersion] = useState(0)
  const [promotingId, setPromotingId] = useState<string | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    fetchCustomConcepts(controller.signal)
      .then((state) => setCustomState(state))
      .catch(() => {
        // Non-fatal: base ontology still works
      })
    return () => controller.abort()
  }, [])

  const handlePromoteConcept = async (payload: CustomConceptPayload) => {
    setPromotingId(payload.concept_id)
    try {
      const next = await promoteCustomConcept(payload)
      setCustomState(next)
      setOntologyVersion((v) => v + 1)
    } finally {
      setPromotingId(null)
    }
  }

  const handleRemoveConcept = async (conceptId: string) => {
    setPromotingId(conceptId)
    try {
      const next = await deleteCustomConcept(conceptId)
      setCustomState(next)
      setOntologyVersion((v) => v + 1)
    } finally {
      setPromotingId(null)
    }
  }

  const handleResetConcepts = async () => {
    setPromotingId('__reset__')
    try {
      const next = await resetCustomConcepts()
      setCustomState(next)
      setOntologyVersion((v) => v + 1)
    } finally {
      setPromotingId(null)
    }
  }

  useEffect(() => {
    const trimmed = text.trim()
    if (!trimmed) {
      setResult(null)
      setSelectedBranchId(null)
      setError(null)
      setIsAnalyzing(false)
      return
    }

    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setIsAnalyzing(true)
      setError(null)
      analyzeTurkishPhrase(
        { text: trimmed, menu, reviews, website },
        controller.signal,
      )
        .then((data) => {
          setSelectedBranchId(null)
          setResult(data)
          setIsAnalyzing(false)
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return
          setError(
            err instanceof Error
              ? err.message
              : 'Çözümleme sırasında beklenmedik bir hata oluştu.',
          )
          setIsAnalyzing(false)
        })
    }, 130)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [text, menu, reviews, website, ontologyVersion])

  const applyPreset = (preset: ExamplePreset) => {
    setText(preset.text)
    setMenu(preset.menu ?? '')
    setReviews('')
    setWebsite('')
  }

  const normalizedInput = text.trim().toLocaleLowerCase('tr-TR')
  const quickContinuation =
    normalizedInput === 'osman'
      ? { label: '+ "Halı" ekle → Osman Halı', next: 'Osman Halı' }
      : normalizedInput === 'osman halı'
        ? { label: '+ "Saha" ekle → Osman Halı Saha', next: 'Osman Halı Saha' }
        : normalizedInput === 'iş bankası'
          ? { label: '+ "Müzesi" ekle → İş Bankası Müzesi', next: 'İş Bankası Müzesi' }
          : normalizedInput === "hasan'ın yeri" && !menu.trim()
            ? {
                label: '+ Hamsi menüsü ekle (bağlam testi)',
                next: "Hasan'ın Yeri",
                menu: 'Karadeniz tava hamsi, ızgara hamsi, hamsili pilav',
              }
            : normalizedInput === 'hava dondurma tesisi' && !menu.trim()
              ? {
                  label: '+ Maraş dondurma menüsü ekle (yiyecek yorumunu güçlendir)',
                  next: 'Hava Dondurma Tesisi',
                  menu: 'Maraş kesme dondurma, külah dondurma, sütlü tatlılar',
                }
              : null

  const activeBranch =
    result?.parse_branches.find((b) => b.branch_id === selectedBranchId) ??
    result?.parse_branches.find((b) => b.is_primary_branch) ??
    null
  const displayedConstituents =
    selectedBranchId && activeBranch
      ? activeBranch.constituents
      : (result?.constituents ?? [])

  const statusMeta = result
    ? STATUS_BADGE_MAP[result.interpretation.status]
    : STATUS_BADGE_MAP.empty

  return (
    <section className="ana-page" aria-label="Türkçe Metin ve Anlam Çözümleyici">
      <header className="ana-hero">
        <div>
          <p className="eyebrow">CANLI MORFO-SÖZDİZİM &amp; ANLAM MÜFETTİŞİ</p>
          <h1>Türkçe Metin Çözümleyici</h1>
          <p className="ana-subtitle">
            Siz yazarken 4 katmanlı morfoloji, tamlama çözümleyici ve kanıt motorumuz
            ifadenin bileşenlerini, bütünsel anlamını ve olası alternatiflerini anlık olarak
            gösterir.
          </p>
        </div>
        <div className="ana-live-meta">
          {mode === 'single' && (
            <>
              <span className={`ana-status-pill ${statusMeta.className}`}>
                {isAnalyzing ? 'Çözümleniyor…' : statusMeta.label}
              </span>
              {result && (
                <span className="ana-latency">{result.elapsed_ms.toFixed(1)} ms</span>
              )}
            </>
          )}
        </div>
      </header>

      <div className="ana-mode-row">
        <div className="ana-mode-tabs" role="tablist" aria-label="Çözümleyici modu">
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'single'}
            className={`ana-mode-tab ${mode === 'single' ? 'ana-mode-tab--active' : ''}`}
            onClick={() => setMode('single')}
          >
            Tekli İfade Çözümleyici (CYK + 4 Katman)
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'corpus'}
            className={`ana-mode-tab ${mode === 'corpus' ? 'ana-mode-tab--active' : ''}`}
            onClick={() => setMode('corpus')}
          >
            Veriden Örüntü &amp; Kavram Keşfi (Uzman Önerisi)
          </button>
        </div>

        <button
          type="button"
          className="ana-guide-toggle"
          aria-expanded={showGuide}
          onClick={() => setShowGuide((v) => !v)}
        >
          {showGuide ? 'Rehberi Gizle ▲' : 'Bu sayfadaki bileşenler ne yapar? ▼'}
        </button>
      </div>

      {showGuide && (
        <section className="ana-guide-strip" aria-label="Sade Türkçe bileşen rehberi">
          <div className="ana-guide-item">
            <strong>1. Kelime &amp; Ek Analizi (Katman 1–2 &amp; 4)</strong>
            <p>
              Her sözcüğü Türkçe köküne ve eklerine ayırır (<code>döner + -ci + -si</code>),
              yazım hatası varsa (<code>Bsnkası → banka + -sı</code>) onarır.
            </p>
          </div>
          <div className="ana-guide-item">
            <strong>2. Türkçe Tamlama Ağacı (CYK Grameri)</strong>
            <p>
              Belirtisiz, belirtili ve zincirleme isim tamlamalarının tüm dilbilgisel
              gruplamalarını üretir (<code>[[Akköy Park] [Çay Bahçesi]]</code>).
            </p>
          </div>
          <div className="ana-guide-item">
            <strong>3. Anlam &amp; Kanıt Kararı (Katman 3 + Sınıflandırıcı)</strong>
            <p>
              Sağdaki asıl mekân başını öne çıkarır, sol özel ad/markaları bastırır ve
              kanıt yetersizse yanlış tahmin yapmak yerine çekinir.
            </p>
          </div>
          <div className="ana-guide-item">
            <strong>4. Veriden Kavram Keşfi &amp; Canlı Öğrenme</strong>
            <p>
              Çok sayıda POI&apos;den yeni Türkiye kavramlarını (ör. <em>Kumpirciler</em>,{' '}
              <em>Kahvaltı Salonları</em>) bulup uzman onayıyla canlı sınıflandırıcıya ekler.
            </p>
          </div>
        </section>
      )}

      {customState && customState.count > 0 && (
        <div
          className="ana-live-ontology-bar"
          role="region"
          aria-label="Canlı ontolojiye eklenen kavramlar"
        >
          <div className="ana-live-ont-head">
            <span className="ana-live-ont-title">
              Canlı Öğrenilen Kavramlar ({customState.count})
            </span>
            <button
              type="button"
              className="ana-mini-btn"
              disabled={promotingId !== null}
              onClick={handleResetConcepts}
            >
              Tümünü Sıfırla
            </button>
          </div>
          <div className="ana-live-ont-chips">
            {customState.concepts.map((item) => (
              <span key={item.concept_id} className="ana-live-ont-pill">
                <span>
                  {item.parent_label ? `${item.parent_label} → ` : ''}
                  <strong>{item.label}</strong>
                </span>
                {item.sample_poi && (
                  <button
                    type="button"
                    className="ana-live-ont-test"
                    title={`"${item.sample_poi}" ile canlı sınıflandırıcıyı test et`}
                    onClick={() => {
                      setText(item.sample_poi)
                      setMenu('')
                      setReviews('')
                      setWebsite('')
                      setMode('single')
                    }}
                  >
                    Test Et ↗
                  </button>
                )}
                <button
                  type="button"
                  className="ana-live-ont-remove"
                  aria-label={`${item.label} kavramını kaldır`}
                  disabled={promotingId !== null}
                  onClick={() => handleRemoveConcept(item.concept_id)}
                >
                  ✕
                </button>
              </span>
            ))}
          </div>
        </div>
      )}

      {mode === 'corpus' ? (
        <CorpusPatternDiscoveryPanel
          customConceptsState={customState}
          ontologyVersion={ontologyVersion}
          promotingId={promotingId}
          onPromoteConcept={handlePromoteConcept}
          onRemoveConcept={handleRemoveConcept}
          onInspectPhrase={(phrase) => {
            setText(phrase)
            setMenu('')
            setReviews('')
            setWebsite('')
            setMode('single')
          }}
        />
      ) : (
        <>
      {/* Live Input Box */}
      <section className="ana-card ana-input-card" aria-label="Metin girişi">
        <div className="ana-input-row">
          <input
            type="text"
            className="ana-main-input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Bir Türkçe mekân adı veya ifade yazın… (örn. Osman Halı → Osman Halı Saha)"
            aria-label="Çözümlenecek Türkçe ifade"
            autoComplete="off"
          />
          {text && (
            <button
              type="button"
              className="ana-clear-btn"
              onClick={() => {
                setText('')
                setMenu('')
                setReviews('')
                setWebsite('')
              }}
            >
              Temizle
            </button>
          )}
        </div>

        <div className="ana-toolbar-row">
          {quickContinuation && (
            <button
              type="button"
              className="ana-continue-btn"
              onClick={() => {
                setText(quickContinuation.next)
                if (quickContinuation.menu) {
                  setMenu(quickContinuation.menu)
                  setShowContextFields(true)
                }
              }}
            >
              {quickContinuation.label}
            </button>
          )}

          <button
            type="button"
            className="ana-toggle-btn"
            onClick={() => setShowContextFields((prev) => !prev)}
          >
            {showContextFields
              ? 'Ek bağlam gözlemlerini gizle'
              : '+ Ek bağlam gözlemi (menü / yorum / web)'}
          </button>
        </div>

        {showContextFields && (
          <div className="ana-context-grid">
            <label className="ana-ctx-field">
              <span>Menü / Ürün Gözlemi</span>
              <input
                type="text"
                value={menu}
                onChange={(e) => setMenu(e.target.value)}
                placeholder="örn. hamsi tava, ızgara hamsi"
              />
            </label>
            <label className="ana-ctx-field">
              <span>Yorum Gözlemi</span>
              <input
                type="text"
                value={reviews}
                onChange={(e) => setReviews(e.target.value)}
                placeholder="örn. çay ocağı, tavla, okey"
              />
            </label>
            <label className="ana-ctx-field">
              <span>Web Sitesi</span>
              <input
                type="text"
                value={website}
                onChange={(e) => setWebsite(e.target.value)}
                placeholder="örn. https://www.itu.edu.tr"
              />
            </label>
          </div>
        )}

        <div className="ana-presets">
          <span className="ana-presets-label">Hızlı örnekler:</span>
          <div className="ana-preset-chips">
            {EXAMPLE_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                className={`ana-preset-chip ${
                  text.trim() === preset.text ? 'ana-preset-chip--active' : ''
                }`}
                title={preset.note}
                onClick={() => applyPreset(preset)}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && (
        <div className="ana-alert ana-alert--error" role="alert">
          {error}
        </div>
      )}

      {!text.trim() ? (
        <section className="ana-card ana-empty-state">
          <p>
            Yukarıya bir Türkçe ifade yazın — örneğin önce <strong>Osman Halı</strong>,
            ardından boşluk bırakıp <strong>Saha</strong> ekleyerek sistemin anlamı nasıl
            canlı biçimde yeniden kurduğunu gözlemleyin.
          </p>
        </section>
      ) : (
        result && (
          <div className="ana-results-stack">
            {/* 1. Whole-Phrase Holistic Interpretation */}
            <section
              className={`ana-card ana-holistic-card ana-holistic-card--${result.interpretation.status}`}
              aria-label="Bütünsel anlam sentezi"
            >
              <div className="ana-card-head">
                <div>
                  <span className="ana-kicker">
                    BÜTÜNSEL ANLAM SENTEZİ (İFADEYİ BERABER DÜŞÜNME)
                  </span>
                  <h2 className="ana-holistic-title">
                    [{result.raw_text}]
                    {result.interpretation.primary_category_path.length > 0 && (
                      <>
                        <span className="ana-arrow" aria-hidden="true">
                          {' '}
                          ⇒{' '}
                        </span>
                        <span className="ana-primary-path">
                          {result.interpretation.primary_category_path.join(' › ')}
                        </span>
                      </>
                    )}
                  </h2>
                </div>
                {result.interpretation.primary_confidence !== null && (
                  <div className="ana-conf-badge">
                    <span>Güven</span>
                    <strong>
                      %{(result.interpretation.primary_confidence * 100).toFixed(0)}
                    </strong>
                  </div>
                )}
              </div>

              <p className="ana-holistic-meaning">
                {result.interpretation.holistic_meaning}
              </p>

              {result.interpretation.structure_formula && (
                <div className="ana-formula-box">
                  <span className="ana-formula-label">Yapısal Formül:</span>
                  <code>{result.interpretation.structure_formula}</code>
                </div>
              )}

              <div className="ana-role-summary-row">
                {result.interpretation.entity_names.length > 0 && (
                  <span className="ana-summary-pill ana-summary-pill--entity">
                    <strong>Özel Ad / Kimlik:</strong>{' '}
                    {result.interpretation.entity_names.join(', ')}
                  </span>
                )}
                {result.interpretation.concept_heads.length > 0 && (
                  <span className="ana-summary-pill ana-summary-pill--head">
                    <strong>Mekân / Kavram:</strong>{' '}
                    {result.interpretation.concept_heads.join(', ')}
                  </span>
                )}
                {result.interpretation.location_qualifiers.length > 0 && (
                  <span className="ana-summary-pill ana-summary-pill--loc">
                    <strong>Konum:</strong>{' '}
                    {result.interpretation.location_qualifiers.join(', ')}
                  </span>
                )}
                {result.interpretation.suppressed_parts.length > 0 && (
                  <span className="ana-summary-pill ana-summary-pill--suppressed">
                    <strong>Bastırılan Sol Tamlayan:</strong>{' '}
                    {result.interpretation.suppressed_parts.join(', ')}
                  </span>
                )}
              </div>
            </section>

            {/* 1.5 Stage 1 -> 2 Grammatical Parse Branches & Candidate Patterns */}
            {result.parse_branches.length > 0 && (
              <section
                className="ana-card"
                aria-label="Olası sözdizimsel dallar ve örüntü adayları"
              >
                <div className="ana-card-head">
                  <div>
                    <h3>
                      Aşama 1: Dilbilgisel Tamlama Ön Elemesi ve Yapısal Dallar (
                      {result.parse_branches.length})
                    </h3>
                    <p className="ana-muted">
                      Tıpkı kelime katmanında &lsquo;kelebeklar&rsquo;ın ünlü uyumuyla elenmesi
                      gibi, burada da iyelikli tamlanan başı (&lsquo;Tesisi&rsquo; vb.) tek
                      başına boşta bırakan dizilimler dilbilgisi kuralıyla elenir; anlamsal
                      ayrım (işlem tesisi vs. yiyecek tesisi) sonraki aşamada bu tamlamalar
                      üzerinde yapılır.
                    </p>
                  </div>
                </div>

                <div className="ana-branch-list">
                  {result.parse_branches.map((branch) => {
                    const isSelected = activeBranch?.branch_id === branch.branch_id
                    return (
                      <button
                        key={branch.branch_id}
                        type="button"
                        className={`ana-branch-card ${
                          branch.is_primary_branch ? 'ana-branch-card--primary' : ''
                        } ${isSelected ? 'ana-branch-card--active' : ''}`}
                        onClick={() =>
                          setSelectedBranchId((prev) =>
                            prev === branch.branch_id ? null : branch.branch_id,
                          )
                        }
                      >
                        <div className="ana-branch-top">
                          <div className="ana-branch-title-group">
                            <span
                              className={`ana-branch-badge ${
                                branch.is_primary_branch
                                  ? 'ana-branch-badge--primary'
                                  : ''
                              }`}
                            >
                              #{branch.rank} ·{' '}
                              {branch.is_primary_branch
                                ? 'Seçilen Birincil Dal'
                                : 'Olası Yapısal / Anlamsal Dal'}
                            </span>
                            <strong>{branch.structural_label}</strong>
                          </div>
                          <div className="ana-branch-scores">
                            <span>
                              Dilbilgisel Öncül:{' '}
                              <strong>{(branch.structural_prior * 100).toFixed(0)}%</strong>
                            </span>
                            <span>
                              Bağlamsal Skor:{' '}
                              <strong>{(branch.contextual_score * 100).toFixed(0)}%</strong>
                            </span>
                          </div>
                        </div>

                        {branch.tree_brackets && (
                          <div className="ana-tree-row">
                            <span className="ana-tree-label">Sözdizim Ağacı:</span>
                            <code className="ana-tree-brackets">{branch.tree_brackets}</code>
                          </div>
                        )}

                        {branch.tamlanan_text && (
                          <div className="ana-tamlama-split">
                            {branch.tamlayan_text && (
                              <span className="ana-tamlama-pill ana-tamlama-pill--tamlayan">
                                <strong>Tamlayan:</strong> {branch.tamlayan_text}
                              </span>
                            )}
                            <span className="ana-tamlama-pill ana-tamlama-pill--tamlanan">
                              <strong>Tamlanan:</strong> {branch.tamlanan_text}
                            </span>
                          </div>
                        )}

                        <div className="ana-branch-formula">
                          {branch.bracketed_formula}
                        </div>

                        <div className="ana-branch-meta-row">
                          {branch.candidate_patterns.length > 0 && (
                            <div className="ana-pattern-row">
                              <span>Aday Örüntüler:</span>
                              {branch.candidate_patterns.map((pat) => (
                                <span key={pat} className="ana-pattern-chip">
                                  &ldquo;{pat}&rdquo;
                                </span>
                              ))}
                            </div>
                          )}
                          {branch.category_path.length > 0 && (
                            <span className="ana-branch-cat">
                              {branch.category_path.join(' › ')}
                            </span>
                          )}
                        </div>

                        {branch.semantic_readings.length > 0 && (
                          <div className="ana-pattern-row">
                            <span>Sonraki Aşama Olası Anlamlar:</span>
                            {branch.semantic_readings.map((reading) => (
                              <span key={reading} className="ana-reading-chip">
                                {reading}
                              </span>
                            ))}
                          </div>
                        )}

                        {branch.explanation && (
                          <p className="ana-branch-expl">{branch.explanation}</p>
                        )}
                      </button>
                    )
                  })}
                </div>
              </section>
            )}

            {/* 2. Syntactic Constituents (Layer 3 Chunks) */}
            <section className="ana-card" aria-label="Sözdizimsel öbekler">
              <div className="ana-card-head">
                <div>
                  <h3>Sözdizimsel Öbekler ve Bileşen Rolleri</h3>
                  <p className="ana-muted">
                    Sistem tek tek kelimelere değil; kısaltma, ünvanlı kişi, yer belirteci,
                    bastırılan tamlayan ve bileşik kavram başı öbeklerine bakar.
                  </p>
                </div>
                {activeBranch && (
                  <div className="ana-active-branch-note">
                    <span>
                      Gösterilen dal: <strong>#{activeBranch.rank}</strong> ·{' '}
                      {activeBranch.structural_label}
                    </span>
                    {selectedBranchId && (
                      <button
                        type="button"
                        className="ana-toggle-btn"
                        onClick={() => setSelectedBranchId(null)}
                      >
                        Varsayılana dön
                      </button>
                    )}
                  </div>
                )}
              </div>

              <div className="ana-constituent-grid">
                {displayedConstituents.map((c, idx) => (
                  <article
                    key={`${c.raw_text}-${idx}`}
                    className={`ana-const-card ana-const-card--${c.constituent_role.toLowerCase()}`}
                  >
                    <div className="ana-const-top">
                      <span className="ana-const-role">{c.role_label}</span>
                      {c.multiplier !== 1 && (
                        <span className="ana-const-mult">
                          ×{c.multiplier.toFixed(2)}
                        </span>
                      )}
                    </div>
                    <strong className="ana-const-decomp">{c.decomposition}</strong>
                    {c.raw_text.toLocaleLowerCase('tr-TR') !==
                      c.decomposition.toLocaleLowerCase('tr-TR') && (
                      <div className="ana-const-surface">Yüzey: &ldquo;{c.raw_text}&rdquo;</div>
                    )}
                    {c.explanation && (
                      <p className="ana-const-expl">{c.explanation}</p>
                    )}
                    {c.is_typo_corrected && (
                      <span className="ana-typo-tag">Katman 4 yazım düzeltme</span>
                    )}
                  </article>
                ))}
              </div>
            </section>

            {/* 3. Primary & Alternative Interpretations */}
            <section className="ana-card" aria-label="Alternatif yorumlar">
              <div className="ana-card-head">
                <div>
                  <h3>
                    Karar ve Alternatif Yorumlar ({result.alternatives.length})
                  </h3>
                  <p className="ana-muted">
                    Birincil anlamın yanında çoklu dallar, bağlamsal/morfolojik alternatifler
                    ve tamlama kurallarıyla elenen adaylar şeffaf biçimde gösterilir.
                  </p>
                </div>
              </div>

              {result.alternatives.length === 0 ? (
                <p className="ana-muted">
                  Henüz kategori adayı üretecek bir kavram veya bağlam kanıtı bulunmadı.
                </p>
              ) : (
                <div className="ana-alt-list">
                  {result.alternatives.map((alt) => (
                    <article
                      key={`${alt.category_id}-${alt.rank}`}
                      className={`ana-alt-card ana-alt-card--${alt.status}`}
                    >
                      <div className="ana-alt-head">
                        <div className="ana-alt-title-group">
                          <span className={`ana-alt-badge ana-alt-badge--${alt.status}`}>
                            #{alt.rank} · {alt.status_label}
                          </span>
                          <strong className="ana-alt-path">
                            {alt.category_path.join(' › ')}
                          </strong>
                        </div>
                        <span className="ana-alt-score">
                          %{(alt.confidence * 100).toFixed(0)}
                        </span>
                      </div>

                      <div className="ana-bar-track" aria-hidden="true">
                        <div
                          className={`ana-bar-fill ana-bar-fill--${alt.status}`}
                          style={{
                            width: `${Math.max(4, Math.min(100, alt.confidence * 100))}%`,
                          }}
                        />
                      </div>

                      <p className="ana-alt-summary">{alt.summary}</p>
                      <p className="ana-alt-rationale">
                        <strong>Gerekçe:</strong> {alt.rationale}
                      </p>
                    </article>
                  ))}
                </div>
              )}
            </section>

            {/* 4. Deep Layer 1 -> 2 -> 3 -> 4 Inspector & Evidence Signals */}
            <section className="ana-card" aria-label="Derin katman müfettişi">
              <div className="ana-card-head">
                <div>
                  <h3>Katman Katman Derin İnceleme (Katman 1 → 4 &amp; Kanıt İzi)</h3>
                  <p className="ana-muted">
                    Her kelimenin Katman 1 yüzeysel kök-ek ayrımını, Katman 2 morfotaktik
                    hipotez olasılıklarını ve üretilen ham kanıt sinyallerini inceleyin.
                  </p>
                </div>
                <button
                  type="button"
                  className="ana-toggle-btn"
                  onClick={() => setShowDeepLayers((prev) => !prev)}
                >
                  {showDeepLayers ? 'Gizle' : 'Göster'}
                </button>
              </div>

              {showDeepLayers && (
                <>
                  <div className="ana-token-grid">
                    {result.token_layers.map((tok) => (
                      <article
                        key={`${tok.raw_token}-${tok.token_index}`}
                        className="ana-token-card"
                      >
                        <div className="ana-token-head">
                          <strong>{tok.raw_token}</strong>
                          <span className="ana-token-role-pill">
                            {tok.layer3_role_label}
                            {tok.layer3_multiplier !== 1
                              ? ` ×${tok.layer3_multiplier.toFixed(2)}`
                              : ''}
                          </span>
                        </div>

                        <div className="ana-layer-row">
                          <span className="ana-layer-tag">K1 Yüzey</span>
                          {tok.layer1_segmentations.length > 0 ? (
                            <div className="ana-l1-chips">
                              {tok.layer1_segmentations.map((seg) => (
                                <code key={seg}>{seg}</code>
                              ))}
                            </div>
                          ) : (
                            <span className="ana-muted">
                              {tok.layer4_typo_corrected
                                ? 'Doğrudan kök yok → Katman 4 yazım kurtarma devreye girdi'
                                : 'Sözlükte kök eşleşmedi (özel ad / marka adayı)'}
                            </span>
                          )}
                        </div>

                        {tok.layer2_hypotheses.length > 0 && (
                          <div className="ana-layer-row ana-layer-row--col">
                            <span className="ana-layer-tag">
                              K2 Morfotaktik &amp; Anlam Hipotezleri
                            </span>
                            <ul className="ana-hyp-list">
                              {tok.layer2_hypotheses.map((h, hIdx) => (
                                <li key={`${tok.token_index}-h-${hIdx}`}>
                                  <div className="ana-hyp-top">
                                    <code>{h.annotated_chain}</code>
                                    <strong>
                                      %{(h.combined_word_prob * 100).toFixed(1)}
                                    </strong>
                                  </div>
                                  <div className="ana-hyp-meta">
                                    <span>Rol: {h.head_role}</span>
                                    {h.sense_label && (
                                      <span>Anlam: {h.sense_label}</span>
                                    )}
                                    {h.is_typo_corrected && (
                                      <span className="ana-typo-tag">Yazım düzeltildi</span>
                                    )}
                                  </div>
                                </li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {tok.layer3_explanation && (
                          <p className="ana-token-l3-note">
                            <strong>K3:</strong> {tok.layer3_explanation}
                          </p>
                        )}
                      </article>
                    ))}
                  </div>

                  <div className="ana-signals-box">
                    <h4>Üretilen Ham Kanıt Sinyalleri ({result.signals.length})</h4>
                    {result.signals.length === 0 ? (
                      <p className="ana-muted">
                        Bu ifade için henüz ontoloji veya deyim kanıt sinyali tetiklenmedi.
                      </p>
                    ) : (
                      <ul className="ana-signal-ul">
                        {result.signals.map((sig, idx) => (
                          <li key={`${sig.concept_id}-${idx}`}>
                            <span className="ana-sig-field">{sig.field}</span>{' '}
                            <code>{sig.matched_text}</code> →{' '}
                            <code>{sig.concept_id}</code>{' '}
                            <strong>({sig.weight.toFixed(2)})</strong>
                            <div className="ana-muted">{sig.reason}</div>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </>
              )}
            </section>
          </div>
        )
      )}
        </>
      )}
    </section>
  )
}
