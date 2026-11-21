import { useEffect, useState } from 'react'
import {
  type InducedConceptCategoryProposal,
  type PhraseAnalyzeResponse,
  analyzeTurkishPhrase,
  deleteCustomConcept,
  discoverCorpusPatterns,
  promoteCustomConcept,
} from '../api/analyzer'
import type { WorkbenchModuleId } from './ComponentWorkbench'
import './SystemShowcase.css'

export type ShowcaseTargetPage = 'components' | 'lab' | 'analyzer' | 'calibration'

interface SystemShowcaseProps {
  apiStatus: 'checking' | 'connected' | 'unavailable'
  statusLabel: string
  onNavigate: (
    page: ShowcaseTargetPage,
    options?: {
      phrase?: string
      menu?: string
      analyzerMode?: 'single' | 'corpus'
      workbenchModule?: WorkbenchModuleId
    },
  ) => void
}

interface GuidedScenario {
  id: string
  title: string
  phrase: string
  menu?: string
  toggleLabel?: string
  togglePhrase?: string
  toggleMenu?: string
  whyInteresting: string
  whatToWatch: string
}

const GUIDED_SCENARIOS: GuidedScenario[] = [
  {
    id: 'hali-saha',
    title: 'Tek kelime anlamı nasıl değiştirir?',
    phrase: 'Osman Halı Saha',
    toggleLabel: '"Saha" olmadan dene → Osman Halı',
    togglePhrase: 'Osman Halı',
    whyInteresting:
      '"Osman Halı" bir halı mağazasıdır; sonuna "Saha" eklendiğinde sistem "Halı" kelimesine kanmaz, bunun bir futbol sahası olduğunu anlar.',
    whatToWatch: 'Bileşen 2 (Tamlama) ve Bileşen 3 (Kategori Kararı) değişimini izleyin.',
  },
  {
    id: 'is-bankasi-muzesi',
    title: 'Adında "Banka" geçen bir Müze',
    phrase: 'İş Bankası Müzesi',
    whyInteresting:
      'Basit anahtar kelime sistemleri "Banka" kelimesi yüzünden bunu Finans/Banka sanır. Bizim sistem Türkçe tamlama kuralıyla sağdaki "Müzesi" başını baskın kılar.',
    whatToWatch: 'Bileşen 2\'de "İş Bankası"nın nasıl bastırıldığını görün.',
  },
  {
    id: 'akkoy-park',
    title: 'İç içe iki mekân: Park mı, Çay Bahçesi mi?',
    phrase: 'Akköy Park Çay Bahçesi',
    whyInteresting:
      'Türkçede zincirleme isim tamlaması vardır: [Akköy Park] yer adı/tamlayan, [Çay Bahçesi] ise asıl mekândır.',
    whatToWatch: 'Bileşen 2\'de CYK dilbilgisi ağacının [[Akköy Park] [Çay Bahçesi]] gruplamasını görün.',
  },
  {
    id: 'typo-banka',
    title: 'Harf hatalı bozuk veriyi kurtarma',
    phrase: 'Türkiye İş Bsnkası',
    whyInteresting:
      'Gerçek harita verisinde yazım hataları çok sıktır ("Bsnkası"). Sistem klavye yakınlığıyla kökü onarıp ekleri çözmeye devam eder.',
    whatToWatch: 'Bileşen 1\'de otomatik yazım onarım rozetini izleyin.',
  },
  {
    id: 'soguk-dondurma',
    title: 'Çok anlamlılık: Tatlı mı, Sanayi mi?',
    phrase: 'Soğuk Hava Dondurma Tesisi',
    toggleLabel: '"Soğuk" olmadan dene → Hava Dondurma Tesisi',
    togglePhrase: 'Hava Dondurma Tesisi',
    whyInteresting:
      '"Dondurma" kelimesi hem yiyecek hem soğutma işlemidir. Sistem "Soğuk Hava" ve "Tesisi" bağlamıyla sanayi anlamını öne çıkarır.',
    whatToWatch: 'Bileşen 3\'te bağlamla nasıl Sanayi ve Üretim seçildiğini görün.',
  },
  {
    id: 'hasanin-yeri',
    title: 'Bilgi azken uydurmaz; menü gelince netleşir',
    phrase: "Hasan'ın Yeri",
    menu: '',
    toggleLabel: '+ Hamsi menüsü ekle ve tekrar gör',
    togglePhrase: "Hasan'ın Yeri",
    toggleMenu: 'Karadeniz tava hamsi, ızgara hamsi, hamsili pilav',
    whyInteresting:
      'Yalnızca "Hasan\'ın Yeri" dendiğinde sistem aşırı spesifik bir alt kategori uydurmaz (güvenli duruş). Menü bilgisi eklenince kanıtla "Hamsici"ye iner.',
    whatToWatch: 'Önce menüsüz, sonra "+ Hamsi menüsü ekle" düğmesine basıp karşılaştırın.',
  },
]

interface LearningDemoCase {
  id: string
  label: string
  description: string
  trainingPois: string[]
  unseenTestPoi: string
}

const LEARNING_DEMOS: LearningDemoCase[] = [
  {
    id: 'kumpir',
    label: 'Örnek 1 · Kumpir (Yeme & İçme)',
    description:
      'Ontolojide hiç kayıtlı olmayan "Kumpir" kavramını 3 farklı mekân adından çıkarıp "Restoranlar > Kumpirciler" kategorisi oluşturur.',
    trainingPois: [
      'Karadeniz Kumpircisi',
      'Sahil Kumpir Evi',
      'Kumpirci Mehmet Usta',
    ],
    unseenTestPoi: 'Boğaziçi Kumpir Evi',
  },
  {
    id: 'sogus',
    label: 'Örnek 2 · Söğüş (Eşgüdümlü Kardeş Aktarımı)',
    description:
      '"Söğüş ve Kokoreç Evi" ifadesindeki kardeş kavram "Kokoreç" üzerinden "Söğüş"ün Kebap ve Et Restoranları dalına ait olduğunu kendisi çıkarır.',
    trainingPois: [
      'İzmir Söğüşçüsü',
      'Kemeraltı Söğüş Salonu',
      'Söğüş ve Kokoreç Evi',
    ],
    unseenTestPoi: 'Alsancak Söğüşçüsü',
  },
  {
    id: 'seramik',
    label: 'Örnek 3 · Seramik (Yemek Dışı Sektör)',
    description:
      'Sistem sadece yemekle sınırlı değildir: Atölye/Galeri başları ve -çi ekinden zanaat/üretim alt kategorisi üretir.',
    trainingPois: [
      'Yıldız Seramik Atölyesi',
      'Anadolu Seramik Galerisi',
      'Seramikçi Ayşe',
    ],
    unseenTestPoi: 'İznik Seramik Atölyesi',
  },
]

function friendlyRoleLabel(role: string): string {
  const map: Record<string, string> = {
    COMPOUND_CONCEPT_HEAD: 'Asıl Mekân Türü (Bileşik)',
    CONCEPT_HEAD: 'Asıl Mekân Türü',
    TRANSPARENT_CONTAINER_HEAD: 'Taşıyıcı Mekân Başı',
    GOVERNING_DOMAIN_MODIFIER: 'Belirleyici Alan Sözcüğü',
    PROPER_ENTITY: 'Özel Ad / Marka',
    PROPER_ACRONYM: 'Kısaltma Adı',
    TITLED_PERSON: 'Ünvanlı Kişi Adı',
    LOCATION_QUALIFIER: 'Yer / Şehir Bilgisi',
    SUPPRESSED_POSSESSOR_MODIFIER: 'Bastırılan Özel Ad (Ana Tür Değil)',
    PEELED_LEGAL_SHELL: 'Şirket Kabuğu (Ayıklandı)',
    ADDRESS_HEAD: 'Adres Türü',
    UNRESOLVED: 'Özel Ad / Sözlük Dışı',
  }
  return map[role] ?? role
}

export function SystemShowcase({
  apiStatus,
  statusLabel,
  onNavigate,
}: SystemShowcaseProps) {
  // Interactive 3-component walkthrough state
  const [activeScenarioId, setActiveScenarioId] = useState<string>(GUIDED_SCENARIOS[0].id)
  const [phrase, setPhrase] = useState<string>(GUIDED_SCENARIOS[0].phrase)
  const [menu, setMenu] = useState<string>('')
  const [analysis, setAnalysis] = useState<PhraseAnalyzeResponse | null>(null)
  const [isParsing, setIsParsing] = useState(false)
  const [parseError, setParseError] = useState<string | null>(null)

  // Interactive Component 4 (Live Learning Closed-Loop) state
  const [demoCaseId, setDemoCaseId] = useState<string>(LEARNING_DEMOS[0].id)
  const [discoveredConcept, setDiscoveredConcept] =
    useState<InducedConceptCategoryProposal | null>(null)
  const [beforeLearning, setBeforeLearning] = useState<PhraseAnalyzeResponse | null>(null)
  const [afterLearning, setAfterLearning] = useState<PhraseAnalyzeResponse | null>(null)
  const [promotedConceptId, setPromotedConceptId] = useState<string | null>(null)
  const [learningBusy, setLearningBusy] = useState<'discover' | 'promote' | 'reset' | null>(null)
  const [learningError, setLearningError] = useState<string | null>(null)

  const activeScenario =
    GUIDED_SCENARIOS.find((s) => s.id === activeScenarioId) ?? null
  const activeDemo =
    LEARNING_DEMOS.find((d) => d.id === demoCaseId) ?? LEARNING_DEMOS[0]

  useEffect(() => {
    const trimmed = phrase.trim()
    if (!trimmed) {
      setAnalysis(null)
      return
    }
    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setIsParsing(true)
      setParseError(null)
      analyzeTurkishPhrase({ text: trimmed, menu }, controller.signal)
        .then((res) => {
          setAnalysis(res)
          setIsParsing(false)
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return
          setParseError(
            err instanceof Error ? err.message : 'Canlı çözümleme alınamadı.',
          )
          setIsParsing(false)
        })
    }, 150)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [phrase, menu])

  const selectScenario = (sc: GuidedScenario) => {
    setActiveScenarioId(sc.id)
    setPhrase(sc.phrase)
    setMenu(sc.menu ?? '')
  }

  const handleToggleScenarioVariant = () => {
    if (!activeScenario || !activeScenario.togglePhrase) return
    const isCurrentlyBase =
      phrase.trim() === activeScenario.phrase && menu.trim() === (activeScenario.menu ?? '')
    if (isCurrentlyBase) {
      setPhrase(activeScenario.togglePhrase)
      setMenu(activeScenario.toggleMenu ?? '')
    } else {
      setPhrase(activeScenario.phrase)
      setMenu(activeScenario.menu ?? '')
    }
  }

  const handleSwitchDemoCase = async (nextId: string) => {
    if (promotedConceptId) {
      try {
        await deleteCustomConcept(promotedConceptId)
      } catch {
        // Ignore cleanup errors
      }
      setPromotedConceptId(null)
    }
    setDemoCaseId(nextId)
    setDiscoveredConcept(null)
    setBeforeLearning(null)
    setAfterLearning(null)
    setLearningError(null)
  }

  const handleRunDiscoverDemo = async () => {
    setLearningBusy('discover')
    setLearningError(null)
    setAfterLearning(null)
    try {
      const [discRes, beforeRes] = await Promise.all([
        discoverCorpusPatterns({
          source: 'manual',
          pois: activeDemo.trainingPois,
          min_support: 2,
          include_known: true,
        }),
        analyzeTurkishPhrase({ text: activeDemo.unseenTestPoi }),
      ])
      const top = discRes.concept_paradigms[0] ?? null
      setDiscoveredConcept(top)
      setBeforeLearning(beforeRes)
      if (!top) {
        setLearningError('Bu örneklerden yeni kavram çıkarılamadı.')
      }
    } catch (err: unknown) {
      setLearningError(
        err instanceof Error ? err.message : 'Keşif sırasında hata oluştu.',
      )
    } finally {
      setLearningBusy(null)
    }
  }

  const handlePromoteAndTestDemo = async () => {
    if (!discoveredConcept) return
    setLearningBusy('promote')
    setLearningError(null)
    try {
      await promoteCustomConcept({
        concept_id: discoveredConcept.proposed_concept_id,
        label: discoveredConcept.proposed_category_label,
        parent_id: discoveredConcept.suggested_parent_id ?? 'services.business',
        keywords: discoveredConcept.suggested_keywords,
        agentive_stems: discoveredConcept.suggested_agentive_stems,
        sample_poi: activeDemo.unseenTestPoi,
      })
      setPromotedConceptId(discoveredConcept.proposed_concept_id)
      const afterRes = await analyzeTurkishPhrase({ text: activeDemo.unseenTestPoi })
      setAfterLearning(afterRes)
    } catch (err: unknown) {
      setLearningError(
        err instanceof Error ? err.message : 'Canlı öğretme sırasında hata oluştu.',
      )
    } finally {
      setLearningBusy(null)
    }
  }

  const handleResetDemo = async () => {
    setLearningBusy('reset')
    try {
      if (promotedConceptId) {
        await deleteCustomConcept(promotedConceptId)
      }
      setPromotedConceptId(null)
      setAfterLearning(null)
      setDiscoveredConcept(null)
      setBeforeLearning(null)
    } finally {
      setLearningBusy(null)
    }
  }

  const primaryBranch =
    analysis?.parse_branches.find((b) => b.is_primary_branch) ??
    analysis?.parse_branches[0] ??
    null
  const primaryAlt = analysis?.alternatives[0] ?? null
  const secondaryAlts = (analysis?.alternatives ?? []).slice(1, 3)

  return (
    <div className="tour-page">
      {/* Compact Plain-Turkish Hero */}
      <section className="tour-hero" aria-labelledby="tour-title">
        <div className="tour-hero-copy">
          <p className="eyebrow">TÜRKİYE MEKÂN TAKSONOMİSİ · ETKİLEŞİMLİ TANITIM</p>
          <h1 id="tour-title" className="tour-h1">
            Mekân adlarını dilbilgisiyle anlayan, veriden yeni kategoriler öğrenen sistem.
          </h1>
          <p className="tour-lead">
            Harita ve rehber verilerindeki Türkçe mekân adlarını (<em>ör. &ldquo;İş Bankası Müzesi&rdquo;</em>,{' '}
            <em>&ldquo;Akköy Park Çay Bahçesi&rdquo;</em>) sadece kelime eşleştirerek değil;{' '}
            <strong>ekleri çözerek, tamlamaları kurarak ve kanıtları tartarak</strong> sınıflandırır.
            Aşağıda tek tıkla deneyip her bileşenin ne ürettiğini canlı olarak görebilirsiniz.
          </p>
        </div>

        <div className="tour-hero-bar">
          <div className={`connection-card connection-card--${apiStatus}`} role="status">
            <span className="status-indicator" aria-hidden="true" />
            <span>{statusLabel}</span>
          </div>
          <button
            type="button"
            className="hero-cta"
            onClick={() => onNavigate('analyzer', { phrase, menu, analyzerMode: 'single' })}
          >
            Derin Çözümleyiciyi Aç →
          </button>
          <button
            type="button"
            className="tour-secondary-cta"
            onClick={() => onNavigate('analyzer', { analyzerMode: 'corpus' })}
          >
            AnythingPOI&apos;den Kavram Keşfet
          </button>
        </div>
      </section>

      {/* SECTION 1: Interactive 3-Component Live Pipeline Walkthrough */}
      <section className="tour-section" aria-label="Bileşen bileşen canlı çözümleme">
        <div className="tour-section-head">
          <div>
            <span className="tour-kicker">ETKİLEŞİMLİ DENEY 1 · ADIM ADIM ÇÖZÜMLEME</span>
            <h2>Bir mekân adı yazdığınızda sistemin bileşenleri sırayla ne üretir?</h2>
            <p className="tour-muted">
              Aşağıdaki hazır örneklerden birine tıklayın veya kutuya kendi istediğiniz bir
              Türkiye mekân adını yazın. Her kutu, sistemin gerçek bir bileşeninin o anki çıktısını gösterir.
            </p>
          </div>
        </div>

        {/* 6 Story Cards */}
        <div className="tour-scenario-grid">
          {GUIDED_SCENARIOS.map((sc) => {
            const isSelected = sc.id === activeScenarioId
            return (
              <button
                key={sc.id}
                type="button"
                className={`tour-scenario-card ${isSelected ? 'is-selected' : ''}`}
                onClick={() => selectScenario(sc)}
              >
                <span className="tour-scenario-phrase">{sc.phrase}</span>
                <strong className="tour-scenario-title">{sc.title}</strong>
                <span className="tour-scenario-why">{sc.whyInteresting}</span>
              </button>
            )
          })}
        </div>

        {/* Live Editable Input Bar */}
        <div className="tour-live-input-box">
          <div className="tour-input-row">
            <label className="tour-input-label" htmlFor="tour-phrase-input">
              Denemek istediğiniz mekân adı:
            </label>
            <input
              id="tour-phrase-input"
              type="text"
              className="tour-text-input"
              value={phrase}
              onChange={(e) => {
                setActiveScenarioId('')
                setPhrase(e.target.value)
              }}
              placeholder="Örn: Osman Halı Saha, Hamsici Hüseyin, Şişli Devlet Hastanesi..."
            />
            {activeScenario?.togglePhrase && (
              <button
                type="button"
                className="tour-toggle-btn"
                onClick={handleToggleScenarioVariant}
              >
                {phrase.trim() === activeScenario.phrase &&
                menu.trim() === (activeScenario.menu ?? '')
                  ? activeScenario.toggleLabel
                  : `← Geri dön: ${activeScenario.phrase}`}
              </button>
            )}
          </div>

          {menu.trim() && (
            <div className="tour-active-menu-pill">
              <span>
                <strong>Eklenen Menü Kanıtı:</strong> {menu}
              </span>
              <button
                type="button"
                className="tour-clear-menu"
                onClick={() => setMenu('')}
              >
                Menüyü Kaldır ✕
              </button>
            </div>
          )}

          {activeScenario && (
            <p className="tour-watch-hint">
              <strong>Neye dikkat etmeli?</strong> {activeScenario.whatToWatch}
            </p>
          )}
        </div>

        {parseError && (
          <div className="tour-error" role="alert">
            {parseError}
          </div>
        )}

        {/* 3 Connected Live Component Output Cards */}
        <div className="tour-pipeline-grid" aria-live="polite">
          {/* Component 1: Morphology & Typo Recovery */}
          <article className="tour-comp-card">
            <div className="tour-comp-head">
              <span className="tour-comp-num">BİLEŞEN 01</span>
              <h3>Kelime &amp; Ek Çözümleyici</h3>
              <p className="tour-comp-desc">
                Her kelimeyi Türkçe köküne ve eklerine ayırır; harf hatası varsa düzeltir.
              </p>
            </div>

            <div className="tour-comp-body">
              {isParsing && !analysis ? (
                <p className="tour-loading">Kelimeler çözümleniyor…</p>
              ) : analysis && analysis.token_layers.length > 0 ? (
                <ul className="tour-token-list">
                  {analysis.token_layers.map((tok) => {
                    const topHyp = tok.layer2_hypotheses[0]
                    return (
                      <li key={tok.token_index} className="tour-token-item">
                        <div className="tour-token-top">
                          <strong>{tok.raw_token}</strong>
                          <span className="tour-arrow">→</span>
                          <code>{topHyp ? topHyp.chain : 'Özel Ad / Kök Dışı'}</code>
                        </div>
                        <div className="tour-token-tags">
                          {tok.layer4_typo_corrected && (
                            <span className="tour-tag tour-tag--warn">
                              Yazım Hatası Onarıldı
                            </span>
                          )}
                          {topHyp?.sense_label && (
                            <span className="tour-tag tour-tag--soft">
                              {topHyp.sense_label}
                            </span>
                          )}
                        </div>
                      </li>
                    )
                  })}
                </ul>
              ) : (
                <p className="tour-empty">Çözümleme için bir ifade yazın.</p>
              )}
            </div>
          </article>

          {/* Component 2: Turkish Syntax & Compound Grouping */}
          <article className="tour-comp-card">
            <div className="tour-comp-head">
              <span className="tour-comp-num">BİLEŞEN 02</span>
              <h3>Tamlama &amp; Öbek Yapısı</h3>
              <p className="tour-comp-desc">
                Türkçe dilbilgisiyle özel adları, yer adlarını ve asıl mekân başını ayırır.
              </p>
            </div>

            <div className="tour-comp-body">
              {analysis && analysis.constituents.length > 0 ? (
                <>
                  <div className="tour-const-stack">
                    {(primaryBranch?.constituents ?? analysis.constituents).map((c) => {
                      const isHead =
                        c.constituent_role === 'COMPOUND_CONCEPT_HEAD' ||
                        c.constituent_role === 'CONCEPT_HEAD' ||
                        c.constituent_role === 'TRANSPARENT_CONTAINER_HEAD'
                      const isSuppressed =
                        c.constituent_role === 'SUPPRESSED_POSSESSOR_MODIFIER' ||
                        c.constituent_role === 'PEELED_LEGAL_SHELL'
                      return (
                        <div
                          key={`${c.start_token_index}-${c.end_token_index}-${c.constituent_role}`}
                          className={`tour-const-pill ${
                            isHead
                              ? 'tour-const-pill--head'
                              : isSuppressed
                                ? 'tour-const-pill--suppressed'
                                : ''
                          }`}
                        >
                          <strong>{c.raw_text}</strong>
                          <span>{friendlyRoleLabel(c.constituent_role)}</span>
                        </div>
                      )
                    })}
                  </div>

                  {primaryBranch?.tree_brackets && (
                    <div className="tour-tree-box">
                      <span className="tour-tree-caption">
                        Türkçe tamlama ağacı ({analysis.parse_branches.length} geçerli yapı):
                      </span>
                      <code className="tour-tree-code">{primaryBranch.tree_brackets}</code>
                      {primaryBranch.tamlayan_text && primaryBranch.tamlanan_text && (
                        <span className="tour-tamlama-note">
                          Tamlayan: <strong>{primaryBranch.tamlayan_text}</strong> · Tamlanan:{' '}
                          <strong>{primaryBranch.tamlanan_text}</strong>
                        </span>
                      )}
                    </div>
                  )}
                </>
              ) : (
                <p className="tour-empty">Öbek yapısı bekleniyor.</p>
              )}
            </div>
          </article>

          {/* Component 3: Evidence-Based Semantic Decision */}
          <article className="tour-comp-card tour-comp-card--result">
            <div className="tour-comp-head">
              <span className="tour-comp-num">BİLEŞEN 03</span>
              <h3>Anlam &amp; Kategori Kararı</h3>
              <p className="tour-comp-desc">
                Kanıtları tartıp en güvenli kategori yolunu seçer; belirsizse uydurmaz.
              </p>
            </div>

            <div className="tour-comp-body">
              {analysis ? (
                <>
                  <div className="tour-decision-box">
                    {analysis.interpretation.primary_category_path.length > 0 ? (
                      <div className="tour-breadcrumb">
                        {analysis.interpretation.primary_category_path.map((step, idx) => (
                          <span key={`${step}-${idx}`} className="tour-crumb">
                            {idx > 0 && <span className="tour-crumb-sep">›</span>}
                            <strong>{step}</strong>
                          </span>
                        ))}
                      </div>
                    ) : (
                      <div className="tour-abstain-badge">
                        Yeterli kanıt yok — sistem tahmin uydurmadı (Çekinildi)
                      </div>
                    )}

                    {analysis.interpretation.primary_confidence !== null && (
                      <div className="tour-conf-row">
                        <span>Karar Güveni</span>
                        <div className="tour-conf-bar">
                          <div
                            className="tour-conf-fill"
                            style={{
                              width: `${Math.round(
                                analysis.interpretation.primary_confidence * 100,
                              )}%`,
                            }}
                          />
                        </div>
                        <strong>
                          %{Math.round(analysis.interpretation.primary_confidence * 100)}
                        </strong>
                      </div>
                    )}

                    <p className="tour-meaning">{analysis.interpretation.holistic_meaning}</p>
                  </div>

                  {primaryAlt && primaryAlt.evidence.length > 0 && (
                    <div className="tour-ev-mini">
                      <span className="tour-ev-title">Bu karara götüren başlıca kanıtlar:</span>
                      <ul>
                        {primaryAlt.evidence.slice(0, 3).map((ev, i) => (
                          <li key={`${ev.concept_id}-${i}`}>
                            <code>{ev.matched_text}</code> — {ev.reason}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {secondaryAlts.length > 0 && (
                    <div className="tour-alt-mini">
                      <span className="tour-ev-title">Değerlendirilen / elenen diğer adaylar:</span>
                      {secondaryAlts.map((alt) => (
                        <div key={`${alt.category_id}-${alt.rank}`} className="tour-alt-line">
                          <span className="tour-tag tour-tag--soft">{alt.status_label}</span>
                          <span>{alt.category_path.join(' › ')}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  <button
                    type="button"
                    className="tour-deep-link"
                    onClick={() =>
                      onNavigate('analyzer', { phrase, menu, analyzerMode: 'single' })
                    }
                  >
                    Bu ifadenin tüm katman detaylarını incele →
                  </button>
                </>
              ) : (
                <p className="tour-empty">Karar bekleniyor.</p>
              )}
            </div>
          </article>
        </div>
      </section>

      {/* SECTION 2: Interactive Component 4 — Closed-Loop Concept Learning Demo */}
      <section className="tour-section tour-learning-section" aria-label="Canlı öğrenme demosu">
        <div className="tour-section-head">
          <div>
            <span className="tour-kicker">ETKİLEŞİMLİ DENEY 2 · BİLEŞEN 04 (VERİDEN ÖĞRENME)</span>
            <h2>Sistem daha önce hiç bilmediği bir mekân türünü veriden nasıl öğrenir?</h2>
            <p className="tour-muted">
              Türkiye&apos;ye özgü her kavramı elle kodlamak mümkün değildir. Sistem farklı
              işletme adlarındaki ortak ekleri (<code>-ci/-cı</code>) ve tamlamaları birleştirerek{' '}
              <strong>yeni kategori önerisi üretir</strong> ve uzman onayıyla anında öğrenir.
              Aşağıda 3 adımda canlı olarak deneyin:
            </p>
          </div>
        </div>

        <div className="tour-demo-tabs" role="tablist" aria-label="Öğrenme senaryosu">
          {LEARNING_DEMOS.map((d) => (
            <button
              key={d.id}
              type="button"
              role="tab"
              aria-selected={d.id === demoCaseId}
              className={`tour-demo-tab ${d.id === demoCaseId ? 'is-active' : ''}`}
              onClick={() => handleSwitchDemoCase(d.id)}
            >
              {d.label}
            </button>
          ))}
        </div>

        <p className="tour-demo-desc">{activeDemo.description}</p>

        <div className="tour-learning-steps">
          {/* Step 1 */}
          <div className="tour-step-box">
            <span className="tour-step-badge">ADIM 1 · HAM VERİ</span>
            <h4>Sisteme 3 ham mekân adı verilir</h4>
            <ul className="tour-raw-list">
              {activeDemo.trainingPois.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
            <p className="tour-step-foot">
              Test için kenarda tutulan görülmemiş mekân:{' '}
              <strong>&ldquo;{activeDemo.unseenTestPoi}&rdquo;</strong>
            </p>
            <button
              type="button"
              className="hero-cta tour-step-btn"
              disabled={learningBusy !== null}
              onClick={handleRunDiscoverDemo}
            >
              {learningBusy === 'discover'
                ? 'Kavram Keşfediliyor…'
                : '1. Veriden Kavramı Keşfet'}
            </button>
          </div>

          {/* Step 2 */}
          <div className={`tour-step-box ${discoveredConcept ? 'is-ready' : ''}`}>
            <span className="tour-step-badge">ADIM 2 · OTOMATİK KEŞİF</span>
            <h4>Sistem ne buldu?</h4>
            {discoveredConcept ? (
              <>
                <div className="tour-discovery-hit">
                  <span className="tour-tag tour-tag--accent">
                    {discoveredConcept.taxonomy_action_label_tr}
                  </span>
                  <div className="tour-discovery-path">
                    {discoveredConcept.suggested_parent_label
                      ? `${discoveredConcept.suggested_parent_label} › `
                      : ''}
                    <strong>{discoveredConcept.proposed_category_label}</strong>
                  </div>
                </div>
                <p className="tour-step-text">{discoveredConcept.knowledge_summary}</p>
                <p className="tour-step-gran">
                  <strong>Neden bu düzey?</strong> {discoveredConcept.granularity_rationale}
                </p>
                <button
                  type="button"
                  className="hero-cta tour-step-btn"
                  disabled={learningBusy !== null || promotedConceptId !== null}
                  onClick={handlePromoteAndTestDemo}
                >
                  {learningBusy === 'promote'
                    ? 'Öğretiliyor ve Test Ediliyor…'
                    : promotedConceptId
                      ? '✓ Canlı Ontolojiye Eklendi'
                      : `2. Onayla ve "${activeDemo.unseenTestPoi}" ile Test Et`}
                </button>
              </>
            ) : (
              <p className="tour-step-placeholder">
                Soldaki <strong>&ldquo;1. Veriden Kavramı Keşfet&rdquo;</strong> düğmesine basın;
                sistem 3 işletme adındaki ek ve tamlamaları birleştirip temel kavramı çıkaracak.
              </p>
            )}
          </div>

          {/* Step 3 */}
          <div className={`tour-step-box ${afterLearning ? 'is-success' : ''}`}>
            <span className="tour-step-badge">ADIM 3 · ÖNCE / SONRA ETKİSİ</span>
            <h4>Görülmemiş yeni mekânda sonuç</h4>
            {beforeLearning ? (
              <div className="tour-compare-stack">
                <div className="tour-compare-card tour-compare-card--before">
                  <span className="tour-compare-label">ÖNCE (Öğrenmeden önce)</span>
                  <strong>{activeDemo.unseenTestPoi}</strong>
                  <span>
                    {beforeLearning.interpretation.primary_category_path.length > 0
                      ? beforeLearning.interpretation.primary_category_path.join(' › ')
                      : 'Bilmediği için çekindi (Kategori yok)'}
                  </span>
                </div>

                {afterLearning ? (
                  <div className="tour-compare-card tour-compare-card--after">
                    <span className="tour-compare-label">SONRA (Onaylanıp öğrenildikten sonra)</span>
                    <strong>{activeDemo.unseenTestPoi}</strong>
                    <span>
                      {afterLearning.interpretation.primary_category_path.join(' › ')}
                    </span>
                  </div>
                ) : (
                  <p className="tour-step-placeholder">
                    Ortadaki <strong>&ldquo;2. Onayla ve Test Et&rdquo;</strong> düğmesine basarak
                    yeni öğrenilen kategorinin görülmemiş mekândaki etkisini anında görün.
                  </p>
                )}
              </div>
            ) : (
              <p className="tour-step-placeholder">
                Adım 1 ve 2 tamamlandığında, sistemin hiç görmediği{' '}
                <strong>&ldquo;{activeDemo.unseenTestPoi}&rdquo;</strong> kaydında öğrenme öncesi
                ve sonrası farkı burada görünecek.
              </p>
            )}

            {promotedConceptId && (
              <div className="tour-step-actions">
                <button
                  type="button"
                  className="tour-deep-link"
                  onClick={() =>
                    onNavigate('analyzer', {
                      phrase: activeDemo.unseenTestPoi,
                      analyzerMode: 'single',
                    })
                  }
                >
                  Çözümleyicide Gör →
                </button>
                <button
                  type="button"
                  className="tour-reset-btn"
                  disabled={learningBusy !== null}
                  onClick={handleResetDemo}
                >
                  Demoyu Sıfırla
                </button>
              </div>
            )}
          </div>
        </div>

        {learningError && (
          <div className="tour-error" role="alert">
            {learningError}
          </div>
        )}
      </section>

      {/* SECTION 3: Guide to Deep Workbenches */}
      <section className="tour-section" aria-label="Çalışma alanları rehberi">
        <div className="tour-section-head">
          <div>
            <span className="tour-kicker">DERİN İNCELEME ARAÇLARI</span>
            <h2>Daha yakından incelemek için 4 çalışma alanı</h2>
          </div>
        </div>

        <div className="tour-pages-grid">
          <article className="tour-page-card">
            <span className="tour-comp-num">ARAÇ 01 · YENİ</span>
            <h3>Modüler Bileşen Atölyesi</h3>
            <p>
              Morfoloji (λ parametresi &amp; yazım onarımı), ikili CYK tamlama ağacı, Katman-3
              ablasyonu, Noisy-OR karar inişi ve keşif güvenlik kapılarını{' '}
              <strong>tek tek ve bağımsız olarak</strong> deneyin.
            </p>
            <button
              type="button"
              className="tour-deep-link"
              onClick={() => onNavigate('components', { workbenchModule: 'morphology' })}
            >
              Bileşen Atölyesini Aç →
            </button>
          </article>

          <article className="tour-page-card">
            <span className="tour-comp-num">ARAÇ 02</span>
            <h3>Metin Çözümleyici &amp; Kavram Keşfi</h3>
            <p>
              Tek bir mekân adının tüm morfoloji katmanlarını ve CYK tamlama ağaçlarını görün;
              veya <strong>AnythingPOI Turkey</strong> veri setinden yüzlerce gerçek mekân çekip
              yeni kavramlar keşfederek canlı ontolojiye ekleyin.
            </p>
            <button
              type="button"
              className="tour-deep-link"
              onClick={() => onNavigate('analyzer', { phrase, menu, analyzerMode: 'single' })}
            >
              Metin Çözümleyiciye Git →
            </button>
          </article>

          <article className="tour-page-card">
            <span className="tour-comp-num">ARAÇ 03</span>
            <h3>Pipeline Deney Stüdyosu</h3>
            <p>
              Farklı sınıflandırma yöntemlerini (N-gram, Morfoloji, Hibrit Motor) aynı AnythingPOI
              Turkey veri dilimi üzerinde adım adım yarıştırın, kapsama ve ağaç kalitesi
              metriklerini karşılaştırın.
            </p>
            <button
              type="button"
              className="tour-deep-link"
              onClick={() => onNavigate('lab')}
            >
              Deney Stüdyosuna Git →
            </button>
          </article>

          <article className="tour-page-card">
            <span className="tour-comp-num">ARAÇ 04</span>
            <h3>Uzman &amp; Kalibrasyon</h3>
            <p>
              Türkiye çekirdek kategori ağacını inceleyin, güven eşiklerini ve kanıt kalibrasyonunu
              ayarlayarak sistemin çekinme/derinleşme dengesini gözlemleyin.
            </p>
            <button
              type="button"
              className="tour-deep-link"
              onClick={() => onNavigate('calibration')}
            >
              Uzman Paneline Git →
            </button>
          </article>
        </div>
      </section>
    </div>
  )
}
