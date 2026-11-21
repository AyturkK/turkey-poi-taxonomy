import { useEffect, useState } from 'react'
import {
  type AnythingPOICatalogInfo,
  type CorpusDiscoveryResponse,
  type CorpusDiscoverySource,
  type CustomConceptPayload,
  type CustomConceptsState,
  type DistributionalPatternProposal,
  type InducedConceptCategoryProposal,
  type PatternDiscoveryRole,
  discoverCorpusPatterns,
  fetchAnythingPOICatalog,
} from '../api/analyzer'

interface AnythingPOIPreset {
  id: string
  label: string
  description: string
  partitions: string[]
  perPartition: number
  maxPois: number
  minSupport: number
  seed: number
}

const ANYTHINGPOI_PRESETS: AnythingPOIPreset[] = [
  {
    id: 'ap-food',
    label: 'Yeme-İçme (200 POI)',
    description: 'Food_and_Beverage bölümünden 200 gerçek Türkiye POI kaydı',
    partitions: ['Food_and_Beverage'],
    perPartition: 200,
    maxPois: 200,
    minSupport: 2,
    seed: 42,
  },
  {
    id: 'ap-retail-services',
    label: 'Perakende & Hizmetler (240 POI)',
    description: 'Retail ve Services bölümlerinden 120’şer gerçek POI',
    partitions: ['Retail', 'Services'],
    perPartition: 120,
    maxPois: 240,
    minSupport: 2,
    seed: 42,
  },
  {
    id: 'ap-balanced-turkey',
    label: 'Dengeli Türkiye (18 Bölüm · 360 POI)',
    description: 'Tüm 18 AnythingPOI Turkey bölümünden 20’şer dengeli örneklem',
    partitions: [],
    perPartition: 20,
    maxPois: 360,
    minSupport: 2,
    seed: 42,
  },
  {
    id: 'ap-culture-sports-parks',
    label: 'Kültür, Spor & Parklar (240 POI)',
    description: 'Culture_and_History, Sports_and_Fitness ve Parks_and_Nature bölümleri',
    partitions: ['Culture_and_History', 'Sports_and_Fitness', 'Parks_and_Nature'],
    perPartition: 80,
    maxPois: 240,
    minSupport: 2,
    seed: 42,
  },
]

interface CorpusPreset {
  id: string
  label: string
  description: string
  lines: string[]
}

const CORPUS_PRESETS: CorpusPreset[] = [
  {
    id: 'concept-induction',
    label: 'Kavram & Kategori İndüksiyonu (Çok-Alanlı)',
    description:
      'Döner, Kumpir, Söğüş, Seramik, Perde, Lastik — farklı ek ve tamlamalardan temel kavram + alt kategori çıkarımı',
    lines: [
      'Antik Yalıkatı Dönercisi',
      'Çarşı Döner Restoran',
      'Gündoğdu Döner ve İskender Salonu',
      'Dönerci Ahmet',
      'Karadeniz Kumpircisi',
      'Sahil Kumpir Evi',
      'Kumpirci Mehmet Usta',
      'İzmir Söğüşçüsü',
      'Kemeraltı Söğüş Salonu',
      'Söğüş ve Kokoreç Evi',
      'Yıldız Seramik Atölyesi',
      'Anadolu Seramik Galerisi',
      'Seramikçi Ayşe',
      'Marmara Perdecisi',
      'Ege Perde ve Tül Mağazası',
      'Perdeci Hasan',
      'Kardeşler Lastikçisi',
      'Otoyol Lastik ve Jant Servisi',
      'Lastikçi Ali Usta',
    ],
  },
  {
    id: 'mixed',
    label: 'Karma Örnek Korpus',
    description: 'Mekân kavramları + faaliyet kalıbı + özel ad adayları (sözlük freni dahil)',
    lines: [
      'Soğuk Hava Dondurma Tesisi',
      'Soğuk Hava Dondurma Hizmetleri',
      'Soğuk Ticari Hizmetler',
      'Güzelyalı Çay Ocağı',
      'Esnaf Çay Ocağı',
      'Forum 5 Boyutlu Sinema',
      'Optimum 5 Boyutlu Sinema',
      'Çaykur Çiftlik Fabrikası',
      'Çaykur Çay Fabrikası',
      'Hava Dondurma Tesisi',
      'Akdeniz Dondurma Tesisi',
      'Maraş Dondurma Tesisi',
    ],
  },
  {
    id: 'soguk-only',
    label: 'Sadece Soğuk Hava Kalıbı',
    description: '"Soğuk Ticari Hizmetler" yokken "Soğuk" elenir, "Soğuk Hava Dondurma" kalır',
    lines: [
      'Soğuk Hava Dondurma Tesisi',
      'Soğuk Hava Dondurma Hizmetleri',
    ],
  },
  {
    id: 'turkey-concepts',
    label: 'Türkiye Mekân Kavramları',
    description: 'Çay ocağı, 5 boyutlu sinema, pilates stüdyosu, futbol sahası',
    lines: [
      'Güzelyalı Çay Ocağı',
      'Esnaf Çay Ocağı',
      'Forum 5 Boyutlu Sinema',
      'Optimum 5 Boyutlu Sinema',
      'Kadıköy Pilates Stüdyosu',
      'Moda Pilates Studyosu',
      'Çankaya Futbol Sahası',
      'Gölbaşı Futbol Sahası',
    ],
  },
]

const ROLE_ORDER: PatternDiscoveryRole[] = [
  'venue_concept',
  'domain_modifier_pattern',
  'proper_entity_candidate',
]

const ROLE_SECTION_META: Record<
  PatternDiscoveryRole,
  { title: string; subtitle: string; badgeClass: string }
> = {
  venue_concept: {
    title: 'Mekân / Kavram Örüntüleri (Sağ Tamlanan)',
    subtitle:
      'Birden fazla farklı sol bağlamın sağında düzenli tekrarlayan mekân ve hizmet kavramları (Sol Erişim Çeşitliliği ≥ 2).',
    badgeClass: 'ana-disc-badge--venue',
  },
  domain_modifier_pattern: {
    title: 'Faaliyet / Alan Tamlayan Kalıpları (Sol Çok-Sözcüklü)',
    subtitle:
      'Sözlükte yer alan ortak kelimelerden oluşup farklı sağ başların solunda tekrarlayan faaliyet kalıpları (Sağ Erişim Çeşitliliği ≥ 2).',
    badgeClass: 'ana-disc-badge--modifier',
  },
  proper_entity_candidate: {
    title: 'Özel Ad / Marka Adayları (Sol Önek · Uzman İncelemeli)',
    subtitle:
      'Farklı sağ devamların solunda tekrarlayan kurum/marka adayları. Yaygın Türkçe sözlük kelimeleri düşük güvenle ve uyarı etiketiyle sunulur.',
    badgeClass: 'ana-disc-badge--entity',
  },
}

interface CorpusPatternDiscoveryPanelProps {
  onInspectPhrase: (phrase: string) => void
  customConceptsState: CustomConceptsState | null
  ontologyVersion: number
  promotingId: string | null
  onPromoteConcept: (payload: CustomConceptPayload) => Promise<void>
  onRemoveConcept: (conceptId: string) => Promise<void>
}

export function CorpusPatternDiscoveryPanel({
  onInspectPhrase,
  customConceptsState,
  ontologyVersion,
  promotingId,
  onPromoteConcept,
  onRemoveConcept,
}: CorpusPatternDiscoveryPanelProps) {
  const [source, setSource] = useState<CorpusDiscoverySource>('manual')
  const [corpusText, setCorpusText] = useState(CORPUS_PRESETS[0].lines.join('\n'))
  const [minSupport, setMinSupport] = useState(2)
  const [includeKnown, setIncludeKnown] = useState(true)
  const [parentOverrides, setParentOverrides] = useState<Record<string, string>>({})

  // AnythingPOI Turkey state
  const [catalog, setCatalog] = useState<AnythingPOICatalogInfo | null>(null)
  const [catalogLoading, setCatalogLoading] = useState(false)
  const [selectedPartitions, setSelectedPartitions] = useState<string[]>([
    'Food_and_Beverage',
  ])
  const [perPartition, setPerPartition] = useState(150)
  const [maxPois, setMaxPois] = useState(300)
  const [seed, setSeed] = useState(42)
  const [runNonce, setRunNonce] = useState(0)

  const [result, setResult] = useState<CorpusDiscoveryResponse | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [expertDecisions, setExpertDecisions] = useState<
    Record<string, 'approved' | 'rejected'>
  >({})

  // Fetch AnythingPOI Turkey partition catalog once when user switches to dataset mode
  useEffect(() => {
    if (source !== 'anythingpoi' || catalog !== null) return
    const controller = new AbortController()
    setCatalogLoading(true)
    fetchAnythingPOICatalog(controller.signal)
      .then((info) => {
        setCatalog(info)
        setCatalogLoading(false)
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setError(
          err instanceof Error
            ? err.message
            : 'AnythingPOI Turkey katalog bilgisi alınamadı.',
        )
        setCatalogLoading(false)
      })
    return () => controller.abort()
  }, [source, catalog])

  // Manual mode: live debounced discovery as user edits text
  useEffect(() => {
    if (source !== 'manual') return
    const lines = corpusText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean)
    if (lines.length < minSupport) {
      setResult(null)
      setError(null)
      setIsLoading(false)
      return
    }

    const controller = new AbortController()
    const timer = window.setTimeout(() => {
      setIsLoading(true)
      setError(null)
      discoverCorpusPatterns(
        {
          source: 'manual',
          pois: lines,
          min_support: minSupport,
          include_known: includeKnown,
        },
        controller.signal,
      )
        .then((data) => {
          setResult(data)
          setIsLoading(false)
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === 'AbortError') return
          setError(
            err instanceof Error
              ? err.message
              : 'Örüntü keşfi sırasında beklenmedik bir hata oluştu.',
          )
          setIsLoading(false)
        })
    }, 180)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [source, corpusText, minSupport, includeKnown, ontologyVersion])

  // AnythingPOI mode: runs when switching to anythingpoi, applying a preset, or clicking "Keşfet"
  useEffect(() => {
    if (source !== 'anythingpoi') return
    const controller = new AbortController()
    setIsLoading(true)
    setError(null)
    discoverCorpusPatterns(
      {
        source: 'anythingpoi',
        partitions: selectedPartitions,
        per_partition: perPartition,
        max_pois: maxPois,
        seed,
        min_support: minSupport,
        include_known: includeKnown,
      },
      controller.signal,
    )
      .then((data) => {
        setResult(data)
        setIsLoading(false)
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') return
        setError(
          err instanceof Error
            ? err.message
            : 'AnythingPOI Turkey verisinden keşif sırasında hata oluştu.',
        )
        setIsLoading(false)
      })
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, minSupport, includeKnown, runNonce, ontologyVersion])

  const togglePartition = (part: string) => {
    setSelectedPartitions((prev) =>
      prev.includes(part) ? prev.filter((p) => p !== part) : [...prev, part],
    )
  }

  const applyAnythingPOIPreset = (preset: AnythingPOIPreset) => {
    setSelectedPartitions(preset.partitions)
    setPerPartition(preset.perPartition)
    setMaxPois(preset.maxPois)
    setMinSupport(preset.minSupport)
    setSeed(preset.seed)
    setExpertDecisions({})
    setRunNonce((n) => n + 1)
  }

  const copySampleToManual = () => {
    if (!result || result.sample_poi_names.length === 0) return
    setCorpusText(result.sample_poi_names.join('\n'))
    setSource('manual')
    setExpertDecisions({})
  }

  const toggleDecision = (key: string, decision: 'approved' | 'rejected') => {
    setExpertDecisions((prev) => {
      if (prev[key] === decision) {
        const next = { ...prev }
        delete next[key]
        return next
      }
      return { ...prev, [key]: decision }
    })
  }

  const groupedByRole: Record<PatternDiscoveryRole, DistributionalPatternProposal[]> = {
    venue_concept: [],
    domain_modifier_pattern: [],
    proper_entity_candidate: [],
  }
  for (const prop of result?.proposals ?? []) {
    groupedByRole[prop.role].push(prop)
  }

  const conceptParadigms: InducedConceptCategoryProposal[] =
    result?.concept_paradigms ?? []
  const totalProposalsCount =
    conceptParadigms.length + (result?.proposals.length ?? 0)
  const approvedCount = Object.values(expertDecisions).filter((v) => v === 'approved').length
  const rejectedCount = Object.values(expertDecisions).filter((v) => v === 'rejected').length

  return (
    <div className="ana-results-stack">
      <section className="ana-card ana-input-card" aria-label="Korpus girişi">
        <div className="ana-card-head">
          <div>
            <h3>Korpus Üzerinden Kavram İndüksiyonu &amp; CYK Örüntü Keşfi</h3>
            <p className="ana-muted">
              İster kendi POI listenizi elle yazın, ister{' '}
              <strong>AnythingPOI Turkey</strong> veri setinden doğrudan bölüm seçip örneklem
              çekin; sistem farklı ekleri (<code>-ci/-cı</code>), odaklı mekân tamlamalarını ve
              eşgüdümlü yapıları (<code>X ve Y</code>) tek bir temel kavramda birleştirerek alt
              kategori ve örüntü önerileri üretir.
            </p>
          </div>
          {result && (
            <div className="ana-live-meta">
              <span className="ana-status-pill ana-status--resolved">
                {isLoading
                  ? 'Keşfediliyor…'
                  : `${result.poi_count} POI · ${conceptParadigms.length} Kavram · ${result.proposals.length} Örüntü`}
              </span>
              <span className="ana-latency">{result.elapsed_ms.toFixed(1)} ms</span>
            </div>
          )}
        </div>

        <div className="ana-source-toggle" role="tablist" aria-label="Veri kaynağı seçimi">
          <button
            type="button"
            role="tab"
            aria-selected={source === 'manual'}
            className={`ana-source-btn ${source === 'manual' ? 'is-active' : ''}`}
            onClick={() => setSource('manual')}
          >
            Elle Metin Girişi
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={source === 'anythingpoi'}
            className={`ana-source-btn ${source === 'anythingpoi' ? 'is-active' : ''}`}
            onClick={() => setSource('anythingpoi')}
          >
            AnythingPOI Turkey Veri Seti
          </button>
        </div>

        {source === 'manual' ? (
          <>
            <textarea
              className="ana-corpus-textarea"
              rows={8}
              value={corpusText}
              onChange={(e) => setCorpusText(e.target.value)}
              placeholder="Her satıra bir POI adı yazın…"
              aria-label="Keşif yapılacak POI listesi"
            />

            <div className="ana-presets">
              <span className="ana-presets-label">Hazır elle test senaryoları:</span>
              <div className="ana-preset-chips">
                {CORPUS_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className="ana-preset-chip"
                    title={preset.description}
                    onClick={() => {
                      setCorpusText(preset.lines.join('\n'))
                      setExpertDecisions({})
                    }}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>
          </>
        ) : (
          <div className="ana-ap-box">
            <div className="ana-ap-header">
              <span className="ana-ap-status">
                {catalogLoading
                  ? 'AnythingPOI Turkey arşivi taranıyor…'
                  : catalog?.archive_available
                    ? `Arşiv hazır: ${catalog.archive_name} (${catalog.partitions.length} bölüm)`
                    : 'Arşiv bulunamadı — yerleşik örnek veri seti kullanılacak'}
              </span>
              <div className="ana-ap-quick-actions">
                <button
                  type="button"
                  className="ana-mini-btn"
                  onClick={() => setSelectedPartitions([])}
                  title="Hiçbiri seçili değilken tüm 18 bölümden dengeli örneklem alınır"
                >
                  Tüm Bölümler (Dengeli)
                </button>
                {result && result.sample_poi_names.length > 0 && (
                  <button
                    type="button"
                    className="ana-mini-btn"
                    onClick={copySampleToManual}
                    title="Çekilen örnek POI adlarını elle düzenlemek üzere metin alanına kopyala"
                  >
                    Örneklemi Elle Giriş&apos;e Kopyala
                  </button>
                )}
              </div>
            </div>

            <div className="ana-presets">
              <span className="ana-presets-label">Hızlı AnythingPOI senaryoları:</span>
              <div className="ana-preset-chips">
                {ANYTHINGPOI_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className="ana-preset-chip"
                    title={preset.description}
                    onClick={() => applyAnythingPOIPreset(preset)}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            {catalog && catalog.partitions.length > 0 && (
              <div className="ana-ap-partitions">
                <span className="ana-presets-label">
                  Bölüm seçimi{' '}
                  <em>
                    (
                    {selectedPartitions.length === 0
                      ? 'Tüm 18 bölüm seçili'
                      : `${selectedPartitions.length} bölüm seçili`}
                    )
                  </em>
                  :
                </span>
                <div className="ana-partition-chips">
                  {catalog.partitions.map((part) => {
                    const active = selectedPartitions.includes(part)
                    return (
                      <button
                        key={part}
                        type="button"
                        className={`ana-partition-chip ${active ? 'is-selected' : ''}`}
                        onClick={() => togglePartition(part)}
                      >
                        {part.replaceAll('_', ' ')}
                      </button>
                    )
                  })}
                </div>
              </div>
            )}

            <div className="ana-ap-controls">
              <label className="ana-inline-control">
                <span>Bölüm Başına POI:</span>
                <select
                  value={perPartition}
                  onChange={(e) => setPerPartition(Number(e.target.value))}
                >
                  <option value={20}>20</option>
                  <option value={50}>50</option>
                  <option value={100}>100</option>
                  <option value={150}>150</option>
                  <option value={250}>250</option>
                </select>
              </label>

              <label className="ana-inline-control">
                <span>Maks. Toplam POI:</span>
                <select
                  value={maxPois}
                  onChange={(e) => setMaxPois(Number(e.target.value))}
                >
                  <option value={120}>120 POI</option>
                  <option value={200}>200 POI</option>
                  <option value={300}>300 POI</option>
                  <option value={500}>500 POI</option>
                  <option value={800}>800 POI</option>
                </select>
              </label>

              <label className="ana-inline-control">
                <span>Seed:</span>
                <input
                  type="number"
                  className="ana-seed-input"
                  min={0}
                  max={999999}
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 0)}
                />
              </label>

              <button
                type="button"
                className="ana-run-ap-btn"
                disabled={isLoading}
                onClick={() => {
                  setExpertDecisions({})
                  setRunNonce((n) => n + 1)
                }}
              >
                {isLoading ? 'AnythingPOI Taranıyor…' : "AnythingPOI'den Keşfet"}
              </button>
            </div>

            {result &&
              result.source === 'anythingpoi' &&
              result.sample_poi_names.length > 0 && (
                <div className="ana-ap-preview">
                  <span className="ana-disc-ctx-label">
                    Örneklemden ilk {Math.min(12, result.sample_poi_names.length)} POI (
                    toplam {result.poi_count} POI tarandı):
                  </span>
                  <div className="ana-disc-chips">
                    {result.sample_poi_names.slice(0, 12).map((name) => (
                      <button
                        key={name}
                        type="button"
                        className="ana-sample-link"
                        title="Tekli CYK çözümleyicide incele"
                        onClick={() => onInspectPhrase(name)}
                      >
                        {name} ↗
                      </button>
                    ))}
                  </div>
                </div>
              )}
          </div>
        )}

        <div className="ana-toolbar-row">
          <label className="ana-inline-control">
            <span>Min. Destek:</span>
            <select
              value={minSupport}
              onChange={(e) => setMinSupport(Number(e.target.value))}
            >
              <option value={2}>2 POI</option>
              <option value={3}>3 POI</option>
              <option value={4}>4 POI</option>
              <option value={5}>5 POI</option>
              <option value={8}>8 POI</option>
            </select>
          </label>

          <label className="ana-inline-check">
            <input
              type="checkbox"
              checked={includeKnown}
              onChange={(e) => setIncludeKnown(e.target.checked)}
            />
            <span>Ontolojide bilinen kavramları da göster</span>
          </label>

          {(approvedCount > 0 || rejectedCount > 0) && (
            <span className="ana-review-summary">
              Uzman Kararı: <strong>{approvedCount} Onaylı</strong> ·{' '}
              <strong>{rejectedCount} Reddedilen</strong>
            </span>
          )}
        </div>
      </section>

      {error && (
        <div className="ana-alert ana-alert--error" role="alert">
          {error}
        </div>
      )}

      {result && totalProposalsCount === 0 ? (
        <section className="ana-card ana-empty-state">
          <p>
            Minimum destek ({minSupport} POI) ve örüntü çeşitliliği koşulunu sağlayan
            kavram veya tekrarlı örüntü bulunamadı.
          </p>
        </section>
      ) : (
        <>
          {conceptParadigms.length > 0 && (
            <section
              className="ana-card"
              aria-label="Çekirdek Kavram ve Kategori İndüksiyonu"
            >
              <div className="ana-card-head">
                <div>
                  <h3>
                    Çekirdek Kavram &amp; Kategori İndüksiyonu ({conceptParadigms.length})
                  </h3>
                  <p className="ana-muted">
                    Farklı ekler (<code>-ci/-cı</code>), odaklı mekân tamlamaları ve eşgüdümlü
                    tamlamalardan (<code>X ve Y</code>) tek bir temel kavram çıkarılır; aşırı
                    spesifik işletme adları ve aşırı genel üst başlar ayıklanarak kategori önerisi
                    üretilir.
                  </p>
                </div>
              </div>

              <div className="ana-disc-list">
                {conceptParadigms.map((cp) => {
                  const decisionKey = `concept:${cp.concept_lemma}`
                  const decision = expertDecisions[decisionKey]
                  const isNewSubcat = cp.taxonomy_action === 'create_new_subcategory'
                  return (
                    <article
                      key={decisionKey}
                      className={`ana-disc-card ana-concept-card ${
                        isNewSubcat ? 'ana-concept-card--new' : ''
                      } ${decision ? `ana-disc-card--${decision}` : ''}`}
                    >
                      <div className="ana-disc-top">
                        <div className="ana-branch-title-group">
                          <span
                            className={`ana-disc-badge ${
                              isNewSubcat
                                ? 'ana-disc-badge--newcat'
                                : 'ana-disc-badge--venue'
                            }`}
                          >
                            {cp.taxonomy_action_label_tr}
                          </span>
                          <strong className="ana-disc-label">
                            {cp.canonical_concept_label}
                          </strong>
                          <span className="ana-concept-path">
                            {cp.suggested_parent_label
                              ? `${cp.suggested_parent_label} → `
                              : ''}
                            <strong>{cp.proposed_category_label}</strong>
                          </span>
                        </div>

                        <div className="ana-branch-scores">
                          <span>
                            Destek: <strong>{cp.support} POI</strong>
                          </span>
                          <span>
                            Kalıp Zenginliği: <strong>{cp.paradigm_richness}/3</strong>
                          </span>
                          <span>
                            Farklı İşletme:{' '}
                            <strong>{cp.distinct_instance_count}</strong>
                          </span>
                          <span>
                            Güven: <strong>%{(cp.confidence * 100).toFixed(0)}</strong>
                          </span>
                        </div>
                      </div>

                      <p className="ana-branch-explanation">{cp.knowledge_summary}</p>
                      <p className="ana-concept-granularity">
                        <strong>Granülarite Kararı:</strong> {cp.granularity_rationale}
                      </p>

                      <div className="ana-disc-evidence">
                        {cp.agentive_surfaces.length > 0 && (
                          <div className="ana-disc-ctx">
                            <span className="ana-disc-ctx-label">
                              Uzmanlık Eki (-CI):
                            </span>
                            <div className="ana-disc-chips">
                              {cp.agentive_surfaces.map((s) => (
                                <span
                                  key={s}
                                  className="ana-disc-chip ana-disc-chip--accent"
                                >
                                  {s}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                        {cp.focused_venue_heads.length > 0 && (
                          <div className="ana-disc-ctx">
                            <span className="ana-disc-ctx-label">
                              Odaklı Mekân Başları:
                            </span>
                            <div className="ana-disc-chips">
                              {cp.focused_venue_heads.map((h) => (
                                <span key={h} className="ana-disc-chip">
                                  {h}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                        {cp.coordinated_siblings.length > 0 && (
                          <div className="ana-disc-ctx">
                            <span className="ana-disc-ctx-label">
                              Eşgüdümlü Kardeşler:
                            </span>
                            <div className="ana-disc-chips">
                              {cp.coordinated_siblings.map((sib) => (
                                <span
                                  key={sib}
                                  className="ana-disc-chip ana-disc-chip--sibling"
                                >
                                  {sib}
                                </span>
                              ))}
                            </div>
                          </div>
                        )}
                        <div className="ana-disc-ctx">
                          <span className="ana-disc-ctx-label">
                            Önerilen Ontoloji Anahtarları (<code>{cp.proposed_concept_id}</code>):
                          </span>
                          <div className="ana-disc-chips">
                            {cp.suggested_keywords.map((kw) => (
                              <span key={kw} className="ana-disc-chip">
                                {kw}
                              </span>
                            ))}
                          </div>
                        </div>
                      </div>

                      {cp.parent_induction_evidence.length > 0 && (
                        <ul className="ana-concept-ev-list">
                          {cp.parent_induction_evidence.map((ev) => (
                            <li key={ev}>{ev}</li>
                          ))}
                        </ul>
                      )}

                      <div className="ana-disc-samples">
                        <span className="ana-disc-ctx-label">Örnek POI&apos;ler:</span>
                        <div className="ana-disc-chips">
                          {cp.sample_pois.map((sample) => (
                            <button
                              key={sample}
                              type="button"
                              className="ana-sample-link"
                              title="Tekli CYK çözümleyicide incele"
                              onClick={() => onInspectPhrase(sample)}
                            >
                              {sample} ↗
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="ana-disc-footer">
                        <p className="ana-disc-review-note">{cp.expert_review_note}</p>
                        <div className="ana-review-actions">
                          {customConceptsState &&
                            customConceptsState.available_parents.length > 0 &&
                            !customConceptsState.concepts.some(
                              (c) => c.concept_id === cp.proposed_concept_id,
                            ) && (
                              <select
                                className="ana-parent-select"
                                aria-label={`${cp.canonical_concept_label} için üst kategori seçimi`}
                                value={
                                  parentOverrides[cp.proposed_concept_id] ??
                                  cp.suggested_parent_id ??
                                  'services.business'
                                }
                                onChange={(e) =>
                                  setParentOverrides((prev) => ({
                                    ...prev,
                                    [cp.proposed_concept_id]: e.target.value,
                                  }))
                                }
                              >
                                {customConceptsState.available_parents.map((opt) => (
                                  <option key={opt.id} value={opt.id}>
                                    {opt.path}
                                  </option>
                                ))}
                              </select>
                            )}
                          {customConceptsState?.concepts.some(
                            (c) => c.concept_id === cp.proposed_concept_id,
                          ) ? (
                            <button
                              type="button"
                              className="ana-review-btn ana-review-btn--live"
                              disabled={promotingId !== null}
                              onClick={() => onRemoveConcept(cp.proposed_concept_id)}
                            >
                              ✓ Canlı Ontolojide (Kaldır)
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="ana-review-btn ana-review-btn--promote"
                              disabled={promotingId !== null}
                              onClick={() => {
                                const chosenParent =
                                  parentOverrides[cp.proposed_concept_id] ??
                                  cp.suggested_parent_id ??
                                  'services.business'
                                const slug =
                                  cp.proposed_concept_id.split('.').pop() ??
                                  cp.concept_lemma
                                const finalId =
                                  cp.taxonomy_action === 'reinforce_existing_category'
                                    ? cp.proposed_concept_id
                                    : `${chosenParent}.${slug}`
                                onPromoteConcept({
                                  concept_id: finalId,
                                  label: cp.proposed_category_label,
                                  parent_id: chosenParent,
                                  keywords: cp.suggested_keywords,
                                  agentive_stems: cp.suggested_agentive_stems,
                                  sample_poi: cp.sample_pois[0] ?? '',
                                })
                                setExpertDecisions((prev) => ({
                                  ...prev,
                                  [decisionKey]: 'approved',
                                }))
                              }}
                            >
                              {promotingId === cp.proposed_concept_id
                                ? 'Ekleniyor…'
                                : 'Ontolojiye Ekle (Canlı)'}
                            </button>
                          )}
                          <button
                            type="button"
                            className={`ana-review-btn ana-review-btn--reject ${
                              decision === 'rejected' ? 'is-selected' : ''
                            }`}
                            onClick={() => toggleDecision(decisionKey, 'rejected')}
                          >
                            {decision === 'rejected' ? '✕ Reddedildi' : 'Reddet'}
                          </button>
                        </div>
                      </div>
                    </article>
                  )
                })}
              </div>
            </section>
          )}

          {result &&
            ROLE_ORDER.map((role) => {
              const items = groupedByRole[role]
              if (items.length === 0) return null
              const meta = ROLE_SECTION_META[role]
              return (
                <section key={role} className="ana-card" aria-label={meta.title}>
                  <div className="ana-card-head">
                    <div>
                      <h3>
                        {meta.title} ({items.length})
                      </h3>
                      <p className="ana-muted">{meta.subtitle}</p>
                    </div>
                  </div>

                  <div className="ana-disc-list">
                    {items.map((prop) => {
                      const decision = expertDecisions[prop.pattern_key]
                      return (
                        <article
                          key={prop.pattern_key}
                          className={`ana-disc-card ${
                            prop.is_common_dictionary_word &&
                            prop.role === 'proper_entity_candidate'
                              ? 'ana-disc-card--caution'
                              : ''
                          } ${decision ? `ana-disc-card--${decision}` : ''}`}
                        >
                          <div className="ana-disc-top">
                            <div className="ana-branch-title-group">
                              <span className={`ana-disc-badge ${meta.badgeClass}`}>
                                {prop.role_label_tr}
                              </span>
                              <strong className="ana-disc-label">{prop.canonical_label}</strong>
                              {prop.is_known_in_ontology ? (
                                <span className="ana-tag-muted">Ontolojide Kayıtlı</span>
                              ) : (
                                <span className="ana-tag-novel">Yeni Keşif</span>
                              )}
                              {prop.is_common_dictionary_word &&
                                prop.role === 'proper_entity_candidate' && (
                                  <span className="ana-tag-warn">Sözlük Kelimesi Freni</span>
                                )}
                            </div>

                            <div className="ana-branch-scores">
                              <span>
                                Destek: <strong>{prop.support} POI</strong>
                              </span>
                              {prop.left_accessor_variety > 0 && (
                                <span>
                                  Sol Çeşitlilik: <strong>{prop.left_accessor_variety}</strong>
                                </span>
                              )}
                              {prop.right_accessor_variety > 0 && (
                                <span>
                              Sağ Çeşitlilik: <strong>{prop.right_accessor_variety}</strong>
                            </span>
                          )}
                          <span>
                            Güven: <strong>%{(prop.confidence * 100).toFixed(0)}</strong>
                          </span>
                        </div>
                      </div>

                      <p className="ana-alt-summary">{prop.rationale}</p>

                      <div className="ana-disc-contexts">
                        {prop.left_contexts.length > 0 && (
                          <div className="ana-pattern-row">
                            <span>Sol Bağlamlar:</span>
                            {prop.left_contexts.map((ctx) => (
                              <span key={ctx} className="ana-tamlama-pill ana-tamlama-pill--tamlayan">
                                {ctx}
                              </span>
                            ))}
                          </div>
                        )}
                        {prop.right_contexts.length > 0 && (
                          <div className="ana-pattern-row">
                            <span>Sağ Devamlar:</span>
                            {prop.right_contexts.map((ctx) => (
                              <span key={ctx} className="ana-tamlama-pill ana-tamlama-pill--tamlanan">
                                {ctx}
                              </span>
                            ))}
                          </div>
                        )}
                        {prop.possible_category_labels.length > 0 && (
                          <div className="ana-pattern-row">
                            <span>Olası Kategoriler:</span>
                            {prop.possible_category_labels.map((cat) => (
                              <span key={cat} className="ana-reading-chip">
                                {cat}
                              </span>
                            ))}
                          </div>
                        )}
                      </div>

                      <p className="ana-disc-note">
                        <strong>Uzman Notu:</strong> {prop.expert_review_note}
                      </p>

                      <div className="ana-disc-footer">
                        <div className="ana-pattern-row">
                          <span>Örnek POI&apos;ler:</span>
                          {prop.sample_pois.map((poiName) => (
                            <button
                              key={poiName}
                              type="button"
                              className="ana-sample-link"
                              title="Tekli ifade çözümleyicide CYK ağacını incele"
                              onClick={() => onInspectPhrase(poiName)}
                            >
                              {poiName} ↗
                            </button>
                          ))}
                        </div>

                        <div className="ana-review-actions">
                          <button
                            type="button"
                            className={`ana-review-btn ana-review-btn--approve ${
                              decision === 'approved' ? 'is-selected' : ''
                            }`}
                            onClick={() => toggleDecision(prop.pattern_key, 'approved')}
                          >
                            {decision === 'approved' ? '✓ Onaylandı' : 'Onayla'}
                          </button>
                          <button
                            type="button"
                            className={`ana-review-btn ana-review-btn--reject ${
                              decision === 'rejected' ? 'is-selected' : ''
                            }`}
                            onClick={() => toggleDecision(prop.pattern_key, 'rejected')}
                          >
                            {decision === 'rejected' ? '✕ Reddedildi' : 'Reddet'}
                          </button>
                        </div>
                      </div>
                    </article>
                  )
                })}
              </div>
            </section>
          )
        })}
        </>
      )}
    </div>
  )
}
