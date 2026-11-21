import { useEffect, useRef, useState } from 'react'
import {
  type CYKSyntaxLabResponse,
  type ContextRolesLabResponse,
  type DiscoveryGatesLabResponse,
  type DiscoveryJobStatus,
  type EvidenceDescentLabResponse,
  type MorphologyLabResponse,
  type SyntaxTreeNode,
  cancelDiscoveryGatesJob,
  pollDiscoveryGatesJob,
  runCYKSyntaxLab,
  runContextRolesLab,
  runDiscoveryGatesLab,
  runEvidenceDescentLab,
  runMorphologyLab,
  startDiscoveryGatesJob,
} from '../api/components'
import './ComponentWorkbench.css'

export type WorkbenchModuleId =
  | 'morphology'
  | 'cyk'
  | 'context'
  | 'descent'
  | 'discovery'

interface ComponentWorkbenchProps {
  initialModule?: WorkbenchModuleId
  moduleNonce?: number
}

const MODULE_META: Array<{
  id: WorkbenchModuleId
  num: string
  shortTitle: string
  layerTag: string
  subtitle: string
}> = [
  {
    id: 'morphology',
    num: '01',
    shortTitle: 'Morfoloji & Yazım Onarımı',
    layerTag: 'Katman 0 → 1 → 2 → 4',
    subtitle: 'Tek kelimede kök-ek ayrışımı, ekonomi λ parametresi ve klavye yazım kurtarma',
  },
  {
    id: 'cyk',
    num: '02',
    shortTitle: 'Tamlama Dilbilgisi (CYK)',
    layerTag: 'Katman 3A → 3B',
    subtitle: 'Katı vs. gevşetilmiş Türkçe CFG kuralları ve etkileşimli ikili sözdizim ağacı',
  },
  {
    id: 'context',
    num: '03',
    shortTitle: 'Bağlamsal Anlam & Ablasyon',
    layerTag: 'Katman 3 (WSD + Sağ-Baş)',
    subtitle: 'Çok anlamlılık (WSD) kayması ve Katman 3 AÇIK / KAPALI canlı karşılaştırması',
  },
  {
    id: 'descent',
    num: '04',
    shortTitle: 'Kanıt Birleştirme & İniş',
    layerTag: 'Noisy-OR + Karar Ağacı',
    subtitle: 'Kaynak aç/kapat, eşik kaydırma ve adım adım yukarıdan aşağı kategori inişi',
  },
  {
    id: 'discovery',
    num: '05',
    shortTitle: 'Keşif & Güvenlik Kapıları',
    layerTag: 'Paradigma + Gate Tanı',
    subtitle: 'Hangi kavram neden kabul edildi, hangi aday hangi dilbilgisel frenle engellendi?',
  },
]

const MORPH_PRESETS = [
  { label: 'dondurmacı (Ekonomi λ)', word: 'dondurmacı', lambda: 0.35, typo: true },
  { label: 'Bsnkası (Yazım hatası)', word: 'Bsnkası', lambda: 0.35, typo: true },
  { label: 'yapmamalı (Çoklu ek işlevi)', word: 'yapmamalı', lambda: 0.35, typo: true },
  { label: 'restorant (Yabancı sözcük)', word: 'restorant', lambda: 0.35, typo: true },
  { label: 'kitabevleri (Yumuşama)', word: 'kitabevleri', lambda: 0.35, typo: true },
  { label: 'hakkında (Ünsüz türemesi)', word: 'hakkında', lambda: 0.35, typo: true },
]

const CYK_PRESETS = [
  {
    label: 'Hastane karşısında medikal market (PP_SPATIAL)',
    phrase: 'Yatağan devlet hastanesi karşısında medikal market',
    mode: 'auto' as const,
  },
  { label: 'Adliye karşısı avukatlık bürosu', phrase: 'Adliye karşısı avukatlık bürosu', mode: 'auto' as const },
  { label: 'Döner ve İskender Salonu (Ortak Baş)', phrase: 'Döner ve İskender Salonu', mode: 'auto' as const },
  { label: 'Kültür ile Sanat Merkezi (ile)', phrase: 'Kültür ile Sanat Merkezi', mode: 'auto' as const },
  { label: 'Odun ateşiyle pide salonu (-(y)lA)', phrase: 'Odun ateşiyle pide salonu', mode: 'auto' as const },
  { label: 'Akköy Park Çay Bahçesi', phrase: 'Akköy Park Çay Bahçesi', mode: 'auto' as const },
  { label: 'İş Bankası Müzesi', phrase: 'İş Bankası Müzesi', mode: 'auto' as const },
  { label: 'Kadıköy Belediyesi Cafe (Relaxed)', phrase: 'Kadıköy Belediyesi Cafe', mode: 'auto' as const },
  { label: '5 Boyutlu Sinema (Sayı+Sıfat)', phrase: '5 Boyutlu Sinema', mode: 'auto' as const },
  { label: "Hasan'ın Yeri (İlgi Eki)", phrase: "Hasan'ın Yeri", mode: 'auto' as const },
]

const CONTEXT_PRESETS = [
  {
    label: 'Hastane karşısında medikal market (Konum + Çok-Biçimli)',
    phrase: 'Yatağan devlet hastanesi karşısında medikal market',
  },
  { label: 'Adliye karşısı avukatlık bürosu (Konum Ayrımı)', phrase: 'Adliye karşısı avukatlık bürosu' },
  { label: 'Adalet Sarayı Karşısı (Salt Konum → Çekinme)', phrase: 'Adalet Sarayı Karşısı' },
  { label: 'Teknoloji market (Çok-Biçimli Baş)', phrase: 'Teknoloji market' },
  { label: 'İş Bankası Müzesi (Sağ-Baş Baskınlığı)', phrase: 'İş Bankası Müzesi' },
  { label: 'Soğuk Hava Dondurma Tesisi (WSD Kayması)', phrase: 'Soğuk Hava Dondurma Tesisi' },
  { label: 'Lazer ile Epilasyon Merkezi (Araç Eklentisi)', phrase: 'Lazer ile Epilasyon Merkezi' },
]

const DESCENT_PRESETS = [
  {
    label: "Hasan'ın Yeri (Menülü)",
    name: "Hasan'ın Yeri",
    menu: 'Karadeniz tava hamsi, ızgara hamsi, hamsili pilav',
    reviews: 'Taze hamsi ve mısır ekmeği harika',
    website: '',
    brand: '',
    operator: '',
  },
  {
    label: 'Belediye Sosyal Tesisi (Yardımcı Sinyal)',
    name: 'Kadıköy Belediyesi Sosyal Tesisi Restoranı',
    menu: 'Izgara köfte, çorba, tatlı',
    reviews: '',
    website: 'https://sosyaltesis.kadikoy.bel.tr',
    brand: '',
    operator: 'Kadıköy Belediyesi',
  },
  {
    label: 'İş Bankası Müzesi',
    name: 'İş Bankası Müzesi',
    menu: '',
    reviews: 'Tarihi sergi salonları ve bankacılık arşivi çok etkileyici',
    website: '',
    brand: 'İş Bankası',
    operator: '',
  },
  {
    label: 'Atatürk Caddesi No: 12 (Adres Çekinmesi)',
    name: 'Atatürk Caddesi No: 12',
    menu: '',
    reviews: '',
    website: '',
    brand: '',
    operator: '',
  },
  {
    label: 'Yıldız Kebap & Cafe (Çoklu Dal)',
    name: 'Yıldız Kebap & Cafe',
    menu: 'Adana kebap, espresso, latte',
    reviews: '',
    website: '',
    brand: '',
    operator: '',
  },
]

const DISCOVERY_PRESETS = [
  {
    label: 'Güvenlik Kapıları Stres Testi',
    source: 'manual' as const,
    pois: [
      'Karadeniz Kumpircisi',
      'Sahil Kumpir Evi',
      'Kumpirci Mehmet Usta',
      'Akıncı Market',
      'Demirci Eczanesi',
      'Çarşı Çay Ocağı',
      'Belediye Çay Ocağı',
      'Soğuk Hava Dondurma Tesisi',
      'Soğuk Ticari Hizmetler',
      'Meşhur Restoran',
      'Tarihi Lokanta',
      "Hasan'ın Yeri",
      "Ali'nin Yeri",
    ],
  },
  {
    label: 'İş Makineleri (CYK Sınır & Varyasyon)',
    source: 'manual' as const,
    pois: [
      'Cenk İş Makineleri',
      'Makine Sanayi',
      'Hızlı İş Makineleri',
      'İş Bankası',
    ],
  },
  {
    label: "Dilbilgisinden Anlama (Kemal'in Kumpir Yeri ↔ Hasan'ın Yeri)",
    source: 'manual' as const,
    pois: [
      "Kemal'in Kumpir Yeri",
      "Hasan'ın Yeri",
      "Kemal'in Oto Yıkama Yeri",
      'Kumpirci Mehmet Usta',
      'Karadeniz Kumpircisi',
      'Dönerci Ahmet Usta',
    ],
  },
  {
    label: 'Döner & Söğüş Paradigmaları',
    source: 'manual' as const,
    pois: [
      'Antik Yalıkatı Dönercisi',
      'Çarşı Döner Restoran',
      'Gündoğdu Döner ve İskender Salonu',
      'Dönerci Ahmet',
      'İzmir Söğüşçüsü',
      'Kemeraltı Söğüş Salonu',
      'Söğüş ve Kokoreç Evi',
    ],
  },
  {
    label: 'AnythingPOI Turkey (Canlı 100 Kayıt)',
    source: 'anythingpoi' as const,
    pois: [],
  },
]

function pct(val: number): string {
  return `${Math.round(val * 100)}%`
}

function formatDurationMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return 'hesaplanıyor…'
  if (ms < 1000) return `${Math.max(1, Math.round(ms))} ms`
  const totalSec = ms / 1000
  if (totalSec < 60) return `${totalSec.toFixed(1)} sn`
  const mins = Math.floor(totalSec / 60)
  const remSec = Math.round(totalSec % 60)
  return `${mins} dk ${remSec} sn`
}

function SyntaxTreeView({ node }: { node: SyntaxTreeNode }) {
  const isLeaf = !node.left && !node.right
  return (
    <div className={`cw-tree-node ${isLeaf ? 'cw-tree-node--leaf' : 'cw-tree-node--branch'}`}>
      <div className="cw-tree-box">
        <div className="cw-tree-box-top">
          <span className={`cw-cat-tag cw-cat-tag--${node.category.toLowerCase()}`}>
            {node.category}
          </span>
          <span className="cw-tree-prior">prior {node.structural_prior.toFixed(2)}</span>
        </div>
        <strong className="cw-tree-text">{node.raw_text}</strong>
        <span className="cw-tree-rule">{node.rule_label_tr}</span>
      </div>
      {!isLeaf && (
        <div className="cw-tree-children">
          {node.left && (
            <div className="cw-tree-child-col">
              <span className="cw-edge-label">Sol (Tamlayan)</span>
              <SyntaxTreeView node={node.left} />
            </div>
          )}
          {node.right && (
            <div className="cw-tree-child-col">
              <span className="cw-edge-label">Sağ (Tamlanan / Baş)</span>
              <SyntaxTreeView node={node.right} />
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export function ComponentWorkbench({
  initialModule,
  moduleNonce,
}: ComponentWorkbenchProps) {
  const [activeModule, setActiveModule] = useState<WorkbenchModuleId>(
    initialModule ?? 'morphology',
  )

  useEffect(() => {
    if (initialModule) {
      setActiveModule(initialModule)
    }
  }, [initialModule, moduleNonce])

  // --- Module 1 State ---
  const [morphWord, setMorphWord] = useState('dondurmacı')
  const [morphLambda, setMorphLambda] = useState(0.35)
  const [morphTypoOn, setMorphTypoOn] = useState(true)
  const [morphTypoPenalty, setMorphTypoPenalty] = useState(0.8)
  const [morphData, setMorphData] = useState<MorphologyLabResponse | null>(null)
  const [morphLoading, setMorphLoading] = useState(false)
  const [morphError, setMorphError] = useState<string | null>(null)

  // --- Module 2 State ---
  const [cykPhrase, setCykPhrase] = useState('Akköy Park Çay Bahçesi')
  const [cykMode, setCykMode] = useState<'auto' | 'strict' | 'relaxed'>('auto')
  const [cykData, setCykData] = useState<CYKSyntaxLabResponse | null>(null)
  const [selectedTreeIdx, setSelectedTreeIdx] = useState(0)
  const [cykLoading, setCykLoading] = useState(false)
  const [cykError, setCykError] = useState<string | null>(null)

  // --- Module 3 State ---
  const [ctxPhrase, setCtxPhrase] = useState('İş Bankası Müzesi')
  const [ctxData, setCtxData] = useState<ContextRolesLabResponse | null>(null)
  const [ctxLoading, setCtxLoading] = useState(false)
  const [ctxError, setCtxError] = useState<string | null>(null)

  // --- Module 4 State ---
  const [descName, setDescName] = useState("Hasan'ın Yeri")
  const [descMenu, setDescMenu] = useState(
    'Karadeniz tava hamsi, ızgara hamsi, hamsili pilav',
  )
  const [descReviews, setDescReviews] = useState('Taze hamsi ve mısır ekmeği harika')
  const [descWebsite, setDescWebsite] = useState('')
  const [descBrand, setDescBrand] = useState('')
  const [descOperator, setDescOperator] = useState('')
  const [enName, setEnName] = useState(true)
  const [enMenu, setEnMenu] = useState(true)
  const [enReviews, setEnReviews] = useState(true)
  const [enWebsite, setEnWebsite] = useState(true)
  const [enBrand, setEnBrand] = useState(true)
  const [enOperator, setEnOperator] = useState(true)
  const [descUseL3, setDescUseL3] = useState(true)
  const [descOffset, setDescOffset] = useState(0.0)
  const [descData, setDescData] = useState<EvidenceDescentLabResponse | null>(null)
  const [descLoading, setDescLoading] = useState(false)
  const [descError, setDescError] = useState<string | null>(null)

  // --- Module 5 State ---
  const [discSource, setDiscSource] = useState<'manual' | 'anythingpoi'>('manual')
  const [discText, setDiscText] = useState(DISCOVERY_PRESETS[0].pois.join('\n'))
  const [discSampleText, setDiscSampleText] = useState('')
  const [discSampleDirty, setDiscSampleDirty] = useState(false)
  const [discMaxPois, setDiscMaxPois] = useState(100)
  const [discSeed, setDiscSeed] = useState(42)
  const [discMinSupport, setDiscMinSupport] = useState(2)
  const [discIncludeKnown, setDiscIncludeKnown] = useState(false)
  const [discGateFilter, setDiscGateFilter] = useState<
    'all' | 'blocked' | 'warned' | 'passed'
  >('all')
  const [discData, setDiscData] = useState<DiscoveryGatesLabResponse | null>(null)
  const [discLoading, setDiscLoading] = useState(false)
  const [discJob, setDiscJob] = useState<DiscoveryJobStatus | null>(null)
  const [discCancelNotice, setDiscCancelNotice] = useState<string | null>(null)
  const [discError, setDiscError] = useState<string | null>(null)
  const activeJobIdRef = useRef<string | null>(null)
  const pollTimerRef = useRef<number | null>(null)
  const fetchAbortRef = useRef<AbortController | null>(null)
  const runTokenRef = useRef(0)
  const isMountedRef = useRef(true)

  // Live auto-fetch for Module 1
  useEffect(() => {
    if (activeModule !== 'morphology') return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      setMorphLoading(true)
      setMorphError(null)
      try {
        const res = await runMorphologyLab({
          word: morphWord,
          economy_lambda: morphLambda,
          enable_typo_recovery: morphTypoOn,
          typo_penalty: morphTypoPenalty,
        })
        if (!cancelled) setMorphData(res)
      } catch (err) {
        if (!cancelled) {
          setMorphError(err instanceof Error ? err.message : 'İstek başarısız')
        }
      } finally {
        if (!cancelled) setMorphLoading(false)
      }
    }, 140)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [activeModule, morphWord, morphLambda, morphTypoOn, morphTypoPenalty])

  // Live auto-fetch for Module 2
  useEffect(() => {
    if (activeModule !== 'cyk') return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      setCykLoading(true)
      setCykError(null)
      try {
        const res = await runCYKSyntaxLab({
          phrase: cykPhrase,
          grammar_mode: cykMode,
        })
        if (!cancelled) {
          setCykData(res)
          const primaryIdx = res.trees.findIndex((t) => t.is_primary_after_stage2)
          setSelectedTreeIdx(primaryIdx >= 0 ? primaryIdx : 0)
        }
      } catch (err) {
        if (!cancelled) {
          setCykError(err instanceof Error ? err.message : 'İstek başarısız')
        }
      } finally {
        if (!cancelled) setCykLoading(false)
      }
    }, 140)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [activeModule, cykPhrase, cykMode])

  // Live auto-fetch for Module 3
  useEffect(() => {
    if (activeModule !== 'context') return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      setCtxLoading(true)
      setCtxError(null)
      try {
        const res = await runContextRolesLab({ phrase: ctxPhrase })
        if (!cancelled) setCtxData(res)
      } catch (err) {
        if (!cancelled) {
          setCtxError(err instanceof Error ? err.message : 'İstek başarısız')
        }
      } finally {
        if (!cancelled) setCtxLoading(false)
      }
    }, 150)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [activeModule, ctxPhrase])

  // Live auto-fetch for Module 4
  useEffect(() => {
    if (activeModule !== 'descent') return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      setDescLoading(true)
      setDescError(null)
      try {
        const res = await runEvidenceDescentLab({
          name: descName,
          menu: descMenu,
          reviews: descReviews,
          website: descWebsite,
          brand: descBrand,
          operator: descOperator,
          enable_name: enName,
          enable_menu: enMenu,
          enable_reviews: enReviews,
          enable_website: enWebsite,
          enable_brand: enBrand,
          enable_operator: enOperator,
          use_morphosyntax_resolver: descUseL3,
          threshold_offset: descOffset,
        })
        if (!cancelled) setDescData(res)
      } catch (err) {
        if (!cancelled) {
          setDescError(err instanceof Error ? err.message : 'İstek başarısız')
        }
      } finally {
        if (!cancelled) setDescLoading(false)
      }
    }, 160)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [
    activeModule,
    descName,
    descMenu,
    descReviews,
    descWebsite,
    descBrand,
    descOperator,
    enName,
    enMenu,
    enReviews,
    enWebsite,
    enBrand,
    enOperator,
    descUseL3,
    descOffset,
  ])

  const clearDiscoveryPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearTimeout(pollTimerRef.current)
      pollTimerRef.current = null
    }
  }

  useEffect(() => {
    isMountedRef.current = true
    return () => {
      isMountedRef.current = false
      runTokenRef.current += 1
      clearDiscoveryPolling()
      fetchAbortRef.current?.abort()
      fetchAbortRef.current = null
      if (activeJobIdRef.current) {
        void cancelDiscoveryGatesJob(activeJobIdRef.current).catch(() => undefined)
        activeJobIdRef.current = null
      }
      setDiscLoading(false)
    }
  }, [])

  const handleCancelDiscovery = async () => {
    const jid = activeJobIdRef.current
    if (!jid) {
      runTokenRef.current += 1
      clearDiscoveryPolling()
      fetchAbortRef.current?.abort()
      fetchAbortRef.current = null
      setDiscLoading(false)
      setDiscJob(null)
      setDiscCancelNotice('Keşif işlemi kullanıcı tarafından iptal edildi.')
      return
    }
    try {
      const updated = await cancelDiscoveryGatesJob(jid)
      if (isMountedRef.current) setDiscJob(updated)
    } catch {
      runTokenRef.current += 1
      activeJobIdRef.current = null
      clearDiscoveryPolling()
      fetchAbortRef.current?.abort()
      fetchAbortRef.current = null
      if (isMountedRef.current) {
        setDiscLoading(false)
        setDiscCancelNotice('Keşif işlemi iptal edildi.')
      }
    }
  }

  const executeDiscoveryGates = async (override?: {
    source?: 'manual' | 'anythingpoi'
    pois?: string[]
    maxPois?: number
    seed?: number
    useEditedSample?: boolean
  }) => {
    const runToken = ++runTokenRef.current
    clearDiscoveryPolling()
    fetchAbortRef.current?.abort()
    const abortCtrl = new AbortController()
    fetchAbortRef.current = abortCtrl
    if (activeJobIdRef.current) {
      const prevId = activeJobIdRef.current
      activeJobIdRef.current = null
      void cancelDiscoveryGatesJob(prevId).catch(() => undefined)
    }

    setDiscLoading(true)
    setDiscError(null)
    setDiscCancelNotice(null)
    setDiscJob(null)
    const effectiveSource = override?.useEditedSample
      ? 'manual'
      : (override?.source ?? discSource)
    const rawListText = override?.useEditedSample ? discSampleText : discText
    const poiList =
      override?.pois ??
      rawListText
        .split('\n')
        .map((s) => s.trim())
        .filter(Boolean)
    const maxPoisVal = Math.max(2, override?.maxPois ?? discMaxPois)
    const seedVal = Math.max(0, override?.seed ?? discSeed)
    const requestPayload = {
      source: effectiveSource,
      pois: effectiveSource === 'manual' ? poiList : [],
      max_pois: maxPoisVal,
      seed: seedVal,
      min_support: discMinSupport,
      include_known: discIncludeKnown,
    }
    try {
      let started: DiscoveryJobStatus
      try {
        started = await startDiscoveryGatesJob(requestPayload, abortCtrl.signal)
      } catch (startErr) {
        if (abortCtrl.signal.aborted) return
        // Fallback if backend process was not yet restarted with /jobs routes
        if (startErr instanceof Error && startErr.message.includes('404')) {
          const syncRes = await runDiscoveryGatesLab(requestPayload)
          if (!isMountedRef.current || runTokenRef.current !== runToken) return
          setDiscData(syncRes)
          if (effectiveSource === 'anythingpoi') {
            setDiscSampleText(syncRes.sample_poi_names.join('\n'))
            setDiscSampleDirty(false)
          }
          setDiscLoading(false)
          return
        }
        throw startErr
      }

      if (!isMountedRef.current || runTokenRef.current !== runToken) {
        void cancelDiscoveryGatesJob(started.job_id).catch(() => undefined)
        return
      }

      const applyTerminalStatus = (status: DiscoveryJobStatus): boolean => {
        if (status.status === 'completed') {
          activeJobIdRef.current = null
          if (status.result) {
            setDiscData(status.result)
            if (effectiveSource === 'anythingpoi') {
              setDiscSampleText(status.result.sample_poi_names.join('\n'))
              setDiscSampleDirty(false)
            }
          } else {
            setDiscError('Keşif tamamlandı ancak sonuç verisi boş döndü.')
          }
          setDiscLoading(false)
          return true
        }
        if (status.status === 'cancelled') {
          activeJobIdRef.current = null
          setDiscCancelNotice(status.stage_label_tr)
          setDiscLoading(false)
          return true
        }
        if (status.status === 'failed') {
          activeJobIdRef.current = null
          setDiscError(status.error || 'Keşif sırasında beklenmeyen hata oluştu.')
          setDiscLoading(false)
          return true
        }
        return false
      }

      setDiscJob(started)
      // Fast manual jobs often finish before POST /jobs even returns — display immediately!
      if (applyTerminalStatus(started)) {
        return
      }
      activeJobIdRef.current = started.job_id

      const poll = async (jobId: string) => {
        if (
          !isMountedRef.current ||
          runTokenRef.current !== runToken ||
          activeJobIdRef.current !== jobId
        ) {
          return
        }
        try {
          const status = await pollDiscoveryGatesJob(jobId, abortCtrl.signal)
          if (
            !isMountedRef.current ||
            runTokenRef.current !== runToken ||
            activeJobIdRef.current !== jobId
          ) {
            return
          }
          setDiscJob(status)

          if (applyTerminalStatus(status)) {
            return
          }
          pollTimerRef.current = window.setTimeout(() => {
            void poll(jobId)
          }, 220)
        } catch (err) {
          if (
            abortCtrl.signal.aborted ||
            !isMountedRef.current ||
            runTokenRef.current !== runToken ||
            activeJobIdRef.current !== jobId
          ) {
            return
          }
          activeJobIdRef.current = null
          setDiscError(err instanceof Error ? err.message : 'Keşif durumu alınamadı')
          setDiscLoading(false)
        }
      }

      pollTimerRef.current = window.setTimeout(() => {
        void poll(started.job_id)
      }, 150)
    } catch (err) {
      if (abortCtrl.signal.aborted || !isMountedRef.current || runTokenRef.current !== runToken) {
        return
      }
      activeJobIdRef.current = null
      setDiscError(err instanceof Error ? err.message : 'Keşif isteği başarısız')
      setDiscLoading(false)
    }
  }

  const filteredDiagnostics =
    discData?.gate_diagnostics.filter(
      (d) => discGateFilter === 'all' || d.outcome === discGateFilter,
    ) ?? []

  return (
    <div className="cw-page">
      {/* Header */}
      <section className="cw-hero">
        <div>
          <span className="cw-kicker">MODÜLER BİLEŞEN ATÖLYESİ</span>
          <h1 className="cw-title">
            Her bileşeni tek başına deneyin; neyi, nasıl ve neden yaptığını içeriden görün
          </h1>
          <p className="cw-lead">
            Aşağıdaki 5 bağımsız laboratuvar doğrudan gerçek motor katmanlarını çalıştırır.
            Parametreleri oynatabilir, katmanları açıp kapatabilir (ablasyon), olasılık
            formüllerini, sözdizim ağaçlarını, karar eşiklerini ve güvenlik kapılarını tek tek
            inceleyebilirsiniz.
          </p>
        </div>

        <div className="cw-module-tabs" role="tablist" aria-label="Sistem bileşenleri">
          {MODULE_META.map((mod) => (
            <button
              key={mod.id}
              type="button"
              role="tab"
              aria-selected={activeModule === mod.id}
              className={`cw-mod-tab ${activeModule === mod.id ? 'cw-mod-tab--active' : ''}`}
              onClick={() => setActiveModule(mod.id)}
            >
              <div className="cw-mod-tab-top">
                <span className="cw-mod-num">MODÜL {mod.num}</span>
                <span className="cw-mod-layer">{mod.layerTag}</span>
              </div>
              <strong>{mod.shortTitle}</strong>
              <p>{mod.subtitle}</p>
            </button>
          ))}
        </div>
      </section>

      {/* ================================================================= */}
      {/* MODULE 1: MORPHOLOGY, MORPHOTACTICS & TYPO RECOVERY               */}
      {/* ================================================================= */}
      {activeModule === 'morphology' && (
        <section className="cw-panel" aria-label="Morfoloji Laboratuvarı">
          <div className="cw-explainer-strip">
            <div>
              <strong>Girdi:</strong> Tek bir Türkçe sözcük
            </div>
            <div>
              <strong>İç Hesaplama:</strong> Kök Trie (Katman 0) → Sesbilgisi Ek Bölütleme (Katman 1)
              → Morfotaktik + Ekonomi <code>e^(-λ·n)</code> (Katman 2) → Klavye/Yabancı Sözcük
              Onarımı (Katman 4)
            </div>
            <div>
              <strong>Neden Önemli?</strong> <code>dondurmacı</code> sözcüğünde sözlükselleşmiş{' '}
              <code>dondurma + -cı</code> yorumunu <code>don + -dur + -ma + -cı</code> zincirine
              tercih eder; <code>Bsnkası</code> gibi harf hatalarını klavye komşuluğuyla kurtarır.
            </div>
          </div>

          <div className="cw-presets">
            <span className="cw-presets-label">Hızlı Deneyler:</span>
            {MORPH_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className={`cw-chip ${morphWord === p.word ? 'cw-chip--active' : ''}`}
                onClick={() => {
                  setMorphWord(p.word)
                  setMorphLambda(p.lambda)
                  setMorphTypoOn(p.typo)
                }}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="cw-controls-grid cw-controls-grid--morph">
            <label className="cw-field">
              <span>İncelenecek Türkçe Sözcük</span>
              <input
                type="text"
                value={morphWord}
                onChange={(e) => setMorphWord(e.target.value)}
                placeholder="Örn: dondurmacı, Bsnkası, yapmamalı"
              />
            </label>

            <label className="cw-field">
              <span>
                Ekonomi Cezası (<code>λ = {morphLambda.toFixed(2)}</code>) — Yapım eki derinliği
                cezası
              </span>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={morphLambda}
                onChange={(e) => setMorphLambda(Number(e.target.value))}
              />
              <small>
                λ = 0 ise uzun türetim zincirleri cezalandırılmaz; λ yükseldikçe sözlükselleşmiş
                kök (örn. <em>dondurma</em>) öne çıkar.
              </small>
            </label>

            <div className="cw-field">
              <span>Katman 4: Yazım &amp; Yabancı Sözcük Kurtarma</span>
              <label className="cw-toggle-row">
                <input
                  type="checkbox"
                  checked={morphTypoOn}
                  onChange={(e) => setMorphTypoOn(e.target.checked)}
                />
                <span>
                  {morphTypoOn
                    ? 'AÇIK (Doğrudan kütle < 0.50 ise mesafe-1 onarım dene)'
                    : 'KAPALI (Yalnızca doğrudan Katman 1→2 çalıştır)'}
                </span>
              </label>
              {morphTypoOn && (
                <div className="cw-inline-slider">
                  <span>Onarım cezası: ×{morphTypoPenalty.toFixed(2)}</span>
                  <input
                    type="range"
                    min={0.3}
                    max={1.0}
                    step={0.05}
                    value={morphTypoPenalty}
                    onChange={(e) => setMorphTypoPenalty(Number(e.target.value))}
                  />
                </div>
              )}
            </div>
          </div>

          {morphError && <div className="cw-error">{morphError}</div>}

          {morphData && (
            <div className="cw-results-stack">
              <div className="cw-meta-bar">
                <span>
                  Sözcük: <strong>{morphData.raw_word}</strong> (normal: <code>{morphData.normalized_word}</code>)
                </span>
                <span>
                  Doğrudan geçerli kütle: <strong>{morphData.direct_valid_mass.toFixed(2)}</strong>
                </span>
                <span>
                  Süre: <strong>{morphData.elapsed_ms} ms</strong>
                  {morphLoading ? ' · güncelleniyor…' : ''}
                </span>
              </div>

              {/* Layer 4 Status Banner */}
              <div
                className={`cw-banner ${
                  morphData.layer4_triggered
                    ? 'cw-banner--warn'
                    : morphData.direct_valid_mass < 0.5
                      ? 'cw-banner--muted'
                      : 'cw-banner--ok'
                }`}
              >
                <strong>Katman 4 Durumu:</strong> {morphData.layer4_trigger_reason}
                {morphData.layer4_distance1_candidates.length > 0 && (
                  <div className="cw-tag-row">
                    <span>Denenen adaylar:</span>
                    {morphData.layer4_distance1_candidates.map((cand) => (
                      <code key={cand} className="cw-pill">
                        {cand}
                      </code>
                    ))}
                  </div>
                )}
              </div>

              {/* Layer 0 + Layer 1 side by side */}
              <div className="cw-two-col">
                <div className="cw-card">
                  <h3>Katman 0 · Kök Sözlüğü (Prefix-Trie Eşleşmeleri)</h3>
                  <p className="cw-card-hint">
                    Sözcüğün solundan sağa Trie taramasıyla bulunan aday kökler ve bağlı
                    allomorflar (yumuşama / ünlü düşmesi / türeme).
                  </p>
                  {morphData.layer0_root_hits.length === 0 ? (
                    <p className="cw-empty">Doğrudan kök eşleşmesi bulunamadı.</p>
                  ) : (
                    <div className="cw-mini-list">
                      {morphData.layer0_root_hits.map((hit, i) => (
                        <div key={`${hit.lemma}-${hit.pos}-${i}`} className="cw-mini-row">
                          <div className="cw-mini-row-head">
                            <strong>
                              {hit.lemma} <small>[{hit.pos}]</small>
                            </strong>
                            <span className="cw-badge">{hit.head_role_label_tr}</span>
                            {hit.used_bound_allomorph && (
                              <span className="cw-badge cw-badge--accent">
                                Bağlı allomorf: {hit.matched_prefix}
                              </span>
                            )}
                            {hit.inverse_harmony && (
                              <span className="cw-badge cw-badge--warn">Ters ünlü uyumu</span>
                            )}
                          </div>
                          {hit.bound_allomorphs.length > 0 && (
                            <div className="cw-subline">
                              Otomatik allomorflar: <code>{hit.bound_allomorphs.join(', ')}</code>
                            </div>
                          )}
                          {hit.senses.length > 0 && (
                            <div className="cw-subline">
                              Sözlük anlamları: {hit.senses.join(' · ')}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="cw-card">
                  <h3>Katman 1 · Yüzey Ek Zincirleri (Yalnızca Sesbilgisi)</h3>
                  <p className="cw-card-hint">
                    Bu katman dilbilgisel işlev bilmez; yalnızca ünlü uyumu, ünsüz benzeşmesi
                    (Fıstıkçı Şahap) ve kaynaştırma harflerini denetler.
                  </p>
                  {morphData.layer1_segmentations.length === 0 ? (
                    <p className="cw-empty">Doğrudan yüzey ek zinciri üretilemedi.</p>
                  ) : (
                    <div className="cw-mini-list">
                      {morphData.layer1_segmentations.map((seg, i) => (
                        <div key={`${seg.chain}-${i}`} className="cw-mini-row">
                          <div className="cw-mini-row-head">
                            <code className="cw-chain">{seg.chain}</code>
                            <span className="cw-badge">
                              Aday POS: {seg.candidate_pos_list.join(' / ')}
                            </span>
                          </div>
                          {seg.suffixes.length > 0 && (
                            <div className="cw-tag-row">
                              {seg.suffixes.map((s, si) => (
                                <span key={`${s.surface}-${si}`} className="cw-pill">
                                  -{s.surface} ({s.canonical}, {s.harmony_type}
                                  {s.buffer_consonant ? `, kaynaştırma:${s.buffer_consonant}` : ''}
                                  {s.subject_to_consonant_assimilation ? ', benzeşme' : ''})
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Layer 2 Final Scored Table */}
              <div className="cw-card">
                <h3>
                  Katman 2 &amp; Nihai Hipotez Puanlaması ({morphData.final_hypotheses.length} aday)
                </h3>
                <p className="cw-card-hint">
                  Her yüzey zinciri tüm olası ek işlevlerine açılır; kök türü uyumu, ek geçiş
                  olasılığı ve <code>exp(-λ × yapım_eki_sayısı)</code> ile puanlanır.
                </p>
                {morphData.final_hypotheses.length === 0 ? (
                  <p className="cw-empty">
                    Geçerli morfolojik çözüm oluşmadı (özel ad / sözlük dışı kelime veya Katman 4
                    kapalı).
                  </p>
                ) : (
                  <div className="cw-hyp-list">
                    {morphData.final_hypotheses.map((h) => (
                      <div
                        key={`${h.rank}-${h.annotated_chain}-${h.sense_id ?? ''}`}
                        className={`cw-hyp-card ${h.rank === 1 ? 'cw-hyp-card--top' : ''}`}
                      >
                        <div className="cw-hyp-top">
                          <div className="cw-hyp-title">
                            <span className="cw-rank">#{h.rank}</span>
                            <code className="cw-chain">{h.annotated_chain}</code>
                            {h.is_typo_corrected && (
                              <span className="cw-badge cw-badge--warn">Katman 4 Onarımı</span>
                            )}
                            {h.has_agentive && (
                              <span className="cw-badge cw-badge--ok">Uzmanlık (-CI)</span>
                            )}
                            {h.has_possessive_3sg && (
                              <span className="cw-badge cw-badge--accent">İyelik (-(s)I)</span>
                            )}
                          </div>
                          <div className="cw-prob-box">
                            <strong>{pct(h.combined_word_prob)}</strong>
                            <div className="cw-bar">
                              <div
                                className="cw-bar-fill"
                                style={{ width: `${Math.min(100, h.combined_word_prob * 100)}%` }}
                              />
                            </div>
                          </div>
                        </div>

                        <div className="cw-hyp-meta">
                          <span>
                            Kök POS: <strong>{h.root_pos}</strong> → Etkin POS:{' '}
                            <strong>{h.effective_pos}</strong>
                          </span>
                          <span>
                            Etkin Baş Rolü: <strong>{h.effective_head_role_label_tr}</strong>
                          </span>
                          {h.sense_label && (
                            <span>
                              Anlam: <strong>{h.sense_label}</strong>
                              {h.concept_id ? ` (${h.concept_id})` : ''}
                            </span>
                          )}
                        </div>

                        <div className="cw-formula-line">
                          <code>{h.formula_explanation}</code>
                        </div>

                        {h.applied_suffixes.length > 0 && (
                          <div className="cw-tag-row">
                            {h.applied_suffixes.map((a, idx) => (
                              <span
                                key={`${a.surface}-${a.function}-${idx}`}
                                className={`cw-pill ${
                                  a.is_derivational ? 'cw-pill--deriv' : 'cw-pill--infl'
                                }`}
                              >
                                -{a.surface} → {a.function_label_tr} ({a.resulting_pos},{' '}
                                {a.is_derivational ? 'yapım eki' : 'çekim eki'})
                              </span>
                            ))}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      {/* ================================================================= */}
      {/* MODULE 2: TURKISH NP CFG / CYK SYNTAX TREE LAB                    */}
      {/* ================================================================= */}
      {activeModule === 'cyk' && (
        <section className="cw-panel" aria-label="CYK Sözdizim Ağacı Laboratuvarı">
          <div className="cw-explainer-strip">
            <div>
              <strong>Girdi:</strong> Çok sözcüklü Türkçe mekân adı
            </div>
            <div>
              <strong>İç Hesaplama:</strong> Atomik Yaprak Etiketleri (<code>NP_BARE</code>,{' '}
              <code>N_POSS3</code>, <code>NP_GEN</code>) → Aşama 1 Saf CFG/CYK Çizelge Ayrıştırma →
              Aşama 2 Anlamsal Yeniden Sıralama
            </div>
            <div>
              <strong>Neden Önemli?</strong> <code>[İş [Bankası Müzesi]]</code> gibi dilbilgisi dışı
              gruplamaları daha anlam bakmadan eler; <code>[[Akköy Park] [Çay Bahçesi]]</code> gibi
              zincirleme tamlamaları ağaç olarak çıkarır.
            </div>
          </div>

          <div className="cw-presets">
            <span className="cw-presets-label">Hızlı Deneyler:</span>
            {CYK_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className={`cw-chip ${cykPhrase === p.phrase ? 'cw-chip--active' : ''}`}
                onClick={() => {
                  setCykPhrase(p.phrase)
                  setCykMode(p.mode)
                }}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="cw-controls-grid cw-controls-grid--two">
            <label className="cw-field">
              <span>Ayrıştırılacak İfade</span>
              <input
                type="text"
                value={cykPhrase}
                onChange={(e) => setCykPhrase(e.target.value)}
                placeholder="Örn: Akköy Park Çay Bahçesi"
              />
            </label>

            <div className="cw-field">
              <span>Dilbilgisi Modu (Strict vs. Relaxed CFG)</span>
              <div className="cw-segmented">
                {(
                  [
                    ['auto', 'Otomatik (Önce Katı)'],
                    ['strict', 'Yalnızca Katı Türkçe CFG'],
                    ['relaxed', 'Gevşetilmiş (Yabancı Baş)'],
                  ] as const
                ).map(([val, lbl]) => (
                  <button
                    key={val}
                    type="button"
                    className={cykMode === val ? 'active' : ''}
                    onClick={() => setCykMode(val)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
              <small>
                &ldquo;Kadıköy Belediyesi Cafe&rdquo; örneğinde <strong>Katı</strong> modun 0 ağaç,
                <strong> Gevşetilmiş</strong> modun ise iyelik düşmeli başı nasıl çözdüğünü görün.
              </small>
            </div>
          </div>

          {cykError && <div className="cw-error">{cykError}</div>}

          {cykData && (
            <div className="cw-results-stack">
              <div className="cw-meta-bar">
                <span>
                  Ayrıştırılan öbek: <strong>{cykData.clause_span_text}</strong>
                </span>
                <span>
                  Katı CFG ağaç sayısı: <strong>{cykData.strict_tree_count}</strong> · Gevşetilmiş:{' '}
                  <strong>{cykData.relaxed_tree_count}</strong>
                </span>
                <span>
                  Süre: <strong>{cykData.elapsed_ms} ms</strong>
                  {cykLoading ? ' · güncelleniyor…' : ''}
                </span>
              </div>

              {/* Atomic Units */}
              <div className="cw-card">
                <h3>1. Atomik Yaprak Birimleri (CYK Taban Satırı)</h3>
                <div className="cw-leaves-row">
                  {cykData.atomic_units.map((u) => (
                    <div key={u.unit_index} className="cw-leaf-card">
                      <span className="cw-leaf-idx">Yaprak {u.unit_index + 1}</span>
                      <strong>{u.raw_text}</strong>
                      <div className="cw-tag-row">
                        {u.categories.map((cat) => (
                          <span
                            key={cat}
                            className={`cw-cat-tag cw-cat-tag--${cat.toLowerCase()}`}
                          >
                            {cat}
                          </span>
                        ))}
                      </div>
                      <div className="cw-leaf-flags">
                        {u.is_atomic_entity && <span>Atomik Özel Ad</span>}
                        {u.is_adjective_only && <span>Saf Sıfat</span>}
                        {u.is_numeral && <span>Sayı</span>}
                      </div>
                    </div>
                  ))}
                  {cykData.peeled_tail_tokens.length > 0 && (
                    <div className="cw-leaf-card cw-leaf-card--peeled">
                      <span className="cw-leaf-idx">Soyulan Kabuk</span>
                      <strong>{cykData.peeled_tail_tokens.join(' ')}</strong>
                      <span className="cw-badge">CFG öncesi soyuldu</span>
                    </div>
                  )}
                </div>

                {/* Grammar laws */}
                <div className="cw-laws-box">
                  <strong>Bu İfadede Çalışan Türkçe Dilbilgisi Yasaları:</strong>
                  <ul>
                    {cykData.active_grammar_laws.map((law, i) => (
                      <li key={i}>{law}</li>
                    ))}
                  </ul>
                </div>
              </div>

              {/* Parse forest + visual binary tree */}
              {cykData.trees.length === 0 ? (
                <div className="cw-banner cw-banner--warn">
                  Seçili <strong>{cykData.grammar_mode}</strong> modunda geçerli tam sözdizim
                  ağacı üretilemedi. (Yabancı/iyelik düşmeli başlar için &ldquo;Otomatik&rdquo; veya
                  &ldquo;Gevşetilmiş&rdquo; moduna geçebilirsiniz.)
                </div>
              ) : (
                <div className="cw-cyk-layout">
                  <div className="cw-card">
                    <h3>2. Aşama 1 (Yapı) vs. Aşama 2 (Anlam) Sıralaması</h3>
                    <p className="cw-card-hint">
                      İncelemek istediğiniz ağacı seçin — sağda ikili kurucu ağacı çizilir.
                    </p>
                    <div className="cw-tree-selector-list">
                      {cykData.trees.map((entry, idx) => (
                        <button
                          key={`${entry.brackets}-${idx}`}
                          type="button"
                          className={`cw-tree-select-btn ${
                            idx === selectedTreeIdx ? 'cw-tree-select-btn--active' : ''
                          }`}
                          onClick={() => setSelectedTreeIdx(idx)}
                        >
                          <div className="cw-tree-select-head">
                            <span className="cw-rank">Aşama-1 #{entry.stage1_rank}</span>
                            {entry.stage2_rank !== null && (
                              <span
                                className={`cw-badge ${
                                  entry.is_primary_after_stage2 ? 'cw-badge--ok' : ''
                                }`}
                              >
                                Aşama-2 #{entry.stage2_rank}
                                {entry.is_primary_after_stage2 ? ' ★ Seçilen' : ''}
                              </span>
                            )}
                            {entry.is_colloquial_fallback && (
                              <span className="cw-badge cw-badge--warn">Gevşetilmiş</span>
                            )}
                          </div>
                          <code className="cw-bracket-str">{entry.brackets}</code>
                          <div className="cw-tree-scores">
                            <span>Yapısal prior: {entry.structural_prior.toFixed(3)}</span>
                            {entry.contextual_score !== null && (
                              <span>Anlamsal skor: {entry.contextual_score.toFixed(3)}</span>
                            )}
                          </div>
                        </button>
                      ))}
                    </div>
                  </div>

                  {cykData.trees[selectedTreeIdx] && (
                    <div className="cw-card">
                      <h3>3. İkili Sözdizim Ağacı (Seçili Dal)</h3>
                      <div className="cw-selected-tree-meta">
                        <span>
                          <strong>Kök Kural:</strong>{' '}
                          {cykData.trees[selectedTreeIdx].root_rule_label_tr}
                        </span>
                        {cykData.trees[selectedTreeIdx].tamlayan_text && (
                          <span>
                            <strong>Tamlayan:</strong>{' '}
                            {cykData.trees[selectedTreeIdx].tamlayan_text}
                          </span>
                        )}
                        {cykData.trees[selectedTreeIdx].tamlanan_text && (
                          <span>
                            <strong>Tamlanan:</strong>{' '}
                            {cykData.trees[selectedTreeIdx].tamlanan_text}
                          </span>
                        )}
                      </div>

                      <div className="cw-tree-canvas">
                        <SyntaxTreeView node={cykData.trees[selectedTreeIdx].tree} />
                      </div>

                      {cykData.trees[selectedTreeIdx].candidate_patterns.length > 0 && (
                        <div className="cw-tag-row">
                          <span>Çıkarılan aday örüntüler:</span>
                          {cykData.trees[selectedTreeIdx].candidate_patterns.map((pat) => (
                            <code key={pat} className="cw-pill">
                              {pat}
                            </code>
                          ))}
                        </div>
                      )}
                      {cykData.trees[selectedTreeIdx].stage2_explanation && (
                        <p className="cw-explain-note">
                          {cykData.trees[selectedTreeIdx].stage2_explanation}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* ================================================================= */}
      {/* MODULE 3: CONTEXTUAL WSD & LAYER-3 ABLATION LAB                   */}
      {/* ================================================================= */}
      {activeModule === 'context' && (
        <section className="cw-panel" aria-label="Bağlamsal Anlam ve Ablasyon Laboratuvarı">
          <div className="cw-explainer-strip">
            <div>
              <strong>Girdi:</strong> Çok anlamlı veya sol-tamlayan tuzaklı mekân adı
            </div>
            <div>
              <strong>İç Hesaplama:</strong> Bağlam Öncesi (Katman 2) vs. Bağlam Sonrası (WSD)
              olasılık kayması + Katman 3 Rol Çarpanları (<code>×1.04</code>, <code>×0.25</code>,{' '}
              <code>×0.00</code>) + Canlı Katman 3 AÇIK/KAPALI ablasyonu
            </div>
            <div>
              <strong>Neden Önemli?</strong> Katman 3 kapatıldığında sistemin neden &ldquo;İş Bankası
              Müzesi&rdquo;ni Banka sandığını veya &ldquo;Dondurma&rdquo;nın bağlamla nasıl sanayi
              anlamına kaydığını canlı kanıtlar.
            </div>
          </div>

          <div className="cw-presets">
            <span className="cw-presets-label">Hızlı Deneyler:</span>
            {CONTEXT_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className={`cw-chip ${ctxPhrase === p.phrase ? 'cw-chip--active' : ''}`}
                onClick={() => setCtxPhrase(p.phrase)}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="cw-controls-grid cw-controls-grid--one">
            <label className="cw-field">
              <span>Ablasyon ve WSD İncelemesi İçin Mekân Adı</span>
              <input
                type="text"
                value={ctxPhrase}
                onChange={(e) => setCtxPhrase(e.target.value)}
                placeholder="Örn: İş Bankası Müzesi veya Soğuk Hava Dondurma Tesisi"
              />
            </label>
          </div>

          {ctxError && <div className="cw-error">{ctxError}</div>}

          {ctxData && (
            <div className="cw-results-stack">
              <div
                className={`cw-banner ${
                  ctxData.ablation_changed_decision ? 'cw-banner--ok' : 'cw-banner--muted'
                }`}
              >
                <strong>Ablasyon Özeti:</strong> {ctxData.ablation_summary}
                {ctxLoading ? ' · güncelleniyor…' : ''}
              </div>

              {/* Layer 3A -> 3B Syntax-Directed Compositional Semantics Summary */}
              {((ctxData.spatial_adjuncts && ctxData.spatial_adjuncts.length > 0) ||
                (ctxData.composition_trace && ctxData.composition_trace.length > 0) ||
                ctxData.is_location_only_reference) && (
                <div className="cw-card">
                  <div className="cw-card-head-row">
                    <h3>Sözdizimi Güdümlü Bileşimsel Anlambilim (Katman 3A → 3B)</h3>
                    {ctxData.is_location_only_reference ? (
                      <span className="cw-badge cw-badge--warn">Salt Konum Referansı → Güvenli Çekinme</span>
                    ) : (
                      <span className="cw-badge cw-badge--ok">Ağaç Tabanlı Anlam Birleştirme</span>
                    )}
                  </div>
                  <div className="cw-sig-mini">
                    {ctxData.spatial_adjuncts && ctxData.spatial_adjuncts.length > 0 && (
                      <div className="cw-sig-line">
                        <strong>Konum Eklentisi (WHERE — Sınıflandırma Dışı):</strong>{' '}
                        {ctxData.spatial_adjuncts.map((a, i) => (
                          <span key={i} className="cw-badge cw-badge--warn" style={{ marginRight: 6 }}>
                            {a.raw_text} (referans: {a.landmark_text} · ilişki: {a.relation_surface})
                          </span>
                        ))}
                      </div>
                    )}
                    {ctxData.subject_entities && ctxData.subject_entities.length > 0 && (
                      <div className="cw-sig-line">
                        <strong>Asıl Mekân Öbeği (WHAT):</strong>{' '}
                        {ctxData.subject_entities.map((s, i) => (
                          <span key={i} className="cw-badge cw-badge--ok" style={{ marginRight: 6 }}>
                            {s.raw_text} [{s.composition_operator}]
                          </span>
                        ))}
                      </div>
                    )}
                    {ctxData.composition_trace && ctxData.composition_trace.length > 0 && (
                      <div style={{ marginTop: 6 }}>
                        <strong>Anlamsal Birleştirme İzi:</strong>
                        {ctxData.composition_trace.map((step, i) => (
                          <div key={i} className="cw-sig-line">
                            <small>
                              {i + 1}. {step}
                            </small>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Side-by-side Layer 3 ON vs OFF */}
              <div className="cw-two-col">
                <div className="cw-card cw-card--on">
                  <div className="cw-card-head-row">
                    <h3>Katman 3 AÇIK (Tam Sistem)</h3>
                    <span className="cw-badge cw-badge--ok">Sağ-Baş + WSD Aktif</span>
                  </div>
                  {ctxData.with_layer3.decisions.length === 0 ? (
                    <p className="cw-empty">Güvenli Çekinme (Abstain)</p>
                  ) : (
                    <div className="cw-decision-list">
                      {ctxData.with_layer3.decisions.map((d) => (
                        <div key={d.category_id} className="cw-decision-pill">
                          <strong>{d.category_path.join(' › ')}</strong>
                          <span>{pct(d.confidence)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="cw-sig-mini">
                    <strong>Üretilen Sinyaller ({ctxData.with_layer3.signals.length}):</strong>
                    {ctxData.with_layer3.signals.map((s, i) => (
                      <div key={i} className="cw-sig-line">
                        <code>{s.matched_text}</code> → <span>{s.concept_id}</span>{' '}
                        <strong>({s.weight.toFixed(2)})</strong>
                        <small>{s.reason}</small>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="cw-card cw-card--off">
                  <div className="cw-card-head-row">
                    <h3>Katman 3 KAPALI (Yalnızca Sözlük / Anahtar Kelime)</h3>
                    <span className="cw-badge cw-badge--warn">Ablasyon</span>
                  </div>
                  {ctxData.without_layer3.decisions.length === 0 ? (
                    <p className="cw-empty">Güvenli Çekinme (Abstain)</p>
                  ) : (
                    <div className="cw-decision-list">
                      {ctxData.without_layer3.decisions.map((d) => (
                        <div key={d.category_id} className="cw-decision-pill">
                          <strong>{d.category_path.join(' › ')}</strong>
                          <span>{pct(d.confidence)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  <div className="cw-sig-mini">
                    <strong>Üretilen Sinyaller ({ctxData.without_layer3.signals.length}):</strong>
                    {ctxData.without_layer3.signals.map((s, i) => (
                      <div key={i} className="cw-sig-line">
                        <code>{s.matched_text}</code> → <span>{s.concept_id}</span>{' '}
                        <strong>({s.weight.toFixed(2)})</strong>
                        <small>{s.reason}</small>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Per-Token Role Multiplier + WSD Before/After */}
              <div className="cw-card">
                <h3>Sözcük Rol Çarpanları &amp; Bağlamsal Anlam Kayması (WSD: Önce → Sonra)</h3>
                <p className="cw-card-hint">
                  Her kelimenin bağlam öncesi tek başına olasılığı ile cümle içi bağlam tetikleri
                  uygulandıktan sonraki olasılığını ve aldığı rol çarpanını inceleyin.
                </p>
                <div className="cw-wsd-list">
                  {ctxData.token_comparisons.map((tok) => (
                    <div
                      key={tok.token_index}
                      className={`cw-wsd-card ${
                        tok.sense_changed ? 'cw-wsd-card--shifted' : ''
                      }`}
                    >
                      <div className="cw-wsd-head">
                        <div className="cw-wsd-title">
                          <strong>{tok.raw_token}</strong>
                          <span className="cw-badge">{tok.phrase_role_label_tr}</span>
                          <span
                            className={`cw-mult-pill ${
                              tok.role_weight_multiplier === 0
                                ? 'cw-mult--zero'
                                : tok.role_weight_multiplier < 0.5
                                  ? 'cw-mult--low'
                                  : tok.role_weight_multiplier > 1.0
                                    ? 'cw-mult--boost'
                                    : ''
                            }`}
                          >
                            ×{tok.role_weight_multiplier.toFixed(2)}
                          </span>
                          {tok.sense_changed && (
                            <span className="cw-badge cw-badge--ok">
                              Anlam Kaydı: {tok.top_sense_before} → {tok.top_sense_after}
                            </span>
                          )}
                        </div>
                        <code className="cw-chain-sm">{tok.selected_chain}</code>
                      </div>
                      <p className="cw-subline">{tok.role_explanation}</p>

                      {tok.sense_shifts.length > 0 && (
                        <div className="cw-shift-table">
                          {tok.sense_shifts.map((sh, si) => (
                            <div key={`${sh.sense_id}-${si}`} className="cw-shift-row">
                              <div className="cw-shift-name">
                                <strong>{sh.sense_label}</strong>
                                {sh.concept_id && <small>{sh.concept_id}</small>}
                              </div>
                              <div className="cw-shift-bars">
                                <div className="cw-shift-metric">
                                  <span>Önce: {pct(sh.before_prob)}</span>
                                  <div className="cw-bar cw-bar--before">
                                    <div
                                      className="cw-bar-fill cw-bar-fill--before"
                                      style={{ width: `${sh.before_prob * 100}%` }}
                                    />
                                  </div>
                                </div>
                                <div className="cw-shift-metric">
                                  <span>Sonra: {pct(sh.after_prob)}</span>
                                  <div className="cw-bar">
                                    <div
                                      className="cw-bar-fill"
                                      style={{ width: `${sh.after_prob * 100}%` }}
                                    />
                                  </div>
                                </div>
                              </div>
                              <span
                                className={`cw-delta ${
                                  sh.delta > 0.01
                                    ? 'cw-delta--up'
                                    : sh.delta < -0.01
                                      ? 'cw-delta--down'
                                      : ''
                                }`}
                              >
                                {sh.delta > 0 ? `+${pct(sh.delta)}` : pct(sh.delta)}
                              </span>
                              {sh.matched_context_triggers.length > 0 && (
                                <div className="cw-triggers">
                                  Tetik: {sh.matched_context_triggers.join(', ')}
                                </div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* ================================================================= */}
      {/* MODULE 4: MULTI-SOURCE NOISY-OR FUSION & TOP-DOWN DESCENT LAB     */}
      {/* ================================================================= */}
      {activeModule === 'descent' && (
        <section className="cw-panel" aria-label="Kanıt Birleştirme ve İniş Laboratuvarı">
          <div className="cw-explainer-strip">
            <div>
              <strong>Girdi:</strong> Çoklu kaynak alanları (Ad, Menü, Yorum, Web, Marka, İşletmeci)
            </div>
            <div>
              <strong>İç Hesaplama:</strong> Yardımcı Sinyal Kapısı → Alt-Ağaç Noisy-OR Birleştirme{' '}
              <code>1 - ∏(1 - wᵢ)</code> → Yukarıdan Aşağı Eşik Denetimi (Top-Down Descent)
            </div>
            <div>
              <strong>Neden Önemli?</strong> Kaynakları tek tek kapatıp açarak veya eşik kaydırıcıyı
              oynatarak sistemin neden bir alt kategoriye indiğini, neden üstte durduğunu ya da neden
              çekindiğini adım adım izleyebilirsiniz.
            </div>
          </div>

          <div className="cw-presets">
            <span className="cw-presets-label">Hızlı Senaryolar:</span>
            {DESCENT_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className={`cw-chip ${descName === p.name ? 'cw-chip--active' : ''}`}
                onClick={() => {
                  setDescName(p.name)
                  setDescMenu(p.menu)
                  setDescReviews(p.reviews)
                  setDescWebsite(p.website)
                  setDescBrand(p.brand)
                  setDescOperator(p.operator)
                  setEnName(true)
                  setEnMenu(true)
                  setEnReviews(true)
                  setEnWebsite(true)
                  setEnBrand(true)
                  setEnOperator(true)
                  setDescOffset(0)
                }}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="cw-sources-grid">
            {(
              [
                ['Ad (name)', descName, setDescName, enName, setEnName, 'Mekân adı'],
                ['Menü (menu)', descMenu, setDescMenu, enMenu, setEnMenu, 'Örn: hamsi, kebap, kahve'],
                ['Yorumlar (reviews)', descReviews, setDescReviews, enReviews, setEnReviews, 'Kullanıcı yorumları'],
                ['Web Sitesi (website)', descWebsite, setDescWebsite, enWebsite, setEnWebsite, 'https://...'],
                ['Marka (brand)', descBrand, setDescBrand, enBrand, setEnBrand, 'Marka adı'],
                ['İşletmeci (operator)', descOperator, setDescOperator, enOperator, setEnOperator, 'Örn: Kadıköy Belediyesi'],
              ] as const
            ).map(([label, val, setVal, enabled, setEnabled, placeholder]) => (
              <div
                key={label}
                className={`cw-source-box ${enabled ? '' : 'cw-source-box--disabled'}`}
              >
                <label className="cw-toggle-row">
                  <input
                    type="checkbox"
                    checked={enabled}
                    onChange={(e) => setEnabled(e.target.checked)}
                  />
                  <strong>{label}</strong>
                </label>
                <input
                  type="text"
                  value={val}
                  disabled={!enabled}
                  onChange={(e) => setVal(e.target.value)}
                  placeholder={placeholder}
                />
              </div>
            ))}
          </div>

          <div className="cw-controls-grid cw-controls-grid--two">
            <label className="cw-field">
              <span>
                İniş Eşiği Kaydırma (<code>{descOffset >= 0 ? `+${descOffset.toFixed(2)}` : descOffset.toFixed(2)}</code>)
              </span>
              <input
                type="range"
                min={-0.2}
                max={0.2}
                step={0.02}
                value={descOffset}
                onChange={(e) => setDescOffset(Number(e.target.value))}
              />
              <small>
                Eksi değerler daha kolay alt dala inmeyi sağlar; artı değerler sistemi daha temkinli
                yapar (üstte durma veya çekinme).
              </small>
            </label>

            <div className="cw-field">
              <span>Katman-3 Morfo-Sözdizim Çözücüsü</span>
              <label className="cw-toggle-row">
                <input
                  type="checkbox"
                  checked={descUseL3}
                  onChange={(e) => setDescUseL3(e.target.checked)}
                />
                <span>
                  {descUseL3
                    ? 'AÇIK (Sağ-baş baskınlığı ve WSD aktif)'
                    : 'KAPALI (Ham sözlük eşleşmesiyle Noisy-OR)'}
                </span>
              </label>
            </div>
          </div>

          {descError && <div className="cw-error">{descError}</div>}

          {descData && (
            <div className="cw-results-stack">
              {/* Final Outcome Banner */}
              <div
                className={`cw-banner ${
                  descData.abstained ? 'cw-banner--warn' : 'cw-banner--ok'
                }`}
              >
                {descData.abstained ? (
                  <>
                    <strong>Güvenli Çekinme (Abstain):</strong> {descData.abstain_explanation}
                  </>
                ) : (
                  <div className="cw-final-decisions-row">
                    <strong>Nihai Karar:</strong>
                    {descData.decisions.map((d) => (
                      <span key={d.category_id} className="cw-final-chip">
                        {d.category_path.join(' › ')} ({pct(d.confidence)}) ·{' '}
                        <em>{d.stopping_reason_tr}</em>
                      </span>
                    ))}
                  </div>
                )}
                {descLoading ? ' · güncelleniyor…' : ''}
              </div>

              <div className="cw-meta-bar">
                <span>
                  Aktif kaynaklar: <strong>{descData.active_sources.join(', ') || 'yok'}</strong>
                </span>
                <span>
                  Ham sinyal: <strong>{descData.raw_signal_count}</strong> · Etkin:{' '}
                  <strong>{descData.effective_signal_count}</strong> · Engellenen yardımcı sinyal:{' '}
                  <strong>{descData.gated_auxiliary_count}</strong>
                </span>
                <span>
                  Süre: <strong>{descData.elapsed_ms} ms</strong>
                </span>
              </div>

              {/* Root Evaluations + Step-by-Step Descent Trace */}
              <div className="cw-two-col">
                <div className="cw-card">
                  <h3>1. Kök Kategori Noisy-OR Değerlendirmesi</h3>
                  <p className="cw-card-hint">
                    Her ana sektörün tüm alt ağaç sinyalleri <code>1 - ∏(1 - wᵢ)</code> ile
                    birleştirilir ve kök eşiğiyle karşılaştırılır.
                  </p>
                  {descData.root_evaluations.length === 0 ? (
                    <p className="cw-empty">Hiçbir kök kategoride kanıt oluşmadı.</p>
                  ) : (
                    <div className="cw-gate-rows">
                      {descData.root_evaluations.map((r) => (
                        <div
                          key={r.concept_id}
                          className={`cw-gate-row ${
                            r.selected ? 'cw-gate-row--selected' : ''
                          }`}
                        >
                          <div className="cw-gate-row-top">
                            <strong>{r.label}</strong>
                            <span>
                              Skor <strong>{r.subtree_prob.toFixed(3)}</strong> / Eşik{' '}
                              <code>{r.effective_threshold.toFixed(2)}</code>
                            </span>
                          </div>
                          <div className="cw-threshold-bar">
                            <div
                              className={`cw-threshold-fill ${
                                r.selected
                                  ? 'cw-threshold-fill--pass'
                                  : 'cw-threshold-fill--fail'
                              }`}
                              style={{ width: `${Math.min(100, r.subtree_prob * 100)}%` }}
                            />
                            <div
                              className="cw-threshold-marker"
                              style={{ left: `${Math.min(100, r.effective_threshold * 100)}%` }}
                              title={`Eşik: ${r.effective_threshold}`}
                            />
                          </div>
                          <small>{r.note}</small>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="cw-card">
                  <h3>2. Adım Adım Yukarıdan Aşağı İniş (Top-Down Descent)</h3>
                  <p className="cw-card-hint">
                    Her düzeyde çocuk kategoriler eşikle sınanır; eşiği geçen çocuk yoksa sistem
                    uydurmak yerine o düğümde güvenle durur.
                  </p>
                  {descData.descent_steps.length === 0 ? (
                    <p className="cw-empty">
                      Hiçbir kök eşiği geçemediği için iniş başlamadı (Güvenli Çekinme).
                    </p>
                  ) : (
                    <div className="cw-descent-steps">
                      {descData.descent_steps.map((step) => (
                        <div key={`${step.depth}-${step.concept_id}`} className="cw-descent-card">
                          <div className="cw-descent-head">
                            <span className="cw-rank">Derinlik {step.depth}</span>
                            <strong>{step.category_path.join(' › ')}</strong>
                            <span className="cw-badge">
                              Noisy-OR: {step.subtree_prob.toFixed(3)}
                            </span>
                          </div>
                          <div
                            className={`cw-outcome-tag cw-outcome-tag--${step.outcome}`}
                          >
                            {step.outcome_label_tr}
                          </div>

                          {step.children_evaluated.length > 0 && (
                            <div className="cw-children-checks">
                              {step.children_evaluated.map((ch) => (
                                <div key={ch.concept_id} className="cw-child-check-row">
                                  <div className="cw-gate-row-top">
                                    <span>
                                      {ch.selected ? '✓ ' : '× '}
                                      <strong>{ch.label}</strong>
                                    </span>
                                    <span>
                                      {ch.subtree_prob.toFixed(3)} / eşik{' '}
                                      <code>{ch.effective_threshold.toFixed(2)}</code>
                                    </span>
                                  </div>
                                  <small>{ch.note}</small>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Signal Audit Table */}
              <div className="cw-card">
                <h3>3. Kaynak Sinyalleri &amp; Yardımcı Sinyal Kapısı (Auxiliary Gate)</h3>
                {descData.signals.length === 0 ? (
                  <p className="cw-empty">Kaynaklardan çıkarılmış kanıt sinyali yok.</p>
                ) : (
                  <div className="cw-sig-audit-list">
                    {descData.signals.map((sig, idx) => (
                      <div
                        key={idx}
                        className={`cw-sig-audit-row ${
                          sig.was_gated_out ? 'cw-sig-audit-row--gated' : ''
                        }`}
                      >
                        <span className="cw-badge">{sig.field}</span>
                        <code>{sig.matched_text}</code>
                        <span>→ {sig.concept_path.join(' › ')}</span>
                        <strong>w={sig.weight.toFixed(2)}</strong>
                        {sig.was_gated_out && (
                          <span className="cw-badge cw-badge--warn">
                            Yardımcı Kapı Engelledi (Sahiplik sinyali rakip kök açamaz)
                          </span>
                        )}
                        <small>{sig.reason}</small>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      {/* ================================================================= */}
      {/* MODULE 5: CONCEPT DISCOVERY & SAFETY GATE DIAGNOSTICS             */}
      {/* ================================================================= */}
      {activeModule === 'discovery' && (
        <section className="cw-panel" aria-label="Kavram Keşfi ve Güvenlik Kapısı Laboratuvarı">
          <div className="cw-explainer-strip">
            <div>
              <strong>Girdi:</strong> Elle POI listesi veya canlı AnythingPOI Turkey örneklemi
            </div>
            <div>
              <strong>İç Hesaplama:</strong> 6 Biçim-Sözdizim Çerçevesi Birleştirme → Bağlam
              Çeşitliliği (<code>Accessor Variety ≥ 2</code>) → Sözlük Kelimesi Freni → Baş-Öncesi
              Soyadı <code>-CI</code> Koruması → Kesmeli Ek / Alfabe Filtresi
            </div>
            <div>
              <strong>Neden Önemli?</strong> Sistemin sadece <em>neyi keşfettiğini</em> değil,
              &ldquo;Akıncı Market&rdquo;, &ldquo;Ocağı&rdquo; veya &ldquo;Soğuk&rdquo; gibi tuzak
              adayları <em>hangi kuralla engellediğini</em> şeffafça gösterir.
            </div>
          </div>

          <div className="cw-presets">
            <span className="cw-presets-label">Hızlı Test Kümeleri:</span>
            {DISCOVERY_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                className="cw-chip"
                onClick={() => {
                  setDiscSource(p.source)
                  if (p.source === 'manual') {
                    setDiscText(p.pois.join('\n'))
                  }
                  void executeDiscoveryGates({ source: p.source, pois: p.pois })
                }}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="cw-controls-grid cw-controls-grid--two">
            <div className="cw-field">
              <span>Veri Kaynağı</span>
              <div className="cw-segmented">
                <button
                  type="button"
                  className={discSource === 'manual' ? 'active' : ''}
                  onClick={() => setDiscSource('manual')}
                >
                  Elle POI Listesi
                </button>
                <button
                  type="button"
                  className={discSource === 'anythingpoi' ? 'active' : ''}
                  onClick={() => setDiscSource('anythingpoi')}
                >
                  AnythingPOI Turkey
                </button>
              </div>

              {discSource === 'manual' ? (
                <textarea
                  rows={7}
                  value={discText}
                  onChange={(e) => setDiscText(e.target.value)}
                  placeholder="Her satıra bir mekân adı yazın..."
                />
              ) : (
                <div className="cw-anythingpoi-box">
                  <div className="cw-num-row">
                    <label className="cw-num-field">
                      <span>Örneklem Büyüklüğü (üst sınır yok)</span>
                      <input
                        type="number"
                        min={2}
                        step={50}
                        value={discMaxPois}
                        onChange={(e) => {
                          const v = Number(e.target.value)
                          if (Number.isFinite(v) && v >= 2) setDiscMaxPois(Math.floor(v))
                        }}
                      />
                    </label>
                    <label className="cw-num-field">
                      <span>Tohum (seed)</span>
                      <input
                        type="number"
                        min={0}
                        max={999999}
                        value={discSeed}
                        onChange={(e) => {
                          const v = Number(e.target.value)
                          if (Number.isFinite(v) && v >= 0) setDiscSeed(Math.floor(v))
                        }}
                      />
                    </label>
                  </div>
                  <div className="cw-presets">
                    {[100, 250, 500, 1000, 2500].map((n) => (
                      <button
                        key={n}
                        type="button"
                        className={`cw-chip ${discMaxPois === n ? 'cw-chip--active' : ''}`}
                        onClick={() => setDiscMaxPois(n)}
                      >
                        {n} POI
                      </button>
                    ))}
                  </div>
                  <div className="cw-sample-editor">
                    <div className="cw-sample-editor-head">
                      <span>
                        Güncel AnythingPOI Örneklemi (
                        <strong>
                          {discSampleText
                            ? discSampleText.split('\n').filter((l) => l.trim()).length
                            : 0}
                        </strong>{' '}
                        kayıt)
                      </span>
                      {discSampleDirty && (
                        <span className="cw-badge cw-badge--warn">
                          Çalışma kopyası düzenlendi
                        </span>
                      )}
                    </div>
                    <textarea
                      rows={7}
                      value={discSampleText}
                      onChange={(e) => {
                        setDiscSampleText(e.target.value)
                        setDiscSampleDirty(true)
                      }}
                      placeholder="AnythingPOI'den örneklem çekildiğinde tüm mekân adları burada kaydırılabilir ve düzenlenebilir olarak görünür..."
                    />
                    <small>
                      Burada yaptığınız ekleme/düzenlemeler yalnızca bu deney içindir; orijinal
                      AnythingPOI veri dosyasını değiştirmez.
                    </small>
                  </div>
                </div>
              )}
            </div>

            <div className="cw-field">
              <span>Keşif Parametreleri</span>
              <div className="cw-inline-slider">
                <span>Minimum tekrar (min_support): {discMinSupport}</span>
                <input
                  type="range"
                  min={2}
                  max={10}
                  step={1}
                  value={discMinSupport}
                  onChange={(e) => setDiscMinSupport(Number(e.target.value))}
                />
              </div>
              <label className="cw-toggle-row">
                <input
                  type="checkbox"
                  checked={discIncludeKnown}
                  onChange={(e) => setDiscIncludeKnown(e.target.checked)}
                />
                <span>Ontolojide zaten kayıtlı bilinen örüntüleri de göster</span>
              </label>
              <div className="cw-btn-row">
                <button
                  type="button"
                  className="cw-primary-btn"
                  disabled={discLoading}
                  onClick={() => void executeDiscoveryGates()}
                >
                  {discLoading
                    ? 'Keşif & Kapı Tanısı Çalışıyor…'
                    : discSource === 'anythingpoi'
                      ? "AnythingPOI'den Yeni Örneklem Çek & Çalıştır"
                      : 'Keşif & Güvenlik Kapılarını Çalıştır'}
                </button>
                {discSource === 'anythingpoi' && discSampleText.trim().length > 0 && (
                  <button
                    type="button"
                    className="cw-secondary-btn"
                    disabled={discLoading}
                    onClick={() =>
                      void executeDiscoveryGates({ useEditedSample: true })
                    }
                  >
                    {discSampleDirty
                      ? 'Düzenlenmiş Örneklemle Tekrar Çalıştır'
                      : 'Mevcut Örneklemle Tekrar Çalıştır'}
                  </button>
                )}
                {discLoading && (
                  <button
                    type="button"
                    className="cw-cancel-btn"
                    disabled={Boolean(discJob?.cancel_requested)}
                    onClick={() => void handleCancelDiscovery()}
                  >
                    {discJob?.cancel_requested ? 'İptal Ediliyor…' : 'İptal Et'}
                  </button>
                )}
              </div>

              {discLoading && discJob && (
                <div className="cw-progress-panel" role="status" aria-live="polite">
                  <div className="cw-progress-head">
                    <strong>{discJob.stage_label_tr}</strong>
                    <span className="cw-progress-pct">%{Math.round(discJob.progress_pct)}</span>
                  </div>
                  <div className="cw-bar cw-bar--progress">
                    <div
                      className="cw-bar-fill cw-bar-fill--animated"
                      style={{ width: `${Math.min(100, Math.max(2, discJob.progress_pct))}%` }}
                    />
                  </div>
                  <div className="cw-progress-meta">
                    <span>
                      Geçen süre: <strong>{formatDurationMs(discJob.elapsed_ms)}</strong>
                    </span>
                    <span>
                      Tahmini kalan:{' '}
                      <strong>
                        {discJob.estimated_remaining_ms !== null
                          ? `~${formatDurationMs(discJob.estimated_remaining_ms)}`
                          : 'hesaplanıyor…'}
                      </strong>
                    </span>
                    {discJob.total_pois > 0 && (
                      <span>
                        İlerleme: <strong>{discJob.processed_pois} / {discJob.total_pois} POI</strong>
                      </span>
                    )}
                  </div>
                </div>
              )}

              {!discLoading && discCancelNotice && (
                <div className="cw-banner cw-banner--warn">
                  <strong>İptal Edildi:</strong> {discCancelNotice}
                </div>
              )}
            </div>
          </div>

          {discError && <div className="cw-error">{discError}</div>}

          {discData && (
            <div className="cw-results-stack">
              <div className="cw-meta-bar">
                <span>
                  Taranan kayıt: <strong>{discData.poi_count}</strong>
                </span>
                <span>
                  Kavram paradigması: <strong>{discData.accepted_paradigms.length}</strong> ·
                  Örüntü: <strong>{discData.accepted_patterns.length}</strong> · Kapı kaydı:{' '}
                  <strong>{discData.gate_diagnostics.length}</strong>
                </span>
                <span>
                  Süre: <strong>{discData.elapsed_ms} ms</strong>
                </span>
              </div>

              {/* Safety Gate Diagnostics */}
              <div className="cw-card">
                <div className="cw-card-head-row">
                  <h3>1. Güvenlik Kapısı (Gate) Tanı Akışı — Neden Engellendi / Uyarıldı / Geçti?</h3>
                  <div className="cw-segmented cw-segmented--sm">
                    {(
                      [
                        ['all', 'Tümü'],
                        ['blocked', 'Engellenenler'],
                        ['warned', 'Frenlenenler'],
                        ['passed', 'Geçenler'],
                      ] as const
                    ).map(([val, lbl]) => (
                      <button
                        key={val}
                        type="button"
                        className={discGateFilter === val ? 'active' : ''}
                        onClick={() => setDiscGateFilter(val)}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>

                {filteredDiagnostics.length === 0 ? (
                  <p className="cw-empty">Bu filtrede kapı kaydı bulunmuyor.</p>
                ) : (
                  <div className="cw-diag-grid">
                    {filteredDiagnostics.map((item, idx) => (
                      <article
                        key={`${item.gate_name}-${item.candidate}-${idx}`}
                        className={`cw-diag-card cw-diag-card--${item.outcome}`}
                      >
                        <div className="cw-diag-top">
                          <span className={`cw-gate-pill cw-gate-pill--${item.outcome}`}>
                            {item.outcome === 'blocked'
                              ? 'ENGELLENDİ'
                              : item.outcome === 'warned'
                                ? 'FRENLENDİ (UZMAN ONAYI)'
                                : 'KAPIDAN GEÇTİ'}
                          </span>
                          <span className="cw-diag-gate-name">{item.gate_name_tr}</span>
                        </div>
                        <strong>{item.candidate}</strong>
                        <p>{item.explanation}</p>
                        {item.sample_pois.length > 0 && (
                          <div className="cw-subline">
                            Örnekler: <em>{item.sample_pois.join(' · ')}</em>
                          </div>
                        )}
                      </article>
                    ))}
                  </div>
                )}
              </div>

              {/* Accepted Paradigms & Patterns */}
              <div className="cw-two-col">
                <div className="cw-card">
                  <h3>2. Kabul Edilen Kavram Paradigmaları ({discData.accepted_paradigms.length})</h3>
                  {discData.accepted_paradigms.length === 0 ? (
                    <p className="cw-empty">Eşiği geçen yeni kavram paradigması bulunamadı.</p>
                  ) : (
                    <div className="cw-mini-list">
                      {discData.accepted_paradigms.map((cp) => (
                        <div key={cp.concept_lemma} className="cw-mini-row">
                          <div className="cw-mini-row-head">
                            <strong>
                              {cp.canonical_concept_label} → {cp.proposed_category_label}
                            </strong>
                            <span className="cw-badge cw-badge--ok">
                              {cp.taxonomy_action_label_tr} ({pct(cp.confidence)})
                            </span>
                          </div>
                          {cp.suggested_parent_label && (
                            <div className="cw-subline">
                              Önerilen üst kategori: <strong>{cp.suggested_parent_label}</strong> ·{' '}
                              {cp.paradigm_richness} çerçeve · {cp.distinct_instance_count} farklı
                              işletme
                            </div>
                          )}
                          <div className="cw-tag-row">
                            {cp.observed_frame_labels_tr.map((f) => (
                              <span key={f} className="cw-pill">
                                {f}
                              </span>
                            ))}
                          </div>
                          {cp.parent_induction_evidence.length > 0 && (
                            <div className="cw-subline">
                              Üst kategori kanıtı: {cp.parent_induction_evidence.join(' | ')}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="cw-card">
                  <h3>3. Dağılımsal Örüntü Adayları ({discData.accepted_patterns.length})</h3>
                  {discData.accepted_patterns.length === 0 ? (
                    <p className="cw-empty">Örüntü adayı bulunamadı.</p>
                  ) : (
                    <div className="cw-mini-list">
                      {discData.accepted_patterns.slice(0, 12).map((pat) => (
                        <div key={pat.pattern_key} className="cw-mini-row">
                          <div className="cw-mini-row-head">
                            <strong>{pat.canonical_label}</strong>
                            <span
                              className={`cw-badge ${
                                pat.is_common_dictionary_word &&
                                pat.role === 'proper_entity_candidate'
                                  ? 'cw-badge--warn'
                                  : ''
                              }`}
                            >
                              {pat.role_label_tr} ({pct(pat.confidence)})
                            </span>
                          </div>
                          <div className="cw-subline">{pat.rationale}</div>
                          <div className="cw-subline">
                            <em>{pat.expert_review_note}</em>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>

              {/* Section 4: Grammatical -> Semantic Construction Schemas & 3-Level Convergence */}
              <div className="cw-two-col">
                <div className="cw-card">
                  <h3>
                    4. Dilbilgisel Kalıptan Anlamsal Şemaya Soyutlama (
                    {discData.construction_schemas?.length ?? 0})
                  </h3>
                  <p className="cw-card-hint">
                    Sistem önce saf dilbilgisel kuruluşları (örn. <code>X&apos;in [M] Y&apos;si</code>,{' '}
                    <code>X-CI + Kişi</code>, <code>Özel Ad + [X + Y-(lAr)I]</code>) yakalar, sonra
                    slotlara anlamsal rol atayarak ortak şemaları çıkarır.
                  </p>
                  {!discData.construction_schemas ||
                  discData.construction_schemas.length === 0 ? (
                    <p className="cw-empty">
                      En az {discMinSupport} kayıtta tekrarlayan dilbilgisel/anlamsal şema bulunamadı.
                    </p>
                  ) : (
                    <div className="cw-mini-list">
                      {discData.construction_schemas.map((sc) => (
                        <div key={sc.schema_id} className="cw-mini-row">
                          <div className="cw-mini-row-head">
                            <strong>{sc.semantic_template}</strong>
                            <span className="cw-badge cw-badge--ok">
                              {sc.support} POI · {sc.inferred_domain_label}
                            </span>
                          </div>
                          <div className="cw-subline">
                            <strong>Dilbilgisel Kalıp:</strong> <code>{sc.grammatical_template}</code>{' '}
                            ({sc.grammatical_label_tr})
                          </div>
                          <div className="cw-subline">
                            <strong>Anlamsal Yorum:</strong> {sc.semantic_meaning_tr}
                          </div>
                          <div className="cw-tag-row">
                            {sc.extracted_concept_slots.length > 0 && (
                              <span className="cw-pill cw-pill--deriv">
                                Uzmanlık/Kavram Slotu: {sc.extracted_concept_slots.join(', ')}
                              </span>
                            )}
                            {sc.extracted_entity_slots.length > 0 && (
                              <span className="cw-pill">
                                Özel İsim Slotu (Kategori Açılmaz):{' '}
                                {sc.extracted_entity_slots.join(', ')}
                              </span>
                            )}
                            {sc.extracted_head_slots.length > 0 && (
                              <span className="cw-pill cw-pill--infl">
                                Mekân/Baş Slotu: {sc.extracted_head_slots.join(', ')}
                              </span>
                            )}
                          </div>
                          <div className="cw-subline">
                            Örnekler: <em>{sc.sample_pois.join(' · ')}</em>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="cw-card">
                  <h3>
                    5. 3 Düzeyli Yakınlaşma: Kelime → Dilbilgisi → Anlamsal Şema (
                    {discData.similarity_convergences?.length ?? 0})
                  </h3>
                  <p className="cw-card-hint">
                    Saf kelime bazında birbirinden çok uzak görünen mekân adlarının dilbilgisi ve
                    anlamsal şema katmanları eklendiğinde nasıl yakınlaştığını gösterir.
                  </p>
                  {!discData.similarity_convergences ||
                  discData.similarity_convergences.length === 0 ? (
                    <p className="cw-empty">
                      Bu veri kümesinde düşük kelime benzerliğine rağmen yüksek anlamsal şema
                      yakınlaşması gösteren çift bulunmadı.
                    </p>
                  ) : (
                    <div className="cw-mini-list">
                      {discData.similarity_convergences.map((pair, idx) => (
                        <div key={`${pair.poi_a}-${pair.poi_b}-${idx}`} className="cw-mini-row">
                          <div className="cw-mini-row-head">
                            <strong>{pair.poi_a}</strong>
                            <span>↔</span>
                            <strong>{pair.poi_b}</strong>
                          </div>
                          <div className="cw-tag-row">
                            <span className="cw-badge">
                              1. Kelime Benzerliği: {pct(pair.surface_similarity)}
                            </span>
                            <span className="cw-badge cw-badge--accent">
                              2. Dilbilgisi: {pct(pair.grammatical_similarity)}
                            </span>
                            <span className="cw-badge cw-badge--ok">
                              3. Anlamsal Şema: {pct(pair.semantic_schema_similarity)}
                            </span>
                          </div>
                          <div className="cw-subline">
                            <strong>Ortak Şema:</strong> <code>{pair.shared_semantic_schema}</code>
                          </div>
                          <div className="cw-subline">{pair.explanation_tr}</div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  )
}
