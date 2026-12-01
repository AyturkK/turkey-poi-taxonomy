import { useEffect, useMemo, useState } from 'react'
import {
  type CustomLabPOI,
  type DatasetPreset,
  type LabCatalogResponse,
  type LabRunRequest,
  type LabRunResponse,
  type PipelineId,
  type POIBranchDecision,
  type POIDecisionInspection,
  type SavedTaxonomyItem,
  type TaxonomyTreeNode,
  deleteSavedLabTaxonomy,
  fetchLabCatalog,
  fetchSavedLabTaxonomies,
  renameSavedLabTaxonomy,
  runLabExperiment,
  saveLabTaxonomy,
} from '../api/lab'
import './PipelineLab.css'

function pathsEqual(a: string[], b: string[]): boolean {
  return a.length === b.length && a.every((seg, idx) => seg === b[idx])
}

function pathStartsWith(candidate: string[], prefix: string[]): boolean {
  return (
    candidate.length >= prefix.length &&
    prefix.every((seg, idx) => candidate[idx] === seg)
  )
}

interface FilteredDecisionEntry {
  decision: POIDecisionInspection
  placement: 'unfiltered' | 'direct' | 'subbranch'
  matchedPath: string[]
  relativeSubPath: string[]
}

const PARTITION_LABELS: Record<string, string> = {
  Accommodation: 'Konaklama',
  Community: 'Topluluk',
  Culture_and_History: 'Kültür & Tarih',
  Education: 'Eğitim',
  Entertainment: 'Eğlence',
  Finance: 'Finans',
  Food_and_Beverage: 'Yeme & İçme',
  Government: 'Kamu',
  Healthcare: 'Sağlık',
  Infrastructure: 'Altyapı',
  Other___Uncategorized: 'Diğer / Belirsiz',
  Parks_and_Nature: 'Park & Doğa',
  Professional_and_Business: 'İş & Ticaret',
  Retail: 'Alışveriş',
  Services: 'Hizmetler',
  Sports_and_Fitness: 'Spor',
  Tourism_and_Recreation: 'Turizm',
  Transportation: 'Ulaşım',
}

const PHRASE_ROLE_LABELS: Record<string, string> = {
  CONCEPT_HEAD: 'Kavram Başı',
  COMPOUND_CONCEPT_HEAD: 'Bileşik Kavram Başı',
  COMPOUND_CONCEPT_MODIFIER: 'Tür Tamlayanı',
  PRIMARY_CONCRETE_HEAD: 'Somut Baş',
  TRANSPARENT_CONTAINER_HEAD: 'Saydam Baş',
  GOVERNING_DOMAIN_MODIFIER: 'Alan Tamlayanı',
  SUPPRESSED_POSSESSOR_MODIFIER: 'Bastırılan Tamlayan',
  PROPER_ACRONYM: 'Özel Ad (Kısaltma)',
  TITLED_PERSON: 'Ünvanlı Kişi / Özel Ad',
  PROPER_ENTITY: 'Özel Ad / Marka',
  HONORIFIC_TITLE: 'Ünvan',
  LOCATION_QUALIFIER: 'Yer Belirteci',
  PEELED_LEGAL_SHELL: 'Hukuki Kabuk',
  ADDRESS_HEAD: 'Adres Başı',
  PROPER_MODIFIER: 'Özel Ad',
  UNRESOLVED: 'Sözlük Dışı',
}

function formatDelta(current: number, baseline: number, isPercent = false): string {
  const diff = current - baseline
  if (Math.abs(diff) < 0.0005) return '0'
  const sign = diff > 0 ? '+' : ''
  return isPercent ? `${sign}${(diff * 100).toFixed(1)} puan` : `${sign}${diff.toFixed(3)}`
}

interface TreeBranchProps {
  node: TaxonomyTreeNode
  depth: number
  parentPath: string[]
  selectedNodePath: string[] | null
  onSelectNode: (path: string[] | null) => void
}

function TreeBranch({
  node,
  depth,
  parentPath,
  selectedNodePath,
  onSelectNode,
}: TreeBranchProps) {
  const [expanded, setExpanded] = useState(depth < 1)
  const hasChildren = node.children.length > 0
  const currentPath = [...parentPath, node.label]
  const isSelected =
    selectedNodePath !== null && pathsEqual(selectedNodePath, currentPath)

  return (
    <div className="lab-tree-branch" style={{ marginLeft: depth === 0 ? 0 : 16 }}>
      <div className={`lab-tree-row ${isSelected ? 'lab-tree-row--selected' : ''}`}>
        {hasChildren ? (
          <button
            type="button"
            className="lab-tree-toggle"
            onClick={() => setExpanded((prev) => !prev)}
            aria-label={expanded ? 'Daralt' : 'Genişlet'}
          >
            {expanded ? '▾' : '▸'}
          </button>
        ) : (
          <span className="lab-tree-leaf-dot" aria-hidden="true">•</span>
        )}

        <button
          type="button"
          className="lab-tree-label-btn"
          onClick={() => onSelectNode(isSelected ? null : currentPath)}
        >
          <span className="lab-tree-label">{node.label}</span>
          <span className="lab-tree-counts">
            <strong>{node.subtree_count}</strong> POI
            {node.direct_count > 0 && node.direct_count !== node.subtree_count
              ? ` (${node.direct_count} doğrudan)`
              : ''}
          </span>
        </button>
      </div>

      {node.sample_pois.length > 0 && (expanded || !hasChildren) && (
        <div className="lab-tree-samples">
          {node.sample_pois.slice(0, 4).join(' · ')}
        </div>
      )}

      {hasChildren && expanded && (
        <div className="lab-tree-children">
          {node.children.map((child) => (
            <TreeBranch
              key={child.id}
              node={child}
              depth={depth + 1}
              parentPath={currentPath}
              selectedNodePath={selectedNodePath}
              onSelectNode={onSelectNode}
            />
          ))}
        </div>
      )}
    </div>
  )
}

interface PipelineLabProps {
  onOpenInMap?: (taxonomyId: string) => void
}

function formatSavedDate(iso: string): string {
  if (!iso) return ''
  const dt = new Date(iso)
  if (Number.isNaN(dt.getTime())) return ''
  return dt.toLocaleString('tr-TR', {
    day: '2-digit',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function PipelineLab({ onOpenInMap }: PipelineLabProps = {}) {
  const [catalog, setCatalog] = useState<LabCatalogResponse | null>(null)
  const [catalogError, setCatalogError] = useState<string | null>(null)

  // Experiment request state
  const [selectedPartitions, setSelectedPartitions] = useState<string[]>([
    'Food_and_Beverage',
    'Healthcare',
    'Culture_and_History',
  ])
  const [perPartition, setPerPartition] = useState(20)
  const [seed, setSeed] = useState(9999)
  const [useExternalObs, setUseExternalObs] = useState(false)
  const [customPois, setCustomPois] = useState<CustomLabPOI[]>([])

  // Custom POI builder inputs
  const [customName, setCustomName] = useState('')
  const [customMenu, setCustomMenu] = useState('')
  const [customWebsite, setCustomWebsite] = useState('')
  const [customReviews, setCustomReviews] = useState('')

  // Pipeline & step control
  const [pipelineId, setPipelineId] = useState<PipelineId>('turkiye-hybrid-engine')
  const [stopAfterStage, setStopAfterStage] = useState<1 | 2 | 3>(3)
  const [minSupport, setMinSupport] = useState(3)
  const [minSubsumption, setMinSubsumption] = useState(0.6)
  const [calibrateCues, setCalibrateCues] = useState(true)
  const [secondaryBranchRatio, setSecondaryBranchRatio] = useState(0.72)

  // Execution results & comparison state
  const [runResult, setRunResult] = useState<LabRunResponse | null>(null)
  const [pinnedRun, setPinnedRun] = useState<LabRunResponse | null>(null)
  const [isRunning, setIsRunning] = useState(false)
  const [runError, setRunError] = useState<string | null>(null)

  // Save & saved-record management state
  const [savedTaxonomies, setSavedTaxonomies] = useState<SavedTaxonomyItem[]>([])
  const [savedManagerOpen, setSavedManagerOpen] = useState(false)
  const [saveBoxOpen, setSaveBoxOpen] = useState(false)
  const [saveTitle, setSaveTitle] = useState('')
  const [isSaving, setIsSaving] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [lastSavedItem, setLastSavedItem] = useState<SavedTaxonomyItem | null>(null)
  const [editingSaveId, setEditingSaveId] = useState<string | null>(null)
  const [editingTitle, setEditingTitle] = useState('')
  const [confirmDeleteSaveId, setConfirmDeleteSaveId] = useState<string | null>(null)
  const [managingSaveId, setManagingSaveId] = useState<string | null>(null)

  // Inspection UI state
  const [activeStageTab, setActiveStageTab] = useState<1 | 2 | 3>(3)
  const [stage1Query, setStage1Query] = useState('')
  const [stage2Query, setStage2Query] = useState('')
  const [poiSearch, setPoiSearch] = useState('')
  const [poiStatusFilter, setPoiStatusFilter] = useState<
    'all' | 'assigned' | 'unassigned' | 'ancestor_stop'
  >('all')
  const [selectedTreePath, setSelectedTreePath] = useState<string[] | null>(null)
  const [selectedPoiId, setSelectedPoiId] = useState<string | null>(null)
  const [selectedBranchIdx, setSelectedBranchIdx] = useState<number>(0)
  const [showAllFilteredPois, setShowAllFilteredPois] = useState(false)

  const currentPipelineMeta = useMemo(
    () => catalog?.pipelines.find((p) => p.id === pipelineId) ?? null,
    [catalog, pipelineId],
  )

  const executeRun = async (overrides?: Partial<LabRunRequest>) => {
    setIsRunning(true)
    setRunError(null)
    setSaveError(null)
    setLastSavedItem(null)
    setSaveBoxOpen(false)
    try {
      const targetStage = overrides?.stop_after_stage ?? stopAfterStage
      const payload: LabRunRequest = {
        source: catalog && !catalog.archive_available ? 'curated_sample' : 'anythingpoi',
        partitions: overrides?.partitions ?? selectedPartitions,
        per_partition: overrides?.per_partition ?? perPartition,
        seed: overrides?.seed ?? seed,
        use_external_observations:
          overrides?.use_external_observations ?? useExternalObs,
        custom_pois: overrides?.custom_pois ?? customPois,
        pipeline_id: overrides?.pipeline_id ?? pipelineId,
        stop_after_stage: targetStage,
        min_support: overrides?.min_support ?? minSupport,
        min_subsumption: overrides?.min_subsumption ?? minSubsumption,
        calibrate_cues: overrides?.calibrate_cues ?? calibrateCues,
        secondary_branch_ratio:
          overrides?.secondary_branch_ratio ?? secondaryBranchRatio,
      }
      const res = await runLabExperiment(payload)
      setRunResult(res)
      setActiveStageTab(targetStage)
      setSelectedTreePath(null)
      setShowAllFilteredPois(false)
      setSelectedPoiId(res.stage3_decisions[0]?.poi_id ?? null)
    } catch (err) {
      setRunError(err instanceof Error ? err.message : 'Bilinmeyen hata')
    } finally {
      setIsRunning(false)
    }
  }

  useEffect(() => {
    let mounted = true
    fetchLabCatalog()
      .then((data) => {
        if (!mounted) return
        setCatalog(data)
        const initialPartitions = data.presets[0]?.partitions ?? []
        setSelectedPartitions(initialPartitions)
        setPerPartition(data.presets[0]?.per_partition ?? 20)
        setSeed(data.presets[0]?.seed ?? 9999)
        setUseExternalObs(data.presets[0]?.use_external_observations ?? false)
        // Auto-run initial quick sample so the user immediately sees real results
        void runLabExperiment({
          source: data.archive_available ? 'anythingpoi' : 'curated_sample',
          partitions: initialPartitions,
          per_partition: data.presets[0]?.per_partition ?? 20,
          seed: data.presets[0]?.seed ?? 9999,
          use_external_observations:
            data.presets[0]?.use_external_observations ?? false,
          custom_pois: [],
          pipeline_id: 'turkiye-hybrid-engine',
          stop_after_stage: 3,
          min_support: 3,
          min_subsumption: 0.6,
          calibrate_cues: true,
          secondary_branch_ratio: 0.72,
        })
          .then((res) => {
            if (!mounted) return
            setRunResult(res)
            setActiveStageTab(3)
            setSelectedPoiId(res.stage3_decisions[0]?.poi_id ?? null)
          })
          .catch((e) => {
            if (mounted) {
              setRunError(e instanceof Error ? e.message : 'Başlangıç koşusu hatası')
            }
          })
      })
      .catch((err) => {
        if (mounted) {
          setCatalogError(err instanceof Error ? err.message : 'Katalog yüklenemedi')
        }
      })

    fetchSavedLabTaxonomies()
      .then((res) => {
        if (!mounted) return
        setSavedTaxonomies(res.items)
      })
      .catch(() => {
        // Non-fatal: saved manager stays empty until saved or refreshed
      })

    return () => {
      mounted = false
    }
  }, [])

  const openSaveBox = () => {
    if (!runResult || runResult.stop_after_stage < 3) return
    setSaveError(null)
    setLastSavedItem(null)
    setSaveTitle(
      `${runResult.pipeline.name} · Seed ${runResult.dataset_summary.seed} (${runResult.dataset_summary.total_pois} POI)`,
    )
    setSaveBoxOpen(true)
  }

  const handleSaveCurrentRun = async () => {
    if (!runResult || runResult.stop_after_stage < 3) return
    const trimmed = saveTitle.trim()
    if (!trimmed) {
      setSaveError('Lütfen kayıt için kısa bir ad girin.')
      return
    }
    setIsSaving(true)
    setSaveError(null)
    try {
      const saved = await saveLabTaxonomy({
        title: trimmed,
        run_hash: runResult.run_hash,
        request: runResult.config as unknown as LabRunRequest,
      })
      setSavedTaxonomies((prev) => [
        saved,
        ...prev.filter((item) => item.save_id !== saved.save_id),
      ])
      setLastSavedItem(saved)
      setSaveBoxOpen(false)
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Kayıt başarısız oldu.')
    } finally {
      setIsSaving(false)
    }
  }

  const handleRenameSaved = async (saveId: string) => {
    const trimmed = editingTitle.trim()
    if (!trimmed) {
      setSaveError('Kayıt adı boş olamaz.')
      return
    }
    setManagingSaveId(saveId)
    setSaveError(null)
    try {
      const updated = await renameSavedLabTaxonomy(saveId, trimmed)
      setSavedTaxonomies((prev) =>
        prev.map((item) => (item.save_id === saveId ? updated : item)),
      )
      if (lastSavedItem?.save_id === saveId) {
        setLastSavedItem(updated)
      }
      setEditingSaveId(null)
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Ad güncellenemedi.')
    } finally {
      setManagingSaveId(null)
    }
  }

  const handleDeleteSaved = async (saveId: string) => {
    setManagingSaveId(saveId)
    setSaveError(null)
    try {
      const res = await deleteSavedLabTaxonomy(saveId)
      setSavedTaxonomies(res.items)
      if (lastSavedItem?.save_id === saveId) {
        setLastSavedItem(null)
      }
      setConfirmDeleteSaveId(null)
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Kayıt silinemedi.')
    } finally {
      setManagingSaveId(null)
    }
  }

  const applyPreset = (preset: DatasetPreset) => {
    setSelectedPartitions(preset.partitions)
    setPerPartition(preset.per_partition)
    setSeed(preset.seed)
    setUseExternalObs(preset.use_external_observations)
  }

  const togglePartition = (part: string) => {
    setSelectedPartitions((prev) =>
      prev.includes(part) ? prev.filter((p) => p !== part) : [...prev, part],
    )
  }

  const handleAddCustomPoi = () => {
    const trimmed = customName.trim()
    if (!trimmed) return
    const newPoi: CustomLabPOI = {
      id: `custom-${Date.now().toString(36)}`,
      name: trimmed,
      menu: customMenu.trim(),
      reviews: customReviews.trim(),
      website: customWebsite.trim(),
      brand: '',
      operator: '',
      wikipedia: '',
    }
    setCustomPois((prev) => [...prev, newPoi])
    setCustomName('')
    setCustomMenu('')
    setCustomWebsite('')
    setCustomReviews('')
  }

  const handleAddHamsiDemo = () => {
    setCustomPois((prev) => [
      ...prev,
      {
        id: `demo-hamsi-${prev.length + 1}`,
        name: "Hasan'ın Yeri",
        menu: 'Karadeniz tava hamsi, ızgara hamsi, hamsi kuşu, hamsili pilav',
        reviews: '',
        website: '',
        brand: '',
        operator: '',
        wikipedia: '',
      },
    ])
  }

  const handleDownloadManifest = () => {
    if (!runResult) return
    const manifest = {
      run_hash: runResult.run_hash,
      pipeline_id: runResult.pipeline.id,
      stop_after_stage: runResult.stop_after_stage,
      config: runResult.config,
      dataset_summary: runResult.dataset_summary,
      stages: runResult.stages,
      stage3_metrics: runResult.stage3_metrics,
    }
    const blob = new Blob([JSON.stringify(manifest, null, 2)], {
      type: 'application/json;charset=utf-8',
    })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `atlas-run-${runResult.pipeline.id}-${runResult.run_hash}.json`
    link.click()
    URL.revokeObjectURL(url)
  }

  const filteredCandidates = useMemo(() => {
    if (!runResult) return []
    const q = stage1Query.trim().toLowerCase()
    if (!q) return runResult.stage1_candidates
    return runResult.stage1_candidates.filter(
      (c) =>
        c.label.toLowerCase().includes(q) ||
        c.sample_pois.some((s) => s.toLowerCase().includes(q)),
    )
  }, [runResult, stage1Query])

  const filteredStage1Evidence = useMemo(() => {
    if (!runResult) return []
    const q = stage1Query.trim().toLowerCase()
    if (!q) return runResult.stage1_evidence
    return runResult.stage1_evidence.filter(
      (item) =>
        item.poi_name.toLowerCase().includes(q) ||
        item.signals.some(
          (s) =>
            s.matched_text.toLowerCase().includes(q) ||
            s.concept_id.toLowerCase().includes(q),
        ),
    )
  }, [runResult, stage1Query])

  const filteredRelations = useMemo(() => {
    if (!runResult) return []
    const q = stage2Query.trim().toLowerCase()
    if (!q) return runResult.stage2_relations
    return runResult.stage2_relations.filter(
      (r) =>
        r.parent_label.toLowerCase().includes(q) ||
        r.child_label.toLowerCase().includes(q),
    )
  }, [runResult, stage2Query])

  const filteredDecisionEntries = useMemo<FilteredDecisionEntry[]>(() => {
    if (!runResult) return []
    const q = poiSearch.trim().toLowerCase()
    const entries: FilteredDecisionEntry[] = []

    for (const d of runResult.stage3_decisions) {
      if (poiStatusFilter === 'assigned' && d.status !== 'assigned') continue
      if (poiStatusFilter === 'unassigned' && d.status !== 'unassigned') continue
      if (
        poiStatusFilter === 'ancestor_stop' &&
        d.stopping_reason !== 'stopped_at_supported_ancestor'
      ) {
        continue
      }

      let placement: FilteredDecisionEntry['placement'] = 'unfiltered'
      let matchedPath: string[] = d.category_path
      let relativeSubPath: string[] = []

      if (selectedTreePath) {
        const matchingPaths = d.all_paths.filter((p) =>
          pathStartsWith(p, selectedTreePath),
        )
        if (matchingPaths.length === 0) continue

        const exactDirect = matchingPaths.find(
          (p) => p.length === selectedTreePath.length,
        )
        if (exactDirect) {
          placement = 'direct'
          matchedPath = exactDirect
          relativeSubPath = []
        } else {
          placement = 'subbranch'
          matchedPath = matchingPaths[0]
          relativeSubPath = matchedPath.slice(selectedTreePath.length)
        }
      }

      if (q) {
        const hitName = d.poi_name.toLowerCase().includes(q)
        const hitPath = matchedPath.join(' ').toLowerCase().includes(q)
        const hitAnyPath = d.all_paths.some((p) =>
          p.join(' ').toLowerCase().includes(q),
        )
        if (!hitName && !hitPath && !hitAnyPath) continue
      }

      entries.push({
        decision: d,
        placement,
        matchedPath,
        relativeSubPath,
      })
    }

    if (selectedTreePath) {
      entries.sort((a, b) => {
        if (a.placement !== b.placement) {
          return a.placement === 'direct' ? -1 : 1
        }
        const subCmp = a.relativeSubPath
          .join(' › ')
          .localeCompare(b.relativeSubPath.join(' › '), 'tr')
        if (subCmp !== 0) return subCmp
        return a.decision.poi_name.localeCompare(b.decision.poi_name, 'tr')
      })
    }

    return entries
  }, [runResult, poiSearch, poiStatusFilter, selectedTreePath])

  const directDecisionEntries = useMemo(
    () => filteredDecisionEntries.filter((e) => e.placement === 'direct'),
    [filteredDecisionEntries],
  )

  const subBranchDecisionEntries = useMemo(
    () => filteredDecisionEntries.filter((e) => e.placement === 'subbranch'),
    [filteredDecisionEntries],
  )

  const inspectedPoi: POIDecisionInspection | null = useMemo(() => {
    if (!filteredDecisionEntries.length) return null
    return (
      filteredDecisionEntries.find((e) => e.decision.poi_id === selectedPoiId)
        ?.decision ?? filteredDecisionEntries[0].decision
    )
  }, [filteredDecisionEntries, selectedPoiId])

  const inspectedBranches: POIBranchDecision[] = useMemo(() => {
    if (!inspectedPoi || inspectedPoi.status !== 'assigned') return []
    if (inspectedPoi.branch_decisions && inspectedPoi.branch_decisions.length > 0) {
      return inspectedPoi.branch_decisions
    }
    return inspectedPoi.all_paths.map((path, idx) => ({
      category_id: idx === 0 ? (inspectedPoi.category_id ?? path.join('.')) : path.join('.'),
      category_path: path,
      confidence: idx === 0 ? inspectedPoi.confidence : null,
      stopping_reason: idx === 0 ? inspectedPoi.stopping_reason : '',
      decision_explanation: idx === 0 ? inspectedPoi.decision_explanation : '',
      is_primary: idx === 0,
      evidence: idx === 0 ? inspectedPoi.evidence : [],
    }))
  }, [inspectedPoi])

  useEffect(() => {
    if (!inspectedBranches.length) {
      setSelectedBranchIdx(0)
      return
    }
    if (selectedTreePath) {
      const matchIdx = inspectedBranches.findIndex((b) =>
        pathStartsWith(b.category_path, selectedTreePath),
      )
      if (matchIdx >= 0) {
        setSelectedBranchIdx(matchIdx)
        return
      }
    }
    setSelectedBranchIdx(0)
  }, [inspectedPoi?.poi_id, selectedTreePath, inspectedBranches])

  const activeBranch: POIBranchDecision | null =
    inspectedBranches[selectedBranchIdx] ?? inspectedBranches[0] ?? null

  const estimatedSubsetSize = useMemo(() => {
    if (!catalog) return 0
    if (!catalog.archive_available) return 24 + customPois.length
    const partCount =
      selectedPartitions.length > 0
        ? selectedPartitions.length
        : catalog.partitions.length
    return partCount * perPartition + customPois.length
  }, [catalog, selectedPartitions, perPartition, customPois.length])

  return (
    <section className="lab-shell" aria-labelledby="lab-title">
      <header className="lab-header">
        <div>
          <p className="eyebrow">TEKRARLANABİLİR ADIM-ADIM ARAŞTIRMA STÜDYOSU</p>
          <h1 id="lab-title" className="lab-title">
            Pipeline Deney Stüdyosu
          </h1>
          <p className="lab-subtitle">
            AnythingPOI Turkey arşivinden kontrollü ve sızıntısız bir alt küme seçin,
            istediğiniz pipeline&apos;ı <strong>Adım 1</strong>, <strong>Adım 2</strong>{' '}
            veya <strong>tüm akış</strong> boyunca çalıştırın ve sistemin her kararını
            kanıt iziyle birlikte yorumlayın.
          </p>
        </div>

        {runResult && (
          <div className="lab-repro-badge">
            <span className="lab-repro-label">TEKRARLANABİLİRLİK İMZASI</span>
            <code className="lab-repro-hash">#{runResult.run_hash}</code>
            <span className="lab-repro-meta">
              seed={runResult.dataset_summary.seed} · {runResult.dataset_summary.total_pois} POI ·{' '}
              {runResult.total_elapsed_ms} ms
            </span>
          </div>
        )}
      </header>

      {catalogError && <div className="lab-alert lab-alert--error">{catalogError}</div>}

      {/* ================================================================= */}
      {/* CONTROL PANEL: 1. DATASET + 2. PIPELINE & STEP CONTROL            */}
      {/* ================================================================= */}
      <div className="lab-control-grid">
        {/* Card 1: Dataset & Subset Builder */}
        <section className="lab-card" aria-label="Veri kümesi kontrolü">
          <div className="lab-card-head">
            <div>
              <span className="lab-card-kicker">1. GİRDİ VERİ KÜMESİ KONTROLÜ</span>
              <h2>Tekrarlanabilir Alt Küme Seçimi</h2>
            </div>
            <span className="lab-pill">~{estimatedSubsetSize} POI</span>
          </div>

          {catalog && catalog.presets.length > 0 && (
            <div className="lab-presets">
              {catalog.presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  className="lab-preset-btn"
                  onClick={() => applyPreset(preset)}
                  title={preset.description}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          )}

          <div className="lab-form-row">
            <label className="lab-field">
              <span>Bölüm başına POI ({perPartition})</span>
              <input
                type="range"
                min={5}
                max={60}
                step={5}
                value={perPartition}
                onChange={(e) => setPerPartition(Number(e.target.value))}
              />
            </label>

            <label className="lab-field lab-field--small">
              <span>Seed (Tekrarlanabilirlik)</span>
              <input
                type="number"
                min={0}
                max={999999}
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
              />
            </label>
          </div>

          <label className="lab-checkbox">
            <input
              type="checkbox"
              checked={useExternalObs}
              onChange={(e) => setUseExternalObs(e.target.checked)}
            />
            <span>
              <strong>Sızıntısız dış gözlemleri dahil et</strong> (<code>brand</code>,{' '}
              <code>operator</code>, <code>website</code>, <code>wikipedia</code>) —{' '}
              <em>tier1/tier2 asla verilmez</em>
            </span>
          </label>

          {catalog && catalog.partitions.length > 0 && (
            <div className="lab-partition-box">
              <div className="lab-partition-head">
                <span>
                  Kaynak Bölümler (
                  {selectedPartitions.length === 0
                    ? `Tümü: ${catalog.partitions.length}`
                    : `${selectedPartitions.length} seçili`}
                  )
                </span>
                <div className="lab-partition-actions">
                  <button
                    type="button"
                    className="lab-link-btn"
                    onClick={() => setSelectedPartitions([])}
                  >
                    Tümü (18)
                  </button>
                  <button
                    type="button"
                    className="lab-link-btn"
                    onClick={() =>
                      setSelectedPartitions([
                        'Food_and_Beverage',
                        'Healthcare',
                        'Culture_and_History',
                      ])
                    }
                  >
                    3 Odak
                  </button>
                </div>
              </div>

              <div className="lab-chip-wrap">
                {catalog.partitions.map((part) => {
                  const active =
                    selectedPartitions.length === 0 ||
                    selectedPartitions.includes(part)
                  const explicit = selectedPartitions.includes(part)
                  return (
                    <button
                      key={part}
                      type="button"
                      className={`lab-chip ${
                        explicit
                          ? 'lab-chip--selected'
                          : active
                            ? 'lab-chip--all'
                            : ''
                      }`}
                      onClick={() => togglePartition(part)}
                    >
                      {PARTITION_LABELS[part] ?? part}
                    </button>
                  )
                })}
              </div>
            </div>
          )}

          {/* Custom POI injection */}
          <details className="lab-custom-details">
            <summary>
              Özel Test POI&apos;si Ekle ({customPois.length} eklendi)
            </summary>
            <div className="lab-custom-form">
              <div className="lab-form-row">
                <input
                  type="text"
                  placeholder="Mekân adı (örn. Hasan'ın Yeri)"
                  value={customName}
                  onChange={(e) => setCustomName(e.target.value)}
                />
                <input
                  type="text"
                  placeholder="Web sitesi (opsiyonel, örn. https://...)"
                  value={customWebsite}
                  onChange={(e) => setCustomWebsite(e.target.value)}
                />
              </div>
              <div className="lab-form-row">
                <input
                  type="text"
                  placeholder="Menü gözlemi (opsiyonel, örn. hamsi tava, ızgara hamsi)"
                  value={customMenu}
                  onChange={(e) => setCustomMenu(e.target.value)}
                />
                <input
                  type="text"
                  placeholder="Yorum gözlemi (opsiyonel, örn. çay ocağı, tavla, okey)"
                  value={customReviews}
                  onChange={(e) => setCustomReviews(e.target.value)}
                />
              </div>
              <div className="lab-custom-actions">
                <button
                  type="button"
                  className="lab-btn lab-btn--secondary"
                  onClick={handleAddCustomPoi}
                >
                  + Listeye Ekle
                </button>
                <button
                  type="button"
                  className="lab-link-btn"
                  onClick={handleAddHamsiDemo}
                >
                  Örnek ekle: &quot;Hasan&apos;ın Yeri + Hamsi Menüsü&quot;
                </button>
              </div>
              {customPois.length > 0 && (
                <ul className="lab-custom-list">
                  {customPois.map((p) => (
                    <li key={p.id}>
                      <span>
                        <strong>{p.name}</strong>
                        {p.menu ? ` · menü: ${p.menu.slice(0, 36)}` : ''}
                        {p.website ? ` · web: ${p.website}` : ''}
                      </span>
                      <button
                        type="button"
                        className="lab-link-btn"
                        onClick={() =>
                          setCustomPois((prev) => prev.filter((x) => x.id !== p.id))
                        }
                      >
                        Kaldır
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </details>
        </section>

        {/* Card 2: Pipeline Selection & Step-by-Step Execution */}
        <section className="lab-card" aria-label="Pipeline ve adım seçimi">
          <div className="lab-card-head">
            <div>
              <span className="lab-card-kicker">2. PİPELİNE VE ADIM KONTROLÜ</span>
              <h2>Yöntem ve Durma Aşaması</h2>
            </div>
            <span className="lab-pill lab-pill--accent">
              {currentPipelineMeta?.paradigm === 'staged'
                ? 'Aşamalı (Staged)'
                : 'Bilgi-Güdümlü Hibrit'}
            </span>
          </div>

          <div className="lab-pipeline-grid">
            {catalog?.pipelines.map((pipe) => (
              <button
                key={pipe.id}
                type="button"
                className={`lab-pipe-card ${
                  pipelineId === pipe.id ? 'lab-pipe-card--active' : ''
                }`}
                onClick={() => setPipelineId(pipe.id)}
              >
                <div className="lab-pipe-card-top">
                  <strong>{pipe.name}</strong>
                  <span className="lab-tag">
                    {pipe.paradigm === 'staged' ? 'staged' : 'hybrid'}
                  </span>
                </div>
                <p>{pipe.summary}</p>
              </button>
            ))}
          </div>

          {/* Interactive Stepper: Run up to Stage 1, 2, or 3 */}
          <div className="lab-stepper-box">
            <span className="lab-stepper-heading">
              Hangi adıma kadar çalıştırılsın? (Ara çıktıları incelemek için erken durdurabilirsiniz)
            </span>
            <div className="lab-stepper">
              {([1, 2, 3] as const).map((stepNum) => {
                const stageMeta = currentPipelineMeta?.stages[stepNum - 1]
                const active = stopAfterStage === stepNum
                const included = stepNum <= stopAfterStage
                return (
                  <button
                    key={stepNum}
                    type="button"
                    className={`lab-step-btn ${
                      active
                        ? 'lab-step-btn--target'
                        : included
                          ? 'lab-step-btn--included'
                          : ''
                    }`}
                    onClick={() => setStopAfterStage(stepNum)}
                  >
                    <span className="lab-step-num">Adım {stepNum}</span>
                    <span className="lab-step-title">
                      {stageMeta
                        ? stageMeta.title.replace(/^Adım \d\s*·\s*/, '')
                        : `Aşama ${stepNum}`}
                    </span>
                    <span className="lab-step-hint">
                      {stepNum === 1
                        ? 'Sadece 1. adımı gör'
                        : stepNum === 2
                          ? 'İlk 2 adımı gör'
                          : 'Tüm pipeline’ı çalıştır'}
                    </span>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Method parameters */}
          <div className="lab-form-row">
            <label className="lab-field">
              <span>Min. Destek (min_support = {minSupport})</span>
              <input
                type="range"
                min={2}
                max={10}
                value={minSupport}
                onChange={(e) => setMinSupport(Number(e.target.value))}
              />
            </label>

            {currentPipelineMeta?.paradigm === 'staged' ? (
              <label className="lab-field">
                <span>Kapsama Eşiği (min_subsumption = {minSubsumption.toFixed(2)})</span>
                <input
                  type="range"
                  min={0.4}
                  max={0.95}
                  step={0.05}
                  value={minSubsumption}
                  onChange={(e) => setMinSubsumption(Number(e.target.value))}
                />
              </label>
            ) : (
              <label className="lab-field">
                <span>Çoklu-Dal Oranı ({secondaryBranchRatio.toFixed(2)})</span>
                <input
                  type="range"
                  min={0.5}
                  max={1.0}
                  step={0.02}
                  value={secondaryBranchRatio}
                  onChange={(e) => setSecondaryBranchRatio(Number(e.target.value))}
                />
              </label>
            )}
          </div>

          {currentPipelineMeta?.paradigm === 'hybrid' && (
            <label className="lab-checkbox">
              <input
                type="checkbox"
                checked={calibrateCues}
                onChange={(e) => setCalibrateCues(e.target.checked)}
              />
              <span>
                <strong>Empirical Bayes Kalibrasyonu</strong> (deyim ağırlıklarını verideki
                bağımsız çapalara göre güncelle)
              </span>
            </label>
          )}

          {/* Action bar */}
          <div className="lab-action-bar">
            <button
              type="button"
              className="lab-btn lab-btn--primary"
              disabled={isRunning}
              onClick={() => void executeRun()}
            >
              {isRunning
                ? 'Çalıştırılıyor…'
                : stopAfterStage === 3
                  ? 'Tüm Pipeline’ı Çalıştır'
                  : `Adım ${stopAfterStage}’e Kadar Çalıştır`}
            </button>

            <button
              type="button"
              className="lab-btn lab-btn--secondary"
              disabled={!runResult}
              onClick={() => {
                if (runResult) setPinnedRun(runResult)
              }}
            >
              {pinnedRun ? 'Karşılaştırma Referansını Güncelle' : 'Karşılaştırmak İçin Sabitle'}
            </button>

            <button
              type="button"
              className="lab-btn lab-btn--secondary"
              disabled={!runResult || runResult.stop_after_stage < 3 || isSaving}
              title={
                runResult && runResult.stop_after_stage < 3
                  ? 'Kaydetmek için önce Adım 3’e kadar çalıştırın'
                  : 'Bu koşudan oluşan taksonomiyi Harita Gezgini için kaydet'
              }
              onClick={openSaveBox}
            >
              Taksonomiyi Kaydet
            </button>

            <button
              type="button"
              className="lab-btn lab-btn--ghost"
              disabled={!runResult}
              onClick={handleDownloadManifest}
            >
              Manifest İndir (JSON)
            </button>
          </div>

          {saveBoxOpen && runResult && runResult.stop_after_stage === 3 && (
            <div className="lab-save-inline">
              <input
                type="text"
                className="lab-save-input"
                value={saveTitle}
                maxLength={120}
                placeholder="Örn: Kadıköy Yeme-İçme Deneyi"
                aria-label="Kayıt adı"
                onChange={(e) => setSaveTitle(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    void handleSaveCurrentRun()
                  }
                }}
              />
              <button
                type="button"
                className="lab-btn lab-btn--primary"
                disabled={isSaving}
                onClick={() => void handleSaveCurrentRun()}
              >
                {isSaving ? 'Kaydediliyor…' : 'Kaydet'}
              </button>
              <button
                type="button"
                className="lab-btn lab-btn--ghost"
                disabled={isSaving}
                onClick={() => setSaveBoxOpen(false)}
              >
                İptal
              </button>
            </div>
          )}

          {lastSavedItem && (
            <div className="lab-save-success" role="status">
              <span>
                <strong>{lastSavedItem.title}</strong> kaydedildi ({lastSavedItem.node_count}{' '}
                kategori · {lastSavedItem.unique_poi_count} POI).
              </span>
              {onOpenInMap && (
                <button
                  type="button"
                  className="lab-btn lab-btn--primary lab-btn--sm"
                  onClick={() => onOpenInMap(lastSavedItem.taxonomy_id)}
                >
                  Haritada İncele →
                </button>
              )}
            </div>
          )}

          {saveError && <div className="lab-alert lab-alert--error">{saveError}</div>}
        </section>
      </div>

      {/* Saved Taxonomies Management Strip */}
      <section className="lab-card lab-saved-card" aria-label="Kaydedilen taksonomiler">
        <div className="lab-card-head">
          <div>
            <span className="lab-card-kicker">HARİTA GEZGİNİ KAYITLARI</span>
            <h3>
              Kaydedilen Taksonomiler{' '}
              <span className="lab-pill">{savedTaxonomies.length} kayıt</span>
            </h3>
            <p className="lab-muted">
              Adım 3 sonunda kaydettiğiniz çıktılar Harita Gezgini menüsünde ayrı bir başlık
              altında listelenir.
            </p>
          </div>
          <button
            type="button"
            className="lab-btn lab-btn--ghost"
            onClick={() => setSavedManagerOpen((prev) => !prev)}
          >
            {savedManagerOpen ? 'Listeyi Gizle' : 'Kayıtları Yönet'}
          </button>
        </div>

        {savedManagerOpen && (
          savedTaxonomies.length === 0 ? (
            <p className="lab-muted">
              Henüz kaydedilmiş deney taksonomisi yok. Yukarıdan tüm pipeline&apos;ı çalıştırıp
              <strong> Taksonomiyi Kaydet</strong> ile ekleyebilirsiniz.
            </p>
          ) : (
            <div className="lab-saved-list">
              {savedTaxonomies.map((item) => {
                const isBusy = managingSaveId === item.save_id
                const isEditing = editingSaveId === item.save_id
                const isConfirmDelete = confirmDeleteSaveId === item.save_id
                return (
                  <div key={item.save_id} className="lab-saved-row">
                    <div className="lab-saved-info">
                      {isEditing ? (
                        <div className="lab-saved-edit-row">
                          <input
                            type="text"
                            className="lab-save-input"
                            value={editingTitle}
                            maxLength={120}
                            aria-label="Yeni kayıt adı"
                            onChange={(e) => setEditingTitle(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter') {
                                e.preventDefault()
                                void handleRenameSaved(item.save_id)
                              } else if (e.key === 'Escape') {
                                setEditingSaveId(null)
                              }
                            }}
                          />
                          <button
                            type="button"
                            className="lab-btn lab-btn--primary lab-btn--sm"
                            disabled={isBusy}
                            onClick={() => void handleRenameSaved(item.save_id)}
                          >
                            Kaydet
                          </button>
                          <button
                            type="button"
                            className="lab-btn lab-btn--ghost lab-btn--sm"
                            disabled={isBusy}
                            onClick={() => setEditingSaveId(null)}
                          >
                            İptal
                          </button>
                        </div>
                      ) : (
                        <>
                          <div className="lab-saved-title">{item.title}</div>
                          <div className="lab-saved-meta">
                            <span>{item.pipeline_name}</span>
                            <span>·</span>
                            <span>{item.node_count} kategori</span>
                            <span>·</span>
                            <span>{item.unique_poi_count} POI</span>
                            {item.seed !== null && (
                              <>
                                <span>·</span>
                                <span>Seed {item.seed}</span>
                              </>
                            )}
                            {item.saved_at && (
                              <>
                                <span>·</span>
                                <span>{formatSavedDate(item.saved_at)}</span>
                              </>
                            )}
                          </div>
                        </>
                      )}
                    </div>

                    {!isEditing && (
                      <div className="lab-saved-actions">
                        {onOpenInMap && (
                          <button
                            type="button"
                            className="lab-btn lab-btn--primary lab-btn--sm"
                            disabled={isBusy}
                            onClick={() => onOpenInMap(item.taxonomy_id)}
                          >
                            Haritada Aç
                          </button>
                        )}
                        <button
                          type="button"
                          className="lab-btn lab-btn--ghost lab-btn--sm"
                          disabled={isBusy}
                          onClick={() => {
                            setEditingSaveId(item.save_id)
                            setEditingTitle(item.title)
                            setConfirmDeleteSaveId(null)
                          }}
                        >
                          Adlandır
                        </button>
                        {isConfirmDelete ? (
                          <>
                            <button
                              type="button"
                              className="lab-btn lab-btn--danger lab-btn--sm"
                              disabled={isBusy}
                              onClick={() => void handleDeleteSaved(item.save_id)}
                            >
                              {isBusy ? 'Siliniyor…' : 'Onayla Sil'}
                            </button>
                            <button
                              type="button"
                              className="lab-btn lab-btn--ghost lab-btn--sm"
                              disabled={isBusy}
                              onClick={() => setConfirmDeleteSaveId(null)}
                            >
                              Vazgeç
                            </button>
                          </>
                        ) : (
                          <button
                            type="button"
                            className="lab-btn lab-btn--ghost lab-btn--sm"
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteSaveId(item.save_id)}
                          >
                            Sil
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )
        )}
      </section>

      {runError && <div className="lab-alert lab-alert--error">{runError}</div>}

      {/* ================================================================= */}
      {/* PINNED RUN COMPARISON STRIP (A vs B)                              */}
      {/* ================================================================= */}
      {pinnedRun && runResult && pinnedRun.run_hash !== runResult.run_hash && (
        <section className="lab-compare-strip" aria-label="Koşu karşılaştırması">
          <div className="lab-compare-head">
            <div>
              <span className="lab-card-kicker">TEKRARLANABİLİR A / B KARŞILAŞTIRMASI</span>
              <h3>
                Referans <code>#{pinnedRun.run_hash}</code> ({pinnedRun.pipeline.name}) ↔ Yeni{' '}
                <code>#{runResult.run_hash}</code> ({runResult.pipeline.name})
              </h3>
            </div>
            <button
              type="button"
              className="lab-link-btn"
              onClick={() => setPinnedRun(null)}
            >
              Karşılaştırmayı Kapat
            </button>
          </div>

          {pinnedRun.stage3_metrics && runResult.stage3_metrics ? (
            <div className="lab-compare-grid">
              <div className="lab-compare-cell">
                <span>Kapsama</span>
                <strong>
                  {(pinnedRun.stage3_metrics.coverage_rate * 100).toFixed(1)}% →{' '}
                  {(runResult.stage3_metrics.coverage_rate * 100).toFixed(1)}%
                </strong>
                <small>
                  {formatDelta(
                    runResult.stage3_metrics.coverage_rate,
                    pinnedRun.stage3_metrics.coverage_rate,
                    true,
                  )}
                </small>
              </div>
              <div className="lab-compare-cell">
                <span>Kardeş Ayrışması (JSD)</span>
                <strong>
                  {pinnedRun.stage3_metrics.sibling_divergence.toFixed(3)} →{' '}
                  {runResult.stage3_metrics.sibling_divergence.toFixed(3)}
                </strong>
                <small>
                  {formatDelta(
                    runResult.stage3_metrics.sibling_divergence,
                    pinnedRun.stage3_metrics.sibling_divergence,
                  )}
                </small>
              </div>
              <div className="lab-compare-cell">
                <span>Yapısal Denge</span>
                <strong>
                  {pinnedRun.stage3_metrics.structural_balance.toFixed(3)} →{' '}
                  {runResult.stage3_metrics.structural_balance.toFixed(3)}
                </strong>
                <small>
                  {formatDelta(
                    runResult.stage3_metrics.structural_balance,
                    pinnedRun.stage3_metrics.structural_balance,
                  )}
                </small>
              </div>
              <div className="lab-compare-cell">
                <span>Bilgi-Kuramsal Kalite</span>
                <strong>
                  {pinnedRun.stage3_metrics.overall_quality_score.toFixed(3)} →{' '}
                  {runResult.stage3_metrics.overall_quality_score.toFixed(3)}
                </strong>
                <small>
                  {formatDelta(
                    runResult.stage3_metrics.overall_quality_score,
                    pinnedRun.stage3_metrics.overall_quality_score,
                  )}
                </small>
              </div>
            </div>
          ) : (
            <p className="lab-muted">
              A/B kalite farkını görmek için her iki koşunun da Adım 3&apos;e kadar çalışmış olması gerekir.
            </p>
          )}
        </section>
      )}

      {/* ================================================================= */}
      {/* EXECUTION TIMELINE + STAGE INSPECTOR                              */}
      {/* ================================================================= */}
      {runResult && (
        <section className="lab-results">
          <div className="lab-leakage-banner">
            <strong>Veri Özeti ({runResult.dataset_summary.total_pois} POI):</strong>{' '}
            {runResult.dataset_summary.leakage_guard_note}
            {runResult.dataset_summary.use_external_observations && (
              <>
                {' '}
                · Dış gözlem içeren POI:{' '}
                <strong>{runResult.dataset_summary.enriched_poi_count}</strong>
              </>
            )}
          </div>

          {/* Stage progress tabs */}
          <div className="lab-stage-tabs" role="tablist">
            {runResult.stages.map((st) => {
              const isSelected = activeStageTab === st.stage
              return (
                <button
                  key={st.stage}
                  type="button"
                  role="tab"
                  aria-selected={isSelected}
                  className={`lab-stage-tab ${isSelected ? 'lab-stage-tab--active' : ''} ${
                    st.status === 'skipped_by_user' ? 'lab-stage-tab--skipped' : ''
                  }`}
                  onClick={() => setActiveStageTab(st.stage as 1 | 2 | 3)}
                >
                  <div className="lab-stage-tab-top">
                    <span>{st.title}</span>
                    <span
                      className={`lab-status-pill ${
                        st.status === 'completed'
                          ? 'lab-status-pill--ok'
                          : 'lab-status-pill--skip'
                      }`}
                    >
                      {st.status === 'completed' ? `${st.elapsed_ms} ms` : 'Durduruldu'}
                    </span>
                  </div>
                  <small>{st.headline}</small>
                </button>
              )
            })}
          </div>

          {/* Active Stage Explanation Box */}
          {(() => {
            const activeMeta = runResult.stages.find((s) => s.stage === activeStageTab)
            if (!activeMeta) return null
            return (
              <div className="lab-stage-guide">
                <div>
                  <strong>Bu adımda sistem ne yapıyor?</strong>
                  <p>{activeMeta.explanation}</p>
                </div>
                {activeMeta.status === 'skipped_by_user' && (
                  <button
                    type="button"
                    className="lab-btn lab-btn--primary"
                    disabled={isRunning}
                    onClick={() => {
                      const nextStage = activeStageTab
                      setStopAfterStage(nextStage)
                      void executeRun({ stop_after_stage: nextStage })
                    }}
                  >
                    Adım {activeStageTab}&apos;e Kadar Şimdi Çalıştır →
                  </button>
                )}
              </div>
            )
          })()}

          {/* -------------------- STAGE 1 VIEW -------------------- */}
          {activeStageTab === 1 && (
            <div className="lab-card">
              <div className="lab-toolbar">
                <div>
                  <h3>
                    {runResult.pipeline.paradigm === 'staged'
                      ? `Çıkarılan Aday Terimler (Toplam ${runResult.stage1_total_candidates})`
                      : `POI Bazlı Ham Kanıt Sinyalleri (${runResult.stage1_pois_with_signals}/${runResult.dataset_summary.total_pois} POI'de sinyal)`}
                  </h3>
                  <p className="lab-muted">
                    {runResult.pipeline.paradigm === 'staged'
                      ? 'Her satır, POI adlarından otomatik çıkarılan bir kavram adayını ve neden seçildiğini gösterir.'
                      : 'Henüz ağaç kurulmadan önce her POI için hangi kural, morfolojik ek veya dış alanın sinyal ürettiğini görün.'}
                  </p>
                </div>
                <input
                  type="search"
                  className="lab-search"
                  placeholder="Terim, POI veya kavram ara…"
                  value={stage1Query}
                  onChange={(e) => setStage1Query(e.target.value)}
                />
              </div>

              {runResult.pipeline.paradigm === 'staged' ? (
                <div className="lab-table-wrap">
                  <table className="lab-table">
                    <thead>
                      <tr>
                        <th>Aday Kavram</th>
                        <th>Destek (POI)</th>
                        <th>Örnek POI&apos;ler</th>
                        <th>Neden Çıkarıldı?</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredCandidates.map((cand) => (
                        <tr key={cand.id}>
                          <td>
                            <strong>{cand.label}</strong>
                          </td>
                          <td>
                            <span className="lab-count-badge">{cand.support}</span>
                          </td>
                          <td className="lab-muted">{cand.sample_pois.join(' · ')}</td>
                          <td>{cand.explanation}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="lab-signal-list">
                  {filteredStage1Evidence.slice(0, 60).map((item) => (
                    <article key={item.poi_id} className="lab-signal-card">
                      <div className="lab-signal-card-head">
                        <strong>{item.poi_name}</strong>
                        <span className="lab-pill">
                          {item.signals.length > 0
                            ? `${item.signals.length} sinyal`
                            : 'Sinyal yok (çekinme adayı)'}
                        </span>
                      </div>
                      {item.external_observations.length > 0 && (
                        <div className="lab-obs-strip">
                          Dış gözlem: {item.external_observations.join(' | ')}
                        </div>
                      )}
                      {item.morphosyntax_tokens && item.morphosyntax_tokens.length > 0 && (
                        <div className="lab-morpho-strip">
                          {item.morphosyntax_tokens.map((mt, mIdx) => (
                            <span
                              key={`${item.poi_id}-mt-${mIdx}`}
                              className={`lab-morpho-chip lab-morpho-chip--${mt.phrase_role.toLowerCase()}`}
                              title={`${mt.explanation} (×${mt.multiplier.toFixed(2)})`}
                            >
                              <strong>{mt.decomposition}</strong>
                              <small>
                                {PHRASE_ROLE_LABELS[mt.phrase_role] ?? mt.phrase_role}
                                {mt.multiplier !== 1 ? ` ×${mt.multiplier.toFixed(2)}` : ''}
                                {mt.is_typo_corrected ? ' · yazım' : ''}
                              </small>
                            </span>
                          ))}
                        </div>
                      )}
                      {item.signals.length > 0 ? (
                        <ul className="lab-evidence-ul">
                          {item.signals.map((sig, idx) => (
                            <li key={`${item.poi_id}-${idx}`}>
                              <span className="lab-tag">{sig.field}</span>{' '}
                              <code>{sig.matched_text}</code> →{' '}
                              <code>{sig.concept_id}</code>{' '}
                              <strong>({sig.weight.toFixed(2)})</strong> —{' '}
                              <span className="lab-muted">{sig.reason}</span>
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="lab-muted">
                          Bu POI adında hiçbir ontoloji kavramı, morfolojik ek veya deyim eşleşmedi.
                        </p>
                      )}
                    </article>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* -------------------- STAGE 2 VIEW -------------------- */}
          {activeStageTab === 2 &&
            runResult.stages[1]?.status === 'completed' && (
              <div className="lab-card">
                {runResult.pipeline.paradigm === 'staged' ? (
                  <>
                    <div className="lab-toolbar">
                      <div>
                        <h3>
                          Önerilen Ebeveyn → Çocuk İlişkileri (Toplam{' '}
                          {runResult.stage2_total_relations})
                        </h3>
                        <p className="lab-muted">
                          İlişki önericisi aday çiftleri arasındaki kapsama oranını ve Türkçe
                          sağ-başlı tamlama yapısını skorlar.
                        </p>
                      </div>
                      <input
                        type="search"
                        className="lab-search"
                        placeholder="Ebeveyn veya çocuk ara…"
                        value={stage2Query}
                        onChange={(e) => setStage2Query(e.target.value)}
                      />
                    </div>

                    {filteredRelations.length === 0 ? (
                      <p className="lab-muted">
                        Bu eşikle önerilen ilişki bulunamadı. Daha fazla ilişki görmek için
                        kapsama eşiğini düşürebilir veya bölüm başına POI sayısını artırabilirsiniz.
                      </p>
                    ) : (
                      <div className="lab-table-wrap">
                        <table className="lab-table">
                          <thead>
                            <tr>
                              <th>Ebeveyn → Çocuk</th>
                              <th>Yöntem</th>
                              <th>Skor</th>
                              <th>Ortak POI</th>
                              <th>Neden Önerildi?</th>
                            </tr>
                          </thead>
                          <tbody>
                            {filteredRelations.map((rel, idx) => (
                              <tr key={`${rel.parent_id}-${rel.child_id}-${idx}`}>
                                <td>
                                  <strong>{rel.parent_label}</strong> →{' '}
                                  <span>{rel.child_label}</span>
                                </td>
                                <td>
                                  <span className="lab-tag">{rel.relation_type}</span>
                                </td>
                                <td>
                                  <strong>{rel.score.toFixed(2)}</strong>
                                </td>
                                <td>
                                  {rel.overlap_count}/{rel.child_support}
                                </td>
                                <td>{rel.explanation}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </>
                ) : (
                  <div className="lab-stage2-hybrid">
                    <div>
                      <h3>Empirical Bayes Deyim Kalibrasyonu (P_hat(c | cue))</h3>
                      <p className="lab-muted">
                        Uzman öncülleri, korpustaki bağımsız (deyim dışı) çapa eşleşmeleriyle
                        güncellenir. Destek (n) düşükse öncül korunur, yükseldikçe veriye yakınsar.
                      </p>
                      <div className="lab-table-wrap">
                        <table className="lab-table">
                          <thead>
                            <tr>
                              <th>Türkçe Mekan Kalıbı</th>
                              <th>Bağımsız Çapa (n)</th>
                              <th>Öncül → Kalibre Olasılıklar</th>
                            </tr>
                          </thead>
                          <tbody>
                            {runResult.stage2_calibrated_cues.map((cue) => (
                              <tr key={cue.cue_id}>
                                <td>
                                  <strong>{cue.label}</strong>
                                </td>
                                <td>
                                  <span className="lab-count-badge">{cue.support}</span>
                                </td>
                                <td>
                                  {cue.top_posteriors.map((item) => (
                                    <div key={String(item.concept_id)}>
                                      <code>{String(item.concept_id)}</code>:{' '}
                                      {Number(item.prior).toFixed(2)} →{' '}
                                      <strong>{Number(item.posterior).toFixed(2)}</strong>{' '}
                                      <span className="lab-muted">
                                        (n={String(item.count)})
                                      </span>
                                    </div>
                                  ))}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div>
                      <h3>
                        Korpustan Otomatik Keşfedilen Kalıplar (
                        {runResult.stage2_discovered_patterns.length})
                      </h3>
                      <p className="lab-muted">
                        Seçili veri kümesinde sık tekrar eden sağ-başlı Türkçe mekan kalıpları ve
                        istatistiksel olarak önerilen ontoloji düğümleri.
                      </p>
                      <div className="lab-table-wrap">
                        <table className="lab-table">
                          <thead>
                            <tr>
                              <th>Kalıp</th>
                              <th>Destek</th>
                              <th>Önerilen Kavramlar</th>
                              <th>Örnekler</th>
                            </tr>
                          </thead>
                          <tbody>
                            {runResult.stage2_discovered_patterns.map((pat) => (
                              <tr key={pat.pattern_id}>
                                <td>
                                  <strong>{pat.label}</strong>
                                </td>
                                <td>
                                  <span className="lab-count-badge">{pat.support}</span>
                                </td>
                                <td>
                                  {pat.suggested_concepts.length > 0
                                    ? pat.suggested_concepts
                                        .map(
                                          (s) =>
                                            `${s.concept_id} (${Number(s.score).toFixed(2)})`,
                                        )
                                        .join(', ')
                                    : 'Yeni kavram adayı'}
                                </td>
                                <td className="lab-muted">
                                  {pat.example_pois.join(' · ')}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}

          {/* -------------------- STAGE 3 VIEW -------------------- */}
          {activeStageTab === 3 && runResult.stage3_metrics && (
            <>
              <div className="lab-metrics-grid">
                <div className="lab-metric-card">
                  <span>KAPSAMA</span>
                  <strong>
                    {(runResult.stage3_metrics.coverage_rate * 100).toFixed(1)}%
                  </strong>
                  <small>
                    {runResult.stage3_metrics.covered_pois} /{' '}
                    {runResult.stage3_metrics.total_pois} POI bir kategoriye atandı
                  </small>
                </div>
                <div className="lab-metric-card">
                  <span>AĞAÇ YAPISI</span>
                  <strong>
                    {runResult.stage3_metrics.node_count} düğüm
                  </strong>
                  <small>
                    {runResult.stage3_metrics.root_count} kök · maks. derinlik{' '}
                    {runResult.stage3_metrics.max_depth} · dallanma{' '}
                    {runResult.stage3_metrics.mean_branching_factor}
                  </small>
                </div>
                <div className="lab-metric-card">
                  <span>KARDEŞ AYRIŞMASI (JSD)</span>
                  <strong>
                    {runResult.stage3_metrics.sibling_divergence.toFixed(3)}
                  </strong>
                  <small>
                    1&apos;e yaklaştıkça kardeş dallar birbirinden net ayrışır
                  </small>
                </div>
                <div className="lab-metric-card">
                  <span>YAPISAL DENGE</span>
                  <strong>
                    {runResult.stage3_metrics.structural_balance.toFixed(3)}
                  </strong>
                  <small>
                    Ağacın ne aşırı düz ne aşırı parçalı olduğunu ölçer
                  </small>
                </div>
                <div className="lab-metric-card lab-metric-card--highlight">
                  <span>BİLGİ-KURAMSAL KALİTE</span>
                  <strong>
                    {runResult.stage3_metrics.overall_quality_score.toFixed(3)}
                  </strong>
                  <small>Referans ağaçtan bağımsız bileşik kalite skoru</small>
                </div>
              </div>

              <div className="lab-stage3-split">
                {/* Left: Interactive Tree */}
                <section className="lab-card" aria-label="Taksonomi ağacı">
                  <div className="lab-card-head">
                    <div>
                      <h3>Oluşturulan Taksonomi Ağacı</h3>
                      <p className="lab-muted">
                        Bir kategoriye tıklayarak sağdaki POI karar listesini o dala filtreleyin.
                      </p>
                    </div>
                    {selectedTreePath && (
                      <button
                        type="button"
                        className="lab-link-btn"
                        onClick={() => {
                          setSelectedTreePath(null)
                          setShowAllFilteredPois(false)
                        }}
                      >
                        Filtreyi Temizle ({selectedTreePath[selectedTreePath.length - 1]})
                      </button>
                    )}
                  </div>

                  <div className="lab-tree-scroll">
                    {runResult.stage3_tree.length === 0 ? (
                      <p className="lab-muted">
                        Bu eşiklerle aktif taksonomi düğümü oluşmadı.
                      </p>
                    ) : (
                      runResult.stage3_tree.map((root) => (
                        <TreeBranch
                          key={root.id}
                          node={root}
                          depth={0}
                          parentPath={[]}
                          selectedNodePath={selectedTreePath}
                          onSelectNode={(nextPath) => {
                            setSelectedTreePath(nextPath)
                            setShowAllFilteredPois(false)
                          }}
                        />
                      ))
                    )}
                  </div>
                </section>

                {/* Right: POI Decision Inspector ("Why did the system do this?") */}
                <section className="lab-card" aria-label="POI karar müfettişi">
                  <div className="lab-card-head">
                    <div>
                      <h3>POI Karar Müfettişi (&quot;Neden Buraya Kondu?&quot;)</h3>
                      <p className="lab-muted">
                        {selectedTreePath ? (
                          <>
                            <strong>{selectedTreePath.join(' › ')}</strong> altında{' '}
                            <strong>{filteredDecisionEntries.length}</strong> POI (
                            {directDecisionEntries.length} doğrudan,{' '}
                            {subBranchDecisionEntries.length} alt dallarda) — ayrıntı için bir
                            POI seçin.
                          </>
                        ) : (
                          <>
                            {filteredDecisionEntries.length} POI listeleniyor — kanıt izini görmek
                            için bir POI seçin.
                          </>
                        )}
                      </p>
                    </div>
                  </div>

                  <div className="lab-poi-filters">
                    <input
                      type="search"
                      className="lab-search"
                      placeholder="POI adı veya kategori ara…"
                      value={poiSearch}
                      onChange={(e) => setPoiSearch(e.target.value)}
                    />
                    <div className="lab-filter-pills">
                      {(
                        [
                          ['all', 'Tümü'],
                          ['assigned', 'Atanan'],
                          ['unassigned', 'Kapsam Dışı'],
                          ['ancestor_stop', 'Üstte Duran'],
                        ] as const
                      ).map(([val, lbl]) => (
                        <button
                          key={val}
                          type="button"
                          className={`lab-chip ${
                            poiStatusFilter === val ? 'lab-chip--selected' : ''
                          }`}
                          onClick={() => setPoiStatusFilter(val)}
                        >
                          {lbl}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="lab-inspector-body">
                    <div className="lab-poi-list">
                      {filteredDecisionEntries.length === 0 ? (
                        <p className="lab-muted lab-poi-empty">
                          Mevcut filtrelerle eşleşen POI bulunamadı.
                        </p>
                      ) : selectedTreePath ? (
                        <>
                          {directDecisionEntries.length > 0 && (
                            <>
                              <div className="lab-poi-group-header">
                                Doğrudan &ldquo;
                                {selectedTreePath[selectedTreePath.length - 1]}
                                &rdquo; altında ({directDecisionEntries.length})
                              </div>
                              {directDecisionEntries.map((entry) => (
                                <button
                                  key={entry.decision.poi_id}
                                  type="button"
                                  className={`lab-poi-row ${
                                    inspectedPoi?.poi_id === entry.decision.poi_id
                                      ? 'lab-poi-row--selected'
                                      : ''
                                  }`}
                                  onClick={() => setSelectedPoiId(entry.decision.poi_id)}
                                >
                                  <span className="lab-poi-name">
                                    {entry.decision.poi_name}
                                  </span>
                                  <span className="lab-poi-path lab-poi-path--direct">
                                    Doğrudan bu kategoride
                                  </span>
                                </button>
                              ))}
                            </>
                          )}

                          {subBranchDecisionEntries.length > 0 && (
                            <>
                              <div className="lab-poi-group-header">
                                Alt dallarda ({subBranchDecisionEntries.length})
                              </div>
                              {(showAllFilteredPois
                                ? subBranchDecisionEntries
                                : subBranchDecisionEntries.slice(0, 150)
                              ).map((entry) => (
                                <button
                                  key={entry.decision.poi_id}
                                  type="button"
                                  className={`lab-poi-row ${
                                    inspectedPoi?.poi_id === entry.decision.poi_id
                                      ? 'lab-poi-row--selected'
                                      : ''
                                  }`}
                                  onClick={() => setSelectedPoiId(entry.decision.poi_id)}
                                >
                                  <span className="lab-poi-name">
                                    {entry.decision.poi_name}
                                  </span>
                                  <span className="lab-poi-path lab-poi-path--subbranch">
                                    <span className="lab-subbranch-badge">Alt dal</span>{' '}
                                    › {entry.relativeSubPath.join(' › ')}
                                  </span>
                                </button>
                              ))}
                              {!showAllFilteredPois &&
                                subBranchDecisionEntries.length > 150 && (
                                  <button
                                    type="button"
                                    className="lab-link-btn lab-poi-more-btn"
                                    onClick={() => setShowAllFilteredPois(true)}
                                  >
                                    Tüm alt dal POI&apos;lerini göster (
                                    {subBranchDecisionEntries.length})
                                  </button>
                                )}
                            </>
                          )}
                        </>
                      ) : (
                        <>
                          {(showAllFilteredPois
                            ? filteredDecisionEntries
                            : filteredDecisionEntries.slice(0, 150)
                          ).map((entry) => (
                            <button
                              key={entry.decision.poi_id}
                              type="button"
                              className={`lab-poi-row ${
                                inspectedPoi?.poi_id === entry.decision.poi_id
                                  ? 'lab-poi-row--selected'
                                  : ''
                              }`}
                              onClick={() => setSelectedPoiId(entry.decision.poi_id)}
                            >
                              <span className="lab-poi-name">
                                {entry.decision.poi_name}
                              </span>
                              <span
                                className={`lab-poi-path ${
                                  entry.decision.status === 'unassigned'
                                    ? 'lab-poi-path--none'
                                    : ''
                                }`}
                              >
                                {entry.decision.status === 'assigned'
                                  ? entry.decision.category_path.join(' › ')
                                  : 'Kapsam dışı (çekinildi)'}
                              </span>
                            </button>
                          ))}
                          {!showAllFilteredPois && filteredDecisionEntries.length > 150 && (
                            <button
                              type="button"
                              className="lab-link-btn lab-poi-more-btn"
                              onClick={() => setShowAllFilteredPois(true)}
                            >
                              Tümünü göster ({filteredDecisionEntries.length} POI)
                            </button>
                          )}
                        </>
                      )}
                    </div>

                    {inspectedPoi && (
                      <div className="lab-decision-detail">
                        <div className="lab-decision-head">
                          <h4>{inspectedPoi.poi_name}</h4>
                          {(activeBranch?.confidence ?? inspectedPoi.confidence) !== null && (
                            <span className="lab-pill lab-pill--accent">
                              Güven:{' '}
                              {(activeBranch?.confidence ?? inspectedPoi.confidence)!.toFixed(2)}
                            </span>
                          )}
                        </div>

                        <div className="lab-decision-path">
                          {inspectedPoi.status === 'assigned'
                            ? (activeBranch?.category_path ?? inspectedPoi.category_path).join(
                                ' › ',
                              )
                            : 'Atama yapılmadı (Güvenli Çekinme / Abstain)'}
                        </div>

                        {inspectedBranches.length > 1 && (
                          <div className="lab-multi-branch-box">
                            <div className="lab-multi-branch-head">
                              <strong>
                                Çoklu Kategori Ataması ({inspectedBranches.length} dal)
                              </strong>
                              <span className="lab-muted">
                                Bu POI birden fazla kategoriye atanmıştır; kanıtını görmek için
                                bir dal seçin:
                              </span>
                            </div>
                            <div className="lab-multi-branch-list">
                              {inspectedBranches.map((branch, bIdx) => {
                                const isCurrent = bIdx === selectedBranchIdx
                                const matchesFilter =
                                  selectedTreePath !== null &&
                                  pathStartsWith(branch.category_path, selectedTreePath)
                                return (
                                  <button
                                    key={`${inspectedPoi.poi_id}-br-${branch.category_id}-${bIdx}`}
                                    type="button"
                                    className={`lab-branch-pill ${
                                      isCurrent ? 'lab-branch-pill--active' : ''
                                    }`}
                                    onClick={() => setSelectedBranchIdx(bIdx)}
                                  >
                                    <span className="lab-branch-pill-path">
                                      {branch.category_path.join(' › ')}
                                    </span>
                                    <span className="lab-branch-pill-meta">
                                      {branch.is_primary ? 'Birincil' : 'Ek dal'}
                                      {branch.confidence !== null
                                        ? ` · ${branch.confidence.toFixed(2)}`
                                        : ''}
                                      {matchesFilter ? ' · seçili ağaç dalı' : ''}
                                    </span>
                                  </button>
                                )
                              })}
                            </div>
                          </div>
                        )}

                        <div className="lab-why-box">
                          <strong>Sistem neden bu kararı verdi?</strong>
                          <p>
                            {activeBranch?.decision_explanation ||
                              inspectedPoi.decision_explanation}
                          </p>
                        </div>

                        {inspectedPoi.morphosyntax_tokens &&
                          inspectedPoi.morphosyntax_tokens.length > 0 && (
                            <div className="lab-morpho-block">
                              <strong>Türkçe Morfoloji &amp; Tamlama Çözümü</strong>
                              <div className="lab-morpho-strip">
                                {inspectedPoi.morphosyntax_tokens.map((mt, mIdx) => (
                                  <span
                                    key={`${inspectedPoi.poi_id}-dmt-${mIdx}`}
                                    className={`lab-morpho-chip lab-morpho-chip--${mt.phrase_role.toLowerCase()}`}
                                    title={`${mt.explanation} (×${mt.multiplier.toFixed(2)})`}
                                  >
                                    <strong>{mt.decomposition}</strong>
                                    <small>
                                      {PHRASE_ROLE_LABELS[mt.phrase_role] ?? mt.phrase_role}
                                      {mt.multiplier !== 1
                                        ? ` ×${mt.multiplier.toFixed(2)}`
                                        : ''}
                                      {mt.is_typo_corrected ? ' · yazım düzeltme' : ''}
                                    </small>
                                  </span>
                                ))}
                              </div>
                            </div>
                          )}

                        {inspectedPoi.external_observations.length > 0 && (
                          <div className="lab-obs-strip">
                            <strong>Dış Gözlemler:</strong>{' '}
                            {inspectedPoi.external_observations.join(' | ')}
                          </div>
                        )}

                        {(() => {
                          const shownEvidence =
                            activeBranch && activeBranch.evidence.length > 0
                              ? activeBranch.evidence
                              : inspectedPoi.evidence
                          return (
                            <div className="lab-evidence-block">
                              <strong>Kanıt İzi ({shownEvidence.length})</strong>
                              {shownEvidence.length > 0 ? (
                                <ul className="lab-evidence-ul">
                                  {shownEvidence.map((ev, idx) => (
                                    <li key={`${inspectedPoi.poi_id}-ev-${idx}`}>
                                      <span className="lab-tag">{ev.field}</span>{' '}
                                      <code>{ev.matched_text}</code> →{' '}
                                      <code>{ev.concept_id}</code>{' '}
                                      <strong>({ev.weight.toFixed(2)})</strong>
                                      <div className="lab-muted">{ev.reason}</div>
                                    </li>
                                  ))}
                                </ul>
                              ) : (
                                <p className="lab-muted">
                                  Eşleşen kanıt sinyali bulunmadığı için sistem tahmin yürütmekten
                                  kaçındı.
                                </p>
                              )}
                            </div>
                          )
                        })()}
                      </div>
                    )}
                  </div>
                </section>
              </div>
            </>
          )}
        </section>
      )}
    </section>
  )
}
