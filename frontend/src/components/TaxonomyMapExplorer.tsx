import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  addProtocol,
  AttributionControl,
  LngLatBounds,
  Map as MapLibreMap,
  setWorkerUrl,
  type GeoJSONSource,
  type MapLayerMouseEvent,
  type StyleSpecification,
} from 'maplibre-gl'
import { layers as protomapsLayers, namedFlavor } from '@protomaps/basemaps'
import { Protocol as PMTilesProtocol } from 'pmtiles'
import maplibreWorkerCode from 'maplibre-gl/dist/maplibre-gl-worker.mjs?raw'
import 'maplibre-gl/dist/maplibre-gl.css'
import {
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Compass,
  Copy,
  Crosshair,
  ExternalLink,
  FolderTree,
  Globe,
  HardDrive,
  Layers,
  MapPin,
  Maximize2,
  Minus,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Pause,
  Phone,
  Play,
  Plus,
  Search,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Tag,
  Utensils,
  Wifi,
  X,
} from 'lucide-react'
import {
  type ShowcaseController,
  attachMapShowcase,
  formatHourClock,
  getDayNightPhaseLabel,
} from './mapShowcaseMode'
import {
  type MapPOI,
  type MapTaxonomyCatalogItem,
  type MapTaxonomyDetailResponse,
  type MapTaxonomyNode,
  type OfflineMapStatus,
  fetchMapTaxonomyCatalog,
  fetchMapTaxonomyDetail,
  fetchOfflineMapStatus,
} from '../api/map'
import './TaxonomyMapExplorer.css'

type BasemapTheme = 'light' | 'voyager' | 'dark'
type MapSourceMode = 'online' | 'local'

interface TaxonomyMapExplorerProps {
  onBackToApp: () => void
  initialTaxonomyId?: string | null
}

interface HoverState {
  poi: MapPOI
  x: number
  y: number
}

const TURKEY_CENTER: [number, number] = [32.4, 39.1]
const TURKEY_ZOOM = 5.25

const BRANCH_PALETTE = [
  '#0f766e', // Deep Teal
  '#c2410c', // Terracotta
  '#4338ca', // Indigo
  '#b45309', // Warm Amber
  '#15803d', // Forest Sage
  '#be185d', // Rosewood
  '#0369a1', // Cerulean
  '#6d28d9', // Plum
  '#4d7c0f', // Moss Olive
  '#0e7490', // Petrol Cyan
  '#9f1239', // Burgundy
  '#475569', // Slate
]

const MAX_POI_PRESETS: Array<{ label: string; value: number | null }> = [
  { label: '50', value: 50 },
  { label: '150', value: 150 },
  { label: '300', value: 300 },
  { label: '500', value: 500 },
  { label: 'Tümü', value: null },
]

function normalizeForSearch(text: string): string {
  return text
    .replace(/İ/g, 'i')
    .replace(/I/g, 'i')
    .replace(/ı/g, 'i')
    .toLowerCase()
    .replace(/ç/g, 'c')
    .replace(/ğ/g, 'g')
    .replace(/ö/g, 'o')
    .replace(/ş/g, 's')
    .replace(/ü/g, 'u')
    .trim()
}

function formatNumber(n: number): string {
  return n.toLocaleString('tr-TR')
}

const BASEMAP_STYLE_URLS: Record<BasemapTheme, string> = {
  light: 'https://tiles.openfreemap.org/styles/positron',
  voyager: 'https://tiles.openfreemap.org/styles/liberty',
  dark: 'https://tiles.openfreemap.org/styles/dark',
}

const OFFLINE_FLAVOR_MAP: Record<BasemapTheme, 'white' | 'light' | 'dark'> = {
  light: 'white',
  voyager: 'light',
  dark: 'dark',
}

const DEFAULT_OFFLINE_STATUS: OfflineMapStatus = {
  available: true,
  file_size_mb: null,
  fonts_available: true,
  sprites_available: true,
  pmtiles_url: '/api/map/offline/turkey.pmtiles',
  glyphs_url: '/api/map/offline/fonts/{fontstack}/{range}.pbf',
  sprites_base_url: '/api/map/offline/sprites/v4',
  setup_command: 'python scripts/download_offline_map.py',
}

function buildOfflineMapStyle(
  theme: BasemapTheme,
  status: OfflineMapStatus,
): StyleSpecification {
  const origin = window.location.origin
  const flavorName = OFFLINE_FLAVOR_MAP[theme]
  const style: StyleSpecification = {
    version: 8,
    glyphs: `${origin}${status.glyphs_url}`,
    sources: {
      protomaps: {
        type: 'vector',
        url: `pmtiles://${origin}${status.pmtiles_url}`,
        attribution: '© OpenStreetMap · Protomaps (Lokal)',
      },
    },
    layers: protomapsLayers('protomaps', namedFlavor(flavorName), {
      lang: 'tr',
    }) as StyleSpecification['layers'],
  }
  if (status.sprites_available) {
    style.sprite = `${origin}${status.sprites_base_url}/${flavorName}`
  }
  return style
}

function buildEmptyBasemapStyle(theme: BasemapTheme): StyleSpecification {
  const bg =
    theme === 'dark' ? '#0f172a' : theme === 'voyager' ? '#f5f2eb' : '#f8fafc'
  return {
    version: 8,
    sources: {},
    layers: [
      {
        id: 'empty-bg',
        type: 'background',
        paint: { 'background-color': bg },
      },
    ],
  }
}

function resolveDefaultMapSourceMode(
  localAvailable: boolean,
  isOnline: boolean,
): MapSourceMode {
  if (typeof window !== 'undefined') {
    if (window.location.hash.includes('source=local')) return 'local'
    if (window.location.hash.includes('source=online')) return 'online'
  }
  // Default to online only when local archive is absent and browser is online;
  // in all other cases (local available, or offline) default to local.
  return !localAvailable && isOnline ? 'online' : 'local'
}

function buildSafeHref(rawUrl: string): string {
  const trimmed = rawUrl.trim()
  if (/^https?:\/\//i.test(trimmed)) return trimmed
  return `https://${trimmed}`
}

if (typeof window !== 'undefined') {
  const workerBlob = new Blob([maplibreWorkerCode], {
    type: 'text/javascript',
  })
  setWorkerUrl(URL.createObjectURL(workerBlob))

  const pmtilesProtocol = new PMTilesProtocol()
  addProtocol('pmtiles', pmtilesProtocol.tile)
}

export function TaxonomyMapExplorer({
  onBackToApp,
  initialTaxonomyId = null,
}: TaxonomyMapExplorerProps) {
  const mapContainerRef = useRef<HTMLDivElement | null>(null)
  const mapRef = useRef<MapLibreMap | null>(null)
  const mapLoadedRef = useRef(false)
  const showcaseControllerRef = useRef<ShowcaseController | null>(null)
  const searchInputRef = useRef<HTMLInputElement | null>(null)
  const selectorPopoverRef = useRef<HTMLDivElement | null>(null)

  const [catalog, setCatalog] = useState<MapTaxonomyCatalogItem[]>([])
  const [selectedTaxonomyId, setSelectedTaxonomyId] = useState<string | null>(null)
  const [detail, setDetail] = useState<MapTaxonomyDetailResponse | null>(null)
  const [loadingCatalog, setLoadingCatalog] = useState(true)
  const [reloadNonce, setReloadNonce] = useState(0)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  const [inspectorOpen, setInspectorOpen] = useState(true)
  const [selectorOpen, setSelectorOpen] = useState(false)
  const [basemapTheme, setBasemapTheme] = useState<BasemapTheme>('light')
  const [mapSourceMode, setMapSourceMode] = useState<MapSourceMode>(() => {
    if (typeof window !== 'undefined' && window.location.hash.includes('source=online')) {
      return 'online'
    }
    return 'local'
  })
  const [offlineStatus, setOfflineStatus] = useState<OfflineMapStatus | null>(null)
  const [offlineNoticeOpen, setOfflineNoticeOpen] = useState(false)
  const userOverrodeSourceRef = useRef(false)
  const [showcaseMode, setShowcaseMode] = useState<boolean>(() => {
    if (typeof window !== 'undefined' && window.location.hash.includes('showcase=1')) {
      return true
    }
    return false
  })
  const [cycleHour, setCycleHour] = useState<number>(() => {
    if (typeof window !== 'undefined') {
      const queryPart = window.location.hash.split('?')[1]
      const hParam = queryPart ? new URLSearchParams(queryPart).get('hour') : null
      if (hParam !== null && Number.isFinite(Number(hParam))) {
        return Number(hParam)
      }
    }
    return 16.4
  })
  const [cyclePlaying, setCyclePlaying] = useState(true)
  const [searchQuery, setSearchQuery] = useState('')
  const [selectedCategoryId, setSelectedCategoryId] = useState<string | null>(null)
  const [expandedNodeIds, setExpandedNodeIds] = useState<Set<string>>(() => new Set())
  const [maxPois, setMaxPois] = useState<number | null>(300)

  const [selectedPoiId, setSelectedPoiId] = useState<string | null>(null)
  const [hoverState, setHoverState] = useState<HoverState | null>(null)
  const [copiedCoords, setCopiedCoords] = useState(false)
  const [copiedPoiId, setCopiedPoiId] = useState(false)

  // Lookup maps for O(1) category & POI access
  const nodeById = useMemo(() => {
    const map = new Map<string, MapTaxonomyNode>()
    if (!detail) return map
    for (const node of detail.nodes) {
      map.set(node.id, node)
    }
    return map
  }, [detail])

  const poiById = useMemo(() => {
    const map = new Map<string, MapPOI>()
    if (!detail) return map
    for (const poi of detail.pois) {
      map.set(poi.id, poi)
    }
    return map
  }, [detail])

  const poiByIdRef = useRef(poiById)
  useEffect(() => {
    poiByIdRef.current = poiById
  }, [poiById])

  // Root branch color mapping
  const rootColorMap = useMemo(() => {
    const map = new Map<string, string>()
    if (!detail) return map
    detail.root_ids.forEach((rootId, idx) => {
      map.set(rootId, BRANCH_PALETTE[idx % BRANCH_PALETTE.length])
    })
    return map
  }, [detail])

  const getNodeColor = useCallback(
    (rootId: string) => rootColorMap.get(rootId) ?? BRANCH_PALETTE[0],
    [rootColorMap],
  )

  // Precompute descendant category IDs (including self) for every node
  const descendantsById = useMemo(() => {
    const map = new Map<string, Set<string>>()
    if (!detail) return map

    const visit = (id: string): Set<string> => {
      const cached = map.get(id)
      if (cached) return cached
      const set = new Set<string>([id])
      const node = nodeById.get(id)
      if (node) {
        for (const childId of node.child_ids) {
          for (const desc of visit(childId)) {
            set.add(desc)
          }
        }
      }
      map.set(id, set)
      return set
    }

    for (const node of detail.nodes) {
      visit(node.id)
    }
    return map
  }, [detail, nodeById])

  // Ancestor chain for any node
  const getAncestorChain = useCallback(
    (nodeId: string): MapTaxonomyNode[] => {
      const chain: MapTaxonomyNode[] = []
      let cursor: string | null = nodeId
      const seen = new Set<string>()
      while (cursor && !seen.has(cursor)) {
        seen.add(cursor)
        const node = nodeById.get(cursor)
        if (!node) break
        chain.push(node)
        cursor = node.parent_id
      }
      return chain.reverse()
    },
    [nodeById],
  )

  // All POIs belonging to the selected category (direct + all subcategories)
  const matchingPois = useMemo(() => {
    if (!detail) return []
    if (!selectedCategoryId) return detail.pois
    const allowedCats = descendantsById.get(selectedCategoryId)
    if (!allowedCats) return []
    return detail.pois.filter((poi) =>
      poi.category_ids.some((cid) => allowedCats.has(cid)),
    )
  }, [detail, selectedCategoryId, descendantsById])

  // Apply max POI display limit (always keeping an explicitly selected POI visible)
  const displayedPois = useMemo(() => {
    if (maxPois === null || matchingPois.length <= maxPois) {
      if (selectedPoiId && !matchingPois.some((p) => p.id === selectedPoiId)) {
        const extra = poiById.get(selectedPoiId)
        return extra ? [...matchingPois, extra] : matchingPois
      }
      return matchingPois
    }

    const sliced = matchingPois.slice(0, maxPois)
    if (selectedPoiId && !sliced.some((p) => p.id === selectedPoiId)) {
      const extra = poiById.get(selectedPoiId)
      if (extra) {
        return [...sliced, extra]
      }
    }
    return sliced
  }, [matchingPois, maxPois, selectedPoiId, poiById])

  const selectedPoi = useMemo(
    () => (selectedPoiId ? poiById.get(selectedPoiId) ?? null : null),
    [selectedPoiId, poiById],
  )

  const selectedCategoryNode = useMemo(
    () => (selectedCategoryId ? nodeById.get(selectedCategoryId) ?? null : null),
    [selectedCategoryId, nodeById],
  )

  const selectedCategoryBreadcrumbs = useMemo(
    () => (selectedCategoryId ? getAncestorChain(selectedCategoryId) : []),
    [selectedCategoryId, getAncestorChain],
  )

  // Unified search across both categories AND POIs
  const normalizedQuery = useMemo(() => normalizeForSearch(searchQuery), [searchQuery])

  const searchResults = useMemo(() => {
    if (!detail || !normalizedQuery) {
      return { categories: [] as MapTaxonomyNode[], pois: [] as MapPOI[] }
    }

    const scoredCats: Array<{ node: MapTaxonomyNode; rank: number }> = []
    for (const node of detail.nodes) {
      const normLabel = normalizeForSearch(node.label)
      const normId = normalizeForSearch(node.id)
      let rank = -1
      if (normLabel === normalizedQuery) rank = 0
      else if (normLabel.startsWith(normalizedQuery)) rank = 1
      else if (normLabel.includes(normalizedQuery)) rank = 2
      else if (normId.includes(normalizedQuery)) rank = 3

      if (rank >= 0) {
        scoredCats.push({ node, rank })
      }
    }
    scoredCats.sort(
      (a, b) =>
        a.rank - b.rank ||
        b.node.subtree_poi_count - a.node.subtree_poi_count ||
        a.node.label.localeCompare(b.node.label, 'tr'),
    )

    const scoredPois: Array<{ poi: MapPOI; rank: number }> = []
    for (const poi of detail.pois) {
      const normName = normalizeForSearch(poi.name)
      let rank = -1
      if (normName === normalizedQuery) rank = 0
      else if (normName.startsWith(normalizedQuery)) rank = 1
      else if (normName.includes(normalizedQuery)) rank = 2
      else {
        const catMatch = poi.category_ids.some((cid) => {
          const n = nodeById.get(cid)
          return n ? normalizeForSearch(n.label).includes(normalizedQuery) : false
        })
        if (catMatch) {
          rank = 3
        } else {
          const extraFields = [
            poi.attributes.address,
            poi.attributes.brand,
            poi.attributes.cuisine,
            poi.attributes.operator,
          ]
          if (
            extraFields.some(
              (f) => f && normalizeForSearch(f).includes(normalizedQuery),
            )
          ) {
            rank = 4
          }
        }
      }

      if (rank >= 0) {
        scoredPois.push({ poi, rank })
      }
    }
    scoredPois.sort(
      (a, b) => a.rank - b.rank || a.poi.name.localeCompare(b.poi.name, 'tr'),
    )

    return {
      categories: scoredCats.slice(0, 12).map((item) => item.node),
      pois: scoredPois.slice(0, 30).map((item) => item.poi),
    }
  }, [detail, normalizedQuery, nodeById])

  // Group catalog items by benchmark run (with user-saved experiments in their own section)
  const groupedCatalog = useMemo(() => {
    const groups = new Map<
      string,
      { runLabel: string; isLabSaved: boolean; items: MapTaxonomyCatalogItem[] }
    >()
    for (const item of catalog) {
      const isLabSaved = item.origin === 'lab_saved'
      const groupId = isLabSaved ? '__lab_saved__' : item.run_id
      const existing = groups.get(groupId)
      if (existing) {
        existing.items.push(item)
      } else {
        groups.set(groupId, {
          runLabel: item.run_label,
          isLabSaved,
          items: [item],
        })
      }
    }
    return Array.from(groups.entries())
      .map(([runId, group]) => ({
        runId,
        runLabel: group.runLabel,
        isLabSaved: group.isLabSaved,
        items: group.items,
      }))
      .sort((a, b) => Number(b.isLabSaved) - Number(a.isLabSaved))
  }, [catalog])

  const activeCatalogItem = useMemo(
    () => catalog.find((item) => item.id === selectedTaxonomyId) ?? null,
    [catalog, selectedTaxonomyId],
  )

  // Fit map camera neatly around a list of POIs
  const fitMapToPois = useCallback(
    (poisToFit: MapPOI[], forceSmooth = true) => {
      const map = mapRef.current
      if (!map || poisToFit.length === 0) return

      if (poisToFit.length === 1) {
        map.flyTo({
          center: [poisToFit[0].lon, poisToFit[0].lat],
          zoom: Math.max(map.getZoom(), 13.5),
          duration: forceSmooth ? 700 : 0,
        })
        return
      }

      const bounds = new LngLatBounds()
      for (const poi of poisToFit) {
        bounds.extend([poi.lon, poi.lat])
      }
      if (bounds.isEmpty()) return

      const isMobile = window.innerWidth < 860
      map.fitBounds(bounds, {
        padding: {
          top: 84,
          bottom: 96,
          left: !isMobile && inspectorOpen ? 392 : 48,
          right: !isMobile && selectedPoiId ? 388 : 56,
        },
        maxZoom: 14,
        duration: forceSmooth ? 700 : 0,
      })
    },
    [inspectorOpen, selectedPoiId],
  )

  const resetTurkeyView = useCallback(() => {
    mapRef.current?.flyTo({
      center: TURKEY_CENTER,
      zoom: TURKEY_ZOOM,
      pitch: showcaseMode ? 28 : 0,
      bearing: showcaseMode ? -5 : 0,
      duration: 650,
    })
  }, [showcaseMode])

  const loadingDetail =
    selectedTaxonomyId !== null &&
    detail?.taxonomy.id !== selectedTaxonomyId &&
    errorMessage === null

  const handleChooseTaxonomy = useCallback((nextTaxonomyId: string) => {
    setSelectedTaxonomyId(nextTaxonomyId)
    setSelectorOpen(false)
    setErrorMessage(null)
    setSelectedCategoryId(null)
    setSelectedPoiId(null)
    setHoverState(null)
    setSearchQuery('')
  }, [])

  // Load taxonomy catalog on mount / retry
  useEffect(() => {
    let cancelled = false
    fetchMapTaxonomyCatalog()
      .then((response) => {
        if (cancelled) return
        setCatalog(response.taxonomies)
        let requestedId = initialTaxonomyId
        if (!requestedId && typeof window !== 'undefined') {
          const queryPart = window.location.hash.split('?')[1]
          const paramId = queryPart
            ? new URLSearchParams(queryPart).get('taxonomy')
            : null
          if (paramId) requestedId = paramId
        }
        const matchedRequested =
          requestedId &&
          response.taxonomies.some((item) => item.id === requestedId)
            ? requestedId
            : null
        const targetId = matchedRequested ?? response.default_taxonomy_id
        if (targetId) {
          setSelectedTaxonomyId((prev) =>
            matchedRequested ? matchedRequested : (prev ?? targetId),
          )
        }
      })
      .catch((error) => {
        if (cancelled) return
        setErrorMessage(
          error instanceof Error ? error.message : 'Taksonomi kataloğu alınamadı.',
        )
      })
      .finally(() => {
        if (!cancelled) setLoadingCatalog(false)
      })
    return () => {
      cancelled = true
    }
  }, [reloadNonce, initialTaxonomyId])

  // Check local offline PMTiles availability on mount & apply default source rule
  useEffect(() => {
    let cancelled = false
    const applyStatus = (status: OfflineMapStatus) => {
      setOfflineStatus(status)
      const isOnline = typeof navigator !== 'undefined' ? navigator.onLine : true
      if (!userOverrodeSourceRef.current) {
        const resolvedMode = resolveDefaultMapSourceMode(status.available, isOnline)
        setMapSourceMode(resolvedMode)
        if (resolvedMode === 'local' && !status.available) {
          setOfflineNoticeOpen(true)
        }
      }
    }

    fetchOfflineMapStatus()
      .then((status) => {
        if (!cancelled) applyStatus(status)
      })
      .catch(() => {
        if (!cancelled) applyStatus({ ...DEFAULT_OFFLINE_STATUS, available: false })
      })
    return () => {
      cancelled = true
    }
  }, [])

  // Auto-switch to local map if network drops while exploring
  useEffect(() => {
    const handleOffline = () => {
      setMapSourceMode('local')
      if (offlineStatus && !offlineStatus.available) {
        setOfflineNoticeOpen(true)
      }
    }
    window.addEventListener('offline', handleOffline)
    return () => window.removeEventListener('offline', handleOffline)
  }, [offlineStatus])

  // Load selected taxonomy details & geolocated POIs
  useEffect(() => {
    if (!selectedTaxonomyId) return
    let cancelled = false

    fetchMapTaxonomyDetail(selectedTaxonomyId)
      .then((data) => {
        if (cancelled) return
        setDetail(data)
        const initialExpanded = new Set<string>()
        for (const rootId of data.root_ids.slice(0, 2)) {
          initialExpanded.add(rootId)
        }
        setExpandedNodeIds(initialExpanded)
      })
      .catch((error) => {
        if (cancelled) return
        setErrorMessage(
          error instanceof Error ? error.message : 'Harita verisi yüklenemedi.',
        )
      })

    return () => {
      cancelled = true
    }
  }, [selectedTaxonomyId, reloadNonce])

  // GeoJSON data built from currently displayed POIs
  const geoJsonData = useMemo(() => {
    return {
      type: 'FeatureCollection' as const,
      features: displayedPois.map((poi) => ({
        type: 'Feature' as const,
        geometry: {
          type: 'Point' as const,
          coordinates: [poi.lon, poi.lat] as [number, number],
        },
        properties: {
          id: poi.id,
          name: poi.name,
          color: getNodeColor(poi.root_category_id),
        },
      })),
    }
  }, [displayedPois, getNodeColor])

  const geoJsonDataRef = useRef(geoJsonData)
  const selectedPoiIdRef = useRef(selectedPoiId)
  const basemapThemeRef = useRef(basemapTheme)
  const mapSourceModeRef = useRef(mapSourceMode)
  const offlineStatusRef = useRef(offlineStatus)

  useEffect(() => {
    geoJsonDataRef.current = geoJsonData
  }, [geoJsonData])

  useEffect(() => {
    selectedPoiIdRef.current = selectedPoiId
  }, [selectedPoiId])

  useEffect(() => {
    basemapThemeRef.current = basemapTheme
  }, [basemapTheme])

  useEffect(() => {
    mapSourceModeRef.current = mapSourceMode
  }, [mapSourceMode])

  useEffect(() => {
    offlineStatusRef.current = offlineStatus
  }, [offlineStatus])

  const syncMapState = useCallback((map: MapLibreMap) => {
    const strokeColor = basemapThemeRef.current === 'dark' ? '#0f1218' : '#ffffff'
    const targetId = selectedPoiIdRef.current ?? ''

    if (!map.getSource('pois')) {
      map.addSource('pois', {
        type: 'geojson',
        data: geoJsonDataRef.current,
      })
    } else {
      const source = map.getSource('pois') as GeoJSONSource
      source.setData(geoJsonDataRef.current)
    }

    if (!map.getLayer('pois-halo')) {
      map.addLayer({
        id: 'pois-halo',
        type: 'circle',
        source: 'pois',
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 9, 12, 14, 16, 18],
          'circle-color': ['get', 'color'],
          'circle-opacity': 0.18,
          'circle-blur': 0.35,
        },
      })
    }

    if (!map.getLayer('pois-circle')) {
      map.addLayer({
        id: 'pois-circle',
        type: 'circle',
        source: 'pois',
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 4.8, 10, 6.5, 15, 8.5],
          'circle-color': ['get', 'color'],
          'circle-opacity': 0.94,
          'circle-stroke-width': 1.5,
          'circle-stroke-color': strokeColor,
          'circle-stroke-opacity': 0.95,
        },
      })
    }

    if (!map.getLayer('pois-hover')) {
      map.addLayer({
        id: 'pois-hover',
        type: 'circle',
        source: 'pois',
        filter: ['==', ['get', 'id'], ''],
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 7.5, 10, 9.5, 15, 11.5],
          'circle-color': ['get', 'color'],
          'circle-opacity': 1,
          'circle-stroke-width': 2.5,
          'circle-stroke-color': strokeColor,
        },
      })
    }

    if (!map.getLayer('pois-selected-ring')) {
      map.addLayer({
        id: 'pois-selected-ring',
        type: 'circle',
        source: 'pois',
        filter: ['==', ['get', 'id'], targetId],
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 13, 10, 16, 15, 20],
          'circle-color': ['get', 'color'],
          'circle-opacity': 0.22,
          'circle-stroke-width': 2,
          'circle-stroke-color': ['get', 'color'],
          'circle-stroke-opacity': 0.78,
        },
      })
    } else {
      map.setFilter('pois-selected-ring', ['==', ['get', 'id'], targetId])
    }

    if (!map.getLayer('pois-selected-dot')) {
      map.addLayer({
        id: 'pois-selected-dot',
        type: 'circle',
        source: 'pois',
        filter: ['==', ['get', 'id'], targetId],
        paint: {
          'circle-radius': ['interpolate', ['linear'], ['zoom'], 5, 7.6, 10, 9.4, 15, 11.4],
          'circle-color': ['get', 'color'],
          'circle-opacity': 1,
          'circle-stroke-width': 2.8,
          'circle-stroke-color': strokeColor,
        },
      })
    } else {
      map.setFilter('pois-selected-dot', ['==', ['get', 'id'], targetId])
    }
  }, [])

  const mapReadyToInit = offlineStatus !== null

  // Initialize MapLibre GL map once offline availability is resolved
  useEffect(() => {
    const container = mapContainerRef.current
    if (!container || !mapReadyToInit) return

    const currentStatus = offlineStatusRef.current
    const currentMode = mapSourceModeRef.current
    const currentTheme = basemapThemeRef.current

    const initialStyle =
      currentMode === 'online'
        ? BASEMAP_STYLE_URLS[currentTheme]
        : currentStatus?.available
          ? buildOfflineMapStyle(currentTheme, currentStatus)
          : buildEmptyBasemapStyle(currentTheme)

    const map = new MapLibreMap({
      container,
      style: initialStyle,
      center: TURKEY_CENTER,
      zoom: TURKEY_ZOOM,
      minZoom: 3.5,
      maxZoom: 18.5,
      attributionControl: false,
    })

    map.addControl(
      new AttributionControl({ compact: true }),
      'bottom-right',
    )

    const onReady = () => {
      mapLoadedRef.current = true
      map.resize()
      syncMapState(map)
      showcaseControllerRef.current?.reapplyStyle(basemapThemeRef.current)
    }

    map.on('style.load', onReady)
    map.on('load', onReady)
    if (map.isStyleLoaded()) {
      onReady()
    }
    map.on('error', (event) => {
      console.error('[MapLibre error]', event.error ?? event)
    })

    const clearHover = () => {
      map.getCanvas().style.cursor = ''
      setHoverState(null)
      if (map.getLayer('pois-hover')) {
        map.setFilter('pois-hover', ['==', ['get', 'id'], ''])
      }
    }

    map.on('mousemove', 'pois-circle', (event: MapLayerMouseEvent) => {
      const feature = event.features?.[0]
      const poiId = feature?.properties?.id as string | undefined
      if (!poiId) {
        clearHover()
        return
      }
      const poi = poiByIdRef.current.get(poiId)
      if (!poi) {
        clearHover()
        return
      }

      map.getCanvas().style.cursor = 'pointer'
      if (map.getLayer('pois-hover')) {
        map.setFilter('pois-hover', ['==', ['get', 'id'], poiId])
      }
      setHoverState({
        poi,
        x: event.point.x,
        y: event.point.y,
      })
    })

    map.on('mouseleave', 'pois-circle', clearHover)
    map.on('dragstart', clearHover)
    map.on('zoomstart', clearHover)

    map.on('click', 'pois-circle', (event: MapLayerMouseEvent) => {
      const feature = event.features?.[0]
      const poiId = feature?.properties?.id as string | undefined
      if (!poiId) return
      event.originalEvent.stopPropagation()
      setSelectedPoiId(poiId)
    })

    map.on('click', (event: MapLayerMouseEvent) => {
      if (!map.getLayer('pois-circle')) return
      const hit = map.queryRenderedFeatures(event.point, {
        layers: ['pois-circle'],
      })
      if (hit.length === 0) {
        setSelectedPoiId(null)
      }
    })

    mapRef.current = map

    return () => {
      showcaseControllerRef.current?.destroy(false)
      showcaseControllerRef.current = null
      mapLoadedRef.current = false
      map.remove()
      mapRef.current = null
    }
  }, [syncMapState, mapReadyToInit])

  // Optional 3D Atmosphere / Globe / Clouds / Water / Day-Night Showcase Mode
  const cycleHourRef = useRef(cycleHour)
  const cyclePlayingRef = useRef(cyclePlaying)
  useEffect(() => {
    cycleHourRef.current = cycleHour
  }, [cycleHour])
  useEffect(() => {
    cyclePlayingRef.current = cyclePlaying
  }, [cyclePlaying])

  useEffect(() => {
    const map = mapRef.current
    if (!map) return

    if (!showcaseMode) {
      if (showcaseControllerRef.current) {
        showcaseControllerRef.current.destroy(true)
        showcaseControllerRef.current = null
      }
      return
    }

    const startController = () => {
      if (showcaseControllerRef.current) return
      showcaseControllerRef.current = attachMapShowcase(map, {
        initialHour: cycleHourRef.current,
        initialPlaying: cyclePlayingRef.current,
        theme: basemapThemeRef.current,
        onHourTick: (h) => setCycleHour(h),
      })
    }

    if (mapLoadedRef.current || map.isStyleLoaded()) {
      startController()
    } else {
      map.once('style.load', startController)
    }

    return () => {
      map.off('style.load', startController)
      if (showcaseControllerRef.current) {
        showcaseControllerRef.current.destroy(true)
        showcaseControllerRef.current = null
      }
    }
  }, [showcaseMode, mapReadyToInit])

  useEffect(() => {
    showcaseControllerRef.current?.setPlaying(cyclePlaying)
  }, [cyclePlaying])

  // Switch vector basemap style cleanly when user changes source mode (online/local) or theme
  const appliedStyleKeyRef = useRef<string>('')
  useEffect(() => {
    const map = mapRef.current
    if (!map || !offlineStatus) return

    const styleModeKey =
      mapSourceMode === 'online'
        ? 'online'
        : offlineStatus.available
          ? 'local-ready'
          : 'local-empty'
    const nextKey = `${styleModeKey}:${basemapTheme}`
    if (!appliedStyleKeyRef.current) {
      appliedStyleKeyRef.current = nextKey
      return
    }
    if (appliedStyleKeyRef.current === nextKey) return

    appliedStyleKeyRef.current = nextKey
    mapLoadedRef.current = false
    if (mapSourceMode === 'online') {
      map.setStyle(BASEMAP_STYLE_URLS[basemapTheme])
    } else if (offlineStatus.available) {
      map.setStyle(buildOfflineMapStyle(basemapTheme, offlineStatus))
    } else {
      map.setStyle(buildEmptyBasemapStyle(basemapTheme))
    }
  }, [basemapTheme, mapSourceMode, offlineStatus])

  // Sync GeoJSON data & selection filters whenever state updates
  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    if (mapLoadedRef.current || map.isStyleLoaded()) {
      syncMapState(map)
    }
  }, [geoJsonData, selectedPoiId, syncMapState, mapReadyToInit])

  // Close taxonomy popover on outside click
  useEffect(() => {
    if (!selectorOpen) return
    const handleOutside = (event: MouseEvent) => {
      if (
        selectorPopoverRef.current &&
        !selectorPopoverRef.current.contains(event.target as Node)
      ) {
        setSelectorOpen(false)
      }
    }
    document.addEventListener('mousedown', handleOutside)
    return () => document.removeEventListener('mousedown', handleOutside)
  }, [selectorOpen])

  // Keyboard shortcuts: '/' focuses search, 'Escape' closes overlays progressively
  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      const isInputFocused =
        target?.tagName === 'INPUT' || target?.tagName === 'TEXTAREA'

      if (event.key === '/' && !isInputFocused) {
        event.preventDefault()
        setInspectorOpen(true)
        requestAnimationFrame(() => searchInputRef.current?.focus())
        return
      }

      if (event.key === 'Escape') {
        if (selectorOpen) {
          setSelectorOpen(false)
        } else if (searchQuery) {
          setSearchQuery('')
          searchInputRef.current?.blur()
        } else if (selectedPoiId) {
          setSelectedPoiId(null)
        }
      }
    }

    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [selectorOpen, searchQuery, selectedPoiId])

  // Handlers
  const toggleExpandNode = useCallback((nodeId: string) => {
    setExpandedNodeIds((prev) => {
      const next = new Set(prev)
      if (next.has(nodeId)) {
        next.delete(nodeId)
      } else {
        next.add(nodeId)
      }
      return next
    })
  }, [])

  const expandAncestorsOf = useCallback(
    (nodeId: string) => {
      const chain = getAncestorChain(nodeId)
      setExpandedNodeIds((prev) => {
        const next = new Set(prev)
        for (const item of chain) {
          if (item.child_ids.length > 0) {
            next.add(item.id)
          }
        }
        return next
      })
    },
    [getAncestorChain],
  )

  const handleSelectCategory = useCallback(
    (categoryId: string | null, opts?: { expand?: boolean; fit?: boolean }) => {
      setSelectedCategoryId(categoryId)
      setHoverState(null)

      if (categoryId && opts?.expand) {
        expandAncestorsOf(categoryId)
      }

      if (opts?.fit && detail) {
        const nextPois = categoryId
          ? detail.pois.filter((poi) => {
              const allowed = descendantsById.get(categoryId)
              return allowed
                ? poi.category_ids.some((cid) => allowed.has(cid))
                : false
            })
          : detail.pois
        const limited =
          maxPois !== null && nextPois.length > maxPois
            ? nextPois.slice(0, maxPois)
            : nextPois
        if (limited.length > 0) {
          fitMapToPois(limited)
        }
      }
    },
    [detail, descendantsById, expandAncestorsOf, fitMapToPois, maxPois],
  )

  const handleSelectSearchCategory = useCallback(
    (node: MapTaxonomyNode) => {
      setSearchQuery('')
      handleSelectCategory(node.id, { expand: true, fit: true })
    },
    [handleSelectCategory],
  )

  const handleSelectSearchPoi = useCallback(
    (poi: MapPOI) => {
      // If active category excludes this POI, smoothly navigate to its primary category
      if (selectedCategoryId) {
        const allowed = descendantsById.get(selectedCategoryId)
        const isInCurrent = allowed
          ? poi.category_ids.some((cid) => allowed.has(cid))
          : false
        if (!isInCurrent) {
          setSelectedCategoryId(poi.primary_category_id)
          expandAncestorsOf(poi.primary_category_id)
        }
      } else {
        expandAncestorsOf(poi.primary_category_id)
      }

      setSelectedPoiId(poi.id)
      setSearchQuery('')
      mapRef.current?.flyTo({
        center: [poi.lon, poi.lat],
        zoom: Math.max(mapRef.current.getZoom(), 14),
        duration: 750,
      })
    },
    [selectedCategoryId, descendantsById, expandAncestorsOf],
  )

  const handleExpandAll = useCallback(() => {
    if (!detail) return
    const next = new Set<string>()
    for (const node of detail.nodes) {
      if (node.child_ids.length > 0) {
        next.add(node.id)
      }
    }
    setExpandedNodeIds(next)
  }, [detail])

  const handleCollapseAll = useCallback(() => {
    setExpandedNodeIds(new Set())
  }, [])

  const handleCopyCoordinates = useCallback((poi: MapPOI) => {
    const coordStr = `${poi.lat.toFixed(6)}, ${poi.lon.toFixed(6)}`
    navigator.clipboard?.writeText(coordStr).then(() => {
      setCopiedCoords(true)
      window.setTimeout(() => setCopiedCoords(false), 1600)
    })
  }, [])

  const handleCopyPoiId = useCallback((poi: MapPOI) => {
    navigator.clipboard?.writeText(poi.id).then(() => {
      setCopiedPoiId(true)
      window.setTimeout(() => setCopiedPoiId(false), 1600)
    })
  }, [])

  const totalCategoryPois = matchingPois.length
  const sliderMax = Math.max(50, detail?.pois.length ?? 500)
  const effectiveSliderValue =
    maxPois === null ? sliderMax : Math.min(maxPois, sliderMax)
  const isCapped = maxPois !== null && totalCategoryPois > maxPois

  // Recursive tree renderer
  const renderTreeNode = (nodeId: string, depth: number) => {
    const node = nodeById.get(nodeId)
    if (!node) return null

    const hasChildren = node.child_ids.length > 0
    const isExpanded = expandedNodeIds.has(nodeId)
    const isSelected = selectedCategoryId === nodeId
    const accentColor = getNodeColor(node.root_id)

    return (
      <div key={nodeId} className="tme-tree-branch">
        <div
          className={`tme-tree-row ${isSelected ? 'tme-tree-row--active' : ''}`}
          style={{ paddingLeft: `${10 + depth * 16}px` }}
          onClick={() => handleSelectCategory(nodeId, { fit: true })}
          role="treeitem"
          aria-selected={isSelected}
          aria-expanded={hasChildren ? isExpanded : undefined}
        >
          {hasChildren ? (
            <button
              type="button"
              className="tme-tree-chevron"
              aria-label={isExpanded ? 'Alt kategorileri gizle' : 'Alt kategorileri aç'}
              onClick={(event) => {
                event.stopPropagation()
                toggleExpandNode(nodeId)
              }}
            >
              {isExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
            </button>
          ) : (
            <span className="tme-tree-chevron-spacer" aria-hidden="true" />
          )}

          <span
            className="tme-branch-dot"
            style={{
              backgroundColor: accentColor,
              opacity: depth === 0 ? 1 : 0.72,
              transform: depth === 0 ? 'scale(1)' : 'scale(0.82)',
            }}
          />

          <span className="tme-tree-label" title={node.label}>
            {node.label}
          </span>

          <span
            className={`tme-tree-count ${node.subtree_poi_count === 0 ? 'tme-tree-count--zero' : ''}`}
            title={
              hasChildren && node.direct_poi_count > 0
                ? `${node.subtree_poi_count} toplam (${node.direct_poi_count} doğrudan atama)`
                : `${node.subtree_poi_count} POI`
            }
          >
            {formatNumber(node.subtree_poi_count)}
          </span>
        </div>

        {hasChildren && isExpanded && (
          <div className="tme-tree-children" role="group">
            {node.child_ids.map((childId) => renderTreeNode(childId, depth + 1))}
          </div>
        )}
      </div>
    )
  }

  return (
    <div
      className={`tme-viewport ${basemapTheme === 'dark' ? 'tme-theme-dark' : ''} ${
        showcaseMode ? 'tme-viewport--showcase' : ''
      }`}
    >
      {/* Full-bleed MapLibre GL Canvas */}
      <div ref={mapContainerRef} className="tme-map-canvas" />

      {/* Instant Hover Tooltip */}
      {hoverState && (
        <div
          className="tme-hover-tooltip"
          style={{
            left: `${Math.min(Math.max(hoverState.x, 120), window.innerWidth - 120)}px`,
            top: `${Math.max(hoverState.y, 72)}px`,
          }}
        >
          <span
            className="tme-hover-dot"
            style={{ backgroundColor: getNodeColor(hoverState.poi.root_category_id) }}
          />
          <div className="tme-hover-text">
            <span className="tme-hover-name">{hoverState.poi.name}</span>
            <span className="tme-hover-cat">
              {nodeById.get(hoverState.poi.primary_category_id)?.label ??
                hoverState.poi.primary_category_id}
            </span>
          </div>
        </div>
      )}

      {/* Left Floating Taxonomy Inspector (or Collapsed Pill) */}
      {!inspectorOpen ? (
        <div className="tme-collapsed-dock">
          <button
            type="button"
            className="tme-pill-btn"
            onClick={onBackToApp}
            title="Atlas ana uygulamasına dön"
          >
            <ArrowLeft size={15} />
            <span>Atlas</span>
          </button>
          <button
            type="button"
            className="tme-pill-btn tme-pill-btn--primary"
            onClick={() => setInspectorOpen(true)}
            title="Taksonomi panelini aç"
          >
            <PanelLeftOpen size={15} />
            <span>Taksonomi</span>
            {selectedCategoryNode && (
              <span className="tme-pill-badge">{selectedCategoryNode.label}</span>
            )}
          </button>
        </div>
      ) : (
        <aside className="tme-inspector" aria-label="Taksonomi Gezgini">
          {/* Inspector Top Bar */}
          <div className="tme-inspector-header">
            <button
              type="button"
              className="tme-back-btn"
              onClick={onBackToApp}
              title="Atlas ana uygulamasına dön"
            >
              <ArrowLeft size={14} />
              <span>Atlas</span>
            </button>

            <div className="tme-header-title">
              <Compass size={14} className="tme-header-icon" />
              <span>Harita Gezgini</span>
            </div>

            <button
              type="button"
              className="tme-icon-btn"
              onClick={() => setInspectorOpen(false)}
              title="Paneli daralt"
              aria-label="Paneli daralt"
            >
              <PanelLeftClose size={15} />
            </button>
          </div>

          {/* Taxonomy Selector Dropdown */}
          <div className="tme-selector-wrap" ref={selectorPopoverRef}>
            <button
              type="button"
              className={`tme-selector-trigger ${selectorOpen ? 'tme-selector-trigger--open' : ''}`}
              onClick={() => setSelectorOpen((prev) => !prev)}
              disabled={loadingCatalog || catalog.length === 0}
              aria-expanded={selectorOpen}
            >
              <div className="tme-selector-meta">
                <span className="tme-selector-eyebrow">SEÇİLİ TAKSONOMİ</span>
                <span className="tme-selector-name">
                  {loadingCatalog
                    ? 'Yükleniyor...'
                    : (activeCatalogItem?.saved_title ?? activeCatalogItem?.label) ??
                      'Taksonomi bulunamadı'}
                </span>
                {activeCatalogItem && (
                  <span className="tme-selector-sub">
                    {activeCatalogItem.origin === 'lab_saved'
                      ? `${activeCatalogItem.label}${
                          activeCatalogItem.dataset_label
                            ? ` · ${activeCatalogItem.dataset_label}`
                            : ''
                        }`
                      : activeCatalogItem.run_label}{' '}
                    · {formatNumber(activeCatalogItem.node_count)} kategori
                  </span>
                )}
              </div>
              <ChevronDown
                size={16}
                className={`tme-selector-caret ${selectorOpen ? 'tme-selector-caret--rotated' : ''}`}
              />
            </button>

            {selectorOpen && (
              <div className="tme-selector-popover" role="listbox">
                {groupedCatalog.map((group) => (
                  <div key={group.runId} className="tme-selector-group">
                    <div className="tme-selector-group-title">{group.runLabel}</div>
                    {group.items.map((item) => {
                      const isCurrent = item.id === selectedTaxonomyId
                      return (
                        <button
                          key={item.id}
                          type="button"
                          role="option"
                          aria-selected={isCurrent}
                          className={`tme-selector-option ${isCurrent ? 'tme-selector-option--active' : ''}`}
                          onClick={() => handleChooseTaxonomy(item.id)}
                        >
                          <div className="tme-selector-option-main">
                            <span className="tme-selector-option-name">
                              {item.saved_title ?? item.label}
                            </span>
                            <span className="tme-selector-option-stats">
                              {item.origin === 'lab_saved'
                                ? `${item.label}${item.dataset_label ? ` · ${item.dataset_label}` : ''} · `
                                : ''}
                              {formatNumber(item.node_count)} kategori ·{' '}
                              {formatNumber(item.unique_poi_count)} POI
                            </span>
                          </div>
                          {isCurrent && <Check size={14} className="tme-selector-check" />}
                        </button>
                      )
                    })}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Unified Search Input (Categories + POIs) */}
          <div className="tme-search-wrap">
            <Search size={15} className="tme-search-icon" />
            <input
              ref={searchInputRef}
              type="text"
              className="tme-search-input"
              placeholder="Kategori veya mekan ara..."
              value={searchQuery}
              onChange={(event) => setSearchQuery(event.target.value)}
              aria-label="Kategori veya mekan ara"
            />
            {searchQuery ? (
              <button
                type="button"
                className="tme-search-clear"
                onClick={() => {
                  setSearchQuery('')
                  searchInputRef.current?.focus()
                }}
                aria-label="Aramayı temizle"
              >
                <X size={13} />
              </button>
            ) : (
              <kbd className="tme-search-kbd">/</kbd>
            )}
          </div>

          {/* Error Banner */}
          {errorMessage && (
            <div className="tme-error-box" role="alert">
              <span>{errorMessage}</span>
              <button
                type="button"
                className="tme-error-retry"
                onClick={() => {
                  setErrorMessage(null)
                  setDetail(null)
                  setReloadNonce((n) => n + 1)
                }}
              >
                Yenile
              </button>
            </div>
          )}

          {/* Inspector Body: Search Results OR Interactive Category Tree */}
          {normalizedQuery ? (
            <div className="tme-scroll-area">
              {searchResults.categories.length === 0 &&
              searchResults.pois.length === 0 ? (
                <div className="tme-empty-state">
                  <Search size={20} strokeWidth={1.6} />
                  <p>"{searchQuery}" için sonuç bulunamadı.</p>
                </div>
              ) : (
                <>
                  {searchResults.categories.length > 0 && (
                    <div className="tme-search-section">
                      <div className="tme-section-heading">
                        <FolderTree size={12} />
                        <span>Kategoriler ({searchResults.categories.length})</span>
                      </div>
                      <div className="tme-search-list">
                        {searchResults.categories.map((node) => {
                          const ancestors = getAncestorChain(node.id)
                            .slice(0, -1)
                            .map((a) => a.label)
                            .join(' › ')
                          return (
                            <button
                              key={node.id}
                              type="button"
                              className="tme-search-item"
                              onClick={() => handleSelectSearchCategory(node)}
                            >
                              <span
                                className="tme-branch-dot"
                                style={{ backgroundColor: getNodeColor(node.root_id) }}
                              />
                              <div className="tme-search-item-body">
                                <span className="tme-search-item-title">{node.label}</span>
                                {ancestors && (
                                  <span className="tme-search-item-sub">{ancestors}</span>
                                )}
                              </div>
                              <span className="tme-tree-count">
                                {formatNumber(node.subtree_poi_count)}
                              </span>
                            </button>
                          )
                        })}
                      </div>
                    </div>
                  )}

                  {searchResults.pois.length > 0 && (
                    <div className="tme-search-section">
                      <div className="tme-section-heading">
                        <MapPin size={12} />
                        <span>Mekanlar ({searchResults.pois.length})</span>
                      </div>
                      <div className="tme-search-list">
                        {searchResults.pois.map((poi) => {
                          const primaryLabel =
                            nodeById.get(poi.primary_category_id)?.label ??
                            poi.primary_category_id
                          return (
                            <button
                              key={poi.id}
                              type="button"
                              className={`tme-search-item ${selectedPoiId === poi.id ? 'tme-search-item--active' : ''}`}
                              onClick={() => handleSelectSearchPoi(poi)}
                            >
                              <span
                                className="tme-branch-dot"
                                style={{
                                  backgroundColor: getNodeColor(poi.root_category_id),
                                }}
                              />
                              <div className="tme-search-item-body">
                                <span className="tme-search-item-title">{poi.name}</span>
                                <span className="tme-search-item-sub">
                                  {primaryLabel}
                                  {poi.attributes.address
                                    ? ` · ${poi.attributes.address}`
                                    : ''}
                                </span>
                              </div>
                            </button>
                          )
                        })}
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          ) : (
            <>
              {/* Active Selection Summary & Breadcrumb */}
              <div className="tme-scope-bar">
                <button
                  type="button"
                  className={`tme-all-row ${selectedCategoryId === null ? 'tme-all-row--active' : ''}`}
                  onClick={() => handleSelectCategory(null, { fit: true })}
                >
                  <span className="tme-all-row-left">
                    <Layers size={14} />
                    <span>Tüm Taksonomi</span>
                  </span>
                  <span className="tme-tree-count">
                    {detail ? formatNumber(detail.taxonomy.geolocated_poi_count) : '—'}
                  </span>
                </button>

                {selectedCategoryNode && (
                  <div className="tme-active-crumb-card">
                    <div className="tme-crumbs-trail">
                      {selectedCategoryBreadcrumbs.map((crumb, index) => (
                        <span key={crumb.id} className="tme-crumb-step">
                          {index > 0 && <ChevronRight size={11} className="tme-crumb-sep" />}
                          <button
                            type="button"
                            className={`tme-crumb-btn ${
                              crumb.id === selectedCategoryId ? 'tme-crumb-btn--current' : ''
                            }`}
                            onClick={() =>
                              handleSelectCategory(crumb.id, { expand: true, fit: true })
                            }
                          >
                            {crumb.label}
                          </button>
                        </span>
                      ))}
                    </div>
                    <div className="tme-active-crumb-footer">
                      <span className="tme-active-crumb-stats">
                        {formatNumber(selectedCategoryNode.subtree_poi_count)} POI
                        {selectedCategoryNode.child_ids.length > 0 &&
                          ` (${formatNumber(selectedCategoryNode.direct_poi_count)} doğrudan)`}
                      </span>
                      <button
                        type="button"
                        className="tme-fit-inline-btn"
                        onClick={() => fitMapToPois(displayedPois)}
                        title="Bu kategorideki mekanlara odaklan"
                      >
                        <Crosshair size={12} />
                        <span>Odakla</span>
                      </button>
                    </div>
                  </div>
                )}

                <div className="tme-tree-toolbar">
                  <span className="tme-tree-toolbar-label">KATEGORİ AĞACI</span>
                  <div className="tme-tree-toolbar-actions">
                    <button
                      type="button"
                      className="tme-text-action"
                      onClick={handleExpandAll}
                      disabled={!detail}
                    >
                      Tümünü Aç
                    </button>
                    <span className="tme-dot-sep">·</span>
                    <button
                      type="button"
                      className="tme-text-action"
                      onClick={handleCollapseAll}
                      disabled={!detail}
                    >
                      Daralt
                    </button>
                  </div>
                </div>
              </div>

              {/* Scrollable Category Hierarchy */}
              <div className="tme-scroll-area" role="tree" aria-label="Taksonomi ağacı">
                {loadingDetail ? (
                  <div className="tme-skeleton-list">
                    {Array.from({ length: 8 }).map((_, i) => (
                      <div key={i} className="tme-skeleton-row" />
                    ))}
                  </div>
                ) : detail && detail.root_ids.length > 0 ? (
                  detail.root_ids.map((rootId) => renderTreeNode(rootId, 0))
                ) : catalog.length === 0 && !loadingCatalog && !errorMessage ? (
                  <div className="tme-empty-state">
                    <FolderTree size={20} strokeWidth={1.6} />
                    <p>
                      Kayıtlı taksonomi bulunamadı. Örnek üretmek için{' '}
                      <code>python -m poi_classifier.benchmark</code> çalıştırıp yenileyin.
                    </p>
                    <button
                      type="button"
                      className="tme-error-retry"
                      onClick={() => {
                        setLoadingCatalog(true)
                        setReloadNonce((n) => n + 1)
                      }}
                    >
                      Yenile
                    </button>
                  </div>
                ) : (
                  <div className="tme-empty-state">
                    <FolderTree size={20} strokeWidth={1.6} />
                    <p>Görüntülenecek kategori bulunamadı.</p>
                  </div>
                )}
              </div>
            </>
          )}
        </aside>
      )}

      {/* Top-Right Minimalist Map Controls */}
      <div className="tme-map-controls" aria-label="Harita kontrolleri">
        <div className="tme-source-switch" role="group" aria-label="Harita kaynağı">
          <button
            type="button"
            className={`tme-source-btn ${mapSourceMode === 'online' ? 'tme-source-btn--active' : ''}`}
            onClick={() => {
              userOverrodeSourceRef.current = true
              setMapSourceMode('online')
              setOfflineNoticeOpen(false)
            }}
            title="Çevrimiçi OpenFreeMap vektör haritası"
          >
            <Wifi size={12} />
            <span>Çevrimiçi</span>
          </button>
          <button
            type="button"
            className={`tme-source-btn ${mapSourceMode === 'local' ? 'tme-source-btn--active' : ''} ${
              !offlineStatus?.available ? 'tme-source-btn--unavailable' : ''
            }`}
            onClick={() => {
              if (offlineStatus?.available) {
                userOverrodeSourceRef.current = true
                setMapSourceMode('local')
                setOfflineNoticeOpen(false)
              } else {
                setOfflineNoticeOpen((prev) => !prev)
              }
            }}
            title={
              offlineStatus?.available
                ? `Lokal çevrimdışı Türkiye haritası (${offlineStatus.file_size_mb ?? ''} MB)`
                : 'Lokal harita paketi henüz indirilmedi'
            }
          >
            <HardDrive size={12} />
            <span>Lokal</span>
            {offlineStatus?.available && <span className="tme-local-ready-dot" />}
          </button>
        </div>

        <span className="tme-control-divider" aria-hidden="true" />

        <div className="tme-theme-switch" role="group" aria-label="Harita teması">
          {(
            [
              { id: 'light', label: 'Açık' },
              { id: 'voyager', label: 'Renkli' },
              { id: 'dark', label: 'Koyu' },
            ] as const
          ).map((mode) => (
            <button
              key={mode.id}
              type="button"
              className={`tme-theme-btn ${basemapTheme === mode.id ? 'tme-theme-btn--active' : ''}`}
              onClick={() => setBasemapTheme(mode.id)}
            >
              {mode.label}
            </button>
          ))}
        </div>

        <span className="tme-control-divider" aria-hidden="true" />

        <button
          type="button"
          className={`tme-showcase-btn ${showcaseMode ? 'tme-showcase-btn--active' : ''}`}
          onClick={() => setShowcaseMode((prev) => !prev)}
          title="Opsiyonel 3D Atmosfer modu (3D binalar, küre, bulutlar, animasyonlu sular, gece/gündüz)"
          aria-pressed={showcaseMode}
        >
          <Sparkles size={13} />
          <span>3D</span>
        </button>

        <span className="tme-control-divider" aria-hidden="true" />

        <div className="tme-control-group">
          <button
            type="button"
            className="tme-ctrl-icon-btn"
            onClick={() => mapRef.current?.zoomIn({ duration: 220 })}
            title="Yakınlaştır"
            aria-label="Yakınlaştır"
          >
            <Plus size={15} />
          </button>
          <button
            type="button"
            className="tme-ctrl-icon-btn"
            onClick={() => mapRef.current?.zoomOut({ duration: 220 })}
            title="Uzaklaştır"
            aria-label="Uzaklaştır"
          >
            <Minus size={15} />
          </button>
          <button
            type="button"
            className="tme-ctrl-icon-btn"
            onClick={() => fitMapToPois(displayedPois)}
            disabled={displayedPois.length === 0}
            title="Görünen mekanlara sığdır"
            aria-label="Görünen mekanlara sığdır"
          >
            <Maximize2 size={14} />
          </button>
          <button
            type="button"
            className="tme-ctrl-icon-btn"
            onClick={resetTurkeyView}
            title="Türkiye görünümüne sıfırla"
            aria-label="Türkiye görünümüne sıfırla"
          >
            <Globe size={14} />
          </button>
        </div>
      </div>

      {/* Subtle Floating Day/Night Cycle Micro-Pill (only visible when 3D Atmosphere mode is ON) */}
      {showcaseMode && (
        <div className="tme-cycle-pill" aria-label="Gündüz gece döngüsü">
          <button
            type="button"
            className="tme-cycle-play-btn"
            onClick={() => setCyclePlaying((prev) => !prev)}
            title={cyclePlaying ? 'Döngüyü duraklat' : 'Döngüyü devam ettir'}
            aria-label={cyclePlaying ? 'Döngüyü duraklat' : 'Döngüyü devam ettir'}
          >
            {cyclePlaying ? <Pause size={12} /> : <Play size={12} />}
          </button>

          <span className="tme-cycle-phase">
            {cycleHour >= 6 && cycleHour < 19.5 ? (
              <Sun size={12} className="tme-cycle-icon-sun" />
            ) : (
              <Moon size={12} className="tme-cycle-icon-moon" />
            )}
            <span>{getDayNightPhaseLabel(cycleHour)}</span>
          </span>

          <input
            type="range"
            className="tme-cycle-slider"
            min={0}
            max={23.95}
            step={0.1}
            value={cycleHour}
            onChange={(event) => {
              const nextHour = Number(event.target.value)
              setCyclePlaying(false)
              setCycleHour(nextHour)
              showcaseControllerRef.current?.setHour(nextHour)
            }}
            aria-label="Günün saati"
          />

          <span className="tme-cycle-clock">{formatHourClock(cycleHour)}</span>
        </div>
      )}

      {/* Offline Setup Hint Popover (only if user clicks Lokal before downloading turkey.pmtiles) */}
      {offlineNoticeOpen && !offlineStatus?.available && (
        <div className="tme-offline-popover" role="dialog" aria-label="Lokal harita kurulumu">
          <div className="tme-offline-popover-header">
            <span>Lokal Türkiye Haritası Bulunamadı</span>
            <button
              type="button"
              className="tme-icon-btn"
              onClick={() => setOfflineNoticeOpen(false)}
              aria-label="Kapat"
            >
              <X size={14} />
            </button>
          </div>
          <p className="tme-offline-popover-desc">
            İnternetsiz kullanım için Türkiye vektör haritasını tek komutla indirebilirsiniz:
          </p>
          <code className="tme-offline-popover-cmd">
            {offlineStatus?.setup_command ?? 'python scripts/download_offline_map.py'}
          </code>
        </div>
      )}

      {/* Loading Indicator Pill */}
      {loadingDetail && (
        <div className="tme-loading-pill" role="status">
          <span className="tme-spinner" />
          <span>Harita verisi hazırlanıyor...</span>
        </div>
      )}

      {/* Right Floating POI Detail Panel */}
      {selectedPoi && (
        <section className="tme-detail-panel" aria-label="Mekan ayrıntıları">
          <div className="tme-detail-header">
            <div className="tme-detail-badge-row">
              <span
                className="tme-detail-cat-pill"
                style={{
                  color: getNodeColor(selectedPoi.root_category_id),
                  backgroundColor: `${getNodeColor(selectedPoi.root_category_id)}16`,
                }}
              >
                <span
                  className="tme-branch-dot"
                  style={{
                    backgroundColor: getNodeColor(selectedPoi.root_category_id),
                  }}
                />
                {nodeById.get(selectedPoi.primary_category_id)?.label ??
                  selectedPoi.primary_category_id}
              </span>
              {selectedPoi.category_ids.length > 1 && (
                <span className="tme-multi-badge">
                  +{selectedPoi.category_ids.length - 1} kategori
                </span>
              )}
            </div>

            <button
              type="button"
              className="tme-icon-btn"
              onClick={() => setSelectedPoiId(null)}
              title="Ayrıntı panelini kapat (Esc)"
              aria-label="Ayrıntı panelini kapat"
            >
              <X size={16} />
            </button>
          </div>

          <h2 className="tme-detail-title">{selectedPoi.name}</h2>

          <div className="tme-detail-scroll">
            {/* Taxonomy Assignment Paths */}
            <div className="tme-detail-section">
              <div className="tme-detail-section-title">
                <FolderTree size={13} />
                <span>
                  Taksonomi {selectedPoi.category_paths.length > 1 ? 'Atamaları' : 'Ataması'}
                </span>
              </div>
              <div className="tme-detail-paths">
                {selectedPoi.category_paths.map((path, pathIdx) => (
                  <div key={pathIdx} className="tme-detail-path-row">
                    {path.map((step, stepIdx) => (
                      <span key={step.id} className="tme-crumb-step">
                        {stepIdx > 0 && (
                          <ChevronRight size={11} className="tme-crumb-sep" />
                        )}
                        <button
                          type="button"
                          className={`tme-path-chip ${
                            stepIdx === path.length - 1 ? 'tme-path-chip--leaf' : ''
                          }`}
                          onClick={() =>
                            handleSelectCategory(step.id, { expand: true, fit: true })
                          }
                        >
                          {step.label}
                        </button>
                      </span>
                    ))}
                  </div>
                ))}
              </div>
            </div>

            {/* Coordinates & Map Quick Actions */}
            <div className="tme-detail-section">
              <div className="tme-detail-section-title">
                <MapPin size={13} />
                <span>Konum</span>
              </div>
              <div className="tme-coord-card">
                <code className="tme-coord-value">
                  {selectedPoi.lat.toFixed(5)}, {selectedPoi.lon.toFixed(5)}
                </code>
                <div className="tme-coord-actions">
                  <button
                    type="button"
                    className="tme-mini-btn"
                    onClick={() => handleCopyCoordinates(selectedPoi)}
                    title="Koordinatları kopyala"
                  >
                    {copiedCoords ? <Check size={12} /> : <Copy size={12} />}
                    <span>{copiedCoords ? 'Kopyalandı' : 'Kopyala'}</span>
                  </button>
                  <button
                    type="button"
                    className="tme-mini-btn"
                    onClick={() =>
                      mapRef.current?.flyTo({
                        center: [selectedPoi.lon, selectedPoi.lat],
                        zoom: 16,
                        pitch: showcaseMode ? 45 : 0,
                        duration: 650,
                      })
                    }
                    title="Haritada yakınlaştır"
                  >
                    <Crosshair size={12} />
                    <span>Yaklaş</span>
                  </button>
                </div>
              </div>

              <div className="tme-external-links">
                <a
                  href={`https://www.google.com/maps/search/?api=1&query=${selectedPoi.lat},${selectedPoi.lon}`}
                  target="_blank"
                  rel="noreferrer"
                  className="tme-ext-link"
                >
                  <span>Google Maps</span>
                  <ExternalLink size={11} />
                </a>
                <a
                  href={`https://www.openstreetmap.org/?mlat=${selectedPoi.lat}&mlon=${selectedPoi.lon}#map=17/${selectedPoi.lat}/${selectedPoi.lon}`}
                  target="_blank"
                  rel="noreferrer"
                  className="tme-ext-link"
                >
                  <span>OpenStreetMap</span>
                  <ExternalLink size={11} />
                </a>
              </div>
            </div>

            {/* Venue Metadata (only rendered when available) */}
            {(selectedPoi.attributes.address ||
              selectedPoi.attributes.phone ||
              selectedPoi.attributes.website ||
              selectedPoi.attributes.opening_hours ||
              selectedPoi.attributes.cuisine ||
              selectedPoi.attributes.brand ||
              selectedPoi.attributes.operator ||
              selectedPoi.attributes.wheelchair) && (
              <div className="tme-detail-section">
                <div className="tme-detail-section-title">
                  <Sparkles size={13} />
                  <span>Mekan Bilgileri</span>
                </div>
                <dl className="tme-meta-list">
                  {selectedPoi.attributes.address && (
                    <div className="tme-meta-row">
                      <dt>
                        <MapPin size={13} /> Adres
                      </dt>
                      <dd>{selectedPoi.attributes.address}</dd>
                    </div>
                  )}
                  {selectedPoi.attributes.phone && (
                    <div className="tme-meta-row">
                      <dt>
                        <Phone size={13} /> Telefon
                      </dt>
                      <dd>
                        <a
                          href={`tel:${selectedPoi.attributes.phone}`}
                          className="tme-meta-link"
                        >
                          {selectedPoi.attributes.phone}
                        </a>
                      </dd>
                    </div>
                  )}
                  {selectedPoi.attributes.website && (
                    <div className="tme-meta-row">
                      <dt>
                        <Globe size={13} /> Web
                      </dt>
                      <dd>
                        <a
                          href={buildSafeHref(selectedPoi.attributes.website)}
                          target="_blank"
                          rel="noreferrer"
                          className="tme-meta-link"
                        >
                          {selectedPoi.attributes.website.replace(/^https?:\/\//i, '')}
                        </a>
                      </dd>
                    </div>
                  )}
                  {selectedPoi.attributes.opening_hours && (
                    <div className="tme-meta-row">
                      <dt>
                        <Clock size={13} /> Saatler
                      </dt>
                      <dd>{selectedPoi.attributes.opening_hours}</dd>
                    </div>
                  )}
                  {selectedPoi.attributes.cuisine && (
                    <div className="tme-meta-row">
                      <dt>
                        <Utensils size={13} /> Mutfak
                      </dt>
                      <dd>{selectedPoi.attributes.cuisine}</dd>
                    </div>
                  )}
                  {selectedPoi.attributes.brand && (
                    <div className="tme-meta-row">
                      <dt>
                        <Tag size={13} /> Marka
                      </dt>
                      <dd>{selectedPoi.attributes.brand}</dd>
                    </div>
                  )}
                  {selectedPoi.attributes.operator && (
                    <div className="tme-meta-row">
                      <dt>İşletmeci</dt>
                      <dd>{selectedPoi.attributes.operator}</dd>
                    </div>
                  )}
                  {selectedPoi.attributes.wheelchair && (
                    <div className="tme-meta-row">
                      <dt>Erişilebilirlik</dt>
                      <dd>{selectedPoi.attributes.wheelchair}</dd>
                    </div>
                  )}
                </dl>
              </div>
            )}

            {/* Source & Dataset Metadata */}
            <div className="tme-detail-section tme-detail-section--subtle">
              <div className="tme-detail-section-title">
                <Layers size={13} />
                <span>Veri Kaynağı &amp; İzlenebilirlik</span>
              </div>

              <div className="tme-source-pills">
                {selectedPoi.attributes.sources.map((src) => (
                  <span key={src} className="tme-source-pill">
                    {src.toUpperCase()}
                  </span>
                ))}
                {selectedPoi.attributes.confidence_score !== null && (
                  <span className="tme-source-pill tme-source-pill--score">
                    Güven %{Math.round(selectedPoi.attributes.confidence_score * 100)}
                  </span>
                )}
              </div>

              <dl className="tme-kv-grid">
                {selectedPoi.attributes.tier1 && (
                  <>
                    <dt>Kaynak Bölüm</dt>
                    <dd>
                      {selectedPoi.attributes.tier1}
                      {selectedPoi.attributes.tier2
                        ? ` · ${selectedPoi.attributes.tier2}`
                        : ''}
                    </dd>
                  </>
                )}
                {selectedPoi.attributes.osm_category && (
                  <>
                    <dt>OSM Etiketi</dt>
                    <dd className="tme-mono">{selectedPoi.attributes.osm_category}</dd>
                  </>
                )}
                {selectedPoi.attributes.overture_category && (
                  <>
                    <dt>Overture</dt>
                    <dd className="tme-mono">
                      {selectedPoi.attributes.overture_category}
                    </dd>
                  </>
                )}
                <dt>POI ID</dt>
                <dd>
                  <button
                    type="button"
                    className="tme-id-copy"
                    onClick={() => handleCopyPoiId(selectedPoi)}
                    title="POI kimliğini kopyala"
                  >
                    <span className="tme-mono">{selectedPoi.id}</span>
                    {copiedPoiId ? <Check size={11} /> : <Copy size={11} />}
                  </button>
                </dd>
              </dl>
            </div>
          </div>
        </section>
      )}

      {/* Bottom-Center Floating Max POI Limit Control Dock */}
      <div
        className={`tme-limit-dock ${inspectorOpen ? 'tme-limit-dock--shifted' : ''}`}
        aria-label="Haritada gösterilen POI sınırı"
      >
        <div className="tme-limit-summary">
          <SlidersHorizontal size={13} className="tme-limit-icon" />
          <span className="tme-limit-count">
            <strong>{formatNumber(displayedPois.length)}</strong>
            <span className="tme-limit-total"> / {formatNumber(totalCategoryPois)} POI</span>
          </span>
          {isCapped && <span className="tme-limit-cap-dot" title="Sınır aktif" />}
        </div>

        <span className="tme-control-divider" aria-hidden="true" />

        <div className="tme-limit-slider-wrap">
          <span className="tme-limit-label">Maks.</span>
          <input
            type="range"
            className="tme-limit-slider"
            min={10}
            max={sliderMax}
            step={10}
            value={effectiveSliderValue}
            onChange={(event) => {
              const nextVal = Number(event.target.value)
              setMaxPois(nextVal >= sliderMax ? null : nextVal)
            }}
            aria-label="Haritada gösterilecek en fazla POI sayısı"
          />
          <span className="tme-limit-readout">
            {maxPois === null ? 'Tümü' : formatNumber(maxPois)}
          </span>
        </div>

        <div className="tme-limit-presets">
          {MAX_POI_PRESETS.map((preset) => {
            const isActive = maxPois === preset.value
            return (
              <button
                key={preset.label}
                type="button"
                className={`tme-preset-chip ${isActive ? 'tme-preset-chip--active' : ''}`}
                onClick={() => setMaxPois(preset.value)}
              >
                {preset.label}
              </button>
            )
          })}
        </div>
      </div>
    </div>
  )
}
