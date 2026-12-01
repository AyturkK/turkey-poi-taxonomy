export interface MapTaxonomyCatalogItem {
  id: string
  label: string
  pipeline_name: string
  run_id: string
  run_label: string
  node_count: number
  edge_count: number
  assignment_count: number
  unique_poi_count: number
  seed: number | null
  per_partition: number | null
  total_sample_pois: number | null
  relative_path: string
  origin?: 'benchmark' | 'lab_saved'
  saved_title?: string | null
  saved_at?: string | null
  dataset_label?: string | null
}

export interface MapTaxonomyCatalogResponse {
  archive_available: boolean
  default_taxonomy_id: string | null
  taxonomies: MapTaxonomyCatalogItem[]
}

export interface MapTaxonomyNode {
  id: string
  label: string
  parent_id: string | null
  root_id: string
  depth: number
  direct_poi_count: number
  subtree_poi_count: number
  child_ids: string[]
}

export interface MapCategoryBreadcrumb {
  id: string
  label: string
}

export interface MapPOIAttributes {
  tier1: string | null
  tier2: string | null
  sources: string[]
  osm_id: string | null
  overture_id: string | null
  website: string | null
  phone: string | null
  opening_hours: string | null
  address: string | null
  addr_postcode: string | null
  cuisine: string | null
  brand: string | null
  operator: string | null
  osm_category: string | null
  overture_category: string | null
  confidence_score: number | null
  wikipedia: string | null
  wikidata: string | null
  social: string | null
  wheelchair: string | null
}

export interface MapPOI {
  id: string
  name: string
  lat: number
  lon: number
  category_ids: string[]
  primary_category_id: string
  root_category_id: string
  category_paths: MapCategoryBreadcrumb[][]
  attributes: MapPOIAttributes
}

export interface MapTaxonomySummary {
  id: string
  label: string
  pipeline_name: string
  run_id: string
  run_label: string
  node_count: number
  edge_count: number
  assignment_count: number
  unique_poi_count: number
  geolocated_poi_count: number
}

export interface MapTaxonomyDetailResponse {
  taxonomy: MapTaxonomySummary
  root_ids: string[]
  nodes: MapTaxonomyNode[]
  pois: MapPOI[]
}

export interface OfflineMapStatus {
  available: boolean
  file_size_mb: number | null
  fonts_available: boolean
  sprites_available: boolean
  pmtiles_url: string
  glyphs_url: string
  sprites_base_url: string
  setup_command: string
}

export async function fetchMapTaxonomyCatalog(): Promise<MapTaxonomyCatalogResponse> {
  const response = await fetch('/api/map/taxonomies', {
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) {
    throw new Error(`Taksonomi listesi yüklenemedi (${response.status})`)
  }
  return (await response.json()) as MapTaxonomyCatalogResponse
}

export async function fetchMapTaxonomyDetail(
  taxonomyId: string,
): Promise<MapTaxonomyDetailResponse> {
  const encodedPath = taxonomyId
    .split('/')
    .map((segment) => encodeURIComponent(segment))
    .join('/')
  const response = await fetch(`/api/map/taxonomies/${encodedPath}`, {
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) {
    throw new Error(`Taksonomi harita verisi yüklenemedi (${response.status})`)
  }
  return (await response.json()) as MapTaxonomyDetailResponse
}

export async function fetchOfflineMapStatus(): Promise<OfflineMapStatus> {
  const response = await fetch('/api/map/offline/status', {
    headers: { Accept: 'application/json' },
  })
  if (!response.ok) {
    throw new Error(`Lokal harita durumu alınamadı (${response.status})`)
  }
  return (await response.json()) as OfflineMapStatus
}
