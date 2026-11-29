import type {
  LayerSpecification,
  Map as MapLibreMap,
  SkySpecification,
} from 'maplibre-gl'
import {
  type PhysicalLightFrame,
  type RGB,
  PbrWaterTextureEngine,
  computeSunDirection,
  createVolumetricCloudLayer,
} from './mapShowcaseShaders'

export type ShowcaseBasemapTheme = 'light' | 'voyager' | 'dark'

export interface ShowcaseController {
  setHour: (hour: number) => void
  setPlaying: (playing: boolean) => void
  reapplyStyle: (theme: ShowcaseBasemapTheme) => void
  destroy: (restoreCamera?: boolean) => void
}

const SHOWCASE_LAYER_IDS = [
  'showcase-volumetric-clouds',
  'showcase-daynight-veil',
  'showcase-buildings-3d',
  'showcase-water-pbr',
] as const

const SHOWCASE_SOURCE_IDS = ['showcase-veil-src'] as const
const WATER_PBR_TEX_ID = 'showcase-water-pbr-tex'

const WORLD_VEIL_GEOJSON = {
  type: 'FeatureCollection' as const,
  features: [
    {
      type: 'Feature' as const,
      properties: {},
      geometry: {
        type: 'Polygon' as const,
        coordinates: [
          [
            [-180, -85],
            [180, -85],
            [180, 85],
            [-180, 85],
            [-180, -85],
          ],
        ],
      },
    },
  ],
}

interface DayNightKey {
  hour: number
  sky: RGB
  horizon: RGB
  fog: RGB
  atmosphere: number
  lightColor: RGB
  lightIntensity: number
  veil: RGB
  veilAlphaLight: number
  veilAlphaDark: number
  waterDeep: RGB
  buildingColorLight: RGB
  buildingColorDark: RGB
  cloudLit: RGB
  cloudShadow: RGB
  sunbeamColor: RGB
  sunbeamStrength: number
}

const DAY_NIGHT_KEYS: DayNightKey[] = [
  {
    hour: 0,
    sky: { r: 6, g: 11, b: 26 },
    horizon: { r: 22, g: 44, b: 86 },
    fog: { r: 12, g: 22, b: 48 },
    atmosphere: 0.94,
    lightColor: { r: 150, g: 184, b: 242 },
    lightIntensity: 0.42,
    veil: { r: 8, g: 16, b: 42 },
    veilAlphaLight: 0.34,
    veilAlphaDark: 0.14,
    waterDeep: { r: 10, g: 24, b: 56 },
    buildingColorLight: { r: 118, g: 132, b: 158 },
    buildingColorDark: { r: 44, g: 56, b: 78 },
    cloudLit: { r: 150, g: 174, b: 220 },
    cloudShadow: { r: 28, g: 40, b: 72 },
    sunbeamColor: { r: 130, g: 165, b: 230 },
    sunbeamStrength: 0.0,
  },
  {
    hour: 6.2,
    sky: { r: 42, g: 64, b: 122 },
    horizon: { r: 244, g: 162, b: 120 },
    fog: { r: 224, g: 166, b: 146 },
    atmosphere: 0.96,
    lightColor: { r: 255, g: 192, b: 138 },
    lightIntensity: 0.72,
    veil: { r: 245, g: 150, b: 105 },
    veilAlphaLight: 0.08,
    veilAlphaDark: 0.06,
    waterDeep: { r: 28, g: 64, b: 108 },
    buildingColorLight: { r: 224, g: 198, b: 186 },
    buildingColorDark: { r: 82, g: 72, b: 86 },
    cloudLit: { r: 255, g: 214, b: 184 },
    cloudShadow: { r: 102, g: 98, b: 132 },
    sunbeamColor: { r: 255, g: 204, b: 148 },
    sunbeamStrength: 0.85,
  },
  {
    hour: 10.0,
    sky: { r: 108, g: 174, b: 244 },
    horizon: { r: 228, g: 243, b: 255 },
    fog: { r: 232, g: 241, b: 250 },
    atmosphere: 0.86,
    lightColor: { r: 255, g: 252, b: 242 },
    lightIntensity: 0.88,
    veil: { r: 255, g: 252, b: 245 },
    veilAlphaLight: 0.0,
    veilAlphaDark: 0.0,
    waterDeep: { r: 30, g: 104, b: 162 },
    buildingColorLight: { r: 226, g: 230, b: 238 },
    buildingColorDark: { r: 78, g: 90, b: 112 },
    cloudLit: { r: 255, g: 255, b: 252 },
    cloudShadow: { r: 176, g: 194, b: 218 },
    sunbeamColor: { r: 255, g: 248, b: 226 },
    sunbeamStrength: 0.68,
  },
  {
    hour: 14.8,
    sky: { r: 98, g: 166, b: 240 },
    horizon: { r: 224, g: 240, b: 255 },
    fog: { r: 228, g: 238, b: 248 },
    atmosphere: 0.86,
    lightColor: { r: 255, g: 248, b: 234 },
    lightIntensity: 0.9,
    veil: { r: 255, g: 248, b: 236 },
    veilAlphaLight: 0.0,
    veilAlphaDark: 0.0,
    waterDeep: { r: 26, g: 98, b: 156 },
    buildingColorLight: { r: 224, g: 228, b: 236 },
    buildingColorDark: { r: 76, g: 88, b: 108 },
    cloudLit: { r: 255, g: 253, b: 248 },
    cloudShadow: { r: 144, g: 164, b: 192 },
    sunbeamColor: { r: 255, g: 244, b: 218 },
    sunbeamStrength: 0.72,
  },
  {
    hour: 18.4,
    sky: { r: 44, g: 62, b: 120 },
    horizon: { r: 248, g: 148, b: 92 },
    fog: { r: 236, g: 152, b: 112 },
    atmosphere: 0.98,
    lightColor: { r: 255, g: 168, b: 96 },
    lightIntensity: 0.82,
    veil: { r: 248, g: 136, b: 78 },
    veilAlphaLight: 0.1,
    veilAlphaDark: 0.07,
    waterDeep: { r: 26, g: 56, b: 102 },
    buildingColorLight: { r: 228, g: 192, b: 172 },
    buildingColorDark: { r: 88, g: 72, b: 84 },
    cloudLit: { r: 255, g: 204, b: 158 },
    cloudShadow: { r: 138, g: 128, b: 164 },
    sunbeamColor: { r: 255, g: 188, b: 118 },
    sunbeamStrength: 0.96,
  },
  {
    hour: 21.2,
    sky: { r: 8, g: 15, b: 36 },
    horizon: { r: 28, g: 52, b: 102 },
    fog: { r: 16, g: 28, b: 60 },
    atmosphere: 0.94,
    lightColor: { r: 154, g: 188, b: 244 },
    lightIntensity: 0.44,
    veil: { r: 10, g: 18, b: 46 },
    veilAlphaLight: 0.32,
    veilAlphaDark: 0.13,
    waterDeep: { r: 12, g: 28, b: 64 },
    buildingColorLight: { r: 124, g: 138, b: 164 },
    buildingColorDark: { r: 46, g: 58, b: 80 },
    cloudLit: { r: 156, g: 180, b: 224 },
    cloudShadow: { r: 30, g: 44, b: 76 },
    sunbeamColor: { r: 136, g: 170, b: 234 },
    sunbeamStrength: 0.0,
  },
  {
    hour: 24,
    sky: { r: 6, g: 11, b: 26 },
    horizon: { r: 22, g: 44, b: 86 },
    fog: { r: 12, g: 22, b: 48 },
    atmosphere: 0.94,
    lightColor: { r: 150, g: 184, b: 242 },
    lightIntensity: 0.42,
    veil: { r: 8, g: 16, b: 42 },
    veilAlphaLight: 0.34,
    veilAlphaDark: 0.14,
    waterDeep: { r: 10, g: 24, b: 56 },
    buildingColorLight: { r: 118, g: 132, b: 158 },
    buildingColorDark: { r: 44, g: 56, b: 78 },
    cloudLit: { r: 150, g: 174, b: 220 },
    cloudShadow: { r: 28, g: 40, b: 72 },
    sunbeamColor: { r: 130, g: 165, b: 230 },
    sunbeamStrength: 0.0,
  },
]

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t
}

function lerpRgb(a: RGB, b: RGB, t: number): RGB {
  return {
    r: Math.round(lerp(a.r, b.r, t)),
    g: Math.round(lerp(a.g, b.g, t)),
    b: Math.round(lerp(a.b, b.b, t)),
  }
}

function rgbStr(c: RGB): string {
  return `rgb(${c.r}, ${c.g}, ${c.b})`
}

function sampleDayNight(hourRaw: number): DayNightKey {
  const hour = ((hourRaw % 24) + 24) % 24
  for (let i = 0; i < DAY_NIGHT_KEYS.length - 1; i++) {
    const a = DAY_NIGHT_KEYS[i]
    const b = DAY_NIGHT_KEYS[i + 1]
    if (hour >= a.hour && hour <= b.hour) {
      const span = Math.max(0.001, b.hour - a.hour)
      const rawT = (hour - a.hour) / span
      const t = rawT * rawT * (3 - 2 * rawT)
      return {
        hour,
        sky: lerpRgb(a.sky, b.sky, t),
        horizon: lerpRgb(a.horizon, b.horizon, t),
        fog: lerpRgb(a.fog, b.fog, t),
        atmosphere: lerp(a.atmosphere, b.atmosphere, t),
        lightColor: lerpRgb(a.lightColor, b.lightColor, t),
        lightIntensity: lerp(a.lightIntensity, b.lightIntensity, t),
        veil: lerpRgb(a.veil, b.veil, t),
        veilAlphaLight: lerp(a.veilAlphaLight, b.veilAlphaLight, t),
        veilAlphaDark: lerp(a.veilAlphaDark, b.veilAlphaDark, t),
        waterDeep: lerpRgb(a.waterDeep, b.waterDeep, t),
        buildingColorLight: lerpRgb(a.buildingColorLight, b.buildingColorLight, t),
        buildingColorDark: lerpRgb(a.buildingColorDark, b.buildingColorDark, t),
        cloudLit: lerpRgb(a.cloudLit, b.cloudLit, t),
        cloudShadow: lerpRgb(a.cloudShadow, b.cloudShadow, t),
        sunbeamColor: lerpRgb(a.sunbeamColor, b.sunbeamColor, t),
        sunbeamStrength: lerp(a.sunbeamStrength, b.sunbeamStrength, t),
      }
    }
  }
  return DAY_NIGHT_KEYS[0]
}

export function getDayNightPhaseLabel(hourRaw: number): string {
  const h = ((hourRaw % 24) + 24) % 24
  if (h >= 5 && h < 7.5) return 'Şafak'
  if (h >= 7.5 && h < 17) return 'Gündüz'
  if (h >= 17 && h < 20.2) return 'Gün Batımı'
  return 'Gece'
}

export function formatHourClock(hourRaw: number): string {
  const h = ((hourRaw % 24) + 24) % 24
  const hh = Math.floor(h)
  const mm = Math.floor((h - hh) * 60)
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`
}

/** Detect active vector basemap source & layer conventions (Protomaps vs OpenFreeMap) */
function detectBasemapSchema(map: MapLibreMap): {
  sourceId: string | null
  buildingSourceLayer: string | null
  buildingHeightExpr: unknown
  buildingBaseExpr: unknown
  waterSourceLayer: string | null
  firstWaterLayerAfterId: string | null
} {
  const style = map.getStyle()
  if (!style) {
    return {
      sourceId: null,
      buildingSourceLayer: null,
      buildingHeightExpr: 12,
      buildingBaseExpr: 0,
      waterSourceLayer: null,
      firstWaterLayerAfterId: null,
    }
  }

  const sources = style.sources ?? {}
  let sourceId: string | null = null
  let buildingSourceLayer: string | null = null
  let buildingHeightExpr: unknown = 12
  let buildingBaseExpr: unknown = 0
  let waterSourceLayer: string | null = null

  if ('protomaps' in sources) {
    sourceId = 'protomaps'
    buildingSourceLayer = 'buildings'
    buildingHeightExpr = [
      'case',
      ['>', ['to-number', ['get', 'height'], 0], 0],
      ['to-number', ['get', 'height'], 10],
      [
        'match',
        ['coalesce', ['get', 'kind_detail'], ''],
        ['apartments', 'dormitory', 'hotel'],
        15,
        ['commercial', 'office', 'retail', 'hospital', 'university'],
        13,
        ['house', 'detached', 'semidetached_house', 'bungalow', 'hut', 'shed', 'garage'],
        7,
        10,
      ],
    ]
    buildingBaseExpr = ['max', 0, ['to-number', ['get', 'min_height'], 0]]
    waterSourceLayer = 'water'
  } else if ('openmaptiles' in sources) {
    sourceId = 'openmaptiles'
    buildingSourceLayer = 'building'
    buildingHeightExpr = [
      'case',
      ['>', ['to-number', ['get', 'render_height'], 0], 0],
      ['to-number', ['get', 'render_height'], 10],
      10,
    ]
    buildingBaseExpr = ['max', 0, ['to-number', ['get', 'render_min_height'], 0]]
    waterSourceLayer = 'water'
  }

  // Insert our PBR water reflection layer directly above the basemap's main water fill layer
  let firstWaterLayerAfterId: string | null = null
  const styleLayers = style.layers ?? []
  for (let i = 0; i < styleLayers.length; i++) {
    const l = styleLayers[i] as LayerSpecification & { 'source-layer'?: string }
    if (l.type === 'fill' && l['source-layer'] === waterSourceLayer) {
      if (i + 1 < styleLayers.length) {
        firstWaterLayerAfterId = styleLayers[i + 1].id
      }
      break
    }
  }

  return {
    sourceId,
    buildingSourceLayer,
    buildingHeightExpr,
    buildingBaseExpr,
    waterSourceLayer,
    firstWaterLayerAfterId,
  }
}

function findPoiAnchorLayerId(map: MapLibreMap): string | undefined {
  if (map.getLayer('pois-halo')) return 'pois-halo'
  if (map.getLayer('pois-circle')) return 'pois-circle'
  return undefined
}

function findLabelOrPoiAnchorLayerId(map: MapLibreMap): string | undefined {
  const style = map.getStyle()
  if (style?.layers) {
    for (const layer of style.layers) {
      if (layer.type === 'symbol') {
        return layer.id
      }
    }
  }
  return findPoiAnchorLayerId(map)
}

export function attachMapShowcase(
  map: MapLibreMap,
  options: {
    initialHour: number
    initialPlaying: boolean
    theme: ShowcaseBasemapTheme
    onHourTick?: (hour: number) => void
  },
): ShowcaseController {
  let active = true
  let currentHour = options.initialHour
  let isPlaying = options.initialPlaying
  let currentTheme = options.theme
  let rafId = 0
  let elapsedSec = 0
  let lastFrameMs = performance.now()
  let lastStyleSyncMs = 0
  let lastWaterUpdateMs = 0
  let lastCloudRepaintMs = 0
  let lastUiReportMs = 0

  const waterEngine = new PbrWaterTextureEngine(64)

  const buildCurrentLightFrame = (): PhysicalLightFrame => {
    const dn = sampleDayNight(currentHour)
    const sun = computeSunDirection(currentHour)
    return {
      hour: currentHour,
      timeSec: elapsedSec,
      sunDir: sun.dir,
      sunElevation: sun.sunElevation,
      lightColor: dn.lightColor,
      lightIntensity: dn.lightIntensity,
      skyColor: dn.sky,
      horizonColor: dn.horizon,
      waterDeepColor: dn.waterDeep,
      cloudShadowColor: dn.cloudShadow,
      cloudLitColor: dn.cloudLit,
      sunbeamColor: dn.sunbeamColor,
      sunbeamStrength: dn.sunbeamStrength,
      isDarkTheme: currentTheme === 'dark',
    }
  }

  let latestFrame: PhysicalLightFrame = buildCurrentLightFrame()
  const volumetricCloudLayer = createVolumetricCloudLayer(() => latestFrame)

  const removeShowcaseArtifacts = () => {
    for (const id of SHOWCASE_LAYER_IDS) {
      if (map.getLayer(id)) {
        map.removeLayer(id)
      }
    }
    for (const id of SHOWCASE_SOURCE_IDS) {
      if (map.getSource(id)) {
        map.removeSource(id)
      }
    }
    if (map.hasImage(WATER_PBR_TEX_ID)) {
      map.removeImage(WATER_PBR_TEX_ID)
    }
  }

  const updateWaterReflectionTexture = (force = false, nowMs = performance.now()) => {
    if (!active || !map.hasImage(WATER_PBR_TEX_ID)) return
    if (!force && nowMs - lastWaterUpdateMs < 90) return // ~11Hz ultra-lightweight PBR water update (<0.15ms)
    lastWaterUpdateMs = nowMs

    const img = waterEngine.update(latestFrame, map.getPitch(), map.getBearing())
    try {
      map.updateImage(WATER_PBR_TEX_ID, img)
    } catch {
      // Style may be reloading
    }
  }

  const applyAtmosphereAndLighting = (hour: number) => {
    if (!active || !map.getStyle()) return
    const state = sampleDayNight(hour)
    const sun = computeSunDirection(hour)
    const isDark = currentTheme === 'dark'

    latestFrame = {
      hour,
      timeSec: elapsedSec,
      sunDir: sun.dir,
      sunElevation: sun.sunElevation,
      lightColor: state.lightColor,
      lightIntensity: state.lightIntensity,
      skyColor: state.sky,
      horizonColor: state.horizon,
      waterDeepColor: state.waterDeep,
      cloudShadowColor: state.cloudShadow,
      cloudLitColor: state.cloudLit,
      sunbeamColor: state.sunbeamColor,
      sunbeamStrength: state.sunbeamStrength,
      isDarkTheme: isDark,
    }

    // 1. Atmospheric glow & horizon
    const skySpec: SkySpecification = {
      'sky-color': rgbStr(state.sky),
      'horizon-color': rgbStr(state.horizon),
      'fog-color': rgbStr(state.fog),
      'sky-horizon-blend': 0.55,
      'horizon-fog-blend': 0.65,
      'fog-ground-blend': 0.4,
      'atmosphere-blend': [
        'interpolate',
        ['linear'],
        ['zoom'],
        1,
        state.atmosphere,
        5,
        state.atmosphere * 0.82,
        8,
        0.35,
      ],
    }
    try {
      map.setSky(skySpec)
    } catch {
      // Ignore if style mid-transition
    }

    // 2. Synchronized 3D directional sunlight on 3D extruded buildings
    try {
      map.setLight({
        anchor: 'map',
        color: rgbStr(state.lightColor),
        intensity: Math.min(0.75, state.lightIntensity * 0.8),
        position: [1.4, sun.azimuthDeg, Math.max(22, Math.min(82, sun.polarDeg))],
      })
    } catch {
      // Ignore if style mid-transition
    }

    // 3. Subtle Day/Night ambient veil (below POIs & clouds)
    if (map.getLayer('showcase-daynight-veil')) {
      const veilAlpha = isDark ? state.veilAlphaDark : state.veilAlphaLight
      map.setPaintProperty('showcase-daynight-veil', 'fill-color', rgbStr(state.veil))
      map.setPaintProperty('showcase-daynight-veil', 'fill-opacity', veilAlpha)
    }

    // 4. 3D building facade tint synchronized to time of day
    if (map.getLayer('showcase-buildings-3d')) {
      const bColor = isDark ? state.buildingColorDark : state.buildingColorLight
      map.setPaintProperty(
        'showcase-buildings-3d',
        'fill-extrusion-color',
        rgbStr(bColor),
      )
    }
  }

  const installShowcaseLayers = () => {
    if (!active || !map.getStyle()) return
    const schema = detectBasemapSchema(map)
    const poiAnchor = findPoiAnchorLayerId(map)
    const labelAnchor = findLabelOrPoiAnchorLayerId(map)

    // 1. Globe projection + allow zooming out to admire the curved 3D planet
    try {
      map.setProjection({ type: 'globe' })
    } catch {
      // Ignore if style not yet ready
    }
    map.setMinZoom(1.6)

    // 2. Real-time PBR Gerstner-wave water reflections clipped strictly to water polygons
    latestFrame = buildCurrentLightFrame()
    const initialWaterImg = waterEngine.update(
      latestFrame,
      map.getPitch(),
      map.getBearing(),
    )
    if (!map.hasImage(WATER_PBR_TEX_ID)) {
      map.addImage(WATER_PBR_TEX_ID, initialWaterImg, { pixelRatio: 1.4 })
    }

    if (schema.sourceId && schema.waterSourceLayer && !map.getLayer('showcase-water-pbr')) {
      const waterAnchor = schema.firstWaterLayerAfterId ?? labelAnchor ?? poiAnchor
      map.addLayer(
        {
          id: 'showcase-water-pbr',
          type: 'fill',
          source: schema.sourceId,
          'source-layer': schema.waterSourceLayer,
          paint: {
            'fill-pattern': WATER_PBR_TEX_ID,
            'fill-opacity': [
              'interpolate',
              ['linear'],
              ['zoom'],
              2,
              0.72,
              6,
              0.84,
              14,
              0.92,
            ],
          },
        },
        waterAnchor,
      )
    }

    // 3. 3D Extruded Buildings (lit by the exact same 3D sun vector)
    if (
      schema.sourceId &&
      schema.buildingSourceLayer &&
      !map.getLayer('showcase-buildings-3d')
    ) {
      const buildingAnchor = labelAnchor ?? poiAnchor
      map.addLayer(
        {
          id: 'showcase-buildings-3d',
          type: 'fill-extrusion',
          source: schema.sourceId,
          'source-layer': schema.buildingSourceLayer,
          minzoom: 12.2,
          paint: {
            'fill-extrusion-color':
              currentTheme === 'dark' ? '#4a566a' : '#dce1e9',
            'fill-extrusion-height': [
              'interpolate',
              ['linear'],
              ['zoom'],
              12.2,
              0,
              13.4,
              schema.buildingHeightExpr,
            ],
            'fill-extrusion-base': schema.buildingBaseExpr,
            'fill-extrusion-opacity': [
              'interpolate',
              ['linear'],
              ['zoom'],
              12.2,
              0,
              13.6,
              0.82,
            ],
            'fill-extrusion-vertical-gradient': true,
          },
        } as LayerSpecification,
        buildingAnchor,
      )
    }

    // 4. Subtle Day/Night ambient lighting veil (below volumetric clouds & POIs)
    if (!map.getSource('showcase-veil-src')) {
      map.addSource('showcase-veil-src', {
        type: 'geojson',
        data: WORLD_VEIL_GEOJSON,
      })
    }
    if (!map.getLayer('showcase-daynight-veil')) {
      map.addLayer(
        {
          id: 'showcase-daynight-veil',
          type: 'fill',
          source: 'showcase-veil-src',
          paint: {
            'fill-color': 'rgb(8, 16, 42)',
            'fill-opacity': 0,
          },
        },
        poiAnchor,
      )
    }

    // 5. True WebGL2 3D Volumetric Clouds + Displaced Ground Shadows + Crepuscular Sunbeams
    if (!map.getLayer('showcase-volumetric-clouds')) {
      map.addLayer(volumetricCloudLayer, poiAnchor)
    }

    applyAtmosphereAndLighting(currentHour)
    updateWaterReflectionTexture(true)
  }

  // Lightweight throttled animation loop (zero unnecessary full-style churn)
  const animate = (nowMs: number) => {
    if (!active) return
    const dtSec = Math.min(0.1, Math.max(0, (nowMs - lastFrameMs) / 1000))
    lastFrameMs = nowMs
    elapsedSec += dtSec

    if (isPlaying) {
      currentHour = (currentHour + dtSec * 0.45) % 24
      // Update heavy MapLibre style props (setSky / setLight / veil) at ~5Hz; MapLibre smooths transitions
      if (nowMs - lastStyleSyncMs >= 200) {
        lastStyleSyncMs = nowMs
        applyAtmosphereAndLighting(currentHour)
      } else {
        latestFrame = { ...latestFrame, hour: currentHour, timeSec: elapsedSec }
      }
      if (options.onHourTick && nowMs - lastUiReportMs >= 250) {
        lastUiReportMs = nowMs
        options.onHourTick(currentHour)
      }
    } else {
      latestFrame = { ...latestFrame, timeSec: elapsedSec }
    }

    updateWaterReflectionTexture(false, nowMs)

    // Gently pace cloud drift repaints (~24fps when idle; MapLibre already repaints at 60fps during pan/zoom!)
    if (map.getZoom() < 7.2 && nowMs - lastCloudRepaintMs >= 42) {
      lastCloudRepaintMs = nowMs
      map.triggerRepaint()
    }

    rafId = window.requestAnimationFrame(animate)
  }

  // Activate with a subtle, tasteful camera tilt
  installShowcaseLayers()
  map.easeTo({
    pitch: Math.max(map.getPitch(), 28),
    bearing: map.getBearing() === 0 ? -5 : map.getBearing(),
    duration: 850,
  })
  rafId = window.requestAnimationFrame(animate)

  return {
    setHour(hour: number) {
      currentHour = ((hour % 24) + 24) % 24
      applyAtmosphereAndLighting(currentHour)
      updateWaterReflectionTexture(true)
      map.triggerRepaint()
    },
    setPlaying(playing: boolean) {
      isPlaying = playing
      lastFrameMs = performance.now()
    },
    reapplyStyle(theme: ShowcaseBasemapTheme) {
      currentTheme = theme
      if (!active) return
      installShowcaseLayers()
    },
    destroy(restoreCamera = true) {
      active = false
      if (rafId) {
        window.cancelAnimationFrame(rafId)
        rafId = 0
      }
      try {
        removeShowcaseArtifacts()
        map.setProjection({ type: 'mercator' })
        map.setSky({ 'atmosphere-blend': 0 })
        map.setLight({
          anchor: 'viewport',
          color: '#ffffff',
          intensity: 0.5,
          position: [1.15, 210, 30],
        })
        map.setMinZoom(3.5)
        if (restoreCamera) {
          map.easeTo({
            pitch: 0,
            bearing: 0,
            duration: 650,
          })
        }
      } catch {
        // Map may already be unmounting
      }
    },
  }
}
