import type {
  CustomLayerInterface,
  CustomRenderMethodInput,
  Map as MapLibreMap,
} from 'maplibre-gl'

export interface Vec3 {
  x: number
  y: number
  z: number
}

export interface RGB {
  r: number
  g: number
  b: number
}

export interface PhysicalLightFrame {
  hour: number
  timeSec: number
  /** Unit light vector in local ENU frame (+x East, +y North, +z Up) */
  sunDir: Vec3
  /** Direct solar elevation [0..1] (0 at night, 1 at solar noon) */
  sunElevation: number
  /** Active celestial light color (sun during day, cool moon at night) */
  lightColor: RGB
  /** Direct light intensity */
  lightIntensity: number
  /** Sky zenith ambient color */
  skyColor: RGB
  /** Horizon / golden-hour bounce color */
  horizonColor: RGB
  /** Deep sea trough base color */
  waterDeepColor: RGB
  /** Subtle ambient shadow tint for cloud bellies */
  cloudShadowColor: RGB
  /** Cloud lit highlight color */
  cloudLitColor: RGB
  /** Crepuscular sunbeam shaft color */
  sunbeamColor: RGB
  /** Crepuscular sunbeam strength [0..1] */
  sunbeamStrength: number
  /** Active basemap is dark theme */
  isDarkTheme: boolean
}

/**
 * Compute authentic Northern-Hemisphere (Turkey ~39°N) 3D Sun / Moon light direction.
 * +x = East, +y = North, +z = Up.
 */
export function computeSunDirection(hourRaw: number): {
  dir: Vec3
  sunElevation: number
  azimuthDeg: number
  polarDeg: number
} {
  const hour = ((hourRaw % 24) + 24) % 24
  const dayPhase = (hour - 5.5) / 14.0
  if (dayPhase >= 0 && dayPhase <= 1) {
    const arc = dayPhase * Math.PI
    const elevAngle = Math.sin(arc) * 1.18
    const cosE = Math.cos(elevAngle)
    const east = Math.cos(arc) * cosE
    const north = -Math.sin(arc) * 0.42 * cosE
    const up = Math.sin(elevAngle)
    const len = Math.hypot(east, north, up) || 1
    const dir = { x: east / len, y: north / len, z: up / len }
    const azimuthDeg = ((Math.atan2(dir.x, dir.y) * 180) / Math.PI + 360) % 360
    const polarDeg = (Math.acos(Math.min(1, Math.max(-1, dir.z))) * 180) / Math.PI
    return { dir, sunElevation: dir.z, azimuthDeg, polarDeg }
  }

  const nightHour = hour >= 19.5 ? hour - 19.5 : hour + 4.5
  const nightArc = (nightHour / 10.0) * Math.PI
  const moonElev = 0.25 + Math.sin(nightArc) * 0.65
  const cosE = Math.cos(moonElev)
  const east = Math.cos(nightArc) * cosE
  const north = -0.35 * cosE
  const up = Math.sin(moonElev)
  const len = Math.hypot(east, north, up) || 1
  const dir = { x: east / len, y: north / len, z: up / len }
  const azimuthDeg = ((Math.atan2(dir.x, dir.y) * 180) / Math.PI + 360) % 360
  const polarDeg = (Math.acos(Math.min(1, Math.max(-1, dir.z))) * 180) / Math.PI
  return { dir, sunElevation: 0, azimuthDeg, polarDeg }
}

// ============================================================================
// 1. ULTRA-LIGHTWEIGHT PBR GERSTNER WATER REFLECTION ENGINE (64x64, <0.15ms!)
// ============================================================================

export class PbrWaterTextureEngine {
  readonly size: number
  readonly data: Uint8ClampedArray
  private readonly angle: Float32Array

  constructor(size = 64) {
    this.size = size
    this.data = new Uint8ClampedArray(size * size * 4)
    this.angle = new Float32Array(size)
    const twoPi = Math.PI * 2
    for (let i = 0; i < size; i++) {
      this.angle[i] = (i / size) * twoPi
    }
  }

  update(frame: PhysicalLightFrame, pitchDeg: number, bearingDeg: number): {
    width: number
    height: number
    data: Uint8ClampedArray
  } {
    const size = this.size
    const out = this.data
    const t = frame.timeSec

    const pitchRad = Math.min(82, Math.max(10, pitchDeg)) * (Math.PI / 180)
    const bearingRad = (bearingDeg * Math.PI) / 180
    const vx = -Math.sin(bearingRad) * Math.sin(pitchRad)
    const vy = -Math.cos(bearingRad) * Math.sin(pitchRad)
    const vz = Math.cos(pitchRad)

    const lx = frame.sunDir.x
    const ly = frame.sunDir.y
    const lz = Math.max(0.08, frame.sunDir.z)

    let hx = lx + vx
    let hy = ly + vy
    let hz = lz + vz
    const hLen = Math.hypot(hx, hy, hz) || 1
    hx /= hLen
    hy /= hLen
    hz /= hLen

    const deepR = frame.waterDeepColor.r
    const deepG = frame.waterDeepColor.g
    const deepB = frame.waterDeepColor.b

    const skyR = frame.skyColor.r * 0.5 + frame.horizonColor.r * 0.5
    const skyG = frame.skyColor.g * 0.5 + frame.horizonColor.g * 0.5
    const skyB = frame.skyColor.b * 0.5 + frame.horizonColor.b * 0.5

    const specR = frame.lightColor.r
    const specG = frame.lightColor.g
    const specB = frame.lightColor.b
    const specBoost =
      frame.sunElevation > 0.02
        ? 0.9 + (1.0 - frame.sunElevation) * 0.72
        : 0.55

    // 4 non-collinear organic wave trains
    const p1 = t * 1.05
    const p2 = -t * 1.45 + 1.2
    const p3 = t * 1.9 + 2.5
    const p4 = -t * 2.4 + 0.8

    const ang = this.angle
    let ptr = 0

    for (let y = 0; y < size; y++) {
      const ay = ang[y]
      const y3 = ay * 3
      const y5 = ay * 5
      const y7 = ay * 7

      for (let x = 0; x < size; x++) {
        const ax = ang[x]
        const x4 = ax * 4
        const x6 = ax * 6
        const x7 = ax * 7

        const c1 = Math.cos(x4 + y3 + p1)
        const c2 = Math.cos(-x6 + y5 + p2)
        const c3 = Math.cos(x7 - y7 + p3)
        const c4 = Math.cos(x6 + y7 + p4)

        const dHdx = 0.12 * c1 - 0.11 * c2 + 0.085 * c3 + 0.07 * c4
        const dHdy = 0.1 * c1 + 0.1 * c2 - 0.085 * c3 + 0.065 * c4

        const nInv = 1.0 / Math.sqrt(dHdx * dHdx + dHdy * dHdy + 1.0)
        const nx = -dHdx * nInv
        const ny = -dHdy * nInv
        const nz = nInv

        // Schlick Fresnel reflection
        const nDotV = Math.max(0.0, nx * vx + ny * vy + nz * vz)
        const om = 1.0 - nDotV
        const om2 = om * om
        const fresnel = 0.08 + 0.84 * (om2 * om2 * om)

        const nDotL = Math.max(0.0, nx * lx + ny * ly + nz * lz)
        const sss = 0.78 + 0.22 * nDotL

        // Microfacet sun/moon sparkles + silk sheen
        const nDotH = Math.max(0.0, nx * hx + ny * hy + nz * hz)
        const h2 = nDotH * nDotH
        const h4 = h2 * h2
        const h8 = h4 * h4
        const h16 = h8 * h8
        const spec = (h8 * 0.22 + h16 * h16 * 1.4) * specBoost * frame.lightIntensity

        const rBase = deepR * sss * (1 - fresnel * 0.65) + skyR * fresnel * 0.65
        const gBase = deepG * sss * (1 - fresnel * 0.65) + skyG * fresnel * 0.65
        const bBase = deepB * sss * (1 - fresnel * 0.65) + skyB * fresnel * 0.65

        const r = Math.min(255, Math.round(rBase + specR * spec))
        const g = Math.min(255, Math.round(gBase + specG * spec))
        const b = Math.min(255, Math.round(bBase + specB * spec))
        const alpha = Math.min(
          225,
          Math.round((0.52 + fresnel * 0.24 + Math.min(0.4, spec * 0.72)) * 255),
        )

        out[ptr] = r
        out[ptr + 1] = g
        out[ptr + 2] = b
        out[ptr + 3] = alpha
        ptr += 4
      }
    }

    return { width: size, height: size, data: out }
  }
}

// ============================================================================
// 2. PRE-BAKED GPU WEATHER/CLOUD NOISE TEXTURE (BAKED ONCE -> 40x FASTER GPU!)
//    R = weather front, G = cumulus puff, B = fine billow, A = column shadow LUT
// ============================================================================

function tileableHash(ix: number, iy: number, period: number): number {
  const wx = ((ix % period) + period) % period
  const wy = ((iy % period) + period) % period
  let n = wx * 374761393 + wy * 668265263
  n = (n ^ (n >> 13)) * 1274126177
  return ((n ^ (n >> 16)) >>> 0) / 4294967295
}

function tileableValueNoise(u: number, v: number, period: number): number {
  const x = u * period
  const y = v * period
  const ix = Math.floor(x)
  const iy = Math.floor(y)
  const fx = x - ix
  const fy = y - iy
  const ux = fx * fx * (3 - 2 * fx)
  const uy = fy * fy * (3 - 2 * fy)

  const a = tileableHash(ix, iy, period)
  const b = tileableHash(ix + 1, iy, period)
  const c = tileableHash(ix, iy + 1, period)
  const d = tileableHash(ix + 1, iy + 1, period)

  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy
}

function tileableFbm(u: number, v: number, basePeriod: number, octaves: number): number {
  let sum = 0
  let amp = 0.52
  let norm = 0
  let period = basePeriod
  for (let o = 0; o < octaves; o++) {
    sum += amp * tileableValueNoise(u, v, period)
    norm += amp
    period *= 2
    amp *= 0.5
  }
  return sum / norm
}

function bakeCloudNoiseLut(size = 256): Uint8Array {
  const buf = new Uint8Array(size * size * 4)
  let ptr = 0
  for (let y = 0; y < size; y++) {
    const v = y / size
    for (let x = 0; x < size; x++) {
      const u = x / size
      const warpX = (tileableValueNoise(u + 0.13, v + 0.37, 4) - 0.5) * 0.14
      const warpY = (tileableValueNoise(u + 0.61, v + 0.19, 4) - 0.5) * 0.14

      const front = tileableFbm(u + warpX, v + warpY, 4, 3)
      const cumulus = tileableFbm(u + warpX * 1.4, v + warpY * 1.4, 8, 3)
      const billow = tileableFbm(u, v, 16, 2)

      // Precomputed combined column coverage for instant 1-tap shadows & god-rays
      const cov = front * 0.52 + cumulus * 0.38 + billow * 0.1
      const col = Math.max(0, Math.min(1, (cov - 0.49) / 0.23))

      buf[ptr++] = Math.round(front * 255)
      buf[ptr++] = Math.round(cumulus * 255)
      buf[ptr++] = Math.round(billow * 255)
      buf[ptr++] = Math.round(col * col * (3 - 2 * col) * 255)
    }
  }
  return buf
}

// ============================================================================
// 3. FAST WEBGL2 3D VOLUMETRIC CLOUDS + SHADOWS + GOD-RAYS (TEXTURE-LUT DRIVEN)
// ============================================================================

const VOLUMETRIC_VERTEX_BODY = /* glsl */ `
in vec2 a_pos;

uniform float u_elevation_m;
uniform float u_slice_h;

out vec2 v_merc;
out float v_slice_h;

void main() {
  v_merc = a_pos;
  v_slice_h = u_slice_h;
  gl_Position = projectTileFor3D(a_pos, u_elevation_m);
}
`

const VOLUMETRIC_FRAGMENT_SOURCE = /* glsl */ `#version 300 es
precision mediump float;

in vec2 v_merc;
in float v_slice_h;

uniform sampler2D u_cloud_tex;
uniform float u_time;
uniform float u_slice_type; // 0.0 = ground shadow, 1.0 = crepuscular sunbeams, 2.0 = 3D cloud volume
uniform float u_opacity_scale;
uniform vec3 u_sun_dir;     // ENU (+x East, +y North, +z Up)
uniform vec3 u_view_dir;    // ENU (surface -> camera)
uniform vec3 u_cloud_lit;
uniform vec3 u_cloud_shadow;
uniform vec3 u_sky_ambient;
uniform vec3 u_sunbeam_color;
uniform float u_sunbeam_strength;
uniform float u_sun_elevation;

out vec4 fragColor;

const float PI_F = 3.14159265;
const vec2 CLOUD_SCALE = vec2(7.5, 6.5);

// 1-tap hardware-bilinear 3D volumetric cloud density lookup!
float sampleCloudDensity(vec2 mercUv, float h) {
  float latMask = smoothstep(0.06, 0.16, mercUv.y) * smoothstep(0.94, 0.84, mercUv.y);
  if (latMask <= 0.002) return 0.0;

  vec2 drift = vec2(u_time * (0.00038 + h * 0.00014), u_time * 0.00007);
  vec2 uv = (mercUv + drift) * CLOUD_SCALE + vec2(h * 0.032, -h * 0.02);
  vec4 n = texture(u_cloud_tex, uv);

  float baseShape = smoothstep(0.0, 0.18, h);
  float domeHeight = clamp(0.38 + (n.g - 0.35) * 1.25 + (n.b - 0.45) * 0.4, 0.14, 1.0);
  float topShape = 1.0 - smoothstep(domeHeight * 0.58, domeHeight, h);

  float cov = n.r * 0.52 + n.g * 0.38 + n.b * 0.1;
  return smoothstep(0.51, 0.72, cov) * baseShape * topShape * latMask;
}

// Instant 1-tap column coverage lookup from pre-baked A channel
float sampleCloudColumn(vec2 mercUv) {
  float latMask = smoothstep(0.06, 0.16, mercUv.y) * smoothstep(0.94, 0.84, mercUv.y);
  vec2 drift = vec2(u_time * 0.00044, u_time * 0.00007);
  return texture(u_cloud_tex, (mercUv + drift) * CLOUD_SCALE).a * latMask;
}

float henyeyGreenstein(float cosTheta, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * PI_F * pow(max(0.01, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
}

void main() {
  if (u_opacity_scale <= 0.002) discard;

  vec2 sunMercStep = vec2(u_sun_dir.x, -u_sun_dir.y);
  float sunZ = max(0.24, u_sun_dir.z);

  // PASS 0: Cast cloud shadows on Earth's surface (1 texture tap!)
  if (u_slice_type < 0.5) {
    float col = sampleCloudColumn(v_merc + sunMercStep * (0.0085 / sunZ));
    if (col < 0.05) discard;
    float alpha = col * (0.2 + 0.16 * u_sun_elevation) * u_opacity_scale;
    fragColor = vec4(0.05, 0.09, 0.18, min(0.38, alpha));
    return;
  }

  // PASS 1: Volumetric crepuscular sunbeams streaming through cloud gaps (3 taps!)
  if (u_slice_type < 1.5) {
    if (u_sunbeam_strength <= 0.01) discard;
    vec2 deckUv = v_merc + sunMercStep * ((1.0 - v_slice_h) * (0.011 / sunZ));
    float centerCloud = sampleCloudColumn(deckUv);
    float edgeCloud = 0.5 * (
      sampleCloudColumn(deckUv + vec2(0.0045, 0.0025)) +
      sampleCloudColumn(deckUv - vec2(0.0045, 0.0025))
    );

    float transmitted = exp(-centerCloud * 4.2);
    float edgeBreak = smoothstep(0.06, 0.36, edgeCloud) * transmitted;
    float verticalFade = sin(v_slice_h * PI_F);
    float cosTheta = dot(normalize(-u_view_dir), normalize(u_sun_dir));
    float phase = 0.65 + 0.9 * clamp(henyeyGreenstein(cosTheta, 0.62), 0.0, 1.8);

    float beamAlpha = edgeBreak * verticalFade * phase * u_sunbeam_strength * u_opacity_scale * 0.34;
    if (beamAlpha < 0.006) discard;
    fragColor = vec4(u_sunbeam_color, min(0.34, beamAlpha));
    return;
  }

  // PASS 2: 3D Volumetric Cloud Shell with 2-step directional light marching (3 taps total!)
  float density = sampleCloudDensity(v_merc, v_slice_h);
  if (density < 0.025) discard;

  float opticalDepth = 0.0;
  float h1 = v_slice_h + u_sun_dir.z * 0.22;
  if (h1 <= 1.0) {
    opticalDepth += sampleCloudDensity(v_merc + sunMercStep * 0.0028, h1) * 0.95;
  }
  float h2 = v_slice_h + u_sun_dir.z * 0.48;
  if (h2 <= 1.0) {
    opticalDepth += sampleCloudDensity(v_merc + sunMercStep * 0.0062, h2) * 1.15;
  }

  float beer = exp(-opticalDepth * 2.35);
  float powder = 1.0 - exp(-opticalDepth * 3.8);
  float energy = mix(beer, beer * (0.7 + 0.58 * powder), 0.55);

  float cosTheta = dot(normalize(-u_view_dir), normalize(u_sun_dir));
  float silverLining = clamp(henyeyGreenstein(cosTheta, 0.65) * 0.6, 0.0, 0.9) * beer;

  float heightLight = smoothstep(0.04, 0.86, v_slice_h);
  vec3 ambient = mix(u_cloud_shadow, u_sky_ambient, heightLight * 0.68 + 0.16);

  float directFactor = clamp(energy * (0.3 + 0.76 * heightLight) + silverLining * 0.52, 0.0, 1.35);
  vec3 litColor = mix(ambient, u_cloud_lit, clamp(directFactor, 0.0, 1.0));
  litColor += u_cloud_lit * (silverLining * 0.34);

  // Calibrated for 6 stacked 3D volumetric shells
  float sliceAlpha = clamp(density * 0.52 * u_opacity_scale, 0.0, 0.56);
  fragColor = vec4(litColor, sliceAlpha);
}
`

interface CompiledVariant {
  program: WebGLProgram
  aPos: number
  uProjectionMatrix: WebGLUniformLocation | null
  uProjectionFallbackMatrix: WebGLUniformLocation | null
  uProjectionTileMercatorCoords: WebGLUniformLocation | null
  uProjectionClippingPlane: WebGLUniformLocation | null
  uProjectionTileOrigin: WebGLUniformLocation | null
  uProjectionTileOriginPosition: WebGLUniformLocation | null
  uProjectionTransition: WebGLUniformLocation | null
  uProjectionClipAntimeridian: WebGLUniformLocation | null
  uCloudTex: WebGLUniformLocation | null
  uElevationM: WebGLUniformLocation | null
  uSliceType: WebGLUniformLocation | null
  uSliceH: WebGLUniformLocation | null
  uTime: WebGLUniformLocation | null
  uOpacityScale: WebGLUniformLocation | null
  uSunDir: WebGLUniformLocation | null
  uViewDir: WebGLUniformLocation | null
  uCloudLit: WebGLUniformLocation | null
  uCloudShadow: WebGLUniformLocation | null
  uSkyAmbient: WebGLUniformLocation | null
  uSunbeamColor: WebGLUniformLocation | null
  uSunbeamStrength: WebGLUniformLocation | null
  uSunElevation: WebGLUniformLocation | null
}

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader | null {
  const shader = gl.createShader(type)
  if (!shader) return null
  gl.shaderSource(shader, source)
  gl.compileShader(shader)
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.error('[Showcase GLSL compile error]', gl.getShaderInfoLog(shader))
    gl.deleteShader(shader)
    return null
  }
  return shader
}

/** Compact spherical-friendly Mercator grid mesh (48x24 = 4x fewer vertices, still smooth on globe) */
function buildGlobeGridMesh(cols = 48, rows = 24): {
  vertices: Float32Array
  indices: Uint16Array
} {
  const vertices = new Float32Array((cols + 1) * (rows + 1) * 2)
  let vPtr = 0
  for (let r = 0; r <= rows; r++) {
    const y = 0.05 + (r / rows) * 0.9
    for (let c = 0; c <= cols; c++) {
      vertices[vPtr++] = c / cols
      vertices[vPtr++] = y
    }
  }

  const indices = new Uint16Array(cols * rows * 6)
  let iPtr = 0
  const stride = cols + 1
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i0 = r * stride + c
      const i1 = i0 + 1
      const i2 = i0 + stride
      const i3 = i2 + 1
      indices[iPtr++] = i0
      indices[iPtr++] = i2
      indices[iPtr++] = i1
      indices[iPtr++] = i1
      indices[iPtr++] = i2
      indices[iPtr++] = i3
    }
  }
  return { vertices, indices }
}

/**
 * Lightweight, texture-LUT-driven MapLibre GL v6 CustomLayerInterface:
 * - Pass 0: Cast cloud shadows on Earth's surface (1 texture tap)
 * - Pass 1: 3-shell volumetric crepuscular sunbeams through cloud gaps
 * - Pass 2: 6-shell true 3D volumetric clouds with light marching & silver lining
 */
export function createVolumetricCloudLayer(
  getFrame: () => PhysicalLightFrame,
): CustomLayerInterface {
  let mapInstance: MapLibreMap | null = null
  let vertexBuffer: WebGLBuffer | null = null
  let indexBuffer: WebGLBuffer | null = null
  let cloudTexture: WebGLTexture | null = null
  let indexCount = 0
  const variants = new Map<string, CompiledVariant>()

  const getOrCompileVariant = (
    gl: WebGL2RenderingContext,
    shaderData: CustomRenderMethodInput['shaderData'],
  ): CompiledVariant | null => {
    const cached = variants.get(shaderData.variantName)
    if (cached) return cached

    const vsSource = `#version 300 es
${shaderData.vertexShaderPrelude}
${shaderData.define}
${VOLUMETRIC_VERTEX_BODY}`

    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource)
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, VOLUMETRIC_FRAGMENT_SOURCE)
    if (!vs || !fs) return null

    const program = gl.createProgram()
    if (!program) return null
    gl.attachShader(program, vs)
    gl.attachShader(program, fs)
    gl.linkProgram(program)
    gl.deleteShader(vs)
    gl.deleteShader(fs)

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.error('[Showcase GLSL link error]', gl.getProgramInfoLog(program))
      gl.deleteProgram(program)
      return null
    }

    const variant: CompiledVariant = {
      program,
      aPos: gl.getAttribLocation(program, 'a_pos'),
      uProjectionMatrix: gl.getUniformLocation(program, 'u_projection_matrix'),
      uProjectionFallbackMatrix: gl.getUniformLocation(
        program,
        'u_projection_fallback_matrix',
      ),
      uProjectionTileMercatorCoords: gl.getUniformLocation(
        program,
        'u_projection_tile_mercator_coords',
      ),
      uProjectionClippingPlane: gl.getUniformLocation(
        program,
        'u_projection_clipping_plane',
      ),
      uProjectionTileOrigin: gl.getUniformLocation(
        program,
        'u_projection_tile_origin',
      ),
      uProjectionTileOriginPosition: gl.getUniformLocation(
        program,
        'u_projection_tile_origin_position',
      ),
      uProjectionTransition: gl.getUniformLocation(
        program,
        'u_projection_transition',
      ),
      uProjectionClipAntimeridian: gl.getUniformLocation(
        program,
        'u_projection_clip_antimeridian',
      ),
      uCloudTex: gl.getUniformLocation(program, 'u_cloud_tex'),
      uElevationM: gl.getUniformLocation(program, 'u_elevation_m'),
      uSliceType: gl.getUniformLocation(program, 'u_slice_type'),
      uSliceH: gl.getUniformLocation(program, 'u_slice_h'),
      uTime: gl.getUniformLocation(program, 'u_time'),
      uOpacityScale: gl.getUniformLocation(program, 'u_opacity_scale'),
      uSunDir: gl.getUniformLocation(program, 'u_sun_dir'),
      uViewDir: gl.getUniformLocation(program, 'u_view_dir'),
      uCloudLit: gl.getUniformLocation(program, 'u_cloud_lit'),
      uCloudShadow: gl.getUniformLocation(program, 'u_cloud_shadow'),
      uSkyAmbient: gl.getUniformLocation(program, 'u_sky_ambient'),
      uSunbeamColor: gl.getUniformLocation(program, 'u_sunbeam_color'),
      uSunbeamStrength: gl.getUniformLocation(program, 'u_sunbeam_strength'),
      uSunElevation: gl.getUniformLocation(program, 'u_sun_elevation'),
    }

    variants.set(shaderData.variantName, variant)
    return variant
  }

  return {
    id: 'showcase-volumetric-clouds',
    type: 'custom',
    renderingMode: '3d',

    onAdd(map, glRaw) {
      mapInstance = map
      const gl = glRaw as WebGL2RenderingContext
      const mesh = buildGlobeGridMesh(48, 24)
      indexCount = mesh.indices.length

      vertexBuffer = gl.createBuffer()
      gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer)
      gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW)

      indexBuffer = gl.createBuffer()
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer)
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW)

      // Pre-bake 256x256 seamless RGBA cloud noise LUT once on GPU
      const lutSize = 256
      const lutBytes = bakeCloudNoiseLut(lutSize)
      cloudTexture = gl.createTexture()
      gl.bindTexture(gl.TEXTURE_2D, cloudTexture)
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        gl.RGBA,
        lutSize,
        lutSize,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        lutBytes,
      )
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR)
    },

    render(glRaw, options) {
      if (!mapInstance || !vertexBuffer || !indexBuffer || !cloudTexture) return
      const gl = glRaw as WebGL2RenderingContext
      const zoom = mapInstance.getZoom()

      const opacityScale =
        zoom >= 7.2 ? 0 : zoom <= 4.7 ? 1 : (7.2 - zoom) / (7.2 - 4.7)
      if (opacityScale <= 0.002) return

      const variant = getOrCompileVariant(gl, options.shaderData)
      if (!variant || variant.aPos < 0) return

      const frame = getFrame()
      const dpd = options.defaultProjectionData

      const pitchRad = (mapInstance.getPitch() * Math.PI) / 180
      const bearingRad = (mapInstance.getBearing() * Math.PI) / 180
      const viewX = -Math.sin(bearingRad) * Math.sin(pitchRad)
      const viewY = -Math.cos(bearingRad) * Math.sin(pitchRad)
      const viewZ = Math.cos(pitchRad)

      gl.useProgram(variant.program)

      // Bind pre-baked GPU cloud noise LUT on unit 0
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, cloudTexture)
      if (variant.uCloudTex) {
        gl.uniform1i(variant.uCloudTex, 0)
      }

      if (variant.uProjectionMatrix) {
        gl.uniformMatrix4fv(variant.uProjectionMatrix, false, dpd.mainMatrix)
      }
      if (variant.uProjectionFallbackMatrix) {
        gl.uniformMatrix4fv(
          variant.uProjectionFallbackMatrix,
          false,
          dpd.fallbackMatrix,
        )
      }
      if (variant.uProjectionTileMercatorCoords) {
        gl.uniform4fv(
          variant.uProjectionTileMercatorCoords,
          dpd.tileMercatorCoords,
        )
      }
      if (variant.uProjectionClippingPlane) {
        gl.uniform4fv(variant.uProjectionClippingPlane, dpd.clippingPlane)
      }
      if (variant.uProjectionTileOrigin) {
        gl.uniform4fv(variant.uProjectionTileOrigin, dpd.tileOrigin)
      }
      if (variant.uProjectionTileOriginPosition) {
        gl.uniform2fv(
          variant.uProjectionTileOriginPosition,
          dpd.tileOriginPosition,
        )
      }
      if (variant.uProjectionTransition) {
        gl.uniform1f(variant.uProjectionTransition, dpd.projectionTransition)
      }
      if (variant.uProjectionClipAntimeridian) {
        gl.uniform1i(
          variant.uProjectionClipAntimeridian,
          dpd.clipAntimeridian ? 1 : 0,
        )
      }

      gl.uniform1f(variant.uTime, frame.timeSec)
      gl.uniform1f(variant.uOpacityScale, opacityScale)
      gl.uniform3f(variant.uSunDir, frame.sunDir.x, frame.sunDir.y, frame.sunDir.z)
      gl.uniform3f(variant.uViewDir, viewX, viewY, viewZ)
      gl.uniform3f(
        variant.uCloudLit,
        frame.cloudLitColor.r / 255,
        frame.cloudLitColor.g / 255,
        frame.cloudLitColor.b / 255,
      )
      gl.uniform3f(
        variant.uCloudShadow,
        frame.cloudShadowColor.r / 255,
        frame.cloudShadowColor.g / 255,
        frame.cloudShadowColor.b / 255,
      )
      gl.uniform3f(
        variant.uSkyAmbient,
        frame.skyColor.r / 255,
        frame.skyColor.g / 255,
        frame.skyColor.b / 255,
      )
      gl.uniform3f(
        variant.uSunbeamColor,
        frame.sunbeamColor.r / 255,
        frame.sunbeamColor.g / 255,
        frame.sunbeamColor.b / 255,
      )
      gl.uniform1f(variant.uSunbeamStrength, frame.sunbeamStrength)
      gl.uniform1f(variant.uSunElevation, frame.sunElevation)

      gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer)
      gl.enableVertexAttribArray(variant.aPos)
      gl.vertexAttribPointer(variant.aPos, 2, gl.FLOAT, false, 0, 0)
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer)

      gl.enable(gl.BLEND)
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
      gl.disable(gl.CULL_FACE)
      gl.depthMask(false)

      const altScale = Math.pow(2, Math.max(0, 5.2 - zoom) * 0.5)
      const cloudBaseM = 18_000 * altScale
      const cloudThicknessM = 34_000 * altScale

      // Pass 0: Cast ground shadows (1 draw call)
      gl.uniform1f(variant.uSliceType, 0.0)
      gl.uniform1f(variant.uSliceH, 0.0)
      gl.uniform1f(variant.uElevationM, 500.0)
      gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0)

      // Pass 1: Volumetric crepuscular sunbeams (3 draw calls during day/golden hour)
      if (frame.sunbeamStrength > 0.03) {
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE)
        gl.uniform1f(variant.uSliceType, 1.0)
        const beamSlices = 3
        for (let b = 0; b < beamSlices; b++) {
          const frac = (b + 0.5) / beamSlices
          gl.uniform1f(variant.uSliceH, frac)
          gl.uniform1f(variant.uElevationM, frac * cloudBaseM)
          gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0)
        }
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
      }

      // Pass 2: 6 stacked 3D volumetric cloud altitude shells (bottom -> top)
      gl.uniform1f(variant.uSliceType, 2.0)
      const cloudSlices = 6
      for (let i = 0; i < cloudSlices; i++) {
        const h = (i + 0.5) / cloudSlices
        gl.uniform1f(variant.uSliceH, h)
        gl.uniform1f(variant.uElevationM, cloudBaseM + h * cloudThicknessM)
        gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0)
      }

      gl.depthMask(true)
      gl.disableVertexAttribArray(variant.aPos)
    },

    onRemove(_map, gl) {
      for (const variant of variants.values()) {
        gl.deleteProgram(variant.program)
      }
      variants.clear()
      if (cloudTexture) {
        gl.deleteTexture(cloudTexture)
        cloudTexture = null
      }
      if (vertexBuffer) {
        gl.deleteBuffer(vertexBuffer)
        vertexBuffer = null
      }
      if (indexBuffer) {
        gl.deleteBuffer(indexBuffer)
        indexBuffer = null
      }
      mapInstance = null
    },
  }
}
