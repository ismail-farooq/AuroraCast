import { useEffect, useMemo, useRef } from 'react'
import { Canvas, type ThreeEvent, useThree } from '@react-three/fiber'
import { Line, OrbitControls, Stars } from '@react-three/drei'
import * as THREE from 'three'
import { geoEquirectangular, geoGraticule10, geoPath } from 'd3-geo'
import { feature } from 'topojson-client'
import type { Topology, GeometryCollection } from 'topojson-specification'
import land110 from 'world-atlas/land-110m.json'
import type { OvalGrid } from '../lib/types'
import { type ColorLut, type Rendering, lookup } from '../lib/colorLut'
import { latLonToVec3, subsolarPoint, vec3ToLatLon } from '../lib/geo'

/** Aurora shell radius: 1 = Earth's surface. Real 110-250 km would be 1.017-1.04; the shell is
 * drawn at 1.035 so it separates clearly from the ground. */
export const AURORA_R = 1.035

function useEarthTexture(): THREE.CanvasTexture {
  return useMemo(() => {
    const w = 2048
    const h = 1024
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')!
    const proj = geoEquirectangular().fitSize([w, h], { type: 'Sphere' })
    const path = geoPath(proj, ctx)
    ctx.fillStyle = '#0b1e33'
    ctx.fillRect(0, 0, w, h)
    const topo = land110 as unknown as Topology<{ land: GeometryCollection }>
    const land = feature(topo, topo.objects.land)
    ctx.beginPath()
    path(land)
    ctx.fillStyle = '#2b3d34'
    ctx.fill()
    ctx.lineWidth = 1.2
    ctx.strokeStyle = '#5f7f70'
    ctx.stroke()
    ctx.beginPath()
    path(geoGraticule10())
    ctx.lineWidth = 0.6
    ctx.strokeStyle = 'rgba(160,190,220,0.18)'
    ctx.stroke()
    const tex = new THREE.CanvasTexture(canvas)
    tex.colorSpace = THREE.NoColorSpace // shader outputs the sRGB values as-is
    tex.anisotropy = 8
    return tex
  }, [])
}

const latLonGLSL = /* glsl */ `
  vec2 latlonUV(vec3 n) {
    float lat = asin(clamp(n.y, -1.0, 1.0));
    float lon = atan(n.x, n.z);
    return vec2(lon / 6.2831853 + 0.5, lat / 3.14159265 + 0.5);
  }
`

const earthVert = /* glsl */ `
  varying vec3 vN;
  void main() {
    vN = normalize(position);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`

const earthFrag = /* glsl */ `
  uniform sampler2D map;
  uniform vec3 sunDir;
  varying vec3 vN;
  ${latLonGLSL}
  void main() {
    vec3 base = texture2D(map, latlonUV(vN)).rgb;
    float s = dot(normalize(vN), sunDir);           // sine of sun elevation
    float day = smoothstep(-0.10, 0.05, s);         // ~ -6 deg to +3 deg
    vec3 col = mix(base * 0.38, base * 1.05 + vec3(0.015, 0.025, 0.04), day);
    // thin marker at sun elevation -12 deg (end of nautical twilight)
    float twl = 1.0 - smoothstep(0.0, 0.006, abs(s - sin(radians(-12.0))));
    col += vec3(0.10, 0.12, 0.20) * twl;
    gl_FragColor = vec4(col, 1.0);
  }
`

const auroraFrag = /* glsl */ `
  uniform sampler2D aurora;
  uniform vec3 sunDir;
  uniform float daySideAlpha;
  varying vec3 vN;
  ${latLonGLSL}
  void main() {
    vec4 a = texture2D(aurora, latlonUV(vN));
    float s = dot(normalize(vN), sunDir);
    // aurora is only visible in darkness: full below -12 deg sun, faded through twilight
    float dark = 1.0 - smoothstep(sin(radians(-12.0)), sin(radians(-3.0)), s);
    float vis = max(dark, daySideAlpha);
    gl_FragColor = vec4(a.rgb * vis, a.a * vis);
  }
`

function Earth({ sunDir, onPick }: { sunDir: THREE.Vector3; onPick: (lat: number, lon: number) => void }) {
  const tex = useEarthTexture()
  const uniforms = useMemo(() => ({ map: { value: tex }, sunDir: { value: sunDir.clone() } }), [tex])
  useEffect(() => {
    uniforms.sunDir.value.copy(sunDir)
  }, [sunDir, uniforms])
  const click = (e: ThreeEvent<MouseEvent>) => {
    e.stopPropagation()
    const { lat, lon } = vec3ToLatLon(e.point)
    onPick(lat, lon)
  }
  return (
    <mesh onClick={click}>
      <sphereGeometry args={[1, 128, 64]} />
      <shaderMaterial vertexShader={earthVert} fragmentShader={earthFrag} uniforms={uniforms} />
    </mesh>
  )
}

function useAuroraTexture(oval: OvalGrid | null, lut: ColorLut | null, rendering: Rendering): THREE.DataTexture {
  const tex = useMemo(() => {
    const t = new THREE.DataTexture(new Uint8Array(360 * 180 * 4), 360, 180, THREE.RGBAFormat)
    t.magFilter = THREE.LinearFilter
    t.minFilter = THREE.LinearFilter
    t.wrapS = THREE.RepeatWrapping
    t.colorSpace = THREE.NoColorSpace
    return t
  }, [])
  useEffect(() => {
    const data = tex.image.data as Uint8Array
    data.fill(0)
    if (oval && lut) {
      for (const c of oval.cells) {
        const { rgb } = lookup(lut, c.eavgKev, c.efluxMwM2, rendering)
        const i = Math.floor(c.lat + 90)
        const j = Math.floor(c.lon + 180)
        const k = (i * 360 + j) * 4
        const m = Math.max(rgb[0], rgb[1], rgb[2])
        data[k] = Math.round(255 * rgb[0])
        data[k + 1] = Math.round(255 * rgb[1])
        data[k + 2] = Math.round(255 * rgb[2])
        data[k + 3] = Math.round(255 * Math.min(1, m * 1.2))
      }
    }
    tex.needsUpdate = true
  }, [oval, lut, rendering, tex])
  return tex
}

function AuroraShell({ tex, sunDir }: { tex: THREE.DataTexture; sunDir: THREE.Vector3 }) {
  const uniforms = useMemo(
    () => ({ aurora: { value: tex }, sunDir: { value: sunDir.clone() }, daySideAlpha: { value: 0.12 } }),
    [tex],
  )
  useEffect(() => {
    uniforms.sunDir.value.copy(sunDir)
  }, [sunDir, uniforms])
  return (
    <mesh raycast={() => null}>
      <sphereGeometry args={[AURORA_R, 128, 64]} />
      <shaderMaterial
        vertexShader={earthVert}
        fragmentShader={auroraFrag}
        uniforms={uniforms}
        transparent
        depthWrite={false}
        blending={THREE.AdditiveBlending}
      />
    </mesh>
  )
}

function BoundaryLines({ oval }: { oval: OvalGrid | null }) {
  const lines = useMemo(() => {
    if (!oval) return []
    const out: { pts: THREE.Vector3[]; color: string; dashed: boolean; width: number }[] = []
    for (const hemi of [1, -1]) {
      const b = oval.boundary.filter((p) => Math.sign(p.lat) === hemi).sort((a, c) => a.lon - c.lon)
      if (b.length < 10) continue
      // circular 7-point moving average along longitude removes the 1-deg grid staircase
      const smooth = (v: number[]) =>
        v.map((_, i) => {
          let s = 0
          for (let k = -3; k <= 3; k++) s += v[(i + k + v.length) % v.length]
          return s / 7
        })
      const mk = (f: (p: (typeof b)[number]) => number) => {
        const lats = smooth(b.map(f))
        const pts = b.map((p, i) => latLonToVec3(lats[i], p.lon, AURORA_R + 0.002))
        pts.push(pts[0].clone())
        return pts
      }
      out.push({ pts: mk((p) => p.lat), color: '#ffffff', dashed: false, width: 1.6 })
      out.push({ pts: mk((p) => p.latLo), color: '#9fd3ff', dashed: true, width: 1.0 })
      out.push({ pts: mk((p) => p.latHi), color: '#9fd3ff', dashed: true, width: 1.0 })
    }
    return out
  }, [oval])
  return (
    <>
      {lines.map((l, i) => (
        <Line
          key={i}
          points={l.pts}
          color={l.color}
          lineWidth={l.width}
          dashed={l.dashed}
          dashSize={0.012}
          gapSize={0.008}
          transparent
          opacity={0.85}
        />
      ))}
    </>
  )
}

function ObserverMarker({ observer }: { observer: { lat: number; lon: number } | null }) {
  if (!observer) return null
  const p = latLonToVec3(observer.lat, observer.lon, 1.004)
  return (
    <mesh position={p}>
      <sphereGeometry args={[0.011, 16, 16]} />
      <meshBasicMaterial color="#ffcc33" />
    </mesh>
  )
}

function InitialView() {
  const { camera, size } = useThree()
  useEffect(() => {
    // Fit the aurora shell (plus margin) in the narrower field of view, so portrait phone
    // screens are not cropped. View: northern auroral zone over the North Atlantic.
    const cam = camera as THREE.PerspectiveCamera
    const vfov = (cam.fov * Math.PI) / 180
    const hfov = 2 * Math.atan(Math.tan(vfov / 2) * (size.width / size.height))
    const dist = Math.max(2.6, (AURORA_R * 1.12) / Math.sin(Math.min(vfov, hfov) / 2))
    cam.position.copy(latLonToVec3(62, -40, dist))
    cam.lookAt(0, 0, 0)
    // only on mount: later resizes keep the user's own zoom
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera])
  return null
}

export interface GlobeProps {
  time: Date
  oval: OvalGrid | null
  lut: ColorLut | null
  rendering: Rendering
  observer: { lat: number; lon: number } | null
  onPick: (lat: number, lon: number) => void
}

export default function Globe({ time, oval, lut, rendering, observer, onPick }: GlobeProps) {
  const sunDir = useMemo(() => {
    const s = subsolarPoint(time)
    return latLonToVec3(s.lat, s.lon).normalize()
  }, [time])
  const tex = useAuroraTexture(oval, lut, rendering)
  const controls = useRef(null)
  return (
    <Canvas camera={{ fov: 40, near: 0.01, far: 100 }} dpr={[1, 2]} gl={{ antialias: true }}>
      <color attach="background" args={['#02040a']} />
      <InitialView />
      <Stars radius={60} depth={20} count={2500} factor={2.2} fade />
      <Earth sunDir={sunDir} onPick={onPick} />
      <AuroraShell tex={tex} sunDir={sunDir} />
      <BoundaryLines oval={oval} />
      <ObserverMarker observer={observer} />
      <OrbitControls ref={controls} enablePan={false} minDistance={1.4} maxDistance={8} rotateSpeed={0.5} />
    </Canvas>
  )
}
