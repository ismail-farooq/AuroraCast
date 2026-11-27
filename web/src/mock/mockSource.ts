// MOCK DATA: a synthetic auroral oval for building and testing the globe before the API
// (Phase 8) and the models (Phase 4) exist. Nothing here is a forecast. The oval is a
// hand-made parametric shape in a centered-dipole frame whose size grows with a made-up Kp
// time series. Used only when VITE_API_URL is not set; the UI then shows a MOCK DATA badge.
import type { Conditions, DataSource, Frame, FrameId, KpForecastPoint, OvalCell, OvalGrid } from '../lib/types'
import { subsolarPoint } from '../lib/geo'

const DEG = Math.PI / 180
const POLE_LAT = 80.8 // approximate geomagnetic north pole (centered dipole), deg
const POLE_LON = -72.7

/** Centered-dipole magnetic latitude/longitude (deg). */
export function toDipole(lat: number, lon: number): { mlat: number; mlon: number } {
  const p = POLE_LAT * DEG
  const dl = (lon - POLE_LON) * DEG
  const la = lat * DEG
  const s = Math.sin(la) * Math.sin(p) + Math.cos(la) * Math.cos(p) * Math.cos(dl)
  const mlat = Math.asin(Math.max(-1, Math.min(1, s))) / DEG
  const mlon = Math.atan2(Math.cos(la) * Math.sin(dl), Math.sin(p) * Math.cos(la) * Math.cos(dl) - Math.cos(p) * Math.sin(la)) / DEG
  return { mlat, mlon }
}

/** Made-up Kp storm: quiet 2.5, peaking near 6.7 about 18 h ahead. */
export function mockKp(h: number): number {
  return 2.5 + 4.2 * Math.exp(-(((h - 18) / 10) ** 2))
}

export function mockKpBand(h: number): [number, number] {
  const k = mockKp(h)
  const w = 0.6 + 0.04 * h
  return [Math.max(0, k - w), Math.min(9, k + w)]
}

/** Synthetic precipitation at magnetic latitude |mlat| and magnetic local time. */
function precip(absMlat: number, mlt: number, kp: number): { q: number; e: number } {
  const night = (1 + Math.cos((2 * Math.PI * mlt) / 24)) / 2 // 1 at midnight, 0 at noon
  const eqBoundary = 67 - 1.9 * kp - 2.5 * night
  const width = 4 + 0.7 * kp + 2 * night
  const peak = eqBoundary + width / 2
  const q = (0.4 + 1.3 * kp) * (0.25 + 0.75 * night) * Math.exp(-(((absMlat - peak) / (width / 2.2)) ** 2))
  const dawn = (1 + Math.cos((2 * Math.PI * (mlt - 3)) / 24)) / 2
  const e = 0.6 + 5.5 * dawn * night + 0.2 * kp // keV: harder near midnight-dawn, soft cusp at noon
  return { q, e }
}

export function mockOvalCells(t: Date, kp: number): OvalCell[] {
  const sun = subsolarPoint(t)
  const sunM = toDipole(sun.lat, sun.lon)
  const cells: OvalCell[] = []
  for (let lat = -89.5; lat < 90; lat += 1) {
    for (let lon = -179.5; lon < 180; lon += 1) {
      const m = toDipole(lat, lon)
      if (Math.abs(m.mlat) < 40) continue
      const mlt = (((m.mlon - sunM.mlon) / 15 + 12) % 24 + 24) % 24
      const { q, e } = precip(Math.abs(m.mlat), mlt, kp)
      if (q > 0.02) cells.push({ lat, lon, efluxMwM2: q, eavgKev: e })
    }
  }
  return cells
}

/** Equatorward edge of Q >= qMin for each geographic longitude (north and south). */
export function boundaryFromCells(cells: OvalCell[], qMin = 1.0): Map<string, number> {
  const out = new Map<string, number>()
  for (const c of cells) {
    if (c.efluxMwM2 < qMin) continue
    const key = `${c.lat > 0 ? 'N' : 'S'}:${c.lon}`
    const prev = out.get(key)
    if (prev === undefined || Math.abs(c.lat) < Math.abs(prev)) out.set(key, c.lat)
  }
  return out
}

export class MockSource implements DataSource {
  name = 'MOCK (synthetic oval, not a forecast)'
  isMock = true
  private t0 = new Date()

  async conditions(): Promise<Conditions> {
    const now = new Date()
    return {
      time: now.toISOString(),
      windowMin: 30,
      bzGsmNt: -6.2,
      byGsmNt: 3.1,
      btNt: 9.4,
      speedKms: 545,
      densityCc: 7.8,
      kp: mockKp(0),
      dstNt: -38,
      spacecraft: 'MOCK',
      propagationDelayMin: 45,
      age: { observedAt: new Date(now.getTime() - 90_000).toISOString(), ageSeconds: 90, source: 'mock' },
    }
  }

  async kpForecast(): Promise<KpForecastPoint[]> {
    const at = (h: number) => new Date(this.t0.getTime() + h * 3600_000).toISOString()
    const pt = (h0: number, h1: number, kind: KpForecastPoint['kind']): KpForecastPoint => {
      let hMax = h0
      for (let h = h0; h < Math.max(h0 + 1, h1); h++) if (mockKp(h) > mockKp(hMax)) hMax = h
      const [lo, hi] = mockKpBand(hMax)
      const k = mockKp(hMax)
      return kind === 'observed'
        ? { time: at(h0), end: at(h1), horizonH: 0, kind, kp: k, kpLo: k, kpHi: k }
        : { time: at(h0), end: at(h1), horizonH: h1, kind, kp: k, kpLo: lo, kpHi: hi }
    }
    return [pt(0, 3, 'observed'), pt(0, 1, 'hour'), pt(0, 24, 'day_max'), pt(24, 48, 'day_max'), pt(48, 72, 'day_max')]
  }

  async frames(): Promise<Frame[]> {
    return [
      { id: 'now', validAt: this.t0.toISOString() },
      { id: 'lead', validAt: new Date(this.t0.getTime() + 45 * 60_000).toISOString() },
    ]
  }

  async oval(frame: FrameId): Promise<OvalGrid> {
    const horizonH = frame === 'lead' ? 0.75 : 0
    const t = new Date(this.t0.getTime() + horizonH * 3600_000)
    const kp = mockKp(horizonH)
    const [lo, hi] = mockKpBand(horizonH)
    const cells = mockOvalCells(t, kp)
    const mid = boundaryFromCells(cells)
    const bLo = boundaryFromCells(mockOvalCells(t, lo)) // smaller oval -> boundary at higher |lat|
    const bHi = boundaryFromCells(mockOvalCells(t, hi))
    const boundary = [...mid.entries()].map(([key, lat]) => {
      const lon = Number(key.split(':')[1])
      const a = bLo.get(key) ?? lat
      const b = bHi.get(key) ?? lat
      return { lon, lat, latLo: Math.abs(a) < Math.abs(b) ? a : b, latHi: Math.abs(a) < Math.abs(b) ? b : a }
    })
    return {
      time: t.toISOString(),
      frame,
      cells,
      boundary,
      boundaryNote: 'MOCK: synthetic oval, not a forecast.',
      kpLevel: 'mock',
      age: { observedAt: this.t0.toISOString(), ageSeconds: Math.round((Date.now() - this.t0.getTime()) / 1000), source: 'mock' },
      isMock: true,
    }
  }
}
