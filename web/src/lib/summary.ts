// "Where to look" summary computed in the browser from the oval grid: the brightest predicted
// aurora in darkness, grouped into distinct spots, each with the nearest well-known viewing
// place. Uses the same brightness model and naked-eye threshold as the observer.
import type { OvalGrid } from './types'
import { type ColorLut, RED_630_RGB, fullBrightness, lookup } from './colorLut'
import { VISIBLE_5577_R } from './observer'
import { compass, bearingDeg, distanceKm, sunElevationDeg } from './geo'

const DARK_SUN_DEG = -6 // aurora can be seen once the sun is below -6 deg (as in the observer)
const SPOT_SEPARATION_KM = 1500
const MAX_SPOTS = 3
const RED_EYE_WEIGHT = 0.3 // the eye is far less sensitive to 630 nm (as in the observer)

/** Well-known places at auroral latitudes, used only to name spots. */
export const PLACES: { name: string; lat: number; lon: number }[] = [
  { name: 'Alert, Canada', lat: 82.5, lon: -62.35 },
  { name: 'Ny-Ålesund, Svalbard', lat: 78.92, lon: 11.93 },
  { name: 'Longyearbyen, Svalbard', lat: 78.22, lon: 15.65 },
  { name: 'Qaanaaq, Greenland', lat: 77.47, lon: -69.23 },
  { name: 'Resolute, Canada', lat: 74.7, lon: -94.83 },
  { name: 'Dikson, Russia', lat: 73.51, lon: 80.55 },
  { name: 'Tiksi, Russia', lat: 71.64, lon: 128.87 },
  { name: 'Utqiagvik, Alaska', lat: 71.29, lon: -156.79 },
  { name: 'Pevek, Russia', lat: 69.7, lon: 170.31 },
  { name: 'Tromsø, Norway', lat: 69.65, lon: 18.96 },
  { name: 'Norilsk, Russia', lat: 69.35, lon: 88.2 },
  { name: 'Murmansk, Russia', lat: 68.97, lon: 33.08 },
  { name: 'Kiruna, Sweden', lat: 67.86, lon: 20.23 },
  { name: 'Rovaniemi, Finland', lat: 66.5, lon: 25.73 },
  { name: 'Fairbanks, Alaska', lat: 64.84, lon: -147.72 },
  { name: 'Nuuk, Greenland', lat: 64.18, lon: -51.72 },
  { name: 'Reykjavík, Iceland', lat: 64.15, lon: -21.94 },
  { name: 'Iqaluit, Canada', lat: 63.75, lon: -68.52 },
  { name: 'Yellowknife, Canada', lat: 62.45, lon: -114.37 },
  { name: 'Anchorage, Alaska', lat: 61.22, lon: -149.9 },
  { name: 'Whitehorse, Canada', lat: 60.72, lon: -135.06 },
  { name: 'Oslo, Norway', lat: 59.91, lon: 10.75 },
  { name: 'Churchill, Canada', lat: 58.77, lon: -94.17 },
  { name: 'Edinburgh, UK', lat: 55.95, lon: -3.19 },
  { name: 'Hobart, Tasmania', lat: -42.88, lon: 147.33 },
  { name: 'Invercargill, New Zealand', lat: -46.41, lon: 168.35 },
  { name: 'Macquarie Island', lat: -54.5, lon: 158.94 },
  { name: 'Ushuaia, Argentina', lat: -54.8, lon: -68.3 },
  { name: 'Casey Station, Antarctica', lat: -66.28, lon: 110.53 },
  { name: 'Mawson Station, Antarctica', lat: -67.6, lon: 62.87 },
  { name: 'Rothera Station, Antarctica', lat: -67.57, lon: -68.13 },
  { name: 'Davis Station, Antarctica', lat: -68.58, lon: 77.97 },
  { name: 'McMurdo Station, Antarctica', lat: -77.85, lon: 166.67 },
  { name: 'South Pole Station', lat: -90, lon: 0 },
]

export interface Spot {
  lat: number
  lon: number
  /** eye-weighted brightness, R (the larger of 557.7 nm and 0.3 x 630.0 nm) */
  r: number
  /** same, at the top of the 90% flux interval */
  rHi: number
  red: boolean
  /** predicted color (camera rendering) at full brightness; physics-derived estimate */
  rgb: [number, number, number]
  place: { name: string; distanceKm: number; direction: string }
}

export interface Summary {
  visible: boolean
  /** some dark cell reaches the naked-eye threshold at the top of its 90% interval */
  possibleAtUpper: boolean
  spots: Spot[]
  /** brightest aurora on the sunlit side, which cannot be seen */
  sunlit: { r: number; hemisphere: 'N' | 'S' } | null
}

function eye(lut: ColorLut, eavg: number, flux: number): { r: number; red: boolean } {
  const { i5577, i6300 } = lookup(lut, eavg, flux, 'camera')
  const red = i6300 * RED_EYE_WEIGHT
  return red > i5577 ? { r: red, red: true } : { r: i5577, red: false }
}

function nearestPlace(lat: number, lon: number): Spot['place'] {
  let best = PLACES[0]
  let bd = Infinity
  for (const p of PLACES) {
    const d = distanceKm(p.lat, p.lon, lat, lon)
    if (d < bd) [best, bd] = [p, d]
  }
  return { name: best.name, distanceKm: bd, direction: compass(bearingDeg(best.lat, best.lon, lat, lon)) }
}

/** Where predicted aurora is brightest in darkness, as up to 3 spots at least 1,500 km apart. */
export function summarize(oval: OvalGrid, lut: ColorLut, time: Date): Summary {
  const dark: { c: OvalGrid['cells'][number]; r: number; red: boolean }[] = []
  let sunlit: Summary['sunlit'] = null
  let possibleAtUpper = false
  for (const c of oval.cells) {
    const e = eye(lut, c.eavgKev, c.efluxMwM2)
    if (sunElevationDeg(time, c.lat, c.lon) >= DARK_SUN_DEG) {
      if (!sunlit || e.r > sunlit.r) sunlit = { r: e.r, hemisphere: c.lat >= 0 ? 'N' : 'S' }
      continue
    }
    dark.push({ c, ...e })
    if (!possibleAtUpper && eye(lut, c.eavgKev, c.efluxHi ?? c.efluxMwM2).r >= VISIBLE_5577_R) possibleAtUpper = true
  }
  dark.sort((a, b) => b.r - a.r)
  const spots: Spot[] = []
  for (const d of dark) {
    if (spots.length >= MAX_SPOTS) break
    if (spots.some((s) => distanceKm(s.lat, s.lon, d.c.lat, d.c.lon) < SPOT_SEPARATION_KM)) continue
    spots.push({
      lat: d.c.lat,
      lon: d.c.lon,
      r: d.r,
      rHi: eye(lut, d.c.eavgKev, d.c.efluxHi ?? d.c.efluxMwM2).r,
      red: d.red,
      rgb: d.red ? RED_630_RGB : fullBrightness(lookup(lut, d.c.eavgKev, d.c.efluxMwM2, 'camera').rgb),
      place: nearestPlace(d.c.lat, d.c.lon),
    })
  }
  const visible = spots.length > 0 && spots[0].r >= VISIBLE_5577_R
  return { visible, possibleAtUpper, spots, sunlit: sunlit && sunlit.r > (spots[0]?.r ?? 0) ? sunlit : null }
}
