// "can I see it from here" - when you click the globe this works out if theres aurora
// above your horizon, which direction, how high and what color, using the oval map
import type { OvalGrid } from './types'
import { type ColorLut, RED_630_RGB, fullBrightness, lookup } from './colorLut'
import { bearingDeg, compass, distanceKm, elevationDeg, sunElevationDeg } from './geo'

export const VISIBLE_5577_R = 1000 // roughly what you need to see green with your eyes (guess)
const MIN_ELEV_DEG = 5 // anything lower is blocked by hills/haze

export interface ObserverAnswer {
  lat: number
  lon: number
  sunElevDeg: number
  darkness: 'dark' | 'twilight' | 'daylight'
  verdict: 'overhead' | 'high' | 'low on horizon' | 'not visible'
  direction: string | null
  elevationDeg: number | null
  brightestR: number | null
  distanceKm: number | null
  colorNote: string
  /** brightest aurora above the horizon even if its too faint to see, so we can say how
   * faint. red counts x0.3 since the eye is bad at red */
  inView: { r: number; red: boolean; el: number; direction: string; distanceKm: number } | null
  /** predicted color of that aurora (camera version, full brightness). only an estimate */
  swatch: [number, number, number] | null
  /** true if its the red line, false if green */
  swatchRed: boolean | null
}


/** the answer for someone standing at lat/lon: visible or not, direction, height, color */
export function observe(lat: number, lon: number, time: Date, oval: OvalGrid, lut: ColorLut): ObserverAnswer {
  const sun = sunElevationDeg(time, lat, lon)
  const darkness = sun < -12 ? 'dark' : sun < -6 ? 'twilight' : 'daylight'
  let best: { score: number; el: number; brg: number; r5577: number; d: number; red: boolean; rgb: [number, number, number] } | null = null
  let top: { r: number; red: boolean; el: number; brg: number; d: number; rgb: [number, number, number] } | null = null
  for (const c of oval.cells) {
    const d = distanceKm(lat, lon, c.lat, c.lon)
    if (d > 2000) continue
    const { rgb, i5577, i6300 } = lookup(lut, c.eavgKev, c.efluxMwM2, 'camera')
    // green is at ~110 km and red at ~250 km, red can be seen from further away
    const elG = elevationDeg(110, d)
    const elR = elevationDeg(250, d)
    const candidates = [
      { el: elG, r: i5577, red: false },
      { el: elR, r: i6300 * 0.3, red: true }, // eyes are bad at seeing red
    ]
    for (const k of candidates) {
      if (k.el < MIN_ELEV_DEG) continue
      if (!top || k.r > top.r) top = { r: k.r, red: k.red, el: k.el, brg: bearingDeg(lat, lon, c.lat, c.lon), d, rgb }
      if (k.r < VISIBLE_5577_R) continue
      const score = Math.log10(k.r) + k.el / 30
      if (!best || score > best.score) best = { score, el: k.el, brg: bearingDeg(lat, lon, c.lat, c.lon), r5577: k.r, d, red: k.red, rgb }
    }
  }
  const inView = top ? { r: top.r, red: top.red, el: top.el, direction: compass(top.brg), distanceKm: top.d } : null
  const pick = best ?? top
  // if only the red top is in view show red, not the mixed color
  const swatch = pick ? (pick.red ? RED_630_RGB : fullBrightness(pick.rgb)) : null
  const base = { lat, lon, sunElevDeg: sun, darkness, inView, swatch, swatchRed: pick ? pick.red : null } as const
  if (!best || darkness === 'daylight') {
    return {
      ...base,
      verdict: 'not visible',
      direction: null,
      elevationDeg: null,
      brightestR: best ? best.r5577 : null,
      distanceKm: null,
      colorNote:
        darkness === 'daylight'
          ? 'Sun is up (above -6 deg): aurora is not visible.'
          : inView
            ? `Aurora is predicted in view but too faint for the naked eye (threshold ~${VISIBLE_5577_R / 1000} kR). A long camera exposure may still show it.`
            : 'No predicted aurora above the horizon from here.',
    }
  }
  const verdict = best.el > 60 ? 'overhead' : best.el > 20 ? 'high' : 'low on horizon'
  return {
    ...base,
    verdict,
    direction: compass(best.brg),
    elevationDeg: best.el,
    brightestR: best.r5577,
    distanceKm: best.d,
    colorNote: best.red
      ? 'Mostly the red upper part (630 nm) is in view; cameras show it far better than eyes.'
      : 'Green (557.7 nm) is the most likely color; faint aurora looks grey-white to the eye.',
  }
}
