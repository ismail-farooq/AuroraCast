// aurora color lookup. the table (public/color_lut.json) comes from notebook 06 / color.py.
// its only an estimate from physics, theres no real data on aurora color to check it against

export type Rendering = 'camera' | 'eye'

export interface ColorLut {
  note: string
  eavg_kev: number[]
  q_mw_m2: number[]
  rgb_camera: number[][][]
  rgb_eye: number[][][]
  i5577: number[][]
  i6300: number[][]
  i4278: number[][]
  h5577: number[]
  h6300: number[]
}

/** downloads the color table */
export async function loadLut(): Promise<ColorLut> {
  const r = await fetch(`${import.meta.env.BASE_URL}color_lut.json`)
  if (!r.ok) throw new Error(`color_lut.json: HTTP ${r.status}`)
  return (await r.json()) as ColorLut
}

// where v falls in a log spaced grid: (index below, index above, fraction in between)
function idx(grid: number[], v: number): [number, number, number] {
  const n = grid.length
  const l0 = Math.log(grid[0])
  const step = (Math.log(grid[n - 1]) - l0) / (n - 1)
  const x = (Math.log(Math.min(Math.max(v, grid[0]), grid[n - 1])) - l0) / step
  const i = Math.min(Math.floor(x), n - 2)
  return [i, i + 1, x - i]
}

/** color (0-1) + green and red brightness for a mean energy and flux, interpolated from the table */
export function lookup(
  lut: ColorLut,
  eavgKev: number,
  qMwM2: number,
  rendering: Rendering,
): { rgb: [number, number, number]; i5577: number; i6300: number } {
  const t = rendering === 'camera' ? lut.rgb_camera : lut.rgb_eye
  const [a0, a1, fa] = idx(lut.eavg_kev, eavgKev)
  const [b0, b1, fb] = idx(lut.q_mw_m2, qMwM2)
  const w00 = (1 - fa) * (1 - fb)
  const w10 = fa * (1 - fb)
  const w01 = (1 - fa) * fb
  const w11 = fa * fb
  const ch = (k: number) => t[a0][b0][k] * w00 + t[a1][b0][k] * w10 + t[a0][b1][k] * w01 + t[a1][b1][k] * w11
  const sc = (m: number[][]) => m[a0][b0] * w00 + m[a1][b0] * w10 + m[a0][b1] * w01 + m[a1][b1] * w11
  return { rgb: [ch(0), ch(1), ch(2)], i5577: sc(lut.i5577), i6300: sc(lut.i6300) }
}

/** roughly the color of the red 630 nm line, used when you can only see the red top part */
export const RED_630_RGB: [number, number, number] = [1, 0.25, 0.1]

/** makes the brightest channel 1 so you just get the hue (for the color swatch) */
export function fullBrightness(rgb: [number, number, number]): [number, number, number] {
  const m = Math.max(...rgb)
  return m > 0 ? [rgb[0] / m, rgb[1] / m, rgb[2] / m] : rgb
}

/** [r, g, b] (0-1) -> css rgb() string */
export function cssRgb(rgb: [number, number, number]): string {
  return `rgb(${rgb.map((c) => Math.round(c * 255)).join(',')})`
}
