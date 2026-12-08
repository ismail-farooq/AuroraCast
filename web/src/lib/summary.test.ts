// tests for summary.ts (the best spots and overall summary for the panel)
import { describe, expect, it } from 'vitest'
import type { ColorLut } from './colorLut'
import { summarize } from './summary'
import type { OvalGrid } from './types'

// fake flat LUT, green is 2000 R per mW m^-2, no red
const grid = [0.1, 1, 10]
const lut: ColorLut = {
  note: 'test',
  eavg_kev: grid,
  q_mw_m2: grid,
  rgb_camera: grid.map(() => grid.map(() => [0, 1, 0])),
  rgb_eye: grid.map(() => grid.map(() => [0, 1, 0])),
  i5577: grid.map(() => grid.map((q) => 2000 * q)),
  i6300: grid.map(() => grid.map(() => 0)),
  i4278: grid.map(() => grid.map(() => 0)),
  h5577: [],
  h6300: [],
}
const cell = (lat: number, lon: number, f: number, hi = f) => ({ lat, lon, efluxMwM2: f, efluxHi: hi, eavgKev: 1 })
const oval = (cells: ReturnType<typeof cell>[]) => ({ cells }) as unknown as OvalGrid
// midwinter midnight, dark in the north and daylight in the south
const t = new Date(Date.UTC(2026, 11, 21, 0, 0))

describe('summarize', () => {
  it('ranks dark spots, merges nearby cells, names the nearest place', () => {
    const s = summarize(oval([cell(70, 19, 0.1), cell(70, 20, 1), cell(75, -150, 0.1)]), lut, t)
    expect(s.visible).toBe(true)
    expect(s.spots).toHaveLength(2) // the two cells near tromso should merge into one spot
    expect(s.spots[0].r).toBeCloseTo(2000)
    expect(s.spots[0].place.name).toBe('Tromsø, Norway')
    expect(Math.max(...s.spots[0].rgb)).toBeCloseTo(1) // swatch is scaled to full brightness
  })

  it('flags faint aurora, the upper interval and brighter sunlit aurora', () => {
    const s = summarize(oval([cell(70, 20, 0.1, 1), cell(-70, 0, 10)]), lut, t)
    expect(s.visible).toBe(false)
    expect(s.possibleAtUpper).toBe(true)
    expect(s.spots[0].rHi).toBeCloseTo(2000)
    expect(s.sunlit?.hemisphere).toBe('S')
  })
})
