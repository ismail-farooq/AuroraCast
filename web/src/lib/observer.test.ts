// tests for observer.ts (what you would see from one spot on the ground)
import { describe, expect, it } from 'vitest'
import { type ColorLut, RED_630_RGB } from './colorLut'
import { observe } from './observer'
import type { OvalGrid } from './types'

// fake flat LUT, green line is 2000 R per mW m^-2 at every energy, no red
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

const oval = (flux: number): OvalGrid =>
  ({ cells: [{ lat: 70, lon: 0, efluxMwM2: flux, eavgKev: 1 }] }) as unknown as OvalGrid
// midwinter midnight so its dark at 70N 0E
const night = new Date(Date.UTC(2026, 11, 21, 0, 0))

describe('observe', () => {
  it('reports faint aurora in view when it is below the naked-eye threshold', () => {
    const a = observe(70, 0, night, oval(0.1), lut) // 200 R, lands right on a grid point
    expect(a.verdict).toBe('not visible')
    expect(a.inView?.r).toBeCloseTo(200)
    expect(a.inView?.red).toBe(false)
    expect(a.colorNote).toMatch(/too faint for the naked eye/)
  })

  it('calls bright aurora overhead visible', () => {
    const a = observe(70, 0, night, oval(1), lut) // 2000 R
    expect(a.verdict).toBe('overhead')
    expect(a.inView?.r).toBeCloseTo(2000)
  })

  it('gives the predicted color as a full-brightness swatch', () => {
    const faint = observe(70, 0, night, oval(0.1), lut)
    expect(faint.swatch).toEqual([0, 1, 0]) // just the green from the LUT, scaled up to full brightness
    expect(faint.swatchRed).toBe(false)
    const none = observe(70, 0, night, { cells: [] } as unknown as OvalGrid, lut)
    expect(none.swatch).toBeNull()
    expect(none.swatchRed).toBeNull()
  })

  it('shows the 630 nm red when the red line is what is in view', () => {
    const redLut: ColorLut = { ...lut, i5577: lut.i5577.map((row) => row.map(() => 0)), i6300: lut.i5577 }
    const a = observe(70, 0, night, oval(0.1), redLut)
    expect(a.swatchRed).toBe(true)
    expect(a.swatch).toEqual(RED_630_RGB)
  })

  it('has nothing in view when there is no aurora', () => {
    const a = observe(70, 0, night, { cells: [] } as unknown as OvalGrid, lut)
    expect(a.inView).toBeNull()
    expect(a.colorNote).toMatch(/No predicted aurora/)
  })
})
