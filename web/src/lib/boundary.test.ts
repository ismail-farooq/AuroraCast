// tests for boundary.ts (splitting the oval edge into runs and smoothing them)
import { describe, expect, it } from 'vitest'
import { boundaryRuns, smoothRun } from './boundary'

const lons = Array.from({ length: 360 }, (_, i) => -179.5 + i)

describe('boundaryRuns', () => {
  it('keeps one circular run when every longitude has a value', () => {
    const r = boundaryRuns(lons, lons.map(() => 65))
    expect(r).toHaveLength(1)
    expect(r[0]).toHaveLength(360)
  })
  it('breaks the line where there is no boundary and never invents values', () => {
    const lats = lons.map((l) => (l > -10 && l < 10 ? null : 60))
    const r = boundaryRuns(lons, lats)
    expect(r).toHaveLength(1) // the two ends join up across the dateline
    expect(r[0]).toHaveLength(340)
    expect(r[0].every((p) => p.lat === 60)).toBe(true)
  })
  it('splits into separate runs for two gaps', () => {
    const lats = lons.map((l) => (Math.abs(l) < 5 || Math.abs(l - 90) < 5 ? null : 60))
    expect(boundaryRuns(lons, lats)).toHaveLength(2)
  })
})

describe('smoothRun', () => {
  it('averages only inside an open run', () => {
    const run = [0, 1, 2, 3].map((i) => ({ lon: i, lat: i === 0 ? 70 : 60 }))
    const s = smoothRun(run, false)
    expect(s[3]).toBeCloseTo(62.5)
  })
})
