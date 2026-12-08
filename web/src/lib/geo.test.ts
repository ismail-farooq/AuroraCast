// tests for geo.ts (globe math, sun position, distances) and a few mock source helpers
import { describe, expect, it } from 'vitest'
import { bearingDeg, compass, distanceKm, elevationDeg, latLonToVec3, maxGroundRangeKm, subsolarPoint, sunElevationDeg, vec3ToLatLon } from './geo'
import { boundaryFromCells, mockOvalCells, toDipole } from '../mock/mockSource'

// expected numbers come from the python version of these functions
describe('geo', () => {
  it('round-trips lat/lon through vectors', () => {
    for (const [lat, lon] of [[0, 0], [65, -147], [-45, 170], [89, 10]]) {
      const back = vec3ToLatLon(latLonToVec3(lat, lon))
      expect(back.lat).toBeCloseTo(lat, 6)
      expect(back.lon).toBeCloseTo(lon, 6)
    }
  })

  it('visibility range matches the Python version', () => {
    expect(maxGroundRangeKm(0)).toBeCloseTo(0, 6)
    expect(maxGroundRangeKm(110)).toBeGreaterThan(1160)
    expect(maxGroundRangeKm(110)).toBeLessThan(1195)
    expect(maxGroundRangeKm(110, 10)).toBeLessThan(maxGroundRangeKm(110, 0))
    // elevation is the reverse, at the max range for 10 deg we should get 10 deg back
    expect(elevationDeg(110, maxGroundRangeKm(110, 10))).toBeCloseTo(10, 3)
  })

  it('sun position: equinox noon, midnight sun, polar night', () => {
    expect(sunElevationDeg(new Date('2015-03-20T12:00:00Z'), 0, 0)).toBeGreaterThan(85)
    expect(sunElevationDeg(new Date('2024-06-21T00:00:00Z'), 70, 0)).toBeGreaterThan(0)
    expect(sunElevationDeg(new Date('2024-12-21T00:00:00Z'), 65, 0)).toBeLessThan(-12)
    expect(Math.abs(subsolarPoint(new Date('2024-06-21T12:00:00Z')).lat - 23.44)).toBeLessThan(0.5)
  })

  it('distance and bearing', () => {
    expect(distanceKm(0, 0, 0, 1)).toBeCloseTo(111.19, 1)
    expect(compass(bearingDeg(60, 10, 70, 10))).toBe('N')
    const b = bearingDeg(60, 10, 60, 20) // great circle along a parallel starts a bit north of east
    expect(b).toBeGreaterThan(80)
    expect(b).toBeLessThan(90)
  })
})

describe('mock source', () => {
  it('dipole pole maps to mlat 90', () => {
    expect(toDipole(80.8, -72.7).mlat).toBeCloseTo(90, 6)
  })

  it('oval moves equatorward with Kp', () => {
    const t = new Date('2026-11-25T00:00:00Z')
    const lowest = (kp: number) =>
      Math.min(...[...boundaryFromCells(mockOvalCells(t, kp)).entries()].filter(([k]) => k.startsWith('N')).map(([, v]) => v))
    expect(lowest(7)).toBeLessThan(lowest(3))
  })
})
