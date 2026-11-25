// Sphere geometry, sun position and visibility range. The Python originals are in
// src/aurora/color.py (sun_elevation_deg, max_ground_range_km). These ports exist only because
// the globe needs them per frame in the browser. The API stays the source of truth for
// visibility answers.
import * as THREE from 'three'

export const R_EARTH_KM = 6371
const DEG = Math.PI / 180

/** lat/lon (deg) -> unit vector in three.js space (y up, lon 0 at +z, east toward +x). */
export function latLonToVec3(lat: number, lon: number, r = 1): THREE.Vector3 {
  const phi = lat * DEG
  const lam = lon * DEG
  return new THREE.Vector3(r * Math.cos(phi) * Math.sin(lam), r * Math.sin(phi), r * Math.cos(phi) * Math.cos(lam))
}

export function vec3ToLatLon(v: THREE.Vector3): { lat: number; lon: number } {
  const n = v.clone().normalize()
  return { lat: Math.asin(n.y) / DEG, lon: Math.atan2(n.x, n.z) / DEG }
}

/** Great-circle distance in km. */
export function distanceKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const a =
    Math.sin(((lat2 - lat1) * DEG) / 2) ** 2 +
    Math.cos(lat1 * DEG) * Math.cos(lat2 * DEG) * Math.sin(((lon2 - lon1) * DEG) / 2) ** 2
  return 2 * R_EARTH_KM * Math.asin(Math.min(1, Math.sqrt(a)))
}

/** Initial bearing from point 1 to point 2, degrees clockwise from north. */
export function bearingDeg(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const y = Math.sin((lon2 - lon1) * DEG) * Math.cos(lat2 * DEG)
  const x =
    Math.cos(lat1 * DEG) * Math.sin(lat2 * DEG) - Math.sin(lat1 * DEG) * Math.cos(lat2 * DEG) * Math.cos((lon2 - lon1) * DEG)
  return (Math.atan2(y, x) / DEG + 360) % 360
}

export function compass(bearing: number): string {
  const names = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE', 'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
  return names[Math.round(bearing / 22.5) % 16]
}

/** Ground distance to the sub-point of an emission at height h seen at elevation el. */
export function maxGroundRangeKm(hKm: number, minElevDeg = 0): number {
  const e = minElevDeg * DEG
  const theta = Math.acos((R_EARTH_KM * Math.cos(e)) / (R_EARTH_KM + hKm)) - e
  return R_EARTH_KM * theta
}

/** Elevation (deg) of a point at height h above the sub-point, seen from ground distance d. */
export function elevationDeg(hKm: number, dKm: number): number {
  const theta = dKm / R_EARTH_KM
  const r = R_EARTH_KM + hKm
  const x = r * Math.sin(theta)
  const y = r * Math.cos(theta) - R_EARTH_KM
  return Math.atan2(y, x) / DEG
}

/** NOAA low-precision solar position: subsolar latitude/longitude (deg) at a UTC time. */
export function subsolarPoint(t: Date): { lat: number; lon: number } {
  const year = t.getUTCFullYear()
  const start = Date.UTC(year, 0, 1)
  const doy = (t.getTime() - start) / 86400000
  const nd = (year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0)) ? 366 : 365
  const g = ((2 * Math.PI) / nd) * doy
  const eqtime =
    229.18 *
    (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g))
  const decl =
    0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) +
    0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g)
  const minutes = (doy - Math.floor(doy)) * 1440
  // solar noon where true solar time = 720 min: lon = (720 - minutes - eqtime) / 4
  let lon = (720 - minutes - eqtime) / 4
  lon = ((lon + 540) % 360) - 180
  return { lat: decl / DEG, lon }
}

export function sunElevationDeg(t: Date, lat: number, lon: number): number {
  const s = subsolarPoint(t)
  const cosz =
    Math.sin(lat * DEG) * Math.sin(s.lat * DEG) + Math.cos(lat * DEG) * Math.cos(s.lat * DEG) * Math.cos((lon - s.lon) * DEG)
  return 90 - Math.acos(Math.max(-1, Math.min(1, cosz))) / DEG
}
