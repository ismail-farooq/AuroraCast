// Equatorward-boundary polylines for the globe: split at gaps, smooth, never fill in values.

/**
 * Split boundary points (sorted by longitude, 1-deg steps) into runs without gaps, smooth each
 * run with a 7-point moving average (circular when the run covers all 360 deg), and return the
 * 3D polylines. Longitudes with no value (null) break the line: nothing is drawn there.
 */
export function boundaryRuns(lons: number[], lats: (number | null)[]): { lon: number; lat: number }[][] {
  const runs: { lon: number; lat: number }[][] = []
  let cur: { lon: number; lat: number }[] = []
  for (let i = 0; i < lons.length; i++) {
    const v = lats[i]
    const contiguous = cur.length > 0 && Math.abs(lons[i] - cur[cur.length - 1].lon - 1) < 1e-6
    if (v === null || (cur.length > 0 && !contiguous)) {
      if (cur.length) runs.push(cur)
      cur = []
    }
    if (v !== null) cur.push({ lon: lons[i], lat: v })
  }
  if (cur.length) runs.push(cur)
  // join the last and first runs across the dateline (179.5 -> -179.5)
  if (runs.length > 1) {
    const f = runs[0], l = runs[runs.length - 1]
    if (Math.abs(f[0].lon + 180 - 0.5) < 1e-6 && Math.abs(l[l.length - 1].lon - 179.5) < 1e-6) {
      runs[0] = [...l, ...f]
      runs.pop()
    }
  }
  return runs
}

export function smoothRun(run: { lon: number; lat: number }[], circular: boolean): number[] {
  const v = run.map((p) => p.lat)
  return v.map((_, i) => {
    let s = 0
    let n = 0
    for (let k = -3; k <= 3; k++) {
      const j = circular ? (i + k + v.length) % v.length : i + k
      if (j >= 0 && j < v.length) {
        s += v[j]
        n++
      }
    }
    return s / n
  })
}
