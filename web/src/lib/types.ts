// Data contract between the web app and the API (Phase 8). The mock source returns the same
// shapes, so swapping to the real API only changes the DataSource implementation.

export interface DataAge {
  /** ISO time of the newest input used */
  observedAt: string
  /** seconds between observedAt and the response */
  ageSeconds: number
  source: string
}

export interface Conditions {
  time: string
  bzGsmNt: number
  byGsmNt: number
  btNt: number
  speedKms: number
  densityCc: number
  kp: number
  dstNt: number
  spacecraft: string
  age: DataAge
}

export interface KpForecastPoint {
  time: string
  horizonH: number
  kp: number
  kpLo: number // lower bound of the prediction interval
  kpHi: number // upper bound of the prediction interval
}

/** One cell of the oval grid (1 x 1 deg). */
export interface OvalCell {
  lat: number
  lon: number
  efluxMwM2: number
  eavgKev: number
}

export interface OvalGrid {
  time: string
  horizonH: number
  /** cells with non-negligible flux only */
  cells: OvalCell[]
  /** equatorward boundary of visible aurora, geographic, with an uncertainty band */
  boundary: { lon: number; lat: number; latLo: number; latHi: number }[]
  age: DataAge
  isMock: boolean
}

export interface DataSource {
  name: string
  isMock: boolean
  conditions(): Promise<Conditions>
  kpForecast(): Promise<KpForecastPoint[]>
  oval(horizonH: number): Promise<OvalGrid>
}
