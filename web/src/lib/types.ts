// Data contract between the web app and the API (api/schemas.py). The mock source returns the
// same shapes, so the only difference between the two is the DataSource implementation.

export interface DataAge {
  /** ISO time of the newest input used */
  observedAt: string | null
  /** seconds between observedAt and now */
  ageSeconds: number | null
  source: string
}

export interface Conditions {
  /** newest solar-wind minute at the bow-shock nose */
  time: string | null
  /** solar-wind values are means over the last `windowMin` minutes */
  windowMin: number
  bzGsmNt: number | null
  byGsmNt: number | null
  btNt: number | null
  speedKms: number | null
  densityCc: number | null
  kp: number | null
  dstNt: number | null
  spacecraft: string
  propagationDelayMin: number | null
  age: DataAge
}

/**
 * One Kp forecast. kind 'hour': Kp of the hour [time, end). kind 'day_max': maximum Kp over the
 * 24-h window [time, end). kind 'observed': last completed 3-h Kp (horizon 0).
 */
export interface KpForecastPoint {
  time: string
  end: string
  horizonH: number
  kind: 'observed' | 'hour' | 'day_max'
  kp: number
  kpLo: number // lower end of the 90% interval
  kpHi: number // upper end of the 90% interval
}

/** One cell of the oval grid (1 x 1 deg geographic). */
export interface OvalCell {
  lat: number
  lon: number
  efluxMwM2: number
  efluxLo?: number
  efluxHi?: number
  eavgKev: number
}

export interface BoundaryPoint {
  lon: number
  /** signed geographic latitude of the equatorward edge */
  lat: number
  /** more equatorward / more poleward edges from the 90% flux intervals (null: none) */
  latLo: number | null
  latHi: number | null
}

export type FrameId = 'now' | 'lead'

export interface Frame {
  id: FrameId
  validAt: string
}

export interface OvalGrid {
  time: string
  frame: FrameId
  /** cells with non-negligible flux only */
  cells: OvalCell[]
  boundary: BoundaryPoint[]
  boundaryNote: string
  kpLevel: string
  age: DataAge
  isMock: boolean
}

export interface ChatReply {
  answer: string
  citations: { n: number; title: string; url: string; source: string }[]
  toolCalls: { name: string; arguments: Record<string, unknown>; ok: boolean }[]
  model: string
}

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
}

export interface DataSource {
  name: string
  isMock: boolean
  conditions(): Promise<Conditions>
  kpForecast(): Promise<KpForecastPoint[]>
  frames(): Promise<Frame[]>
  oval(frame: FrameId): Promise<OvalGrid>
  /** chatbot turn; absent for the mock source */
  chat?(message: string, history: ChatTurn[]): Promise<ChatReply>
}
