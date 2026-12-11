// all the data types the website uses. they match the API responses (api/schemas.py).
// the mock source gives back the same shapes so the rest of the app doesnt care which one it is

export interface DataAge {
  /** when the newest data was measured (ISO time) */
  observedAt: string | null
  /** how many seconds ago that was */
  ageSeconds: number | null
  source: string
}

export interface Conditions {
  /** time of the newest solar wind (at the bow shock) */
  time: string | null
  /** values are averages over this many minutes */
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
 * one kp value for the chart. hour = next hour, day_max = highest kp over a day,
 * observed = the last real kp (not a forecast)
 */
export interface KpForecastPoint {
  time: string
  end: string
  horizonH: number
  kind: 'observed' | 'hour' | 'day_max'
  kp: number
  kpLo: number // bottom of the 90% range
  kpHi: number // top of the 90% range
}

/** one 1x1 deg grid cell of the aurora map */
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
  /** latitude of the bottom edge of the oval (negative in the south) */
  lat: number
  /** edge using the top / bottom of the flux range (null if there isnt one) */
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
  /** only cells with some flux */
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
  /** send a chat message. the mock and static modes dont have this */
  chat?(message: string, history: ChatTurn[]): Promise<ChatReply>
  /** start loading whatever the chat needs (the static site's search model) before the first question */
  prepareChat?(): void
}
