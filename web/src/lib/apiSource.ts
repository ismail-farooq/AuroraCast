// gets the real data. either from the FastAPI server (VITE_API_URL) or from the static
// json files github actions publishes (VITE_DATA_URL, made by api/export.py).
// in static mode (the vercel site) the chatbot searches in the browser (browserRag.ts) and
// posts the picked chunk ids to the site's own /api/chat function
import { chunkIdsFor, loadRag } from './browserRag'
import type { ChatReply, ChatTurn, Conditions, DataSource, Frame, FrameId, KpForecastPoint, OvalCell, OvalGrid } from './types'

interface ApiAge {
  observedAt: string | null
  ageSeconds: number | null
  source: string
}

interface ApiPoint {
  target: string
  kind: 'hour' | 'day_max' | 'day_min'
  start: string
  end: string
  horizonH: number
  value: number
  lo: number
  hi: number
}

/** api path -> static file name. has to match FILES in api/export.py */
export const STATIC_FILES: Record<string, string> = {
  '/api/health': 'health.json',
  '/api/conditions': 'conditions.json',
  '/api/forecast/kp': 'forecast_kp.json',
  '/api/forecast/dst': 'forecast_dst.json',
  '/api/oval?frame=now': 'oval_now.json',
  '/api/oval?frame=lead': 'oval_lead.json',
  '/api/sources': 'sources.json',
  '/api/model': 'model.json',
}

/** DataSource that reads from the API or the static files */
export class ApiSource implements DataSource {
  isMock = false
  name: string
  chat?: (message: string, history: ChatTurn[]) => Promise<ChatReply>
  prepareChat?: () => void
  private base: string
  private staticFiles: boolean
  /** base = api or static files url. chatUrl = where /api/chat is in static mode (same site by default) */
  constructor(base: string, opts: { staticFiles?: boolean; chatUrl?: string } = {}) {
    this.base = base.replace(/\/$/, '')
    this.staticFiles = opts.staticFiles ?? false
    this.name = this.staticFiles ? `static forecast files ${this.base}` : `API ${this.base}`
    if (!this.staticFiles) {
      this.chat = (message, history) => this.postChat(this.base, message, history)
    } else {
      const chatBase = (opts.chatUrl ?? '').replace(/\/$/, '')
      this.prepareChat = () => void loadRag().catch(() => undefined)
      this.chat = async (message, history) => {
        const ids = await chunkIdsFor(message)
        return this.postChat(chatBase, message, history, { chunk_ids: ids })
      }
    }
  }

  /** full url for an api path (or its json file in static mode) */
  url(path: string): string {
    if (!this.staticFiles) return `${this.base}${path}`
    const file = STATIC_FILES[path]
    if (!file) throw new Error(`${path}: not in the static forecast files`)
    // github caches files for 5 min, adding the current minute to the url gets around that
    // but everyone still shares the same copy within a minute
    return `${this.base}/${file}?m=${Math.floor(Date.now() / 60_000)}`
  }

  /** fetch + parse json, throws on errors */
  private async get<T>(path: string): Promise<T> {
    const r = await fetch(this.url(path))
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status} ${await r.text()}`)
    return (await r.json()) as T
  }

  /** static files have the age from when they were made, so work it out again */
  private age(a: ApiAge): ApiAge {
    if (!this.staticFiles || !a.observedAt) return { observedAt: a.observedAt, ageSeconds: a.ageSeconds, source: a.source }
    return { observedAt: a.observedAt, ageSeconds: (Date.now() - Date.parse(a.observedAt)) / 1000, source: a.source }
  }

  /** current solar wind, kp, dst */
  async conditions(): Promise<Conditions> {
    const c = await this.get<Conditions & { age: ApiAge }>('/api/conditions')
    return { ...c, age: this.age(c.age) }
  }

  /** kp forecast points, with the last real kp added at the start */
  async kpForecast(): Promise<KpForecastPoint[]> {
    const [f, c] = await Promise.all([
      this.get<{ points: ApiPoint[] }>('/api/forecast/kp'),
      this.get<Conditions & { kpTime: string | null }>('/api/conditions'),
    ])
    const pts: KpForecastPoint[] = f.points.map((p) => ({
      time: p.start,
      end: p.end,
      horizonH: p.horizonH,
      kind: p.kind === 'hour' ? 'hour' : 'day_max',
      kp: p.value,
      kpLo: Math.max(0, p.lo),
      kpHi: Math.min(9, p.hi),
    }))
    if (c.kp !== null && c.kpTime) {
      const t = new Date(c.kpTime)
      pts.unshift({ time: c.kpTime, end: new Date(t.getTime() + 3 * 3600_000).toISOString(), horizonH: 0, kind: 'observed', kp: c.kp, kpLo: c.kp, kpHi: c.kp })
    }
    return pts
  }

  /** which maps are available (now, and lead if we have it) */
  async frames(): Promise<Frame[]> {
    const h = await this.get<{ frames: FrameId[]; frameTimes: Record<string, string> }>('/api/health')
    return h.frames.map((id) => ({ id, validAt: h.frameTimes[id] }))
  }

  /** the aurora map for a frame, turned from rows into cell objects */
  async oval(frame: FrameId): Promise<OvalGrid> {
    const o = await this.get<{
      validAt: string
      kpLevel: string
      cellColumns: string[]
      cells: number[][]
      boundary: { lon: number; lat: number | null; latLo: number | null; latHi: number | null }[]
      boundaryDefinition: string
      age: ApiAge
    }>(`/api/oval?frame=${frame}`)
    const col = Object.fromEntries(o.cellColumns.map((c, i) => [c, i]))
    const cells: OvalCell[] = o.cells.map((r) => ({
      lat: r[col.lat],
      lon: r[col.lon],
      efluxMwM2: r[col.efluxMwM2],
      efluxLo: r[col.efluxLo],
      efluxHi: r[col.efluxHi],
      eavgKev: r[col.eavgKev],
    }))
    return {
      time: o.validAt,
      frame,
      cells,
      // skip longitudes with no edge (flux never gets high enough there)
      boundary: o.boundary.filter((b) => b.lat !== null).map((b) => ({ lon: b.lon, lat: b.lat as number, latLo: b.latLo, latHi: b.latHi })),
      boundaryNote: o.boundaryDefinition,
      kpLevel: o.kpLevel,
      age: this.age(o.age),
      isMock: false,
    }
  }

  /** sends a message to the chatbot, last 10 messages go as history */
  private async postChat(base: string, message: string, history: ChatTurn[], extra: object = {}): Promise<ChatReply> {
    const r = await fetch(`${base}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, history: history.slice(-10), ...extra }),
    })
    if (r.status === 404 && base !== this.base) throw new Error('The chatbot is not deployed with this site.')
    if (!r.ok) {
      const body = await r.json().catch(() => ({ detail: r.statusText }))
      throw new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${r.status}`)
    }
    return (await r.json()) as ChatReply
  }
}
