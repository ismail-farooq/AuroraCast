// Live data from the FastAPI service (api/main.py). Base URL from VITE_API_URL.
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

export class ApiSource implements DataSource {
  isMock = false
  name: string
  private base: string
  constructor(base: string) {
    this.base = base.replace(/\/$/, '')
    this.name = `API ${this.base}`
  }

  private async get<T>(path: string): Promise<T> {
    const r = await fetch(`${this.base}${path}`)
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status} ${await r.text()}`)
    return (await r.json()) as T
  }

  async conditions(): Promise<Conditions> {
    const c = await this.get<Conditions & { age: ApiAge }>('/api/conditions')
    return { ...c, age: { observedAt: c.age.observedAt, ageSeconds: c.age.ageSeconds, source: c.age.source } }
  }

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

  async frames(): Promise<Frame[]> {
    const h = await this.get<{ frames: FrameId[]; frameTimes: Record<string, string> }>('/api/health')
    return h.frames.map((id) => ({ id, validAt: h.frameTimes[id] }))
  }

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
      // longitudes where the predicted flux never reaches the threshold have no boundary
      boundary: o.boundary.filter((b) => b.lat !== null).map((b) => ({ lon: b.lon, lat: b.lat as number, latLo: b.latLo, latHi: b.latHi })),
      boundaryNote: o.boundaryDefinition,
      kpLevel: o.kpLevel,
      age: o.age,
      isMock: false,
    }
  }

  async chat(message: string, history: ChatTurn[]): Promise<ChatReply> {
    const r = await fetch(`${this.base}/api/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, history: history.slice(-10) }),
    })
    if (!r.ok) {
      const body = await r.json().catch(() => ({ detail: r.statusText }))
      throw new Error(typeof body.detail === 'string' ? body.detail : `HTTP ${r.status}`)
    }
    return (await r.json()) as ChatReply
  }
}
