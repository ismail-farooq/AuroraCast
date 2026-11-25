import type { Conditions, KpForecastPoint } from '../lib/types'
import type { Rendering } from '../lib/colorLut'
import type { ObserverAnswer } from '../lib/observer'

export function age(seconds: number): string {
  if (seconds < 120) return `${seconds} s old`
  if (seconds < 7200) return `${Math.round(seconds / 60)} min old`
  return `${(seconds / 3600).toFixed(1)} h old`
}

export function ConditionsPanel({ c }: { c: Conditions | null }) {
  if (!c) return <section className="card">Loading conditions…</section>
  const bzClass = c.bzGsmNt < -5 ? 'bad' : c.bzGsmNt < 0 ? 'warn' : 'ok'
  return (
    <section className="card">
      <h2>Solar wind now</h2>
      <div className="stats">
        <div>
          <span className="label">Bz (GSM)</span>
          <span className={`value ${bzClass}`}>{c.bzGsmNt.toFixed(1)} nT</span>
        </div>
        <div>
          <span className="label">Speed</span>
          <span className="value">{Math.round(c.speedKms)} km/s</span>
        </div>
        <div>
          <span className="label">Density</span>
          <span className="value">{c.densityCc.toFixed(1)} /cm³</span>
        </div>
        <div>
          <span className="label">|B|</span>
          <span className="value">{c.btNt.toFixed(1)} nT</span>
        </div>
        <div>
          <span className="label">Kp</span>
          <span className="value">{c.kp.toFixed(1)}</span>
        </div>
        <div>
          <span className="label">Dst</span>
          <span className="value">{c.dstNt} nT</span>
        </div>
      </div>
      <p className="meta">
        Spacecraft {c.spacecraft} · data {age(c.age.ageSeconds)}
      </p>
    </section>
  )
}

export function KpChart({ pts, horizon }: { pts: KpForecastPoint[]; horizon: number }) {
  if (!pts.length) return null
  const W = 300
  const H = 120
  const x = (h: number) => 28 + (h / 72) * (W - 36)
  const y = (k: number) => 8 + (1 - k / 9) * (H - 28)
  const band =
    pts.map((p) => `${x(p.horizonH)},${y(p.kpHi)}`).join(' ') +
    ' ' +
    [...pts].reverse().map((p) => `${x(p.horizonH)},${y(p.kpLo)}`).join(' ')
  const line = pts.map((p) => `${x(p.horizonH)},${y(p.kp)}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="kpchart" role="img" aria-label="Kp forecast with uncertainty band">
      {[0, 3, 5, 7, 9].map((k) => (
        <g key={k}>
          <line x1={28} x2={W - 8} y1={y(k)} y2={y(k)} className={k === 5 ? 'g1' : 'grid'} />
          <text x={22} y={y(k) + 3} className="tick" textAnchor="end">
            {k}
          </text>
        </g>
      ))}
      <polygon points={band} className="band" />
      <polyline points={line} className="kpline" />
      <line x1={x(horizon)} x2={x(horizon)} y1={6} y2={H - 20} className="now" />
      {[0, 24, 48, 72].map((h) => (
        <text key={h} x={x(h)} y={H - 6} className="tick" textAnchor="middle">
          +{h}h
        </text>
      ))}
      <text x={W - 10} y={y(5) - 3} className="tick g1t" textAnchor="end">
        G1 storm
      </text>
    </svg>
  )
}

export function ForecastPanel(props: {
  pts: KpForecastPoint[]
  horizon: number
  setHorizon: (h: number) => void
  time: Date
}) {
  const p = props.pts.reduce<KpForecastPoint | null>(
    (best, q) => (best === null || Math.abs(q.horizonH - props.horizon) < Math.abs(best.horizonH - props.horizon) ? q : best),
    null,
  )
  return (
    <section className="card">
      <h2>Forecast horizon</h2>
      <input
        type="range"
        min={0}
        max={72}
        step={1}
        value={props.horizon}
        onChange={(e) => props.setHorizon(Number(e.target.value))}
        aria-label="Forecast horizon in hours"
      />
      <p className="meta">
        +{props.horizon} h · {props.time.toUTCString().replace(' GMT', ' UTC')}
        {p && (
          <>
            {' '}
            · Kp {p.kp.toFixed(1)} (range {p.kpLo.toFixed(1)}–{p.kpHi.toFixed(1)})
          </>
        )}
      </p>
      <KpChart pts={props.pts} horizon={props.horizon} />
      <p className="meta">Shaded band: prediction interval. On the globe, dashed lines show the same interval for the aurora's equatorward edge.</p>
    </section>
  )
}

export function ColorPanel({ rendering, setRendering }: { rendering: Rendering; setRendering: (r: Rendering) => void }) {
  return (
    <section className="card">
      <h2>Aurora color</h2>
      <div className="seg" role="radiogroup" aria-label="Color rendering">
        {(['camera', 'eye'] as const).map((r) => (
          <button key={r} role="radio" aria-checked={rendering === r} className={rendering === r ? 'on' : ''} onClick={() => setRendering(r)}>
            {r === 'camera' ? 'Camera-like' : 'Dark-adapted eye'}
          </button>
        ))}
      </div>
      <p className="meta">
        Colors are a <strong>physics-derived estimate</strong> from predicted electron energy and flux. No dataset of real aurora
        colors exists to check them against.
      </p>
    </section>
  )
}

export function ObserverPanel({ a }: { a: ObserverAnswer | null }) {
  return (
    <section className="card">
      <h2>Observer</h2>
      {!a ? (
        <p className="meta">Click anywhere on the globe to check whether aurora is likely visible there.</p>
      ) : (
        <>
          <p className="obs-loc">
            {Math.abs(a.lat).toFixed(1)}°{a.lat >= 0 ? 'N' : 'S'}, {Math.abs(a.lon).toFixed(1)}°{a.lon >= 0 ? 'E' : 'W'} · sun{' '}
            {a.sunElevDeg.toFixed(0)}° ({a.darkness})
          </p>
          <p className={`verdict v-${a.verdict.replace(/ /g, '-')}`}>
            {a.verdict === 'not visible'
              ? 'Aurora unlikely'
              : `Likely visible: ${a.verdict}${a.direction ? `, look ${a.direction}` : ''}`}
          </p>
          {a.elevationDeg !== null && (
            <p className="meta">
              Elevation ~{a.elevationDeg.toFixed(0)}° · brightest in view ~{(a.brightestR! / 1000).toFixed(1)} kR · {Math.round(a.distanceKm!)} km
              away
            </p>
          )}
          <p className="meta">{a.colorNote}</p>
        </>
      )}
    </section>
  )
}

export function ChatPanel() {
  return (
    <section className="card">
      <h2>Ask about space weather</h2>
      <div className="chat-log">
        <p className="meta">The assistant connects in a later phase (RAG over SWPC material, with citations and forecast tools).</p>
      </div>
      <form className="chat-input" onSubmit={(e) => e.preventDefault()}>
        <input disabled placeholder="Chat not connected yet" aria-label="Chat message" />
        <button disabled>Send</button>
      </form>
    </section>
  )
}
