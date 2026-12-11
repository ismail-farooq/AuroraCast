// all the side panels: where to look, observer, forecast chart, solar wind and the chatbot
import { type CSSProperties, type FormEvent, useState } from 'react'
import type { ChatReply, ChatTurn, Conditions, DataSource, Frame, FrameId, KpForecastPoint } from '../lib/types'
import { cssRgb } from '../lib/colorLut'
import { type ObserverAnswer, VISIBLE_5577_R } from '../lib/observer'
import type { Summary } from '../lib/summary'

/** seconds -> "45 s old" / "3 min old" / "1.5 h old" */
export function age(seconds: number | null): string {
  if (seconds === null) return 'age unknown'
  if (seconds < 120) return `${Math.round(seconds)} s old`
  if (seconds < 7200) return `${Math.round(seconds / 60)} min old`
  return `${(seconds / 3600).toFixed(1)} h old`
}

// number with d decimals + unit, or a dash if theres no value
const fmt = (v: number | null, d = 1, unit = '') => (v === null ? '–' : `${v.toFixed(d)}${unit}`)

/** current solar wind numbers (bz goes orange/red when its southward) */
export function ConditionsPanel({ c }: { c: Conditions | null }) {
  if (!c) return <section className="card">Loading conditions…</section>
  const bz = c.bzGsmNt
  const bzClass = bz === null ? '' : bz < -5 ? 'bad' : bz < 0 ? 'warn' : 'ok'
  return (
    <section className="card">
      <h2>Solar wind now</h2>
      <div className="stats">
        <div>
          <span className="label">Bz (GSM)</span>
          <span className={`value ${bzClass}`}>{fmt(bz, 1, ' nT')}</span>
        </div>
        <div>
          <span className="label">Speed</span>
          <span className="value">{fmt(c.speedKms, 0, ' km/s')}</span>
        </div>
        <div>
          <span className="label">Density</span>
          <span className="value">{fmt(c.densityCc, 1, ' /cm³')}</span>
        </div>
        <div>
          <span className="label">|B|</span>
          <span className="value">{fmt(c.btNt, 1, ' nT')}</span>
        </div>
        <div>
          <span className="label">Kp</span>
          <span className="value">{fmt(c.kp, 2)}</span>
        </div>
        <div>
          <span className="label">Dst</span>
          <span className="value">{fmt(c.dstNt, 0, ' nT')}</span>
        </div>
      </div>
      <p className="meta">
        {c.windowMin}-min means at Earth's bow shock · spacecraft {c.spacecraft}
        {c.propagationDelayMin !== null && <> · L1 → Earth {Math.round(c.propagationDelayMin)} min</>} · data {age(c.age.ageSeconds)}
      </p>
      <p className="meta">Kp (SWPC estimate) and Dst (Kyoto quick-look) are provisional values.</p>
    </section>
  )
}

/** little svg chart of the kp forecast: next hour + max kp for the next 3 days, with ranges */
export function KpChart({ pts }: { pts: KpForecastPoint[] }) {
  if (!pts.length) return null
  const W = 300
  const H = 130
  const t0 = new Date(pts[0].time).getTime()
  const hrs = (iso: string) => (new Date(iso).getTime() - t0) / 3600_000
  const x = (h: number) => 28 + (Math.min(Math.max(h, 0), 72) / 72) * (W - 36)
  const y = (k: number) => 8 + (1 - Math.min(Math.max(k, 0), 9) / 9) * (H - 30)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="kpchart" role="img" aria-label="Kp forecast: next hour and daily maxima with 90% intervals">
      {[0, 3, 5, 7, 9].map((k) => (
        <g key={k}>
          <line x1={28} x2={W - 8} y1={y(k)} y2={y(k)} className={k === 5 ? 'g1' : 'grid'} />
          <text x={22} y={y(k) + 3} className="tick" textAnchor="end">
            {k}
          </text>
        </g>
      ))}
      {pts.map((p, i) => {
        const a = x(hrs(p.time))
        const b = Math.max(x(hrs(p.end)), a + 4)
        return (
          <g key={i}>
            <title>
              {p.kind === 'observed' ? 'Last completed Kp' : p.kind === 'hour' ? 'Kp, next hour' : 'Maximum Kp over the day'}: {p.kp.toFixed(1)}
              {p.kind !== 'observed' && ` (90% interval ${p.kpLo.toFixed(1)}–${p.kpHi.toFixed(1)})`}
            </title>
            {p.kind !== 'observed' && <rect x={a} width={b - a} y={y(p.kpHi)} height={Math.max(1, y(p.kpLo) - y(p.kpHi))} className="band" />}
            <line x1={a} x2={b} y1={y(p.kp)} y2={y(p.kp)} className={p.kind === 'observed' ? 'obsline' : 'kpline'} />
          </g>
        )
      })}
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

/** now / ahead buttons for the map + the kp chart */
export function ForecastPanel(props: { pts: KpForecastPoint[]; frames: Frame[]; frame: FrameId; setFrame: (f: FrameId) => void; time: Date }) {
  const lead = props.frames.find((f) => f.id === 'lead')
  const now = props.frames.find((f) => f.id === 'now')
  const leadMin = lead && now ? Math.round((new Date(lead.validAt).getTime() - new Date(now.validAt).getTime()) / 60000) : null
  const day = (i: number) => props.pts.filter((p) => p.kind === 'day_max')[i]
  const hour = props.pts.find((p) => p.kind === 'hour')
  return (
    <section className="card">
      <h2>Aurora map</h2>
      <div className="seg" role="radiogroup" aria-label="Map time">
        <button role="radio" aria-checked={props.frame === 'now'} className={props.frame === 'now' ? 'on' : ''} onClick={() => props.setFrame('now')}>
          Now
        </button>
        <button
          role="radio"
          aria-checked={props.frame === 'lead'}
          className={props.frame === 'lead' ? 'on' : ''}
          disabled={!lead}
          onClick={() => props.setFrame('lead')}
          title={lead ? undefined : 'No solar wind ahead of Earth yet'}
        >
          {leadMin !== null ? `+${leadMin} min` : 'Ahead'}
        </button>
      </div>
      <p className="meta">
        {props.time.toUTCString().replace(' GMT', ' UTC')}. The map reaches only as far ahead as the solar wind measured at L1 (its travel time to Earth).
      </p>
      <h2>Kp forecast</h2>
      <KpChart pts={props.pts} />
      <p className="meta">
        {hour && <>Next hour {hour.kp.toFixed(1)} ({hour.kpLo.toFixed(1)}–{hour.kpHi.toFixed(1)}). </>}
        {day(0) && <>Max today+24 h {day(0).kp.toFixed(1)}. </>}
        Bands: 90% intervals. Days 2–3 have almost no storm skill.
      </p>
    </section>
  )
}

/** small pill showing the predicted color (dot + Red/Green) */
function ColorChip({ rgb, red, big = false }: { rgb: [number, number, number]; red: boolean; big?: boolean }) {
  return (
    <span className={`color-chip${big ? ' big' : ''}`} style={{ '--chip': cssRgb(rgb) } as CSSProperties}>
      <span className="color-dot" />
      {red ? 'Red' : 'Green'}
      {big && <span className="color-nm">{red ? '630 nm' : '557.7 nm'}</span>}
    </span>
  )
}

/** the "where to look" box with the best spots right now */
export function WhereToLookPanel({ s, frameLabel }: { s: Summary | null; frameLabel: string }) {
  const kR = (r: number) => (r >= 1000 ? `${(r / 1000).toFixed(1)} kR` : `${Math.round(r / 10) * 10} R`)
  const ll = (lat: number, lon: number) =>
    `${Math.abs(lat).toFixed(0)}°${lat >= 0 ? 'N' : 'S'} ${Math.abs(lon).toFixed(0)}°${lon >= 0 ? 'E' : 'W'}`
  return (
    <section className="card where">
      <h2>Where to look · {frameLabel}</h2>
      {!s ? (
        <p className="meta">Loading…</p>
      ) : s.spots.length === 0 ? (
        <p className="verdict v-not-visible">No predicted aurora in darkness</p>
      ) : (
        <>
          <p className={`verdict ${s.visible ? 'v-high' : 'v-not-visible'}`}>
            {s.visible ? 'Visible to the naked eye' : 'Too faint for the naked eye anywhere'}
          </p>
          <ol className="spots">
            {s.spots.map((p) => (
              <li key={`${p.lat},${p.lon}`}>
                <strong>{ll(p.lat, p.lon)}</strong> · ~{kR(p.r)} <ColorChip rgb={p.rgb} red={p.red} />
                {p.r < VISIBLE_5577_R && p.rHi >= VISIBLE_5577_R && ' (up to ' + kR(p.rHi) + ')'}
                <br />
                <span className="meta">
                  {Math.round(p.place.distanceKm)} km {p.place.direction} of {p.place.name}
                </span>
              </li>
            ))}
          </ol>
          {!s.visible && (
            <p className="meta">
              Naked eye needs ~{VISIBLE_5577_R / 1000} kR. {s.possibleAtUpper ? 'Possible at the top of the 90% interval; ' : ''}
              long camera exposures may still show it.
            </p>
          )}
        </>
      )}
      {s?.sunlit && (
        <p className="meta">
          Brighter aurora (~{kR(s.sunlit.r)}) is on the sunlit side ({s.sunlit.hemisphere === 'N' ? 'north' : 'south'}), where it can't be
          seen.
        </p>
      )}
      <p className="meta fine">
        Brightness and colors are a <strong>physics-derived estimate</strong> from predicted electron flux and energy; no dataset of real
        aurora colors exists to check them.
      </p>
    </section>
  )
}

// brightness bar goes from 10 R to 30 kR on a log scale
const METER_MIN_R = 10
const METER_MAX_R = 30_000
// where r sits on the bar (0-1)
const meterPos = (r: number) =>
  Math.min(1, Math.max(0, Math.log10(r / METER_MIN_R) / Math.log10(METER_MAX_R / METER_MIN_R)))

/** rayleigh as "450 R" or "2.3 kR" */
function fmtR(r: number): string {
  return r >= 1000 ? `${(r / 1000).toFixed(1)} kR` : `${Math.round(r)} R`
}

/** the big title + line under it for the observer box, and which color style to use */
function observerHeadline(a: ObserverAnswer): { title: string; sub: string; tone: string } {
  if (a.darkness === 'daylight') return { title: 'Not visible', sub: 'The sun is up here', tone: 'off' }
  if (a.verdict !== 'not visible') {
    const where = a.verdict === 'overhead' ? 'overhead' : a.verdict === 'high' ? 'high in the sky' : 'low on the horizon'
    return {
      title: 'Likely visible',
      sub: `Look ${a.direction ?? ''}, ${where} (${a.elevationDeg!.toFixed(0)}° up)`,
      tone: a.verdict === 'low on horizon' ? 'low' : 'yes',
    }
  }
  if (a.inView) return { title: 'Camera only', sub: `Too faint for the eye; aim ${a.inView.direction}, ${a.inView.el.toFixed(0)}° up`, tone: 'faint' }
  return { title: 'Not visible', sub: 'No predicted aurora above the horizon', tone: 'off' }
}

/** observer box: can you see it from where you clicked */
export function ObserverPanel({ a }: { a: ObserverAnswer | null }) {
  if (!a) {
    return (
      <section className="card observer-card">
        <h2>Observer</h2>
        <p className="obs-empty">
          <span className="obs-pin" aria-hidden="true">◎</span>
          Click anywhere on the globe to check whether aurora is likely visible there.
        </p>
      </section>
    )
  }
  const h = observerHeadline(a)
  const r = a.darkness === 'daylight' ? null : (a.brightestR ?? a.inView?.r ?? null)
  const red = a.swatchRed ?? false
  const sw = a.swatch && a.darkness !== 'daylight' ? cssRgb(a.swatch) : null
  return (
    <section className={`card observer-card tone-${h.tone}`} key={`${a.lat},${a.lon}`}>
      <h2>Observer</h2>
      <div className="obs-hero">
        <div
          className={`obs-swatch${sw ? '' : ' none'}`}
          style={sw ? { background: sw, boxShadow: `0 0 18px 2px ${sw}` } : undefined}
          aria-hidden="true"
        />
        <div>
          <div className="obs-title">{h.title}</div>
          <div className="obs-sub">{h.sub}</div>
          {a.swatch && a.darkness !== 'daylight' && (
            <div className="obs-color">
              <ColorChip rgb={a.swatch} red={red} big />
            </div>
          )}
        </div>
      </div>

      {r !== null && (
        <div className="obs-meter" title="Predicted brightness of the brightest aurora in view (eye-weighted)">
          <div className="obs-meter-bar">
            <div className="obs-meter-fill" style={{ width: `${meterPos(r) * 100}%`, background: sw ?? undefined }} />
            <div className="obs-meter-mark" style={{ left: `${meterPos(VISIBLE_5577_R) * 100}%` }} />
          </div>
          <div className="obs-meter-labels">
            <span>camera only</span>
            <span>naked eye ({fmtR(VISIBLE_5577_R)})</span>
          </div>
          <div className="obs-meter-value">
            Brightest in view ~{fmtR(r)}
          </div>
        </div>
      )}

      <p className="obs-loc">
        {Math.abs(a.lat).toFixed(1)}°{a.lat >= 0 ? 'N' : 'S'}, {Math.abs(a.lon).toFixed(1)}°{a.lon >= 0 ? 'E' : 'W'} · sun{' '}
        {a.sunElevDeg.toFixed(0)}° ({a.darkness})
      </p>
      <p className="meta">{a.colorNote}</p>
      <p className="meta fine">Brightness and color are physics-derived estimates from the predicted electron flux; there is no ground truth.</p>
    </section>
  )
}

/** the chatbot box */
export function ChatPanel({ source }: { source: DataSource }) {
  const [turns, setTurns] = useState<(ChatTurn & { reply?: ChatReply; error?: string })[]>([])
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  // sends the message and adds the reply (or error) to the chat
  const send = async (e: FormEvent) => {
    e.preventDefault()
    const msg = text.trim()
    if (!msg || !source.chat || busy) return
    const history: ChatTurn[] = turns.map(({ role, content }) => ({ role, content }))
    setTurns((t) => [...t, { role: 'user', content: msg }])
    setText('')
    setBusy(true)
    try {
      const r = await source.chat(msg, history)
      setTurns((t) => [...t, { role: 'assistant', content: r.answer, reply: r }])
    } catch (err) {
      setTurns((t) => [...t, { role: 'assistant', content: '', error: String(err instanceof Error ? err.message : err) }])
    } finally {
      setBusy(false)
    }
  }
  return (
    <section className="card">
      <h2>Ask about space weather</h2>
      <div className="chat-log" aria-live="polite">
        {!source.chat && <p className="meta">Chat needs the live API (not available with mock data).</p>}
        {source.chat && turns.length === 0 && (
          <p className="meta">Answers cite SWPC, DONKI and this project's reports, and can look up the live forecast and similar past storms.</p>
        )}
        {turns.map((t, i) => (
          <div key={i} className={`msg ${t.role}`}>
            {t.error ? <p className="error-inline">{t.error}</p> : <p>{t.content}</p>}
            {t.reply && (t.reply.citations.length > 0 || t.reply.toolCalls.length > 0) && (
              <p className="meta">
                {t.reply.toolCalls.map((c) => `tool: ${c.name}${c.ok ? '' : ' (failed)'}`).join(' · ')}
                {t.reply.toolCalls.length > 0 && t.reply.citations.length > 0 && ' · '}
                {t.reply.citations.map((c, j) => (
                  <span key={c.n}>
                    {j > 0 && ', '}[{c.n}]{' '}
                    {c.url.startsWith('http') ? (
                      <a href={c.url} target="_blank" rel="noreferrer">
                        {c.title}
                      </a>
                    ) : (
                      c.title
                    )}
                  </span>
                ))}
              </p>
            )}
          </div>
        ))}
        {busy && (
          <p className="meta">
            {source.prepareChat && turns.filter((t) => t.role === 'user').length === 1
              ? 'Searching… (the first question loads a ~25 MB search model)'
              : 'Thinking…'}
          </p>
        )}
      </div>
      <form className="chat-input" onSubmit={send}>
        <input
          value={text}
          onChange={(e) => setText(e.target.value)}
          onFocus={() => source.prepareChat?.()}
          disabled={!source.chat || busy}
          maxLength={2000}
          placeholder={source.chat ? 'e.g. Can I see the aurora in Oslo tonight?' : 'Chat not available'}
          aria-label="Chat message"
        />
        <button disabled={!source.chat || busy || !text.trim()}>Send</button>
      </form>
    </section>
  )
}
