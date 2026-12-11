// the main page: loads the data every minute and puts the globe and panels together
import { useEffect, useMemo, useState } from 'react'
import Globe from './components/Globe'
import { ChatPanel, ConditionsPanel, ForecastPanel, ObserverPanel, WhereToLookPanel, age } from './components/Panels'
import { ApiSource } from './lib/apiSource'
import { type ColorLut, type Rendering, loadLut } from './lib/colorLut'
import { observe } from './lib/observer'
import { summarize } from './lib/summary'
import type { Conditions, DataSource, Frame, FrameId, KpForecastPoint, OvalGrid } from './lib/types'
import { MockSource } from './mock/mockSource'
import './App.css'

const API_URL: string | undefined = import.meta.env.VITE_API_URL
// static json files from github actions (api/export.py). the chat then searches in the browser
// and calls the site's own /api/chat function (or VITE_CHAT_URL)
const DATA_URL: string | undefined = import.meta.env.VITE_DATA_URL
const CHAT_URL: string | undefined = import.meta.env.VITE_CHAT_URL
const source: DataSource = DATA_URL
  ? new ApiSource(DATA_URL, { staticFiles: true, chatUrl: CHAT_URL })
  : API_URL
    ? new ApiSource(API_URL)
    : new MockSource()
const RENDERING: Rendering = 'camera' // use the camera colors (theres also an eye version)
const REFRESH_MS = 60_000 // new data every minute
const STALE_S = 3600 // show DELAYED if the solar wind is older than an hour

/** the whole app */
export default function App() {
  const [lut, setLut] = useState<ColorLut | null>(null)
  const [cond, setCond] = useState<Conditions | null>(null)
  const [kp, setKp] = useState<KpForecastPoint[]>([])
  const [frames, setFrames] = useState<Frame[]>([])
  const [frame, setFrame] = useState<FrameId>('now')
  const [oval, setOval] = useState<OvalGrid | null>(null)
  const [tick, setTick] = useState(0)
  const [observer, setObserver] = useState<{ lat: number; lon: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [panelOpen, setPanelOpen] = useState(true)

  useEffect(() => {
    loadLut().then(setLut).catch((e) => setError(String(e)))
  }, [])

  useEffect(() => {
    const id = setInterval(() => setTick((t) => t + 1), REFRESH_MS)
    return () => clearInterval(id)
  }, [])

  useEffect(() => {
    let alive = true
    Promise.all([source.conditions(), source.kpForecast(), source.frames()])
      .then(([c, k, f]) => {
        if (!alive) return
        setCond(c)
        setKp(k)
        setFrames(f)
        setError(null)
        if (!f.some((x) => x.id === frame)) setFrame('now')
      })
      .catch((e) => alive && setError(String(e)))
    return () => {
      alive = false
    }
    // only reruns on the timer, frame is just used to fall back to now
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tick])

  useEffect(() => {
    let alive = true
    source
      .oval(frame)
      .then((o) => alive && setOval(o))
      .catch((e) => alive && setError(String(e)))
    return () => {
      alive = false
    }
  }, [frame, tick])

  const time = useMemo(() => (oval ? new Date(oval.time) : new Date()), [oval])
  const answer = useMemo(
    () => (observer && oval && lut ? observe(observer.lat, observer.lon, time, oval, lut) : null),
    [observer, oval, lut, time],
  )
  const summary = useMemo(() => (oval && lut ? summarize(oval, lut, time) : null), [oval, lut, time])
  const frameLabel = useMemo(() => {
    const now = frames.find((f) => f.id === 'now')
    const cur = frames.find((f) => f.id === frame)
    if (frame === 'now' || !now || !cur) return 'now'
    return `+${Math.round((new Date(cur.validAt).getTime() - new Date(now.validAt).getTime()) / 60000)} min`
  }, [frames, frame])

  // solar wind is normally a few min old, if its older something stopped updating
  const stale = (cond?.age.ageSeconds ?? 0) > STALE_S

  return (
    <div className="app">
      <header className="topbar">
        <h1>AuroraCast</h1>
        {source.isMock ? (
          <span className="badge mock" title={source.name}>
            MOCK DATA<span className="long">, not a forecast</span>
          </span>
        ) : (
          <span className={`badge ${stale ? 'stale' : 'live'}`} title={`${source.name}: ${cond?.age.source ?? ''}`}>
            {stale ? 'DELAYED' : 'LIVE'}<span className="long"> · solar wind {age(cond?.age.ageSeconds ?? null)}</span>
          </span>
        )}
        <button className="toggle" onClick={() => setPanelOpen((o) => !o)} aria-expanded={panelOpen}>
          {panelOpen ? 'Hide panel' : 'Show panel'}
        </button>
      </header>
      <main className="globe-wrap">
        <div className="where-wrap">
          <WhereToLookPanel s={summary} frameLabel={frameLabel} />
        </div>
        <Globe time={time} oval={oval} lut={lut} rendering={RENDERING} observer={observer} onPick={(lat, lon) => setObserver({ lat, lon })} />
        <div className="legend" title={oval?.boundaryNote}>
          <span className="sw solid" /> aurora edge (flux ≥ 0.25 mW m⁻²)
          <span className="sw dashed" /> from 90% flux intervals
          <span className="sw twl" /> sun at −12° (dark beyond)
          <span className="sw dot" /> observer
          <span className="legend-note">glow drawn from 0.05 mW m⁻², far fainter than the eye can see</span>
        </div>
        {error && <div className="error">{error}</div>}
      </main>
      {panelOpen && (
        <aside className="panel">
          <div className="where-mobile">
            <WhereToLookPanel s={summary} frameLabel={frameLabel} />
          </div>
          <ObserverPanel a={answer} />
          <ForecastPanel pts={kp} frames={frames} frame={frame} setFrame={setFrame} time={time} />
          <ConditionsPanel c={cond} />
          {(source.chat || source.isMock) && <ChatPanel source={source} />}
        </aside>
      )}
    </div>
  )
}
