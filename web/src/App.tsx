import { useEffect, useMemo, useState } from 'react'
import Globe from './components/Globe'
import { ChatPanel, ColorPanel, ConditionsPanel, ForecastPanel, ObserverPanel } from './components/Panels'
import { type ColorLut, type Rendering, loadLut } from './lib/colorLut'
import { observe } from './lib/observer'
import type { Conditions, DataSource, KpForecastPoint, OvalGrid } from './lib/types'
import { MockSource } from './mock/mockSource'
import './App.css'

const source: DataSource = new MockSource()

export default function App() {
  const [lut, setLut] = useState<ColorLut | null>(null)
  const [cond, setCond] = useState<Conditions | null>(null)
  const [kp, setKp] = useState<KpForecastPoint[]>([])
  const [horizon, setHorizon] = useState(0)
  const [oval, setOval] = useState<OvalGrid | null>(null)
  const [rendering, setRendering] = useState<Rendering>('camera')
  const [observer, setObserver] = useState<{ lat: number; lon: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [panelOpen, setPanelOpen] = useState(true)

  useEffect(() => {
    loadLut().then(setLut).catch((e) => setError(String(e)))
    source.conditions().then(setCond).catch((e) => setError(String(e)))
    source.kpForecast().then(setKp).catch((e) => setError(String(e)))
  }, [])

  useEffect(() => {
    let alive = true
    source
      .oval(horizon)
      .then((o) => alive && setOval(o))
      .catch((e) => setError(String(e)))
    return () => {
      alive = false
    }
  }, [horizon])

  const time = useMemo(() => (oval ? new Date(oval.time) : new Date()), [oval])
  const answer = useMemo(
    () => (observer && oval && lut ? observe(observer.lat, observer.lon, time, oval, lut) : null),
    [observer, oval, lut, time],
  )

  return (
    <div className="app">
      <header className="topbar">
        <h1>Aurora Forecast</h1>
        {source.isMock && (
          <span className="badge mock" title={source.name}>
            MOCK DATA<span className="long">, not a forecast</span>
          </span>
        )}
        <button className="toggle" onClick={() => setPanelOpen((o) => !o)} aria-expanded={panelOpen}>
          {panelOpen ? 'Hide panel' : 'Show panel'}
        </button>
      </header>
      <main className="globe-wrap">
        <Globe time={time} oval={oval} lut={lut} rendering={rendering} observer={observer} onPick={(lat, lon) => setObserver({ lat, lon })} />
        <div className="legend">
          <span className="sw solid" /> aurora edge (expected)
          <span className="sw dashed" /> uncertainty band
          <span className="sw twl" /> sun at −12° (dark beyond)
          <span className="sw dot" /> observer
        </div>
        {error && <div className="error">{error}</div>}
      </main>
      {panelOpen && (
        <aside className="panel">
          <ForecastPanel pts={kp} horizon={horizon} setHorizon={setHorizon} time={time} />
          <ObserverPanel a={answer} />
          <ConditionsPanel c={cond} />
          <ColorPanel rendering={rendering} setRendering={setRendering} />
          <ChatPanel />
        </aside>
      )}
    </div>
  )
}
