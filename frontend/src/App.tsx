import { useCallback, useEffect, useRef, useState } from 'react'
import { api, Candidate, Diagnosis, GraphView, Meta, Recommendation, Row, State, Verification } from './api'
import CausalGraph from './components/CausalGraph'
import { ChallengePanel, DiagnosePanel, FixPanel, LearnPanel, ProofPanel, Run, WhatIfPanel } from './components/Panels'
import Telemetry from './components/Telemetry'

const TABS = ['Diagnose', 'What-if', 'Fix', 'Learn', 'Challenge', 'Proof'] as const
type Tab = typeof TABS[number]
const wait = (ms: number) => new Promise(r => setTimeout(r, ms))

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [state, setState] = useState<State | null>(null)
  const [rows, setRows] = useState<Row[]>([])
  const [graph, setGraph] = useState<GraphView | null>(null)
  const [diag, setDiag] = useState<Diagnosis | null>(null)
  const [rec, setRec] = useState<Recommendation | null>(null)
  const [ver, setVer] = useState<Verification | null>(null)
  const [tab, setTab] = useState<Tab>('Diagnose')
  const [working, setWorking] = useState<string | null>(null)
  const [toast, setToast] = useState<string | null>(null)
  const [demo, setDemo] = useState<string | null>(null)
  const since = useRef(-1)

  useEffect(() => {
    let live = true
    const poll = async () => {
      try {
        const s = await api.state(since.current)
        if (!live) return
        since.current = s.t
        setState(s)
        setRows(old => [...old, ...s.rows].slice(-300))
        const v = await api.verification()
        if (live && 'id' in v) setVer(v as Verification)
        setMeta(m => { if (!m) api.meta().then(setMeta).catch(() => {}); return m })
        setToast(t => t === 'Cannot reach the server' ? null : t)
      } catch { if (live) setToast('Cannot reach the server') }
      if (live) setTimeout(poll, 1000)
    }
    poll()
    return () => { live = false }
  }, [])
  // once the system has recovered, the old diagnosis no longer describes it
  const wasFailing = useRef(false)
  useEffect(() => {
    if (state?.breached) wasFailing.current = true
    else if (wasFailing.current && state && !state.incident_active) { wasFailing.current = false; setDiag(null) }
  }, [state])
  const loadGraph = useCallback(() => { api.graph().then(setGraph).catch(() => {}) }, [])
  useEffect(loadGraph, [state?.version, loadGraph])

  const run: Run = async (name, f) => {
    setWorking(name)
    try { return await f() } catch (e) { setToast(String(e)); setTimeout(() => setToast(null), 5000) } finally { setWorking(null) }
  }
  const diagnose = async () => { const d = await run('Diagnosing', api.diagnose); if (d) setDiag(d); return d }
  const recommend = async () => { const r = await run('Simulating fixes', api.recommend); if (r) setRec(r); return r }
  const apply = (c: Candidate) => run('Applying', () => api.apply(c.do, c.trigger))
  const inject = async (f: string | null) => { setDiag(null); setRec(null); await run('Injecting', () => api.inject(f)) }
  const reset = async () => { setDiag(null); setRec(null); await run('Repairing', api.reset) }

  const guided = async () => {
    try {
      setDemo('Step 1 of 5: starting from a healthy system'); await reset(); await wait(15000)
      setDemo('Step 2 of 5: a bad release goes live'); setTab('Challenge'); await inject('bad_deploy'); await wait(12000)
      setDemo('Step 3 of 5: the twin looks for the cause'); setTab('Diagnose'); await diagnose(); await wait(5000)
      setDemo('Step 4 of 5: it tests fixes in simulation and picks the cheapest that works'); setTab('Fix')
      const r = await recommend(); await wait(3000)
      if (r && r.status !== 'healthy') {
        setDemo('Step 5 of 5: fix applied. The dashed line is the prediction, the solid line is reality')
        await apply(r.recommendation); await wait(45000)
      }
    } finally { setDemo(null) }
  }

  if (!state || !meta || !graph) return <div style={{ padding: 24 }}>{toast ?? 'Starting the twin…'}</div>
  const busy = !!working || !!state.busy
  return (
    <div className="app">
      <header className="top">
        <div className="brand"><h1>CausalTwin</h1><small>Finds why a system is failing, and proves the fix</small></div>
        <span className={`pill ${state.breached ? 'bad' : 'ok'}`} role="status"><span className={`dot ${state.breached ? 'pulse' : ''}`} />{state.breached ? 'Failing' : 'Healthy'}</span>
        <span className="pill">tick {state.t}</span><span className="pill">twin v{state.version}</span>
        {(working || state.busy) && <span className="pill info"><span className="dot pulse" />{working ?? state.busy}</span>}
        {demo && <span className="demo-step" role="status">{demo}</span>}
        <span className="spacer" />
        <button className="btn danger" disabled={!!demo} onClick={() => { setTab('Challenge'); inject(null) }}>Break it</button>
        <button className="btn primary" disabled={!!demo || busy} onClick={guided}>Guided demo</button>
      </header>
      <main className="grid">
        <div className="col"><section className="card fill"><div className="card-head"><h3>Live system</h3></div><Telemetry rows={rows} events={state.events} slo={state.slo} ver={ver} /></section></div>
        <div className="col"><section className="card fill"><div className="card-head"><h3>Cause map</h3></div><CausalGraph graph={graph} last={rows[rows.length - 1]} diag={diag} /></section></div>
        <div className="col right"><section className="card fill">
          <div className="tabs" role="tablist">{TABS.map(t => <button key={t} role="tab" aria-selected={t === tab} className={`tab ${t === tab ? 'on' : ''}`} onClick={() => setTab(t)}>{t}</button>)}</div>
          <div className="scroll">
            {tab === 'Diagnose' && <DiagnosePanel diag={diag} onDiagnose={diagnose} busy={busy} run={run} />}
            {tab === 'What-if' && <WhatIfPanel meta={meta} state={state} run={run} busy={busy} />}
            {tab === 'Fix' && <FixPanel rec={rec} onRecommend={recommend} onApply={apply} ver={ver} busy={busy} />}
            {tab === 'Learn' && <LearnPanel graph={graph} run={run} busy={busy} onDone={loadGraph} />}
            {tab === 'Challenge' && <ChallengePanel meta={meta} onInject={inject} onReset={reset} tick={Math.floor(state.t / 3)} />}
            {tab === 'Proof' && <ProofPanel />}
          </div>
        </section></div>
      </main>
      {toast && <div className="toast" role="alert">{toast}</div>}
    </div>
  )
}
