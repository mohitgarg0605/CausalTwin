import { ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import { api, Candidate, CLIENT, fmt, LABEL, Diagnosis, GraphView, Meta, Recommendation, Row, State, Verification } from './api'
import CausalGraph from './components/CausalGraph'
import { ChallengePanel, DiagnosePanel, FixPanel, LearnPanel, ProofPanel, Run, WhatIfPanel } from './components/Panels'
import MetricStrip, { EventLog } from './components/Telemetry'

const TABS = ['Investigate', 'What-if', 'Learn', 'Challenge', 'Proof'] as const
type Tab = typeof TABS[number]
const wait = (ms: number) => new Promise(r => setTimeout(r, ms))

// what the twin is doing while the user waits
const DOING: Record<string, string> = {
  Diagnosing: 'Replaying the incident with each suspect repaired, one at a time',
  'Simulating fixes': 'Testing candidate fixes in simulated futures, including a stress test with 25% more traffic',
  Applying: 'Applying the change to the live system and recording the twin’s prediction',
  Injecting: 'Choosing a hidden fault that will hurt users (right after a repair, the shop first settles for a few seconds)',
  Repairing: 'Clearing faults and restoring the default settings',
  Simulating: 'Running simulated futures with and without your change',
  'Running experiment': 'Changing one setting at a time on a copy of the system',
  Replaying: 'Re-running the incident as if the broken part had stayed healthy',
}

function Working({ name }: { name: string }) {
  const [start] = useState(() => Date.now())
  const [now, setNow] = useState(start)
  useEffect(() => { const id = setInterval(() => setNow(Date.now()), 250); return () => clearInterval(id) }, [])
  const s = Math.floor((now - start) / 1000)
  return (
    <div className="working" role="status" aria-live="polite">
      <span className="spin" />
      <div><b>{name}…</b> <span className="mono faint">{s}s</span>
        <p className="hint">{DOING[name] ?? 'Working on it'}{s >= 8 ? '. Still working: the bigger simulations can take up to half a minute.' : ''}</p></div>
    </div>
  )
}

function Step({ step, n, title, hint, children }: { step: number; n: number; title: string; hint: string; children?: ReactNode }) {
  const st = n === step ? 'now' : n < step ? 'done' : 'later'
  const ref = useRef<HTMLLIElement>(null)
  useEffect(() => {  // bring the active step into view inside the drawer only, never jump the page
    const el = ref.current, body = el?.closest('.drawer-body')
    if (st === 'now' && n > 1 && el && body) body.scrollTo({ top: el.offsetTop - 12, behavior: 'smooth' })
  }, [st, n])
  return (
    <li ref={ref} className={`step ${st}`}>
      <span className="step-dot">{st === 'done' ? '✓' : n}</span>
      <div className="step-body"><h4>{title}</h4>{(st === 'later' || !children) && <p className="hint">{hint}</p>}{children}</div>
    </li>
  )
}

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [state, setState] = useState<State | null>(null)
  const [rows, setRows] = useState<Row[]>([])
  const [graph, setGraph] = useState<GraphView | null>(null)
  const [diag, setDiag] = useState<Diagnosis | null>(null)
  const [rec, setRec] = useState<Recommendation | null>(null)
  const [ver, setVer] = useState<Verification | null>(null)
  const [tab, setTab] = useState<Tab>('Investigate')
  // every request in flight; the newest one is shown. A list, not a flag, so two
  // overlapping requests can't clear each other's indicator
  const [jobs, setJobs] = useState<string[]>([])
  const working = jobs[jobs.length - 1] ?? null
  const [toast, setToast] = useState<string | null>(null)
  const [demo, setDemo] = useState<string | null>(null)
  const since = useRef(-1)
  const seenAction = useRef(-1)  // last shared action this page has accounted for

  useEffect(() => {
    let live = true
    const poll = async () => {
      try {
        const s = await api.state(since.current)
        if (!live) return
        since.current = s.t
        // the demo is shared: say so when someone else changes the shop, or it looks random
        const a = s.last_action
        if (a && a.seq > seenAction.current) {
          if (seenAction.current >= 0 && a.by !== CLIENT) {
            const msg = { inject: 'Another visitor just broke the shop.', reset: 'Another visitor just repaired the shop.',
              apply: 'Another visitor just applied a fix.' }[a.kind] + ' This is a shared live demo.'
            setToast(msg); setTimeout(() => setToast(t => (t === msg ? null : t)), 8000)
          }
          seenAction.current = a.seq
        } else if (!a && seenAction.current < 0) seenAction.current = 0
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

  // remember the button the user just pressed, so it can show a spinner while the server works
  const pressed = useRef<{ el: HTMLButtonElement; at: number } | null>(null)
  useEffect(() => {
    const on = (e: MouseEvent) => {
      const el = (e.target as HTMLElement).closest('button')
      if (el) pressed.current = { el, at: Date.now() }
    }
    document.addEventListener('click', on, true)
    return () => document.removeEventListener('click', on, true)
  }, [])
  const run: Run = async (name, f) => {
    const btn = pressed.current && Date.now() - pressed.current.at < 500 ? pressed.current.el : null
    // a data attribute, not a class: React rewrites className on re-render and would drop it
    btn?.setAttribute('data-loading', '')
    setJobs(j => [...j, name])
    try { return await f() } catch (e) {
      const msg = `${name} failed: ${e instanceof Error ? e.message : String(e)}`
      setToast(msg); setTimeout(() => setToast(t => (t === msg ? null : t)), 6000)
    } finally {
      setJobs(j => { const i = j.lastIndexOf(name); return i < 0 ? j : [...j.slice(0, i), ...j.slice(i + 1)] })
      btn?.removeAttribute('data-loading')
    }
  }
  const diagnose = async () => { const d = await run('Diagnosing', api.diagnose); if (d) setDiag(d); return d }
  const recommend = async () => { const r = await run('Simulating fixes', api.recommend); if (r) setRec(r); return r }
  const apply = (c: Candidate) => run('Applying', () => api.apply(c.do, c.trigger))
  const inject = async (f: string | null) => { setDiag(null); setRec(null); await run('Injecting', () => api.inject(f)) }
  const reset = async () => { setDiag(null); setRec(null); await run('Repairing', api.reset) }

  const guided = async () => {
    try {
      setDemo('Step 1 of 5: starting from a healthy system'); await reset(); await wait(15000)
      setDemo('Step 2 of 5: a bad release goes live'); setTab('Investigate'); await inject('bad_deploy'); await wait(12000)
      setDemo('Step 3 of 5: the twin looks for the cause'); await diagnose(); await wait(5000)
      setDemo('Step 4 of 5: it tests fixes in simulation and picks the cheapest that works'); 
      const r = await recommend(); await wait(3000)
      if (r && r.status !== 'healthy') {
        setDemo('Step 5 of 5: fix applied. The dashed line is the prediction, the solid line is reality')
        await apply(r.recommendation); await wait(45000)
      }
    } finally { setDemo(null) }
  }

  if (!state || !meta || !graph) return <div className="boot"><span className="logo-mark" />{toast ?? 'Starting the twin…'}</div>
  const busy = !!working || !!state.busy
  // a finished check from an earlier incident should not show up in this one
  const freshVer = ver && (!ver.done || (rec && (!diag || ver.t0 >= diag.onset_t))) ? ver : null
  const resolved = !diag && !!rec && !!freshVer?.grade && !state.breached && !state.incident_active
  const step = resolved ? 4 : !state.breached && !state.incident_active && !diag ? 1 : !diag ? 2 : 3
  const now = rows[rows.length - 1]
  const checking = !!ver && !ver.done
  const mood = checking ? 'checking' : resolved ? 'resolved' : diag?.ranking[0] ? 'found' : state.breached ? 'failing' : state.incident_active ? 'brewing' : 'healthy'
  const KICK = { checking: 'Verifying the fix', resolved: 'Incident resolved', found: 'Cause found', failing: 'Incident', brewing: 'Fault active', healthy: 'All systems normal' }
  const headline = {
    checking: <>Fix applied. Watching whether reality follows the twin’s prediction.</>,
    found: <><em>{LABEL[diag?.ranking[0]?.variable ?? ''] ?? ''}</em> is the cause. Now find the cheapest fix.</>,
    failing: <>Pages take <em>{fmt('p99_latency_ms', now?.p99_latency_ms)}</em> and {fmt('error_rate', now?.error_rate)} of requests fail. Why?</>,
    brewing: <>A fault is active, but users are not hurt yet. Some faults build up slowly and take up to a minute. Wait, or ask for an early guess.</>,
    resolved: <>Fixed. The twin predicted p99 <em>{fmt('p99_latency_ms', freshVer?.grade?.p99_latency_ms?.pred_settled)}</em>; reality settled at <em>{fmt('p99_latency_ms', freshVer?.grade?.p99_latency_ms?.actual_settled)}</em>.</>,
    healthy: <>A live online shop and its digital twin. Break the shop, and the twin must find out why.</>,
  }[mood]
  return (
    <div className={`app mood-${mood}`} aria-busy={!!working}>
      {(working || state.busy) && <div className="progress" aria-hidden="true" />}
      <header className="topbar">
        <div className="brand">
          <svg className="logo" viewBox="0 0 32 32" aria-hidden="true"><circle cx="9" cy="10" r="4.5" /><circle cx="23" cy="22" r="4.5" className="hot" /><path d="M12.5 13.5l6.5 5.5" /></svg>
          <h1>CausalTwin</h1>
        </div>
        {/* three states: some faults take up to a minute to reach users, and 'Healthy' would look like nothing happened */}
        <span className={`pill ${state.breached ? 'bad' : state.incident_active ? 'brewing' : 'ok'}`} role="status"
          title={!state.breached && state.incident_active ? 'A fault is active but users are not affected yet' : undefined}>
          <span className="dot" />{state.breached ? 'Failing' : state.incident_active ? 'Fault active' : 'Healthy'}</span>
        {(working || state.busy) && <span className="pill info"><span className="spin" />{working ?? state.busy}</span>}
        <span className="spacer" />
        {demo && <span className="demo-step" role="status">{demo}</span>}
        <button className="btn" disabled={!!demo || busy} onClick={guided}>Guided demo</button>
        <button className="btn primary" disabled={!!demo} onClick={() => { setTab('Investigate'); inject(null) }}>Break it</button>
      </header>

      <MetricStrip rows={rows} events={state.events} slo={state.slo} ver={ver} />

      <main className="main">
        <section className="stage" aria-label="Cause map">
          <div className="stage-head" aria-live="polite">
            <div className={`kicker k-${mood}`}><span className="dot" />{KICK[mood]}</div>
            <p className="headline" key={mood}>{headline}</p>
          </div>
          <CausalGraph graph={graph} last={now} diag={diag} />
          <EventLog events={state.events} />
        </section>

        <aside className="drawer">
          <nav className="seg" role="tablist">{TABS.map(t => <button key={t} role="tab" aria-selected={t === tab} className={t === tab ? 'on' : ''} onClick={() => setTab(t)}>{t}</button>)}</nav>
          {working && <Working key={working} name={working} />}
          <div className="drawer-body fade-in" key={tab}>
            {tab === 'Investigate' && <ol className="story">
              <Step step={step} n={1} title="Break it" hint="Inject a hidden fault. The twin is not told which one.">
                {step === 1 ? <><p className="hint">Inject a hidden fault. The twin is not told which one.</p><div className="row">
                  <button className="btn primary" disabled={!!demo || busy} onClick={() => inject(null)}>Inject a hidden fault</button>
                  <button className="btn ghost" onClick={() => setTab('Challenge')}>Pick one</button>
                </div></> : <p className="hint">{step === 4 ? 'A hidden fault was injected.' : 'A hidden fault is live.'}</p>}
              </Step>
              <Step step={step} n={2} title="Ask why" hint="When the shop turns red, the twin replays the incident to find the cause.">
                {step >= 2 && <DiagnosePanel diag={diag} onDiagnose={diagnose} busy={busy} run={run} />}
              </Step>
              <Step step={step} n={3} title="Fix and check" hint="It tests fixes in simulation, applies the cheapest, then grades its own prediction.">
                {(step >= 3 || checking) && <FixPanel rec={rec} onRecommend={recommend} onApply={apply} ver={freshVer} busy={busy} />}
              </Step>
            </ol>}
            {tab === 'What-if' && <WhatIfPanel meta={meta} state={state} run={run} busy={busy} />}
            {tab === 'Learn' && <LearnPanel graph={graph} run={run} busy={busy} onDone={loadGraph} />}
            {tab === 'Challenge' && <ChallengePanel meta={meta} busy={busy || !!demo} onInject={f => { inject(f); setTab('Investigate') }} onReset={reset} tick={Math.floor(state.t / 3)} />}
            {tab === 'Proof' && <ProofPanel />}
          </div>
          <button className="proof" onClick={() => setTab('Proof')}>
            <span><b>28/29</b> unseen failures fixed first try</span>
            <span><b>Beats BARO</b> on real microservices</span>
            <span className="arrow">→</span>
          </button>
        </aside>
      </main>
      {toast && <div className="toast" role="alert">{toast}</div>}
    </div>
  )
}
