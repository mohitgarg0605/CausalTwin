import { useEffect, useState } from 'react'
import { Line, LineChart, ReferenceLine, ResponsiveContainer, XAxis, YAxis } from 'recharts'
import { api, Candidate, Challenge, Diagnosis, fmt, GraphView, LABEL, Meta, Recommendation, Replay, State, Verification, WhatIf } from '../api'

const pct = (x: number) => `${Math.round(x * 100)}%`
const KIND: Record<string, string> = { 'lever change': 'setting changed', 'broken mechanism': 'acting abnormally' }
export type Run = <T>(name: string, f: () => Promise<T>) => Promise<T | undefined>

export function DiagnosePanel({ diag, onDiagnose, busy, run }: { diag: Diagnosis | null; onDiagnose: () => void; busy: boolean; run: Run }) {
  const [replay, setReplay] = useState<Replay | null>(null)
  return (
    <div className="stack">
      <div className="row">
        <button className="btn primary" disabled={busy} onClick={onDiagnose}>Why is it failing?</button>
        <button className="btn" disabled={busy || !diag} onClick={async () => setReplay(await run('Replaying', api.replay) ?? null)}>What if it never happened?</button>
      </div>
      {!diag && <p className="muted">The twin replays the incident with one suspect repaired at a time and measures how much of the failure goes away. The biggest share is the cause.</p>}
      {diag && diag.ranking.length > 0 && <div className="faint small">Suspects, most likely first. The % is how much of the failure disappears if that part is fixed.</div>}
      {diag && diag.severity < 0.05 && <div className="callout warn">Users are not affected yet, so this is an early guess. If it gets worse, ask again.</div>}
      {diag && diag.ranking.length === 0 && <div className="callout ok">No broken part found.</div>}
      {diag?.ranking.slice(0, 4).map((s, i) => (
        <div className={`suspect rise ${i === 0 ? "top" : ""}`} key={s.variable} style={{ animationDelay: `${i * 90}ms` }}>
          <span className={`rank ${i === 0 ? 'top' : ''}`}>{i + 1}</span>
          <div>
            <b>{LABEL[s.variable]}</b> <span className="muted">{KIND[s.kind] ?? s.kind}</span>
            <div className="path">{s.path.map(p => LABEL[p]).join(' → ')}</div>
            {i === 0 && s.trigger && <div className="path">Nearest change: <b>{s.trigger.type.replace(/_/g, ' ')}</b> at tick {s.trigger.t}</div>}
            {s.kind === 'lever change'
              ? <div className="path">A setting was changed just before the failure started, so undoing it comes first</div>
              : <div className="bar"><i style={{ width: pct(Math.max(0, s.explained)) }} /></div>}
          </div>
          {s.kind === 'lever change'
            ? <span className="pill warn">recent change</span>
            : <span className="mono" title="Share of the failure that disappears if this part is repaired">{pct(Math.max(0, s.explained))}</span>}
        </div>
      ))}
      {diag && diag.correlated_but_innocent.length > 0 &&
        <div className="callout info pop">Moves with the failure but is <b>not</b> the cause: {diag.correlated_but_innocent.map(v => LABEL[v]).join(', ')}</div>}
      {diag?.challenge && <div className={`callout pop ${diag.challenge.correct ? 'ok' : 'bad'}`}>
        {diag.challenge.correct ? 'Correct.' : 'Wrong.'} The injected fault was: {diag.challenge.fault_desc}</div>}
      {replay && <ReplayChart r={replay} />}
    </div>
  )
}

function ReplayChart({ r }: { r: Replay }) {
  const data = r.t.map((t, i) => ({ t, a: r.actual.p99_latency_ms[i], c: r.counterfactual.p99_latency_ms[i] }))
  if (!r.repaired.length) return <div className="callout">Nothing is broken, so there is nothing to undo.</div>
  return (
    <div>
      <div className="chart-title"><span>p99 latency: what happened (red) vs. with {r.repaired.map(v => LABEL[v]).join(', ')} healthy (green)</span></div>
      <ResponsiveContainer width="100%" height={150}>
        <LineChart data={data}><XAxis dataKey="t" hide /><YAxis width={48} tick={{ fontSize: 11 }} />
          <ReferenceLine y={500} stroke="var(--bad)" strokeDasharray="4 3" />
          <Line dataKey="a" stroke="var(--bad)" dot={false} isAnimationActive={false} />
          <Line dataKey="c" stroke="var(--ok)" dot={false} isAnimationActive={false} /></LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function WhatIfPanel({ meta, state, run, busy }: { meta: Meta; state: State; run: Run; busy: boolean }) {
  const [vals, setVals] = useState<Record<string, number>>({})
  const [res, setRes] = useState<WhatIf | null>(null)
  const changed = Object.fromEntries(Object.entries(vals).filter(([k, v]) => v !== state.levers[k]))
  return (
    <div className="stack">
      <p className="muted">Move a setting and see what the twin predicts, before touching the real system.</p>
      {Object.entries(meta.levers).map(([k, [lo, hi]]) => {
        const v = vals[k] ?? state.levers[k]
        return (
          <label className="slider" key={k}><span>{LABEL[k]}</span>
            <input type="range" min={lo} max={hi} step={k === 'cache_size_gb' ? 0.5 : 1} value={v} onChange={e => setVals({ ...vals, [k]: +e.target.value })} />
            <b className="mono">{fmt(k, v)}</b></label>
        )
      })}
      <div className="row">
        <button className="btn primary" disabled={busy || !Object.keys(changed).length} onClick={async () => setRes(await run('Simulating', () => api.whatif(changed)) ?? null)}>Simulate</button>
        <button className="btn" onClick={() => { setVals({}); setRes(null) }}>Clear</button>
        {!Object.keys(changed).length && <span className="faint">Move a slider first</span>}
      </div>
      {res && <>
        <div className="kpi-pair pop">
          {(['baseline', 'intervention'] as const).map(n => (
            <div className="kpi" key={n}><div className="label">{n === 'baseline' ? 'Do nothing' : 'With your change'}</div>
              <div className="big">{pct(res[n].summary.failure_probability)}</div><div className="label">chance of failure</div>
              <div className="mono">{fmt('p99_latency_ms', res[n].summary.p99_latency_ms.mean)}</div>
              <div className="faint">rough estimate</div></div>
          ))}
        </div>
        {Object.entries(res.evidence).filter(([, e]) => !e.inside).map(([k, e]) =>
          <div className="callout warn" key={k}>{LABEL[k]}: outside what the twin has seen ({fmt(k, e.range[0])} to {fmt(k, e.range[1])}). Don't trust this one.</div>)}
      </>}
    </div>
  )
}

export function FixPanel({ rec, onRecommend, onApply, ver, busy }: {
  rec: Recommendation | null; onRecommend: () => void; onApply: (c: Candidate) => void; ver: Verification | null; busy: boolean
}) {
  const best = rec?.recommendation
  return (
    <div className="stack">
      {!rec && <p className="muted">The twin tries many fixes in simulation, stress-tests them with 25% more traffic, and picks the cheapest one that works.</p>}
      <div className="row"><button className="btn primary" disabled={busy} onClick={onRecommend}>Find the smallest fix</button></div>
      {rec && best && <>
        <div className={`callout pop ${rec.status === 'best_effort' || rec.status === 'low_trust' ? 'warn' : 'ok'}`}>
          <b>{best.label}</b>
          {rec.status !== 'healthy' && rec.status !== 'low_trust' && <div>Chance of failure {pct(rec.baseline.failure_probability)} → <b>{pct(best.failure_probability)}</b></div>}
          <div className="muted">{rec.explanation}</div>
          {rec.status === 'best_effort' && <div>No option reaches the {pct(rec.target_failure_probability)} target. This one helps most.</div>}
        </div>
        {rec.status !== 'healthy' && <button className="btn primary" disabled={busy || (!!ver && !ver.done)} onClick={() => onApply(best)}>
          {ver && !ver.done ? 'Applied. Checking the result…' : 'Apply to the live system'}</button>}
        {rec.negligible_levers.length > 0 && <div className="callout">Would not help: {rec.negligible_levers.map(l => LABEL[l]).join(', ')}</div>}
        {rec.alternatives.length > 0 && <table className="t"><thead><tr><th>Alternative</th><th className="num">Failure</th><th className="num">$/h</th></tr></thead>
          <tbody>{rec.alternatives.map(a => <tr key={a.label}><td>{a.label}</td><td className="num">{pct(a.failure_probability)}</td><td className="num">{a.cost.toFixed(2)}</td></tr>)}</tbody></table>}
      </>}
      {ver && <>
        <h3>Prediction vs. reality</h3>
        {!ver.done && <div className="callout info">Checking: {ver.actual.p99_latency_ms.length} of 40 ticks. The dashed line on the charts is the prediction.</div>}
        {ver.done && ver.grade && <div className={`callout pop ${ver.grade.slo_restored ? 'ok' : 'bad'}`}>
          <b>{ver.grade.slo_restored ? 'System is within its limits' : 'System is still failing'}</b>
          {['p99_latency_ms', 'error_rate'].map(k => <div key={k}>{LABEL[k]}: predicted {fmt(k, ver.grade![k].pred_settled)}, actual {fmt(k, ver.grade![k].actual_settled)}</div>)}
        </div>}
        {ver.track_record.n > 0 && <div className="muted">Track record: {ver.track_record.slo_restored} of {ver.track_record.n} applied changes ended within limits.</div>}
      </>}
    </div>
  )
}

export function LearnPanel({ graph, run, busy, onDone }: { graph: GraphView; run: Run; busy: boolean; onDone: () => void }) {
  const [r, setR] = useState<any>(null)
  const list = (xs: string[][]) => xs.map(([a, b]) => `${LABEL[a]} → ${LABEL[b]}`).join(', ') || 'none'
  return (
    <div className="stack">
      <p className="muted">Data alone shows what moves together. To learn what causes what, the twin changes one setting at a time on a copy of the system.</p>
      <div className="row"><button className="btn primary" disabled={busy} onClick={async () => { setR(await run('Running experiment', api.experiment)); onDone() }}>Run canary experiment</button></div>
      {r && !r.error && <div className="callout info"><div><b>Proven:</b> {list(r.verified)}</div><div><b>No effect seen:</b> {list(r.refuted)}</div></div>}
      {r?.error && <div className="callout warn">{r.error}</div>}
      <h3>Twin versions</h3>
      <table className="t"><thead><tr><th>#</th><th>What changed</th><th className="num">Links</th><th className="num">Proven</th></tr></thead>
        <tbody>{[...graph.versions].reverse().map(v => <tr key={v.version}><td>{v.version}</td><td>{v.note}</td><td className="num">{v.n_edges}</td><td className="num">{v.n_verified}</td></tr>)}</tbody></table>
    </div>
  )
}

export function ChallengePanel({ meta, busy, onInject, onReset, tick }: { meta: Meta; busy: boolean; onInject: (f: string | null) => void; onReset: () => void; tick: number }) {
  const [sb, setSb] = useState<{ challenges: Challenge[]; solved: number; attempted: number } | null>(null)
  useEffect(() => { api.scoreboard().then(setSb).catch(() => {}) }, [tick])
  return (
    <div className="stack">
      <p className="muted">Break the live system. The twin is never told which fault you picked. Pick a fault and you go straight to Investigate: when the shop turns red, press "Why is it failing?"</p>
      <div className="row"><button className="btn danger" disabled={busy} onClick={() => onInject(null)}>Random hidden fault</button><button className="btn" disabled={busy} onClick={onReset}>Repair everything</button></div>
      <div className="stack">{Object.entries(meta.faults).map(([k, d]) => <button key={k} className="btn small" disabled={busy} style={{ textAlign: 'left' }} onClick={() => onInject(k)}>{d}{SILENT.has(k) && <span className="faint"> · silent: users are not affected</span>}</button>)}</div>
      {sb && <><h3>Scoreboard: {sb.solved} of {sb.attempted} correct</h3>
        <table className="t"><tbody>{[...sb.challenges].reverse().map(c => <tr key={c.id}><td>#{c.id}</td><td>{c.fault_desc ?? 'Hidden'}</td>
          <td>{c.diagnosis ? LABEL[c.diagnosis] : '…'}</td><td>{c.correct === null ? '' : c.correct ? '✓' : '✗'}</td></tr>)}</tbody></table></>}
    </div>
  )
}

const SILENT = new Set(['worker_crash'])  // a real fault that never reaches users: the status stays amber

const SYSTEMS: [string, string][] = [['RE2-ob', 'Online Boutique'], ['RE2-ss', 'Sock Shop'], ['RE2-tt', 'Train Ticket']]

function RealSystems({ r }: { r: Record<string, Record<string, { 'AC@1': number; 'Avg@5': number }>> }) {
  const rows = SYSTEMS.filter(([k]) => r[k])
  if (!rows.length) return null
  const methods = Object.keys(r[rows[0][0]])
  return <>
    <h3>Real systems we did not build (RCAEval, 270 unseen failures)</h3>
    <p className="muted">Right service named first. Microservice apps on Kubernetes with real injected faults. Developed on RE1, then run once on RE2.</p>
    <table className="t"><thead><tr><th>Method</th>{rows.map(([, n]) => <th key={n} className="num">{n}</th>)}</tr></thead>
      <tbody>{methods.map(m => <tr key={m} className={m.startsWith('CausalTwin') ? 'win' : ''}><td>{m.replace(' (official scoring)', '').replace(' (sustained shift)', '')}</td>
        {rows.map(([k]) => <td key={k} className="num">{pct(r[k][m]['AC@1'])}</td>)}</tr>)}</tbody></table>
    <p className="faint">BARO is a published method (FSE’24), run with the authors’ scoring. Only root-cause ranking is tested here: recorded data cannot be fixed.</p>
  </>
}

export function ProofPanel() {
  const [b, setB] = useState<any>(null)
  useEffect(() => { api.benchmark().then(setB).catch(() => setB({})) }, [])
  if (!b) return null
  if (!b.root_cause) return <p className="muted">No benchmark results yet.</p>
  const table = (title: string, rows: [string, number][]) => <><h3>{title}</h3><table className="t"><tbody>
    {rows.sort((x, y) => y[1] - x[1]).map(([n, v]) => <tr key={n} className={n.startsWith('CausalTwin') ? 'win' : ''}><td>{n}</td><td className="num">{pct(v)}</td></tr>)}</tbody></table></>
  const by = (o: any, k: string): [string, number][] => Object.entries(o).map(([n, v]: any) => [n, v[k]])
  return (
    <div className="stack">
      <p className="muted">How well the twin does on incidents it was never tuned on, compared with simpler methods.</p>
      {b.real_systems && <RealSystems r={b.real_systems} />}
      {table(`Right cause first (${b.root_cause.n_incidents} incidents)`, by(b.root_cause.summary, 'top1'))}
      {b.what_if && table(`Picked a working fix (${b.what_if.n_scenarios} incidents)`, by(b.what_if.summary, 'picks_working_fix'))}
      {b.closed_loop && table(`Fix cured the live system (${b.closed_loop.n_incidents} incidents)`, Object.entries(b.closed_loop.resolved_rate) as [string, number][])}
      {b.closed_loop && <p className="faint">In the last table only CausalTwin can roll back a change. The other methods choose among setting changes.</p>}
    </div>
  )
}
