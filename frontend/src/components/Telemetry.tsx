import { Area, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Event, fmt, LABEL, Row, Verification } from '../api'

const SHOWN = ['p99_latency_ms', 'error_rate', 'api_cpu', 'db_latency_ms']

export default function MetricStrip({ rows, events, slo, ver }: {
  rows: Row[]; events: Event[]; slo: Record<string, number>; ver: Verification | null
}) {
  const view = rows.slice(-150)
  const first = view[0]?.t ?? 0
  const marks = events.filter(e => e.t >= first)
  return (
    <section className="strip" aria-label="Live metrics">
      {SHOWN.map(k => {
        const data = view.map(r => ({ t: r.t, v: r[k], pred: ver ? ver.predicted[k]?.p50[r.t - ver.t0] : undefined }))
        const last = view[view.length - 1]?.[k]
        const over = slo[k] !== undefined && last !== undefined && last > slo[k]
        const [num, ...unit] = fmt(k, last).split(' ')
        const c = over ? 'var(--bad)' : 'var(--text)'
        return (
          <div key={k} className={`metric ${over ? 'over' : ''}`}>
            <div className="m-top">
              <span>{LABEL[k]}</span>
              {slo[k] !== undefined && <span className="m-limit">{over ? 'over limit' : `limit ${fmt(k, slo[k])}`}</span>}
            </div>
            <div className="m-val" key={over ? 'o' : 'u'}>{num}<small>{unit.join(' ')}</small></div>
            <div className="m-chart">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={data} margin={{ top: 2, right: 0, bottom: 0, left: 0 }}>
                  <defs><linearGradient id={`g-${k}`} x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={c} stopOpacity={0.22} /><stop offset="100%" stopColor={c} stopOpacity={0} />
                  </linearGradient></defs>
                  <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} hide />
                  <YAxis hide domain={[0, 'auto']} />
                  <Tooltip cursor={{ stroke: 'var(--line-2)' }} formatter={(x: number, n: string) => [fmt(k, x), n === 'v' ? 'Actual' : 'Twin predicted']}
                    labelFormatter={t => `tick ${t}`} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line-2)', borderRadius: 8, fontSize: 12 }} />
                  {slo[k] !== undefined && <ReferenceLine y={slo[k]} stroke="var(--bad)" strokeOpacity={0.6} strokeDasharray="3 3" ifOverflow="extendDomain" />}
                  {marks.map((e, i) => <ReferenceLine key={i} x={e.t} stroke="var(--warn)" strokeOpacity={0.22} />)}
                  <Area dataKey="v" stroke={c} fill={`url(#g-${k})`} strokeWidth={1.5} dot={false} isAnimationActive={false} />
                  <Line dataKey="pred" stroke="var(--ok)" strokeDasharray="4 3" dot={false} strokeWidth={2} isAnimationActive={false} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>
        )
      })}
    </section>
  )
}

export function EventLog({ events }: { events: Event[] }) {
  const last = events.slice(-4).reverse()
  if (!last.length) return null
  return (
    <div className="eventlog">
      <div className="kicker">Recent changes</div>
      {last.map((e, i) => (
        <div key={`${e.t}-${i}`} className="ev"><span className="mono">t{e.t}</span><b>{e.type.replace(/_/g, ' ')}</b><span className="faint">{e.detail}</span></div>
      ))}
    </div>
  )
}
