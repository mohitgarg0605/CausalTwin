import { Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Event, fmt, LABEL, Row, Verification } from '../api'

const SHOWN = ['p99_latency_ms', 'error_rate', 'api_cpu', 'db_latency_ms']

export default function Telemetry({ rows, events, slo, ver }: {
  rows: Row[]; events: Event[]; slo: Record<string, number>; ver: Verification | null
}) {
  const view = rows.slice(-150)
  const first = view[0]?.t ?? 0
  const marks = events.filter(e => e.t >= first)
  return (
    <div className="scroll">
      {SHOWN.map(k => {
        const data = view.map(r => {
          const i = ver ? r.t - ver.t0 : -1
          return { t: r.t, v: r[k], pred: ver?.predicted[k]?.p50[i] }
        })
        return (
          <div key={k}>
            <div className="chart-title"><span>{LABEL[k]}</span><b>{fmt(k, view[view.length - 1]?.[k])}</b></div>
            <ResponsiveContainer width="100%" height={110}>
              <LineChart data={data} margin={{ top: 4, right: 6, bottom: 0, left: 0 }}>
                <XAxis dataKey="t" type="number" domain={['dataMin', 'dataMax']} hide />
                <YAxis width={52} tick={{ fontSize: 11, fill: 'var(--muted)' }} tickFormatter={x => fmt(k, x).split(' ')[0]} />
                <Tooltip formatter={(x: number, n: string) => [fmt(k, x), n === 'v' ? 'Actual' : 'Twin predicted']} labelFormatter={t => `tick ${t}`}
                  contentStyle={{ background: 'var(--panel)', border: '1px solid var(--line)' }} />
                {slo[k] !== undefined && <ReferenceLine y={slo[k]} stroke="var(--bad)" strokeDasharray="4 3" ifOverflow="extendDomain" />}
                {marks.map((e, i) => <ReferenceLine key={i} x={e.t} stroke="var(--warn)" strokeOpacity={0.5} />)}
                <Line dataKey="v" stroke="var(--accent)" dot={false} strokeWidth={1.8} isAnimationActive={false} />
                <Line dataKey="pred" stroke="var(--ok)" strokeDasharray="5 3" dot={false} strokeWidth={2} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )
      })}
      <div className="legend">
        <span><i style={{ color: 'var(--accent)' }} />Actual</span>
        <span><i style={{ color: 'var(--ok)', borderTopStyle: 'dashed' }} />Twin predicted</span>
        <span><i style={{ color: 'var(--bad)', borderTopStyle: 'dashed' }} />Limit</span>
        <span><i style={{ color: 'var(--warn)' }} />Change event</span>
      </div>
      <h3 style={{ marginTop: 14 }}>Recent changes</h3>
      <table className="t"><tbody>
        {marks.slice(-6).reverse().map((e, i) => (
          <tr key={i}><td className="mono">{e.t}</td><td>{e.type.replace(/_/g, ' ')}</td><td className="muted">{e.detail}</td></tr>
        ))}
      </tbody></table>
    </div>
  )
}
