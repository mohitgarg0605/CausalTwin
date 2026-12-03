import { Background, Controls, Handle, MarkerType, Position, ReactFlow } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Diagnosis, fmt, GraphView, LABEL, Row } from '../api'

const POS: Record<string, [number, number]> = {
  traffic_rps: [0, 0], replicas: [0, 131], retry_limit: [0, 262], cache_size_gb: [0, 393], db_pool_size: [0, 525], workers: [0, 656],
  api_cpu: [168, 70], retry_rps: [168, 227], cache_hit: [168, 393], worker_queue: [168, 656],
  db_qps: [328, 393], db_latency_ms: [328, 227], pool_util: [328, 542],
  p99_latency_ms: [488, 140], error_rate: [488, 350],
}

function TwinNode({ data }: { data: { label: string; value: string; cls: string } }) {
  return (
    <div className={`tnode ${data.cls}`}>
      <Handle type="target" position={Position.Left} style={{ opacity: 0 }} />
      {data.label}<small>{data.value}</small>
      <Handle type="source" position={Position.Right} style={{ opacity: 0 }} />
    </div>
  )
}
const nodeTypes = { twin: TwinNode }

export default function CausalGraph({ graph, last, diag }: { graph: GraphView; last?: Row; diag: Diagnosis | null }) {
  const root = diag?.ranking[0]?.variable
  const nodes = graph.variables.map(v => ({
    id: v, type: 'twin', measured: { width: 104, height: 42 }, width: 104, height: 42, position: { x: POS[v]?.[0] ?? 0, y: POS[v]?.[1] ?? 0 },
    data: {
      label: LABEL[v] ?? v, value: fmt(v, last?.[v]),
      cls: v === root ? 'root' : diag && v in diag.broken ? 'broken' : graph.kpis.includes(v) ? 'kpi' : graph.levers.includes(v) ? 'lever' : '',
    },
  }))
  const edges = graph.edges.map(e => {
    const color = e.status === 'verified' ? 'var(--ok)' : 'var(--faint)'
    return {
      id: `${e.src}-${e.dst}`, source: e.src, target: e.dst,
      style: { stroke: color, strokeWidth: 1 + 2.5 * e.strength, strokeDasharray: e.status === 'verified' ? undefined : '5 4' },
      markerEnd: e.directed ? { type: MarkerType.ArrowClosed, color } : undefined,
    }
  })
  return (
    <>
      <div className="graph-wrap">
        <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.04 }} colorMode="system" nodesDraggable={false} proOptions={{ hideAttribution: false }}>
          <Background /><Controls showInteractive={false} />
        </ReactFlow>
      </div>
      <div className="legend">
        <span><i style={{ color: 'var(--ok)' }} />Effect proven by experiment</span>
        <span><i style={{ color: 'var(--faint)', borderTopStyle: 'dashed' }} />Found in data only</span>
        <span>No arrow: direction unknown</span>
        <span style={{ color: 'var(--bad)' }}>Red: broken</span>
      </div>
    </>
  )
}
