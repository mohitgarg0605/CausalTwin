import { Background, BackgroundVariant, Controls, Handle, MarkerType, Position, ReactFlow } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { Diagnosis, fmt, GraphView, LABEL, Row } from '../api'

// columns run cause -> effect, left to right
const POS: Record<string, [number, number]> = {
  traffic_rps: [0, 0], replicas: [0, 100], retry_limit: [0, 200], cache_size_gb: [0, 300], db_pool_size: [0, 400], workers: [0, 500],
  api_cpu: [250, 50], retry_rps: [250, 175], cache_hit: [250, 300], worker_queue: [250, 500],
  db_qps: [500, 300], db_latency_ms: [500, 175], pool_util: [500, 412],
  p99_latency_ms: [760, 110], error_rate: [760, 270],
}

function TwinNode({ data }: { data: { label: string; value: string; cls: string } }) {
  return (
    <div className={`tnode ${data.cls}`}>
      <Handle type="target" position={Position.Left} style={{ opacity: 0 }} />
      <span>{data.label}</span><small>{data.value}</small>
      <Handle type="source" position={Position.Right} style={{ opacity: 0 }} />
    </div>
  )
}
const nodeTypes = { twin: TwinNode }

export default function CausalGraph({ graph, last, diag }: { graph: GraphView; last?: Row; diag: Diagnosis | null }) {
  const root = diag?.ranking[0]?.variable
  const chain = new Set<string>()
  const path = diag?.ranking[0]?.path ?? []
  path.forEach((v, i) => { if (i + 1 < path.length) chain.add(`${v}-${path[i + 1]}`) })
  const nodes = graph.variables.map(v => ({
    id: v, type: 'twin', measured: { width: 140, height: 50 }, width: 140, height: 50, position: { x: POS[v]?.[0] ?? 0, y: POS[v]?.[1] ?? 0 },
    data: {
      label: LABEL[v] ?? v, value: fmt(v, last?.[v]),
      cls: v === root ? 'root' : diag && v in diag.broken ? 'broken' : graph.kpis.includes(v) ? 'kpi' : graph.levers.includes(v) ? 'lever' : '',
    },
  }))
  const edges = graph.edges.map(e => {
    const hot = chain.has(`${e.src}-${e.dst}`)
    const proven = e.status === 'verified'
    const color = hot ? 'var(--bad)' : proven ? 'var(--ok)' : 'var(--edge)'
    return {
      id: `${e.src}-${e.dst}`, source: e.src, target: e.dst, animated: hot, zIndex: hot ? 1 : 0,
      style: {
        stroke: color, strokeWidth: hot ? 2.5 : proven ? 1.4 + 1.2 * e.strength : 1,
        strokeDasharray: hot ? '6 4' : proven ? undefined : '3 4',
        opacity: chain.size && !hot ? 0.18 : proven ? 0.9 : 0.3 + 0.4 * e.strength,
      },
      markerEnd: e.directed ? { type: MarkerType.ArrowClosed, color } : undefined,
    }
  })
  return (
    <div className="graph-wrap">
      <ReactFlow nodes={nodes} edges={edges} nodeTypes={nodeTypes} fitView fitViewOptions={{ padding: 0.08 }} minZoom={0.2} colorMode="system"
        nodesDraggable={false} panOnScroll={false} zoomOnScroll={false} proOptions={{ hideAttribution: true }}>
        <Background variant={BackgroundVariant.Dots} gap={22} size={1} color="var(--grid)" />
        <Controls position="top-right" showInteractive={false} />
      </ReactFlow>
      <div className="map-legend">
        <span><i className="ln ok" />Proven by experiment</span>
        <span><i className="ln dash" />Seen in data only</span>
        {chain.size > 0 && <span className="bad"><i className="ln bad" />Cause chain</span>}
      </div>
    </div>
  )
}
