export type Row = Record<string, number>
export type Event = { t: number; type: string; detail: string; source: string }
export type Band = { p05: number[]; p50: number[]; p95: number[] }
export type Bands = Record<string, Band>

export type State = {
  t: number; rows: Row[]; events: Event[]; levers: Record<string, number>
  slo: Record<string, number>; breached: boolean; incident_active: boolean
  busy: string | null; version: number
  last_action: { seq: number; kind: 'inject' | 'reset' | 'apply'; by: string } | null
}
export type GraphEdge = {
  src: string; dst: string; lag: number; strength: number; directed: boolean
  confidence: number; status: 'observational' | 'verified' | 'refuted'
}
export type GraphView = {
  version: number; variables: string[]; levers: string[]; kpis: string[]; memory: string[]
  edges: GraphEdge[]
  versions: { version: number; note: string; t: number; n_edges: number; n_verified: number; score: Record<string, number> }[]
  observational_score: Record<string, number>
}
export type Suspect = {
  variable: string; explained: number; z: number; is_root: boolean; kind: string
  path: string[]; trigger: Event | null
}
export type Challenge = {
  id: number; fault: string; t: number; blind: boolean; diagnosis: string | null
  correct: boolean | null; diagnosed_after_s?: number; fault_desc: string | null
}
export type Diagnosis = {
  onset: number; onset_t: number; severity: number; ranking: Suspect[]
  broken: Record<string, number>; correlated_but_innocent: string[]; challenge?: Challenge
}
export type Summary = {
  failure_probability: number; severity?: number
  p99_latency_ms: { mean: number; p05: number; p95: number }
  error_rate: { mean: number; p05: number; p95: number }
}
export type Candidate = Summary & {
  do: Record<string, number>; levers: string[]; cost: number; label: string; trigger?: Event
}
export type Recommendation = {
  status: 'meets_target' | 'best_effort' | 'healthy' | 'low_trust'
  target_failure_probability: number; baseline: Summary; recommendation: Candidate
  alternatives: Candidate[]; negligible_levers: string[]
  root_causes: Record<string, { z?: number; explained?: number; capacity?: { input: string; factor: number } }>
  explanation: string
}
export type WhatIf = {
  horizon: number; t0: number
  baseline: { summary: Summary; bands: Bands }; intervention: { summary: Summary; bands: Bands }
  evidence: Record<string, { range: [number, number]; inside: boolean }>
}
export type Verification = {
  id: number; t0: number; do: Record<string, number>; rollback: Event | null
  predicted: Bands; actual: Record<string, number[]>; done: boolean
  grade?: Record<string, { pred_settled: number; actual_settled: number }> & { slo_restored: boolean }
  track_record: { n: number; slo_restored?: number }
}
export type Replay = {
  t: number[]; onset_t: number; repaired: string[]
  actual: Record<string, number[]>; counterfactual: Record<string, number[]>
}
export type Meta = { faults: Record<string, string>; levers: Record<string, [number, number]>; tick_seconds: number }

const TIMEOUT_MS = 90_000  // the slowest request (fix search under load) takes well under this

async function call<T>(path: string, body?: unknown): Promise<T> {
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS)  // never leave a spinner running forever
  try {
    const r = await fetch(`/api/${path}`, body === undefined ? { signal: ctl.signal } : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: ctl.signal,
    })
    if (!r.ok) throw new Error(`the server answered ${r.status}. ${(await r.text()).slice(0, 160)}`)
    return await r.json()
  } catch (e) {
    if (ctl.signal.aborted) throw new Error('the server took too long to answer. Please try again.')
    if (e instanceof TypeError) throw new Error('cannot reach the server. Check your connection and try again.')
    throw e
  } finally { clearTimeout(timer) }
}

// random id for this browser tab, so the page can tell its own actions from other visitors' (shared demo)
export const CLIENT = Math.random().toString(36).slice(2, 12)

export const api = {
  meta: () => call<Meta>('meta'),
  state: (since: number) => call<State>(`state?since=${since}`),
  graph: () => call<GraphView>('graph'),
  inject: (fault: string | null) => call<{ id: number; blind: boolean; fault: string | null }>('inject', { fault, client: CLIENT }),
  reset: () => call('reset', { client: CLIENT }),
  diagnose: () => call<Diagnosis>('diagnose', {}),
  whatif: (d: Record<string, number>) => call<WhatIf>('whatif', { do: d }),
  recommend: () => call<Recommendation>('recommend', {}),
  apply: (d: Record<string, number>, trigger?: Event | null) => call<{ verification_id: number }>('apply', { do: d, trigger, client: CLIENT }),
  verification: () => call<Verification | Record<string, never>>('verification'),
  experiment: () => call<Record<string, unknown>>('experiment', {}),
  replay: () => call<Replay>('replay'),
  scoreboard: () => call<{ challenges: Challenge[]; solved: number; attempted: number }>('scoreboard'),
  benchmark: () => call<Record<string, any>>('benchmark'),
}

export const LABEL: Record<string, string> = {
  traffic_rps: 'Traffic', replicas: 'API replicas', cache_size_gb: 'Cache size', db_pool_size: 'DB pool',
  retry_limit: 'Retry limit', workers: 'Workers', api_cpu: 'API CPU', retry_rps: 'Retries',
  cache_hit: 'Cache hit ratio', db_qps: 'DB load', db_latency_ms: 'DB latency', pool_util: 'Pool usage',
  worker_queue: 'Job queue', p99_latency_ms: 'p99 latency', error_rate: 'Error rate', rollback: 'Rollback',
}
export const UNIT: Record<string, string> = {
  traffic_rps: 'rps', cache_size_gb: 'GB', db_latency_ms: 'ms', p99_latency_ms: 'ms', db_qps: 'qps', retry_rps: 'rps',
}

export function fmt(v: string, x: number | undefined | null): string {
  if (x === undefined || x === null || Number.isNaN(x)) return '–'
  if (v === 'error_rate' || v === 'cache_hit' || v === 'api_cpu' || v === 'pool_util') return `${(x * 100).toFixed(1)}%`
  if (Math.abs(x) >= 100) return `${Math.round(x)}${UNIT[v] ? ' ' + UNIT[v] : ''}`
  return `${+x.toFixed(2)}${UNIT[v] ? ' ' + UNIT[v] : ''}`
}
