"""The digital twin: a nonlinear structural causal model over the discovered graph.

Every non-lever variable v gets a mechanism

    v_t = f_v(parents_t, parents_{t-lag}, v_{t-1}, v_{t-2}) + u_v,t

fitted with gradient-boosted trees (so saturation, queueing knees and pool
exhaustion are learnable; a linear twin systematically overshoots them).
Levers are held at their last value unless intervened on.

Three uses, one machinery:
* simulate(do=...)   Monte Carlo rollouts under an intervention -> outcome
                     distribution, failure probability, confidence bands.
                     Uncertainty = bootstrap ensemble (epistemic) + resampled
                     residuals (aleatoric).
* abduce/replay      counterfactuals (Pearl's abduction-action-prediction):
                     recover the noise u that explains what actually happened,
                     change one thing, replay the same world.
* residual z-scores  which mechanism broke (used by root-cause analysis).
"""
from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from . import gpu
from .discovery import CausalGraph

# Calibration: log-space widening per KPI and phase after a change
_CAL = Path(__file__).parent / "calibration.json"
CALIBRATION: dict[str, list[float]] = json.loads(_CAL.read_text()) if _CAL.exists() else {}
CAL_EPS = {"p99_latency_ms": 1.0, "error_rate": 1e-3}


def phase(t: int) -> int:
    return 0 if t < 5 else 1 if t < 15 else 2  # shock, recovery, settled


OWN_LAGS = (1, 2)
PARENT_LAGS = (1,)


class Mechanism:
    """Partially linear mechanism: a log-linear core captures power laws
    (cpu ~ load / replicas) and extrapolates; boosted trees on its residual
    capture the knees (saturation, pool exhaustion, timeouts)."""

    def __init__(self, log_cols: np.ndarray, offsets: np.ndarray, seed: int, tree_cols: np.ndarray,
                 linear_only: bool = False):
        self.log_cols, self.offsets, self.linear_only = log_cols, offsets, linear_only
        # trees see causal parents only; own past lives in the linear core, so the
        # trees can't learn the shortcut "high latency because latency was high"
        self.tree_cols = tree_cols
        self.lin = Ridge(alpha=1.0)
        self.gbm = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
                                                 min_samples_leaf=20, random_state=seed)

    def _lin_features(self, F: np.ndarray) -> np.ndarray:
        G = F.copy()
        G[..., self.log_cols] = np.log(np.maximum(F[..., self.log_cols], 0) + self.offsets)
        return G

    def fit(self, F: np.ndarray, y: np.ndarray) -> "Mechanism":
        G = self._lin_features(F)
        self.lin.fit(G, y)
        if not self.linear_only:
            self.gbm.fit(F[..., self.tree_cols], y - self.lin.predict(G))
        return self

    def predict(self, F: np.ndarray) -> np.ndarray:
        out = self.lin.predict(self._lin_features(F))
        return out if self.linear_only else out + self.gbm.predict(F[..., self.tree_cols])


class Twin:
    def __init__(self, graph: CausalGraph, levers: list[str], kpis: list[str], slo: dict[str, float]):
        self.graph = graph
        self.vars = list(graph.variables)
        self.idx = {v: i for i, v in enumerate(self.vars)}
        self.levers = set(levers)
        self.kpis, self.slo = kpis, slo
        self._structure()

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_gpu"}  # GPU tensors are rebuilt on load

    # --- structure ---------------------------------------------------------
    def _structure(self) -> None:
        """Contemporaneous parents must form a DAG to simulate tick by tick.
        Ambiguous same-tick edges are oriented away from the variable that is
        further (graph distance) from the KPIs; cycles drop their weakest edge."""
        G = nx.Graph()
        G.add_nodes_from(self.vars)
        G.add_edges_from(e.key() for e in self.graph.edges)
        dist = {}
        for v in self.vars:
            ds = [nx.shortest_path_length(G, v, k) for k in self.kpis if nx.has_path(G, v, k)]
            dist[v] = min(ds) if ds else 99

        D = nx.DiGraph()
        D.add_nodes_from(self.vars)
        self.lagged: dict[str, set[tuple[str, int]]] = {v: set() for v in self.vars}
        for e in sorted(self.graph.edges, key=lambda e: -e.strength):
            src, dst = e.src, e.dst
            if not e.directed and (dist[dst], dst) > (dist[src], src):
                src, dst = dst, src
            if dst in self.levers:
                continue  # levers are set by operators/autoscaler, not modelled
            if e.lag == 0:
                D.add_edge(src, dst, w=e.strength)
                if not nx.is_directed_acyclic_graph(D):
                    D.remove_edge(src, dst)
                    self.lagged[dst].add((src, 1))  # keep the information, one tick late
            else:
                self.lagged[dst].add((src, e.lag))
        self.dag = D
        self.order = [v for v in nx.topological_sort(D)]
        self.parents0 = {v: sorted(D.predecessors(v)) for v in self.vars}
        self.max_lag = max([2] + [l for s in self.lagged.values() for _, l in s])

    def _feature_spec(self, v: str) -> list[tuple[str, int]]:
        spec = [(p, 0) for p in self.parents0[v]]
        for p in self.parents0[v]:
            spec += [(p, l) for l in PARENT_LAGS]
        spec += sorted(self.lagged[v])
        if v in self.graph.memory or not spec:  # own past only where discovery found real memory (or nothing else is known)
            spec += [(v, l) for l in OWN_LAGS]
        return list(dict.fromkeys(spec))

    def _features(self, X: np.ndarray, t: np.ndarray | int, spec) -> np.ndarray:
        """X: (..., time, var). Returns features for time index t."""
        return np.stack([X[..., t - lag, self.idx[p]] for p, lag in spec], axis=-1)

    # --- fitting -------------------------------------------------------------
    def fit(self, df: pd.DataFrame, n_models: int = 3, seed: int = 0, kind: str = "hybrid") -> "Twin":
        """kind='linear' builds the baseline a linear SCM twin would be (raw-space
        linear mechanisms, no trees) -- used only for benchmarking."""
        linear = kind == "linear"
        X = df[self.vars].to_numpy(dtype=float)
        T, L = len(X), self.max_lag
        rng = np.random.default_rng(seed)
        self.lo, self.hi = X.min(0), X.max(0)
        self.seen_lo, self.seen_hi = self.lo.copy(), self.hi.copy()
        span = self.hi - self.lo
        self.lo, self.hi = self.lo - 0.25 * span, self.hi + 0.25 * span
        # positive, skewed metrics are modelled in log space: noise in real systems
        # is multiplicative, and additive noise on a feedback loop blows up rollouts
        self.logv = set() if linear else {v for v in self.vars if v not in self.levers and X[:, self.idx[v]].min() >= 0
                     and pd.Series(X[:, self.idx[v]]).skew() > 1.0}
        self.offset = {v: max(np.percentile(X[:, self.idx[v]], 5), 1e-3) for v in self.logv}
        self.models: dict[str, list] = {}
        self.resid: dict[str, list[np.ndarray]] = {}
        self.resid_sd: dict[str, float] = {}
        self.specs = {}
        ts = np.arange(L, T)
        for v in self.vars:
            if v in self.levers:
                continue
            spec = self._feature_spec(v)
            self.specs[v] = spec
            F = self._features(X, ts, spec)
            y = self._fwd(v, X[ts, self.idx[v]])
            pos = [p for p, _ in spec]
            log_cols = np.array([X[:, self.idx[p]].min() >= 0 and not linear for p in pos], dtype=bool)
            offs = np.array([max(np.percentile(X[:, self.idx[p]], 5), 0.05 * np.percentile(X[:, self.idx[p]], 95), 1e-3)
                             for p, c in zip(pos, log_cols) if c])
            ms, rs = [], []
            for k in range(n_models):
                # moving-block bootstrap keeps the temporal structure
                starts = rng.integers(0, len(ts) - 100, size=len(ts) // 100)
                b = np.concatenate([np.arange(s, s + 100) for s in starts])
                tree_cols = np.array([p != v for p in pos]) if any(p != v for p in pos) else np.ones(len(pos), bool)
                m = Mechanism(log_cols, offs, seed + k, tree_cols, linear_only=linear).fit(F[b], y[b])
                ms.append(m)
                r = y - m.predict(F)
                lo, hi = np.percentile(r, [1, 99])
                rs.append(r[(r >= lo) & (r <= hi)])  # rare shocks are faults, not noise
            self.models[v], self.resid[v] = ms, rs
            self.resid_sd[v] = float(np.std(np.concatenate(rs))) + 1e-9
        return self

    def _fwd(self, v: str, x: np.ndarray) -> np.ndarray:
        return np.log(x + self.offset[v]) if v in self.logv else x

    def _inv(self, v: str, z: np.ndarray) -> np.ndarray:
        return np.exp(z) - self.offset[v] if v in self.logv else z

    def evidence_range(self, v: str) -> tuple[float, float]:
        """Values of v the twin has actually seen; outside it, trees can't extrapolate."""
        return float(self.seen_lo[self.idx[v]]), float(self.seen_hi[self.idx[v]])

    def _predict(self, v: str, F: np.ndarray, member: int | None = None) -> np.ndarray:
        ms = self.models[v]
        if member is not None:
            return ms[member].predict(F)
        return np.mean([m.predict(F) for m in ms], axis=0)

    # --- what-if -------------------------------------------------------------
    def detect_onset(self, X: np.ndarray) -> int:
        """Start of the LATEST breach episode (minus a small lead); with no
        breach at all (silent fault), a third of the way in."""
        bad = np.flatnonzero(self.breaching(X))
        bad = bad[bad >= self.max_lag]
        if not len(bad):
            return max(len(X) // 3, self.max_lag)
        start = bad[-1]
        for t in bad[::-1]:
            if start - t > 8:  # 8 healthy ticks in between: an older, separate incident
                break
            start = t
        return max(int(start) - 2, self.max_lag)

    def breaching(self, X: np.ndarray) -> np.ndarray:
        return np.any([X[..., self.idx[k]] > thr for k, thr in self.slo.items()], axis=0)

    def frozen_residuals(self, X: np.ndarray, onset: int) -> np.ndarray:
        """Mechanism noise with each variable's own past held at its pre-incident
        level. Plain abduction lets momentum ("it was high, so it's high")
        absorb a persistent fault after one tick; this keeps it visible."""
        base = X[max(onset - 10, 0):max(onset, 1)].mean(axis=0)
        U = np.full_like(X, np.nan)
        ts = np.arange(self.max_lag, len(X))
        for v in self.models:
            i = self.idx[v]
            F = self._features(X, ts, self.specs[v])
            for c, (p, lag) in enumerate(self.specs[v]):
                if p == v:
                    F[:, c] = np.where(ts - lag >= onset, base[i], F[:, c])
            U[ts, i] = self._fwd(v, X[ts, i]) - self._predict(v, F)
        return U

    def nowcast(self, context: pd.DataFrame, z: float = 3.0) -> dict[str, dict]:
        """Which mechanisms are broken right now, and which of those are root
        causes? Returns {var: {shift, base, z, explained, harmful, root}}.

        broken   = persistent shift in a mechanism's momentum-free noise, judged
                   from the onset (in a full meltdown everything explains
                   everything else; only the onset shows what broke first)
        harmful  = repairing it in a counterfactual replay of this very
                   incident reduces the SLO violation (breakage in the benign
                   direction, e.g. DB idling because traffic stalled, is a symptom)
        root     = harmful, with no harmful upstream cause"""
        X = context[self.vars].to_numpy(dtype=float)
        bad = self.breaching(X)
        if bad.any() and not bad[-8:].any():
            return {}  # that incident is over; don't carry it forward
        onset = self.detect_onset(X)
        if onset >= len(X) - 2:
            return {}
        Uz = self.frozen_residuals(X, onset)
        base = X[max(onset - 10, 0):max(onset, 1)].mean(axis=0)
        out = {}
        for v in self.models:
            m = float(np.median(Uz[onset:, self.idx[v]]))
            if abs(m) > z * self.resid_sd[v]:
                out[v] = {"shift": m, "base": float(base[self.idx[v]]), "z": m / self.resid_sd[v]}
        if not out:
            return out
        sev = self.severity(X[onset:])
        names = list(out)
        worlds = self.replay_many(context, self.abduce(context), [{"repair": {v: 0.0}} for v in names], start=onset)
        for v, W in zip(names, worlds):
            out[v]["explained"] = float(1 - self.severity(W[onset:]) / sev) if sev > 0.05 else 0.0
            out[v]["harmful"] = out[v]["explained"] > 0.05 or sev <= 0.05
        harmful = {v for v in out if out[v]["harmful"]}
        for v in out:
            out[v]["root"] = v in harmful and not (nx.ancestors(self.dag, v) & harmful)
            if out[v]["root"]:
                out[v].update(self._capacity_abduction(v, X, onset, out[v]))
        return out

    def _capacity_abduction(self, v: str, X: np.ndarray, onset: int, info: dict) -> dict:
        """Explain a broken mechanism as lost capacity rather than an offset:
        find the input p and factor k such that v behaves exactly as if p were
        k times its real value ("the DB acts as if it had 3.2x the load").
        Unlike an offset, this lets the twin see that cutting the load cures it."""
        ts = np.arange(max(onset, self.max_lag), len(X))
        spec = self.specs[v]
        F = self._features(X, ts, spec)
        own = [c for c, (p, _) in enumerate(spec) if p == v]
        F[:, own] = info["base"]
        y = self._fwd(v, X[ts, self.idx[v]])
        best = None
        for p in dict.fromkeys(q for q, _ in spec if q != v):
            cols = [c for c, (q, _) in enumerate(spec) if q == p]
            for k in np.geomspace(0.1, 10, 41):
                Fk = F.copy()
                Fk[:, cols] *= k
                err = float(np.median(y - self._predict(v, Fk)))
                cost = abs(err) / self.resid_sd[v] + 0.3 * abs(np.log(k))
                if best is None or cost < best[0]:
                    best = (cost, p, float(k), err)
        if best and abs(best[3]) < abs(info["shift"]) * 0.5 and abs(np.log(best[2])) > 0.1:
            return {"scale": {"input": best[1], "factor": best[2]}, "shift": best[3]}
        return {}

    def roots(self, broken: dict[str, dict]) -> dict[str, dict]:
        """The cause, not the symptoms: downstream 'breakage' is usually hidden
        state (e.g. a request backlog) that heals once the cause is fixed."""
        return {v: d for v, d in broken.items() if d.get("root")}

    def simulate(self, context: pd.DataFrame, horizon: int = 60, do: dict | None = None,
                 n: int = 60, seed: int = 0, shifts: dict | None = None) -> np.ndarray:
        """Monte Carlo rollouts from the end of `context` under do(...).
        Returns array (n, horizon, n_vars)."""
        return self.simulate_many(context, [do or {}], horizon, n, seed, shifts)[0]

    def simulate_many(self, context: pd.DataFrame, dos: list[dict], horizon: int = 60, n: int = 60,
                      seed: int = 0, shifts: dict | None = None) -> np.ndarray:
        """Rollouts for many interventions in one batched pass, with common
        random numbers (every candidate sees the same noise, so differences
        between them are the intervention, not luck). Currently-broken root
        mechanisms (nowcast) stay broken. Returns (len(dos), n, horizon, n_vars)."""
        shifts = self.roots(self.nowcast(context)) if shifts is None else shifts
        # a broken root runs on its causes + persistent fault offset, own past
        # pinned at the pre-incident level (consistent with how it was detected)
        frozen_cols = {v: [c for c, (p, _) in enumerate(self.specs[v]) if p == v] for v in shifts}
        scale_cols = {v: [c for c, (p, _) in enumerate(self.specs[v]) if p == d["scale"]["input"]]
                      for v, d in shifts.items() if d.get("scale")}
        C, L = len(dos), self.max_lag
        R = C * n
        ctx = context[self.vars].to_numpy(dtype=float)[-L:]
        rng = np.random.default_rng(seed)
        K = len(next(iter(self.models.values())))
        member = np.tile(np.arange(n) % K, C)
        pins = {}
        for v in {k for d in dos for k in d}:
            vals = np.repeat([float(d.get(v, np.nan)) for d in dos], n)
            pins[v] = (~np.isnan(vals), vals)
        # draw all noise up front, so the CPU and GPU paths share it exactly
        noise = np.zeros((horizon, len(self.vars), n))
        for t in range(horizon):
            for v in self.order:
                if v not in self.levers:
                    for k in range(K):
                        sel = np.arange(n) % K == k
                        r = self.resid[v][k]
                        noise[t, self.idx[v], sel] = r[rng.integers(0, len(r), sel.sum())]
        noise = np.tile(noise, (1, 1, C))
        if gpu.available():
            if getattr(self, "_gpu", None) is None:
                self._gpu = gpu.GpuTwin(self)
            out = self._gpu.rollout(self, ctx, horizon, member, pins, shifts, frozen_cols, scale_cols, noise)
            return out.reshape(C, n, horizon, len(self.vars))
        X = np.empty((R, L + horizon, len(self.vars)))
        X[:, :L] = ctx
        for t in range(L, L + horizon):
            X[:, t] = X[:, t - 1]  # levers (and anything unmodelled) persist
            for v, (mask, vals) in pins.items():
                X[mask, t, self.idx[v]] = vals[mask]
            for v in self.order:
                if v in self.levers:
                    continue
                F = self._features(X, t, self.specs[v])
                if v in shifts:
                    F[:, frozen_cols[v]] = shifts[v]["base"]
                    if v in scale_cols:
                        F[:, scale_cols[v]] *= shifts[v]["scale"]["factor"]
                out = np.empty(R)
                for k in range(K):
                    sel = member == k
                    out[sel] = self.models[v][k].predict(F[sel])
                out += noise[t - L, self.idx[v]]
                if v in shifts:
                    out += shifts[v]["shift"]
                i = self.idx[v]
                new = np.clip(self._inv(v, out), self.lo[i], self.hi[i])
                if v in pins:
                    new = np.where(pins[v][0], pins[v][1], new)
                X[:, t, i] = new
        return X[:, L:].reshape(C, n, horizon, len(self.vars))

    def band(self, paths: np.ndarray, k: str) -> dict[str, np.ndarray]:
        """90% prediction band per tick, widened by how far real outcomes fell
        outside the raw band in past incidents (conformal, bench/calibrate.py)."""
        x = paths[..., self.idx[k]]
        lo, mid, hi = np.percentile(x, [5, 50, 95], axis=0)
        eps = CAL_EPS.get(k)
        if eps is not None:
            q = np.array([CALIBRATION[k][phase(t)] for t in range(len(mid))]) if CALIBRATION.get(k) else 0.0
            lo, hi = (np.exp(np.log(lo + eps) - q) - eps).clip(0), np.exp(np.log(hi + eps) + q) - eps
            hi = np.minimum(hi, max(self.hi[self.idx[k]], float(hi.min())))
        return {"p05": lo, "p50": mid, "p95": hi}

    def summarize(self, paths: np.ndarray, window: int = 20) -> dict:
        """KPI distribution over the settled tail of the horizon."""
        tail = paths[:, -window:]
        out = {}
        for k in self.kpis:
            per_path = tail[..., self.idx[k]].mean(axis=1)
            out[k] = {"mean": float(per_path.mean()), "p05": float(np.percentile(per_path, 5)),
                      "p95": float(np.percentile(per_path, 95))}
        breach = np.zeros(paths.shape[0], bool)
        for k, thr in self.slo.items():
            breach |= tail[..., self.idx[k]].mean(axis=1) > thr
        out["failure_probability"] = float(breach.mean())
        return out

    # --- counterfactuals ------------------------------------------------------
    def abduce(self, window: pd.DataFrame) -> np.ndarray:
        """Noise u that reproduces the observed window exactly under the
        ensemble-mean mechanisms. Returns (time, var); NaN for levers/context."""
        X = window[self.vars].to_numpy(dtype=float)
        U = np.full_like(X, np.nan)
        ts = np.arange(self.max_lag, len(X))
        for v in self.models:
            F = self._features(X, ts, self.specs[v])
            U[ts, self.idx[v]] = self._fwd(v, X[ts, self.idx[v]]) - self._predict(v, F)
        return U

    def replay(self, window: pd.DataFrame, U: np.ndarray, do: dict | None = None,
               repair: dict | None = None, start: int | None = None) -> np.ndarray:
        """Deterministic counterfactual replay of `window` using abduced noise U.
        do: {var: value} interventions from `start` on.
        repair: {var: noise_value} replaces a mechanism's abduced noise (u := normal)."""
        return self.replay_many(window, U, [{"do": do or {}, "repair": repair or {}}], start)[0]

    def replay_many(self, window: pd.DataFrame, U: np.ndarray, scenarios: list[dict],
                    start: int | None = None) -> np.ndarray:
        """Batched counterfactual replay: one world per scenario, same abduced
        noise. Returns (n_scenarios, time, var)."""
        C = len(scenarios)
        X = np.repeat(window[self.vars].to_numpy(dtype=float)[None], C, axis=0)
        start = self.max_lag if start is None else max(start, self.max_lag)
        for t in range(start, X.shape[1]):
            for c, sc in enumerate(scenarios):
                for v, val in sc.get("do", {}).items():
                    X[c, t, self.idx[v]] = val
            for v in self.order:
                if v in self.levers:
                    continue
                i = self.idx[v]
                u = np.array([sc.get("repair", {}).get(v, U[t, i]) for sc in scenarios])
                pinned = np.array([v in sc.get("do", {}) for sc in scenarios])
                F = self._features(X, t, self.specs[v])
                new = np.clip(self._inv(v, self._predict(v, F) + u), self.lo[i], self.hi[i])
                X[:, t, i] = np.where(pinned, X[:, t, i], new)
        return X

    def severity(self, X: np.ndarray) -> float:
        """How badly a path violates the SLO (0 = healthy). Log-ratio over threshold."""
        s = 0.0
        for k, thr in self.slo.items():
            s += np.maximum(0.0, np.log(np.maximum(X[..., self.idx[k]], 1e-6) / thr)).mean()
        return float(s)
