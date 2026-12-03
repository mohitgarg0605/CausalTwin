"""Causal discovery from multivariate telemetry.

A time-lagged constraint-based method in the spirit of PCMCI (Runge et al.
2019), implemented from scratch:

1. Rank-transform every series to normal scores (Gaussian copula), so monotone
   nonlinear mechanisms (queueing curves, saturation) become testable with
   partial correlation.
2. Parent preselection: for each variable Y_t, iteratively drop candidate
   parents X_{t-tau} (tau = 0..tau_max) that are conditionally independent of
   Y_t given the strongest other candidates.
3. Momentary conditional independence (MCI): re-test each surviving link
   conditioning on the parents of BOTH ends. This removes links that only
   exist because both series are autocorrelated.
4. Orientation: lagged links are oriented by time. Same-tick links are
   oriented away from declared exogenous inputs (levers, external load) or by
   a lagged hint; whatever is still ambiguous is left undirected, to be
   settled by intervention (see experiments.py).
5. Stability: repeat on moving-block bootstrap resamples; an edge's
   confidence is the fraction of resamples that recover it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm, rankdata


def normal_scores(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    out = {c: ndtri((rankdata(df[c].to_numpy()) - 0.5) / n) for c in df.columns}
    return pd.DataFrame(out, index=df.index)


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Log for positive skewed series (turns multiplicative mechanisms like
    Little's law into additive ones), standardised; everything else as is."""
    out = {}
    for c in df.columns:
        x = df[c].to_numpy(dtype=float)
        if x.min() >= 0 and pd.Series(x).skew() > 1.0:
            x = np.log(x + max(np.percentile(x, 5), 0.05 * x.std(), 1e-3))
        sd = x.std()
        out[c] = (x - x.mean()) / (sd if sd > 0 else 1.0)
    return pd.DataFrame(out, index=df.index)


def poly2(Z: np.ndarray) -> np.ndarray:
    """Z plus squares and pairwise products: lets the CI test remove
    multiplicative mechanisms (e.g. Little's law: in_use = qps * latency)."""
    k = Z.shape[1]
    extra = [Z[:, a] * Z[:, b] for a in range(k) for b in range(a, k)]
    return np.column_stack([Z] + extra) if extra else Z


def pcorr(y: np.ndarray, x: np.ndarray, Z: np.ndarray | None, nonlinear: bool = False) -> tuple[float, float]:
    """Partial correlation of y and x given Z, with Fisher-z p-value."""
    n = len(y)
    if Z is not None and Z.shape[1]:
        if nonlinear:
            Z = poly2(Z)
        A = np.column_stack([Z, np.ones(n)])
        coef = np.linalg.lstsq(A, np.column_stack([y, x]), rcond=None)[0]
        res = np.column_stack([y, x]) - A @ coef
        ry, rx, k = res[:, 0], res[:, 1], Z.shape[1]
    else:
        ry, rx, k = y - y.mean(), x - x.mean(), 0
    den = np.sqrt((ry @ ry) * (rx @ rx))
    if den < 1e-12:
        return 0.0, 1.0
    r = float(np.clip((ry @ rx) / den, -0.999999, 0.999999))
    z = np.arctanh(r) * np.sqrt(max(n - k - 3, 1))
    return r, float(2 * norm.sf(abs(z)))


@dataclass
class Edge:
    src: str
    dst: str
    lag: int  # smallest lag at which the link was found (0 = same tick)
    strength: float  # |partial correlation| from MCI
    directed: bool = True
    confidence: float = 1.0  # bootstrap stability
    status: str = "observational"  # -> "verified" / "refuted" by experiments

    def key(self) -> tuple[str, str]:
        return (self.src, self.dst)


@dataclass
class CausalGraph:
    variables: list[str]
    edges: list[Edge] = field(default_factory=list)
    memory: set[str] = field(default_factory=set)  # variables with genuine own-lag dynamics (queues, warm-up)

    def parents(self, v: str) -> list[str]:
        return [e.src for e in self.edges if e.dst == v and e.directed]

    def ambiguous(self) -> list[Edge]:
        return [e for e in self.edges if not e.directed]

    def to_dict(self) -> dict:
        return {"variables": self.variables, "edges": [e.__dict__ for e in self.edges]}


class Discoverer:
    def __init__(self, variables: list[str], exogenous: set[str], tau_max: int = 6,
                 alpha_pc: float = 0.01, alpha_mci: float = 0.001, pc_max: int = 10,
                 min_effect: float = 0.05):
        self.vars = list(variables)
        self.exo = set(exogenous)
        self.tau_max, self.alpha_pc, self.alpha_mci, self.pc_max = tau_max, alpha_pc, alpha_mci, pc_max
        self.min_effect = min_effect

    # columns of the lagged design matrix are (var_index, lag)
    def _design(self, df: pd.DataFrame) -> np.ndarray:
        raw = df[self.vars].to_numpy(dtype=float)
        # step-like series (config levers): lag 1 is a copy of lag 0, which would
        # make the two cancel out in every conditional test
        self.slow = {i for i in range(len(self.vars)) if np.mean(raw[1:, i] != raw[:-1, i]) < 0.05}
        X = transform(df[self.vars]).to_numpy()
        T, n = self.tau_max, len(X)
        return np.concatenate([X[T - tau: n - tau] for tau in range(T + 1)], axis=1)

    def _col(self, i: int, tau: int) -> int:
        return tau * len(self.vars) + i

    def _preselect(self, M: np.ndarray, j: int) -> list[tuple[int, int]]:
        V, T = len(self.vars), self.tau_max
        y = M[:, self._col(j, 0)]
        cands = [(i, tau) for tau in range(T + 1) for i in range(V)
                 if not (tau == 0 and i == j)
                 and not (tau == 0 and self.vars[j] in self.exo)  # nothing drives an input within a tick
                 and not (tau > 0 and i in self.slow and i != j)]
        strength = {c: 0.0 for c in cands}
        for p in range(self.pc_max + 1):
            if len(cands) <= p:
                break
            ranked = sorted(cands, key=lambda c: -strength[c])
            keep = []
            for c in ranked:
                Z = [self._col(*d) for d in ranked if d != c][:p]
                r, pv = pcorr(y, M[:, self._col(*c)], M[:, Z] if Z else None)
                if pv <= self.alpha_pc:
                    keep.append(c)
                    strength[c] = min(strength[c], abs(r)) if p else abs(r)
            cands = keep
        return sorted(cands, key=lambda c: -strength[c])

    def _mci(self, M: np.ndarray, pre: dict[int, list]) -> list[tuple[int, int, int, float]]:
        links = []
        for j, parents in pre.items():
            y_col = self._col(j, 0)
            for (i, tau) in parents:
                Zy = [d for d in parents if d != (i, tau)][:8]
                Zx = [(k, s + tau) for (k, s) in pre[i][:3] if s + tau <= self.tau_max
                      and not (k == i and i in self.slow)]  # a lever's own past is a copy of it
                Z = {self._col(*d) for d in Zy + Zx} - {y_col, self._col(i, tau)}
                r, pv = pcorr(M[:, y_col], M[:, self._col(i, tau)], M[:, sorted(Z)] if Z else None, nonlinear=True)
                if pv <= self.alpha_mci and abs(r) >= self.min_effect:
                    links.append((i, j, tau, abs(r)))
        return links

    def _graph(self, links) -> CausalGraph:
        best: dict[tuple[int, int], tuple[int, float]] = {}
        for i, j, tau, r in links:
            if i == j:
                continue  # own lags are memory, not edges
            k = (i, j)
            if k not in best or r > best[k][1]:
                best[k] = (min(tau, best.get(k, (tau, 0))[0]), r)
        lagged = {k for k in best if any(l[0] == k[0] and l[1] == k[1] and l[2] > 0 for l in links)}
        edges, done = [], set()
        for (i, j), (tau, r) in best.items():
            if (i, j) in done:
                continue
            a, b = self.vars[i], self.vars[j]
            rev = best.get((j, i))
            if tau > 0 and (rev is None or rev[0] > 0 or (j, i) not in lagged):
                # time order settles it (a reverse same-tick link is absorbed)
                if rev is not None and rev[0] == 0:
                    done.add((j, i))
                edges.append(Edge(a, b, tau, r))
            elif rev is not None and (j, i) not in done:
                done.add((j, i))
                # same-tick pair: orient by exogeneity, then lagged hint, else ambiguous
                if a in self.exo and b not in self.exo:
                    edges.append(Edge(a, b, 0, max(r, rev[1])))
                elif b in self.exo and a not in self.exo:
                    edges.append(Edge(b, a, 0, max(r, rev[1])))
                elif (i, j) in lagged and (j, i) not in lagged:
                    edges.append(Edge(a, b, 0, max(r, rev[1])))
                elif (j, i) in lagged and (i, j) not in lagged:
                    edges.append(Edge(b, a, 0, max(r, rev[1])))
                else:
                    edges.append(Edge(a, b, 0, max(r, rev[1]), directed=False))
            else:
                directed = a in self.exo or tau > 0
                edges.append(Edge(a, b, tau, r, directed=directed))
            done.add((i, j))
        memory = {self.vars[i] for i, j, tau, r in links if i == j and tau > 0}
        return CausalGraph(self.vars, edges, memory)

    def fit_matrix(self, M: np.ndarray) -> CausalGraph:
        pre = {j: self._preselect(M, j) for j in range(len(self.vars))}
        return self._graph(self._mci(M, pre))

    def fit(self, df: pd.DataFrame) -> CausalGraph:
        return self.fit_matrix(self._design(df))

    def fit_stable(self, df: pd.DataFrame, n_boot: int = 20, block: int = 200,
                   threshold: float = 0.6, seed: int = 0) -> CausalGraph:
        """Stability selection over moving-block bootstrap resamples."""
        M = self._design(df)
        rng = np.random.default_rng(seed)
        n = len(M)
        counts: dict[tuple[str, str], list[Edge]] = {}
        mem: dict[str, int] = {}
        for _ in range(n_boot):
            starts = rng.integers(0, n - block, size=n // block)
            idx = np.concatenate([np.arange(s, s + block) for s in starts])
            g = self.fit_matrix(M[idx])
            for e in g.edges:
                k = e.key() if e.directed else tuple(sorted(e.key()))
                counts.setdefault(k, []).append(e)
            for v in g.memory:
                mem[v] = mem.get(v, 0) + 1
        edges = []
        for k, es in counts.items():
            conf = len(es) / n_boot
            if conf < threshold:
                continue
            directed = sum(e.directed for e in es) > len(es) / 2
            edges.append(Edge(k[0], k[1], int(np.median([e.lag for e in es])),
                              float(np.mean([e.strength for e in es])), directed, round(conf, 2)))
        # if both a->b and b->a survived as directed, keep the more stable one
        by_key = {e.key(): e for e in edges}
        out = []
        for e in edges:
            r = by_key.get((e.dst, e.src))
            if r is not None and r.directed and e.directed and (r.confidence, r.strength) > (e.confidence, e.strength):
                continue
            out.append(e)
        return CausalGraph(self.vars, out, {v for v, c in mem.items() if c / n_boot >= threshold})


def score(graph: CausalGraph, truth: set[tuple[str, str]]) -> dict:
    """Precision/recall/F1 on directed edges plus skeleton (adjacency) F1 and SHD."""
    directed = {e.key() for e in graph.edges if e.directed}
    skel = {frozenset(e.key()) for e in graph.edges}
    t_skel = {frozenset(k) for k in truth}

    def prf(found, true):
        tp = len(found & true)
        p = tp / len(found) if found else 0.0
        r = tp / len(true) if true else 0.0
        return round(p, 3), round(r, 3), round(2 * p * r / (p + r), 3) if p + r else 0.0

    p, r, f1 = prf(directed, truth)
    sp, sr, sf1 = prf(skel, t_skel)
    shd = len(skel ^ t_skel) + sum(1 for e in graph.edges if frozenset(e.key()) in t_skel
                                   and (not e.directed or e.key() not in truth))
    return {"precision": p, "recall": r, "f1": f1, "skeleton_precision": sp,
            "skeleton_recall": sr, "skeleton_f1": sf1, "shd": shd,
            "n_edges": len(graph.edges), "n_ambiguous": len(graph.ambiguous())}
