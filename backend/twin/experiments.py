"""Canary experiments: turning correlation into verified causation.

Observational telemetry can't settle which knobs actually work: the
autoscaler hides the replicas -> cpu link (raw correlation ~0.03), config
levers barely move, and step changes correlate with any slow trend.

So the twin intervenes. On a canary cell (a fork of the live system, as a
canary deployment would be), each lever is set to randomised values in a
switchback design. Randomisation breaks every confounder, so:

1. Effect test: did metric M respond to lever L? (regression on the randomised
   dose, adjusted for traffic, with whole arms as the unit of analysis.)
2. Re-discovery on telemetry + experiment data gives levers real variance, so
   their links become identifiable; only links the effect test confirms are kept.
3. Direction of a metric-to-metric link is only inferred (right about half the
   time when checked one by one), so it is labelled "oriented", never "verified".
   It stays because diagnosis is measurably better with it: 87% vs 65-72% right
   first guess without (108 development incidents, two independent histories).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .discovery import CausalGraph, Discoverer, Edge
from .system import LEVERS, METRICS, System


# Safe test ranges: scaling resources up is safe, starving them is not, so
# arms span from a little below the default up to the lever's ceiling. This is
# also what gives the twin evidence (trees can't extrapolate past what they saw).
SAFE_LEVELS = {
    "replicas": [5, 8, 11, 15, 20],
    "cache_size_gb": [3.0, 5.0, 8.0, 12.0, 16.0],
    "db_pool_size": [24, 40, 60, 90, 120],
    "retry_limit": [0, 1, 2, 3],
    "workers": [6, 10, 14, 19, 24],
}


def run_canary(live: System, levers: list[str] | None = None, rounds: int = 2,
               arm_ticks: int = 12, seed: int = 0) -> tuple[pd.DataFrame, list[dict]]:
    """Switchback experiment on a fork of the live system: every lever visits
    each of its safe levels in random order, `rounds` times. Returns telemetry
    and a log of every arm (lever, value, tick range)."""
    canary = live.fork()
    canary.rng = np.random.default_rng(seed)
    rng = np.random.default_rng(seed + 1)
    levers = levers or list(LEVERS)
    rows, log = [], []
    for _ in range(rounds):
        for lever in rng.permutation(levers):
            for value in rng.permutation(SAFE_LEVELS[lever]):
                canary.overrides = {lever: float(value)}
                start = canary.t
                rows.extend(canary.step(background=False) for _ in range(arm_ticks))
                log.append({"lever": lever, "value": value, "start": start, "end": canary.t})
        canary.overrides = {}
    return pd.DataFrame(rows), log


def lever_effects(df: pd.DataFrame, log: list[dict], burn_in: int = 3) -> dict[str, dict[str, dict]]:
    """Total effect of each lever on each metric from the randomised arms.
    Returns {lever: {metric: {"effect": change per unit of log(1 + lever), "t": t-stat, "p": p}}}."""
    out: dict[str, dict[str, dict]] = {}
    t_index = df["t"].to_numpy()
    for lever in {a["lever"] for a in log}:
        arms = [a for a in log if a["lever"] == lever]
        mask = np.zeros(len(df), bool)
        for a in arms:
            mask |= (t_index >= a["start"] + burn_in) & (t_index < a["end"])
        sub = df[mask]
        # arm means as the unit of analysis: robust to autocorrelation within an arm
        groups = [sub[(sub.t >= a["start"] + burn_in) & (sub.t < a["end"])] for a in arms]
        x = np.array([a["value"] for a in arms], float)
        traffic = np.log(np.array([g["traffic_rps"].mean() for g in groups]))
        res = {}
        for m in METRICS:
            if m == "traffic_rps":
                continue
            y = np.array([g[m].mean() for g in groups])
            y = np.log(y + 1e-3) if m not in ("api_cpu", "cache_hit", "error_rate") else y
            # log-dose response, adjusted for the traffic each arm happened to get
            A = np.column_stack([np.log1p(x), traffic, np.ones(len(x))])
            df_ = len(x) - A.shape[1]
            if np.ptp(x) == 0 or df_ < 2:
                continue
            coef = np.linalg.lstsq(A, y, rcond=None)[0]
            r_ = y - A @ coef
            se = np.sqrt(r_ @ r_ / df_ * np.linalg.pinv(A.T @ A)[0, 0]) + 1e-12
            tstat = coef[0] / se
            res[m] = {"effect": float(coef[0]), "t": float(tstat), "p": float(2 * student_t.sf(abs(tstat), df_))}
        out[lever] = res
    return out


def affected(effects: dict, alpha: float = 0.01) -> dict[str, set[str]]:
    return {L: {m for m, r in ms.items() if r["p"] < alpha} for L, ms in effects.items()}


def verify(graph: CausalGraph, discoverer: Discoverer, observational: pd.DataFrame,
           interventional: pd.DataFrame, log: list[dict]) -> tuple[CausalGraph, dict]:
    """Re-discover on telemetry + experiment data, then let the randomised
    experiment settle what it can. `graph` is what was known before.

    verified  lever moved, metric moved. Proof.
    oriented  a working assumption, NOT proof: some lever strongly moved one end
              of an undirected link and left the other flat.
    refuted   lever link seen in data only, no sign of it in the experiment.
              A link proven earlier is never erased by a later weak result
              (retry_limit does nothing while there is nothing to retry)."""
    pooled = discoverer.fit(pd.concat([observational, interventional], ignore_index=True))
    raw = lever_effects(interventional, log)
    effects = affected(raw)
    strong = {L: {m for m, r in ms.items() if r["p"] < 1e-3} for L, ms in raw.items()}
    flat = {L: {m for m, r in ms.items() if r["p"] > 0.3} for L, ms in raw.items()}
    pval = lambda e: raw[e.src].get(e.dst, {}).get("p", 1.0)
    report = {"verified": [], "refuted": [], "oriented": [], "added": [], "effects": effects}
    edges: list[Edge] = []
    for e in pooled.edges:
        if e.src in effects:
            if pval(e) > 0.1:
                report["refuted"].append(e.key())
                continue
            if e.dst in effects[e.src]:
                e.status = "verified"
                report["verified"].append(e.key())
        elif not e.directed:
            a_only = any(e.src in strong[L] and e.dst in flat[L] for L in raw)
            b_only = any(e.dst in strong[L] and e.src in flat[L] for L in raw)
            if a_only != b_only:
                if a_only:
                    e.src, e.dst = e.dst, e.src
                e.directed, e.status = True, "oriented"
                report["oriented"].append(e.key())
        edges.append(e)
    have = {e.key() for e in edges}
    for e in graph.edges:
        if e.src not in effects or e.key() in have:
            continue
        if e.status == "verified" or pval(e) <= 0.1:
            edges.append(replace(e, status="verified" if e.status == "verified" or e.dst in effects[e.src] else e.status))
        else:
            report["refuted"].append(e.key())
    proven = {e.key() for e in edges if e.status == "verified"}
    report["refuted"] = sorted(set(report["refuted"]) - proven)
    report["added"] = sorted({e.key() for e in edges} - {e.key() for e in graph.edges})
    return CausalGraph(graph.variables, edges, pooled.memory), report
