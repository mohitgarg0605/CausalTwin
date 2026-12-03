"""Canary experiments: turning correlation into verified causation.

Observational telemetry can't settle which knobs actually work: the
autoscaler hides the replicas -> cpu link (raw correlation ~0.03), config
levers barely move, and step changes correlate with any slow trend.

So the twin intervenes. On a canary cell (a fork of the live system, as a
canary deployment would be), each lever is set to randomised values in a
switchback design. Randomisation breaks every confounder, so:

1. Effect test: did metric M respond to lever L? (regression of M on the
   randomised L, HAC-free because arms are long and alternate.)
2. Pooled re-discovery: observational + interventional data together give
   levers real variance, so their direct edges become identifiable.
3. Orientation: for an ambiguous same-tick pair A--B, if some lever moves A
   but leaves B untouched, A cannot cause B, so the edge is B -> A.
4. Refutation: an observational edge out of a lever the experiment shows has
   no effect on its target is removed.
"""
from __future__ import annotations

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
    Returns {lever: {metric: {"effect": change per unit, "t": t-stat, "p": p}}}."""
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
        res = {}
        for m in METRICS:
            y = np.array([g[m].mean() for g in groups])
            y = np.log(y + 1e-3) if m not in ("api_cpu", "cache_hit", "error_rate") else y
            xc = x - x.mean()
            if xc @ xc == 0 or len(x) < 3:
                continue
            beta = (xc @ (y - y.mean())) / (xc @ xc)
            resid = y - y.mean() - beta * xc
            se = np.sqrt(resid @ resid / max(len(x) - 2, 1) / (xc @ xc)) + 1e-12
            tstat = beta / se
            res[m] = {"effect": float(beta), "t": float(tstat),
                      "p": float(2 * student_t.sf(abs(tstat), max(len(x) - 2, 1)))}
        out[lever] = res
    return out


def affected(effects: dict, alpha: float = 0.01) -> dict[str, set[str]]:
    return {L: {m for m, r in ms.items() if r["p"] < alpha} for L, ms in effects.items()}


def verify(graph: CausalGraph, discoverer: Discoverer, observational: pd.DataFrame,
           interventional: pd.DataFrame, log: list[dict], n_boot: int = 0) -> tuple[CausalGraph, dict]:
    """Re-discover on pooled data, then orient / verify / refute with the
    experiment's effect tests. Returns the new graph and a change report."""
    pooled = pd.concat([observational, interventional], ignore_index=True)
    new = discoverer.fit_stable(pooled, n_boot=n_boot) if n_boot else discoverer.fit(pooled)
    raw = lever_effects(interventional, log)
    effects = affected(raw)
    # for orientation demand clear evidence on both sides: A strongly moved, B clearly flat
    strong = {L: {m for m, r in ms.items() if r["p"] < 1e-3} for L, ms in raw.items()}
    flat = {L: {m for m, r in ms.items() if r["p"] > 0.3} for L, ms in raw.items()}
    tested = set(effects)
    report = {"oriented": [], "verified": [], "refuted": [], "added": [], "effects": effects}

    edges: list[Edge] = []
    for e in new.edges:
        # refute lever edges the randomised experiment contradicts
        if e.src in tested and e.dst not in effects[e.src]:
            report["refuted"].append(e.key())
            continue
        if not e.directed:
            a, b = e.src, e.dst
            moves_a_not_b = any(a in strong[L] and b in flat[L] for L in raw)
            moves_b_not_a = any(b in strong[L] and a in flat[L] for L in raw)
            if moves_a_not_b and not moves_b_not_a:
                e.src, e.dst, e.directed = b, a, True
                report["oriented"].append(e.key())
            elif moves_b_not_a and not moves_a_not_b:
                e.directed = True
                report["oriented"].append(e.key())
        if e.directed and e.src in tested and e.dst in effects[e.src]:
            e.status = "verified"
            report["verified"].append(e.key())
        elif e.key() in report["oriented"]:
            e.status = "verified"
        edges.append(e)
    before = {e.key() for e in graph.edges}
    report["added"] = [e.key() for e in edges if e.key() not in before and (e.dst, e.src) not in before]
    return CausalGraph(graph.variables, edges, new.memory), report
