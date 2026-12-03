"""Smallest intervention that prevents the failure.

Candidates are lever changes inside the twin's evidence range (it refuses to
extrapolate past what it has observed), plus "roll back the change" when the
incident is tied to a deploy/migration/config push. All candidates are rolled
out in one batched Monte Carlo pass with common random numbers, then:

    pick the CHEAPEST candidate whose failure probability <= target;
    if no single lever is enough, try pairs of the most effective ones;
    if nothing reaches the target, recommend the one that helps most.

Every number comes with an interval, and levers that would not help are named
explicitly ("adding cache: negligible") -- the brief's correlation-vs-cause test.
"""
from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd

from . import gpu
from .model import Twin
from .system import EXTERNAL

# Illustrative running cost per unit-hour of each lever (USD). Only the
# ordering matters for "smallest intervention"; swap in real prices freely.
UNIT_COST = {"replicas": 0.12, "cache_size_gb": 0.05, "db_pool_size": 0.002, "workers": 0.08, "retry_limit": 0.0}
INTEGER = {"replicas", "db_pool_size", "retry_limit", "workers"}
REVERTIBLE = {"deploy", "config_change", "db_migration"}
HORIZON, TAIL = 40, 15
STRESS = 1.25


def _candidates(twin: Twin, current: dict[str, float]) -> list[dict]:
    out = []
    for lever, cur in current.items():
        lo, hi = twin.evidence_range(lever)
        if lever == "retry_limit":
            values = [0, 1]
        else:
            values = [cur * f for f in (1.25, 1.5, 2.0, 3.0)] + [hi]
        seen = set()
        for v in values:
            v = float(np.clip(v, lo, hi))
            v = float(round(v)) if lever in INTEGER else round(v, 1)
            if v == cur or v in seen:
                continue
            seen.add(v)
            out.append({"do": {lever: v}, "levers": [lever],
                        "cost": max(0.0, v - cur) * UNIT_COST[lever]})
    return out


def _score(twin: Twin, paths: np.ndarray) -> dict:
    tail = paths[:, -TAIL:]
    s = twin.summarize(paths, window=TAIL)
    s["severity"] = twin.severity(tail)
    return s


def _describe(lever: str, cur: float, new: float) -> str:
    pct = (new - cur) / cur * 100 if cur else 0.0
    verb = "Increase" if new > cur else "Reduce"
    unit = {"cache_size_gb": " GB"}.get(lever, "")
    return f"{verb} {lever} from {cur:g}{unit} to {new:g}{unit} ({pct:+.0f}%)"


def recommend(twin: Twin, context: pd.DataFrame, events: list[dict] | None = None,
              target: float = 0.1, seed: int = 0) -> dict:
    events = events or []
    N = 300 if gpu.available() else 30  # worlds per candidate: the GPU affords 10x more
    broken = twin.nowcast(context)
    shifts = twin.roots(broken)
    current = {v: float(context[v].iloc[-1]) for v in twin.levers}

    cands = _candidates(twin, current)
    dos = [{}] + [c["do"] for c in cands]
    sims = twin.simulate_many(context, dos, HORIZON, N, seed, shifts)
    base = _score(twin, sims[0])
    for c, paths in zip(cands, sims[1:]):
        c.update(_score(twin, paths))
        c["label"] = _describe(c["levers"][0], current[c["levers"][0]], c["do"][c["levers"][0]])

    # rollback = restoring the broken mechanism. Only offered when a revertible
    # change landed right at the incident onset, and the root is something a
    # change can break (external load, a root with no causes, can't be rolled back)
    X = context[twin.vars].to_numpy(dtype=float)
    trigger = _trigger(events, context, twin.detect_onset(X))
    external = [v for v in shifts if v in EXTERNAL]
    if trigger and not external and twin.breaching(X)[-10:].mean() >= 0.5:
        paths = twin.simulate_many(context, [{}], HORIZON, N, seed, shifts={})[0]
        c = {"do": {}, "levers": ["rollback"], "cost": 0.0,
             "label": f"Roll back the {trigger['type'].replace('_', ' ')} at t={trigger['t']}", "trigger": trigger}
        c.update(_score(twin, paths))
        cands.append(c)

    # Reality outranks the forecast. If the SLO is being violated right now and
    # the twin forecasts recovery on its own, the twin is missing something.
    failing_now = twin.breaching(X)[-10:].mean() >= 0.5
    low_trust = bool(failing_now and base["failure_probability"] <= 0.5)
    if base["failure_probability"] <= target and not failing_now:
        none = {"do": {}, "levers": [], "cost": 0.0, "label": "No action needed", **base}
        return {"status": "healthy", "target_failure_probability": target, "baseline": base,
                "recommendation": none, "alternatives": [], "negligible_levers": [],
                "root_causes": {}, "explanation": "The twin predicts the system stays within its SLO "
                f"(failure probability {base['failure_probability'] * 100:.0f}%); no intervention is worth its cost."}

    # Stress test: mid-incident forecasts run optimistic, so a fix must also hold
    # if external load rises by STRESS. Scores below are the worse of the two.
    inputs = sorted(EXTERNAL & set(twin.models))
    load = {v: float(context[v].iloc[-10:].mean()) * STRESS for v in inputs if v in twin.order}

    def stress(group: list[dict]) -> None:
        sims = twin.simulate_many(context, [{**load, **c["do"]} for c in group], HORIZON, N, seed, shifts)
        for c, paths in zip(group, sims):
            hard = _score(twin, paths)
            c["stress_failure_probability"] = max(c["failure_probability"], hard["failure_probability"])
            c["severity"] = max(c["severity"], hard["severity"])

    levers_only = [c for c in cands if c["levers"] != ["rollback"]]
    if failing_now:
        stress(levers_only)
    risk = lambda c: c.get("stress_failure_probability", c["failure_probability"])
    ok = [c for c in cands if risk(c) <= target]
    if not ok:  # no single lever suffices: combine the strongest two
        top = sorted((c for c in cands if c["levers"][0] != "rollback"), key=lambda c: c["severity"])[:4]
        pairs = [(a, b) for a, b in combinations(top, 2) if a["levers"][0] != b["levers"][0]]
        if pairs:
            sims = twin.simulate_many(context, [{**a["do"], **b["do"]} for a, b in pairs], HORIZON, N, seed, shifts)
            for (a, b), paths in zip(pairs, sims):
                c = {"do": {**a["do"], **b["do"]}, "levers": a["levers"] + b["levers"],
                     "cost": a["cost"] + b["cost"], "label": f"{a['label']} and {b['label'][0].lower()}{b['label'][1:]}"}
                c.update(_score(twin, paths))
                cands.append(c)
                if failing_now:
                    stress([c])
        ok = [c for c in cands if risk(c) <= target]

    rollback = next((c for c in cands if c["levers"] == ["rollback"]), None)
    if failing_now and rollback:
        # a change landed right when it broke: undoing it is free and reversible,
        # so try it first; if that fails, the next recommendation excludes it
        best, status = rollback, ("meets_target" if rollback["failure_probability"] <= target else "best_effort")
    elif low_trust:
        surge = any(v in inputs for v in shifts)  # load is the cause: nothing inside is broken
        best = (None if surge else _upstream_lever(twin, broken, cands, current)) or min(cands, key=lambda c: (c["severity"], c["cost"]))
        status = "low_trust"
    elif ok:
        best = min(ok, key=lambda c: (c["cost"], c["failure_probability"], len(c["levers"])))
        status = "meets_target"
    else:
        best = min(cands, key=lambda c: (c["severity"], c["cost"]))
        status = "best_effort"
        mapped = _upstream_lever(twin, broken, cands, current)
        if failing_now and mapped and best["levers"] != ["rollback"] and not set(mapped["levers"]) & set(best["levers"]):
            # forecast alone is not enough: also act on the cause map
            both = {"do": {**best["do"], **mapped["do"]}, "levers": best["levers"] + mapped["levers"],
                    "cost": best["cost"] + mapped["cost"],
                    "label": f"{best['label']} and {mapped['label'][0].lower()}{mapped['label'][1:]}"}
            both.update(_score(twin, twin.simulate_many(context, [both["do"]], HORIZON, N, seed, shifts)[0]))
            best = both

    # levers that would not help: the correlation-vs-cause verdict per knob
    effect = {}
    for c in cands:
        if len(c["levers"]) == 1:
            gain = base["failure_probability"] - c["failure_probability"]
            effect[c["levers"][0]] = max(effect.get(c["levers"][0], -1.0), gain)
    negligible = sorted(l for l, g in effect.items() if g < 0.05 and l != "rollback")

    alternatives = sorted((c for c in cands if c is not best and c["failure_probability"] < base["failure_probability"]),
                          key=lambda c: (c["failure_probability"], c["cost"]))[:4]
    return {
        "status": status,
        "target_failure_probability": target,
        "baseline": base,
        "recommendation": best,
        "alternatives": alternatives,
        "negligible_levers": negligible,
        "root_causes": {v: {k: d[k] for k in ("z", "explained") if k in d} | ({"capacity": d["scale"]} if d.get("scale") else {})
                        for v, d in shifts.items()},
        "explanation": ("The system is failing now, but the twin forecasts it would recover by itself, so its numbers "
                        "can't be trusted here. Suggested from the cause map instead: " + best["label"] + "."
                        if status == "low_trust" else _explain(best, base, negligible, current)),
    }


def _upstream_lever(twin: Twin, broken: dict, cands: list[dict], current: dict) -> dict | None:
    """Without a forecast to trust, act on the map: push the lever closest
    upstream of the most broken part as far as the evidence allows."""
    G = nx.DiGraph(twin.dag.edges)
    G.add_edges_from(e.key() for e in twin.graph.edges if e.directed)
    # external causes (a traffic surge) have no lever; look at what they overload
    for v in sorted((v for v in broken if v not in twin.kpis), key=lambda v: -abs(broken[v]["z"])):
        near = [l for l in twin.levers if l in G and v in G and nx.has_path(G, l, v)]
        if near:
            lever = min(near, key=lambda l: (nx.shortest_path_length(G, l, v), l))
            opts = [c for c in cands if c["levers"] == [lever]]
            if opts:
                return max(opts, key=lambda c: abs(c["do"][lever] - current[lever]))
    return None


def _trigger(events: list[dict], context: pd.DataFrame, onset: int) -> dict | None:
    """The revertible change closest to the incident onset (within ~75 s before)."""
    if not events or "t" not in context:
        return None
    t0 = int(context["t"].iloc[onset])
    undone = {e["detail"] for e in events if e["type"] == "rollback"}
    near = [e for e in events if e["type"] in REVERTIBLE and e.get("source") == "change"
            and f"{e['type']}@{e['t']}" not in undone and t0 - 15 <= e["t"] <= t0 + 3]
    return min(near, key=lambda e: abs(e["t"] - t0)) if near else None


def _explain(best: dict, base: dict, negligible: list[str], current: dict) -> str:
    p0, p1 = base["failure_probability"] * 100, best["failure_probability"] * 100
    q = best["p99_latency_ms"]
    text = (f"{best['label']}: failure probability {p0:.0f}% -> {p1:.0f}%, "
            f"p99 latency {base['p99_latency_ms']['mean']:.0f} -> {q['mean']:.0f} ms "
            f"(90% interval {q['p05']:.0f}-{q['p95']:.0f} ms), at ${best['cost']:.2f}/h.")
    if negligible:
        text += " Negligible improvement from changing: " + ", ".join(negligible) + "."
    return text
