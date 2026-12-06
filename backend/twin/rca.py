"""Root-cause analysis by counterfactual replay.

For an incident window the twin:
1. Abduces the noise of every mechanism (what must have happened inside each
   component to produce exactly the telemetry we saw).
2. Flags mechanisms whose noise is persistently shifted (broken components).
3. For every suspect (broken mechanisms, plus levers that changed), replays the
   SAME incident with that one thing repaired and measures how much of the SLO
   violation disappears. That fraction is the suspect's causal responsibility.
4. Ties the winner to the nearest change event (deploy, migration, config push)
   so the answer reads like an engineer's: "it was the 14:02 deploy".

Correlated-but-innocent metrics (they move because the root moved) score ~0:
repairing them does not fix anything.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from .model import Twin

AUTOSCALED, SYMPTOM = "replicas", "p99_latency_ms"


def diagnose(twin: Twin, window: pd.DataFrame, events: list[dict] | None = None,
             onset: int | None = None, z: float = 3.0) -> dict:
    """window: telemetry with some clean ticks before the incident.
    onset: row index where the incident starts (auto-detected if None)."""
    events = events or []
    window = _after_last_incident(twin, window)
    X = window[twin.vars].to_numpy(dtype=float)
    U = twin.abduce(window)
    L = twin.max_lag
    if onset is None:
        onset = twin.detect_onset(X)
    inc = slice(max(onset, L), len(X))

    # 1. which mechanisms broke? Own-past inputs are held at their pre-incident
    # level, otherwise momentum ("it was high, so it's high") absorbs a
    # persistent fault after the first tick and the broken part looks healthy.
    Uz = twin.frozen_residuals(X, onset)
    zscores = {v: float(np.median(Uz[inc, twin.idx[v]]) / twin.resid_sd[v]) for v in twin.models}
    broken = {v: s for v, s in zscores.items() if abs(s) > z}

    # 2. suspects: broken mechanisms + levers changed around the incident
    suspects: list[tuple[str, dict]] = []
    for v in broken:
        suspects.append((v, {"repair": {v: 0.0}}))
    pre = max(onset - 1, 0)
    unseen = set()  # settings just moved to a value outside anything ever observed
    for v in twin.levers:
        if v == AUTOSCALED:
            continue  # moved by the autoscaler in response: an effect, not a cause
        i = twin.idx[v]
        if np.any(X[inc, i] != X[pre, i]):
            lo, hi = twin.evidence_range(v)
            margin = 0.2 * (hi - lo)
            if X[-1, i] < lo - margin or X[-1, i] > hi + margin:
                unseen.add(v)
            suspects.append((v, {"do": {v: X[pre, i]}}))

    severity = twin.severity(X[inc])
    results = []
    if suspects:
        worlds = twin.replay_many(window, U, [s for _, s in suspects], start=onset)
        for (v, _), Xc in zip(suspects, worlds):
            cf = twin.severity(Xc[inc])
            explained = 1.0 - cf / severity if severity > 1e-9 else 0.0
            results.append({"variable": v, "explained": float(np.clip(explained, -1, 1)),
                            "z": zscores.get(v, 0.0),
                            "kind": "lever change" if v in twin.levers else "broken mechanism"})
    # only harmful breakage can be a cause (benign 'breakage', e.g. an idle DB
    # because traffic stalled, is a symptom); roots have no harmful upstream cause
    harmful = {r["variable"] for r in results if r["explained"] > 0.05 or severity <= 0.05}
    for r in results:
        r["is_root"] = r["kind"] == "lever change" or (
            r["variable"] in harmful and not (nx.ancestors(twin.dag, r["variable"]) & harmful))
    # rank: responsibility for the SLO violation first; if the KPIs are fine
    # (silent fault), fall back to how broken the mechanism is
    # a lever is only a suspect if reverting it actually helps
    results = [r for r in results if r["kind"] != "lever change" or r["explained"] > 0.05 or severity <= 0.05
               or r["variable"] in unseen]
    if severity > 0.05:
        # causes before symptoms: a downstream mechanism can soak up an upstream
        # fault's effect in the replay, so root status outranks explained share
        results.sort(key=lambda r: (not r["is_root"], -round(r["explained"], 2), -abs(r["z"])))
    else:
        results.sort(key=lambda r: (not r["is_root"], -abs(r["z"])))

    if severity > 0.05:
        # what users feel is the symptom being explained, so it goes last; so do
        # parts whose repair changes nothing (a queue nobody waits on)
        def tier(r):
            if r["variable"] in unseen:
                return 0
            if r["variable"] == SYMPTOM:
                return 2
            return 3 if r["variable"] == "worker_queue" and r["explained"] <= 0.05 else 1
        results.sort(key=tier)  # stable: keeps the order above within a tier

    for r in results:
        r["path"] = _path_to_kpi(twin, r["variable"])
        r["trigger"] = _nearest_event(events, window, onset)

    with np.errstate(invalid="ignore", divide="ignore"):
        innocent = sorted(v for v in twin.vars if v not in broken and v not in twin.kpis and v not in twin.levers
                          and abs(np.nan_to_num(np.corrcoef(X[:, twin.idx[v]], X[:, twin.idx[twin.kpis[0]]])[0, 1])) > 0.5)
    return {"onset": int(onset), "onset_t": int(window["t"].iloc[onset]) if "t" in window else int(onset), "severity": severity, "ranking": results, "broken": broken,
            "correlated_but_innocent": innocent}


def _after_last_incident(twin: Twin, window: pd.DataFrame, gap: int = 8, keep: int = 25) -> pd.DataFrame:
    """Drop an older, already finished incident, if enough healthy data follows."""
    bad = np.flatnonzero(twin.breaching(window[twin.vars].to_numpy(dtype=float)))
    n = len(window)
    ends = [t for t, nxt in zip(bad, list(bad[1:]) + [n + gap]) if nxt - t > gap]  # last tick of each episode
    ends = [t for t in ends if n - t - 1 >= keep and t < n - gap]
    return window.iloc[ends[-1] + 3:].reset_index(drop=True) if ends else window


def _path_to_kpi(twin: Twin, v: str) -> list[str]:
    G = nx.DiGraph()
    G.add_edges_from(e.key() for e in twin.graph.edges if e.directed)
    G.add_edges_from(twin.dag.edges)
    best = None
    for k in twin.kpis:
        if v in G and k in G and nx.has_path(G, v, k):
            p = nx.shortest_path(G, v, k)
            best = p if best is None or len(p) < len(best) else best
    return best or [v]


def _nearest_event(events: list[dict], window: pd.DataFrame, onset: int) -> dict | None:
    if "t" not in window or not events:
        return None
    t0 = int(window["t"].iloc[onset])
    near = [e for e in events if t0 - 15 <= e["t"] <= t0 + 3 and e.get("source") != "autoscaler"]
    return min(near, key=lambda e: abs(e["t"] - t0)) if near else None
