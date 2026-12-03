"""CausalTwin benchmark: every number in the README comes from here.

Incident seeds are held out: development used seeds below 700 only. The twin
finds each incident's onset itself; the baselines are told it.

Ground truth is the live system itself: faults are injected for real and every
candidate fix is applied to an exact fork of the live system (same random
stream), so "what actually happened" is measured, not modelled.

Run:  python -m bench.benchmark            (from backend/)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from twin.discovery import score
from twin.model import Twin
from twin.pipeline import build_twin
from twin.rca import diagnose
from twin.recommend import UNIT_COST, recommend
from twin.system import slo_breached
from twin.system import FAULTS, KPIS, LEVERS, METRICS, SLO, TRUE_EDGES, System

OUT = Path(__file__).parent / "results.json"
HORIZON, TAIL = 40, 15
CANDIDATES = [{}, {"replicas": 14}, {"replicas": 20}, {"cache_size_gb": 12.0}, {"db_pool_size": 90},
              {"retry_limit": 0}, {"workers": 20}]
MAX_ALL = {"replicas": 20, "cache_size_gb": 16.0, "db_pool_size": 120, "workers": 24}
SLO_FAULTS = [f for f in FAULTS if f != "worker_crash"]


def severity(df: pd.DataFrame) -> float:
    return float(sum(np.maximum(0, np.log(np.maximum(df[k].to_numpy(), 1e-6) / thr)).mean() for k, thr in SLO.items()))


# --- baselines ---------------------------------------------------------------
def rca_most_anomalous(window: pd.DataFrame, onset: int) -> list[str]:
    pre, post = window.iloc[:onset], window.iloc[onset:]
    cand = [m for m in METRICS if m not in KPIS]
    z = {m: abs(post[m].mean() - pre[m].mean()) / (pre[m].std() + 1e-9) for m in cand}
    return sorted(z, key=lambda m: -z[m])


def rca_most_correlated(window: pd.DataFrame, onset: int) -> list[str]:
    cand = [m for m in METRICS if m not in KPIS]
    with np.errstate(invalid="ignore", divide="ignore"):
        c = {m: abs(np.nan_to_num(np.corrcoef(window[m], window["p99_latency_ms"])[0, 1])) for m in cand}
    return sorted(c, key=lambda m: -c[m])


class CorrelationalML:
    """What most 'AI for ops' does: predict the KPI from a snapshot of all
    other metrics; what-if = change the lever feature, keep everything else."""

    def __init__(self, data: pd.DataFrame):
        self.feats = [v for v in data.columns if v not in KPIS and v != "t"]
        self.models = {k: HistGradientBoostingRegressor(max_iter=200).fit(data[self.feats], np.log(data[k] + 1e-4))
                       for k in KPIS}

    def predict_severity(self, context: pd.DataFrame, do: dict) -> float:
        row = context[self.feats].iloc[[-1]].copy()
        for v, val in do.items():
            row[v] = val
        pred = {k: float(np.exp(m.predict(row)[0]) - 1e-4) for k, m in self.models.items()}
        return float(sum(max(0.0, np.log(max(pred[k], 1e-6) / thr)) for k, thr in SLO.items()))


def twin_severities(twin: Twin, context: pd.DataFrame) -> list[float]:
    sims = twin.simulate_many(context, CANDIDATES, HORIZON, n=24, seed=1)
    return [twin.severity(p[:, -TAIL:]) for p in sims]


# --- benchmarks ----------------------------------------------------------------
def bench_rca(twin: Twin, seeds=(11, 12, 13)) -> dict:
    rows = []
    for fault, meta in FAULTS.items():
        for seed in seeds:
            s = System(seed)
            s.run(400)
            pre = s.run(25, background=False)
            s.inject(fault)
            post = s.run(60, background=False)
            w = pd.DataFrame(pre + post)
            ours = [r["variable"] for r in diagnose(twin, w, s.events)["ranking"]]
            for name, ranking in (("CausalTwin (counterfactual)", ours),
                                  ("Most anomalous metric", rca_most_anomalous(w, 25)),
                                  ("Most correlated with latency", rca_most_correlated(w, 25))):
                rows.append({"method": name, "fault": fault, "seed": seed,
                             "top1": bool(ranking) and ranking[0] in meta["roots"],
                             "top3": any(v in meta["roots"] for v in ranking[:3])})
    df = pd.DataFrame(rows)
    summary = df.groupby("method")[["top1", "top3"]].mean().round(3)
    per_fault = df[df.method.str.startswith("CausalTwin")].groupby("fault")["top1"].mean().round(2)
    return {"n_incidents": int(len(df) / 3), "summary": summary.to_dict(orient="index"),
            "causaltwin_top1_by_fault": per_fault.to_dict()}


def bench_whatif(hybrid: Twin, linear: Twin, corr: CorrelationalML, seeds=(21, 22)) -> dict:
    rows = []
    for fault in SLO_FAULTS:
        for seed in seeds:
            s = System(seed)
            s.run(400)
            s.overrides = {"replicas": s.levers["replicas"]}  # freeze the autoscaler: isolate the fix
            pre = s.run(25, background=False)
            s.inject(fault)
            ctx = pd.DataFrame(pre + s.run(45, background=False))
            truth, preds = [], {"CausalTwin (hybrid SCM)": [], "Linear causal twin": [], "Correlational ML": []}
            for do in CANDIDATES:
                f = s.fork()
                f.overrides = {**s.overrides, **do}
                truth.append(severity(pd.DataFrame(f.run(HORIZON, background=False)).iloc[-TAIL:]))
                preds["Correlational ML"].append(corr.predict_severity(ctx, do))
            preds["CausalTwin (hybrid SCM)"] = twin_severities(hybrid, ctx)
            preds["Linear causal twin"] = twin_severities(linear, ctx)
            truth = np.array(truth)
            if truth[0] < 0.05:
                continue  # incident not active at decision time: nothing to fix
            best = truth.min()
            for name, p in preds.items():
                p = np.array(p)
                pick = int(np.argmin(p))
                gain_true = truth[0] - truth  # how much each fix actually helps
                gain_pred = p[0] - p
                helpful = gain_true[1:] > 0.1 * truth[0]
                rows.append({
                    "method": name, "fault": fault, "seed": seed,
                    "picks_working_fix": truth[pick] <= best + 0.15 * truth[0],
                    "direction_acc": float(np.mean((gain_pred[1:] > 0.05 * max(p[0], 1e-6)) == helpful)),
                    "severity_mae": float(np.mean(np.abs(p - truth))),
                })
    df = pd.DataFrame(rows)
    summary = df.groupby("method")[["picks_working_fix", "direction_acc", "severity_mae"]].mean().round(3)
    return {"n_scenarios": int(len(df) / 3), "n_candidate_fixes": len(CANDIDATES) - 1,
            "summary": summary.to_dict(orient="index")}


def bench_closed_loop(hybrid: Twin, linear: Twin, corr: CorrelationalML, seeds) -> dict:
    """Apply each method's choice to the LIVE system: did the incident end (SLO
    breached < 20% of the settled window)? CausalTwin also gets scored with one
    follow-up action. Two blunt baselines are included on purpose."""
    rows = []
    for fault in SLO_FAULTS:
        for seed in seeds:
            s = System(seed)
            s.run(400)
            s.overrides = {"replicas": s.levers["replicas"]}
            pre = s.run(25, background=False)
            s.inject(fault)
            seen = pre + s.run(45, background=False)
            ctx = pd.DataFrame(seen)

            def play(sys_, do, rollback=None):
                f = sys_.fork()
                if rollback:
                    f.rollback(rollback)
                f.overrides = {**f.overrides, **do}
                out = f.run(HORIZON, background=False)
                return f, out, bool(np.mean([slo_breached(x) for x in out[-TAIL:]]) < 0.2)

            if np.mean([slo_breached(x) for x in seen[-10:]]) < 0.5 or play(s, {})[2]:
                continue  # not failing now, or ends by itself: no decision to make
            change = next((e for e in reversed(s.events) if e["source"] == "change" and e["t"] >= s.t - 60), None)
            rec = recommend(hybrid, ctx, s.events)["recommendation"]
            f, out, ok = play(s, rec["do"], rec.get("trigger"))
            ok2 = ok
            if not ok:
                r2 = recommend(hybrid, pd.DataFrame((seen + out)[-90:]), f.events)["recommendation"]
                ok2 = play(f, r2["do"], r2.get("trigger"))[2]
            cost = lambda do: sum(max(0.0, v - s.levers[k]) * UNIT_COST[k] for k, v in do.items())
            add = lambda m, v, do=None: rows.append({"method": m, "fault": fault, "resolved": v,
                                                     "cost": np.nan if do is None else cost(do)})
            add("CausalTwin (first action)", ok, rec["do"])
            add("CausalTwin (up to two actions)", ok2)
            add("Runbook: undo latest change, else 20 replicas", play(s, {} if change else {"replicas": 20}, change)[2],
                {} if change else {"replicas": 20})
            add("Everything to maximum", play(s, MAX_ALL)[2], MAX_ALL)
            add("Always 20 replicas", play(s, {"replicas": 20})[2], {"replicas": 20})
            for name, sev in (("Linear causal twin", twin_severities(linear, ctx)),
                              ("Correlational ML", [corr.predict_severity(ctx, d) for d in CANDIDATES])):
                pick = CANDIDATES[int(np.argmin(sev))]
                add(name, play(s, pick)[2], pick)
    df = pd.DataFrame(rows)
    ours = df[df.method == "CausalTwin (up to two actions)"]
    return {"n_incidents": int(len(ours)), "incidents_by_fault": ours.fault.value_counts().to_dict(),
            "resolved_rate": df.groupby("method")["resolved"].mean().round(3).to_dict(),
            "extra_cost_usd_per_hour": df.groupby("method")["cost"].mean().dropna().round(2).to_dict(),
            "by_fault": df.pivot_table(index="fault", columns="method", values="resolved").round(2).to_dict(orient="index")}


def bench_discovery(seeds=range(700, 705)) -> dict:
    """Mean over held-out systems, not one lucky seed."""
    rows = {"observational": [], "after_canary_experiments": []}
    for seed in seeds:
        b = build_twin(seed)
        rows["observational"].append(score(b["discoverer"].fit(b["history"]), TRUE_EDGES))
        rows["after_canary_experiments"].append(score(b["graph"], TRUE_EDGES))
    return {k: pd.DataFrame(v).mean().round(3).to_dict() for k, v in rows.items()}


def main(fast: bool = False) -> dict:
    t0 = time.time()
    built = build_twin(0)
    twin, data = built["twin"], built["data"]
    results = {
        "discovery": bench_discovery(),
    }
    print("discovery", json.dumps(results["discovery"], indent=1), flush=True)
    results["root_cause"] = bench_rca(twin, seeds=(201,) if fast else (711, 712, 713))
    print("rca", json.dumps(results["root_cause"], indent=1), flush=True)
    linear = Twin(built["graph"], list(LEVERS), KPIS, SLO).fit(data, kind="linear")
    corr = CorrelationalML(data)
    results["what_if"] = bench_whatif(twin, linear, corr, seeds=(221,) if fast else (721, 722))
    print("what-if", json.dumps(results["what_if"], indent=1), flush=True)
    results["closed_loop"] = bench_closed_loop(twin, linear, corr, seeds=(501,) if fast else range(701, 707))
    print("closed-loop", json.dumps(results["closed_loop"], indent=1), flush=True)
    results["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main(fast="--fast" in sys.argv)
