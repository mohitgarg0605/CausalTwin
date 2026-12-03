"""Fit and test prediction-band calibration (conformalised quantiles).

Fit on one set of incidents, test on another. Run: python -m bench.calibrate
"""
import json

import numpy as np
import pandas as pd

import twin.model as M
from twin.pipeline import build_twin
from twin.system import KPIS, SLO_FAULTS, System

H = 40


def collect(twin, seeds):
    """For each incident and candidate action: raw bands vs. what really happened."""
    rows = []
    for fault in SLO_FAULTS:
        for seed in seeds:
            s = System(seed)
            s.run(400)
            s.overrides = {"replicas": s.levers["replicas"]}
            pre = s.run(25, background=False)
            s.inject(fault)
            t0 = s.faults[fault]
            ctx = pd.DataFrame(pre + s.run(45, background=False))
            shifts = twin.roots(twin.nowcast(ctx))
            actions = [({}, shifts, False), ({"replicas": 18.0}, shifts, False), ({"cache_size_gb": 12.0}, shifts, False)]
            change = next((e for e in s.events if e["t"] == t0 and e["source"] == "change"), None)
            if change:
                actions.append(({}, {}, True))
            for do, sh, rollback in actions:
                paths = twin.simulate_many(ctx, [do], H, 40, 0, sh)[0]
                f = s.fork()
                if rollback:
                    f.rollback(change)
                f.overrides = {**f.overrides, **do}
                real = pd.DataFrame(f.run(H, background=False))
                for k in KPIS:
                    rows.append((k, fault, paths[..., twin.idx[k]], real[k].to_numpy()))
    return rows


def misfit(rows):
    out = []
    for k, fault, x, y in rows:
        e = M.CAL_EPS[k]
        lo, hi = np.percentile(x, [5, 95], axis=0)
        s = np.maximum(np.log(lo + e) - np.log(y + e), np.log(y + e) - np.log(hi + e))
        out += [(k, fault, M.phase(t), s[t]) for t in range(H)]
    return pd.DataFrame(out, columns=["kpi", "fault", "phase", "s"])


if __name__ == "__main__":
    twin = build_twin(0)["twin"]
    fit, test = misfit(collect(twin, range(301, 305))), misfit(collect(twin, range(401, 405)))
    cal = {k: [max(0.0, round(float(g[g.phase == p].s.quantile(0.9)), 4)) for p in range(3)] for k, g in fit.groupby("kpi")}
    M._CAL.write_text(json.dumps(cal))
    q = np.array([cal[k][p] for k, p in zip(test.kpi, test.phase)])
    res = {"raw": round(float((test.s <= 0).mean()), 3), "calibrated": round(float((test.s <= q).mean()), 3),
           "calibrated_by_kpi": {k: round(float((g.s <= q[g.index]).mean()), 3) for k, g in test.groupby("kpi")},
           "calibrated_by_fault": {k: round(float((g.s <= q[g.index]).mean()), 3) for k, g in test.groupby("fault")},
           "n_test_points": len(test)}
    (M._CAL.parent.parent / "bench" / "calibration_results.json").write_text(json.dumps(res, indent=1))
    print("widening (log units):", cal)
    print(json.dumps(res, indent=1))
