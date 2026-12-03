"""How far can the twin's numbers be trusted? Recommend, apply to the live
system, compare. (Widening the spread until 95% of reality fits inside was
tried: it needs a 33x-wide range, so the app claims no interval at all.)
Run: python -m bench.calibrate
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from twin.pipeline import build_twin
from twin.recommend import recommend
from twin.system import KPIS, SLO_FAULTS, System, slo_breached

H = 40
EPS = {"p99_latency_ms": 1.0, "error_rate": 1e-3}


def phase(t: int) -> int:
    return 0 if t < 5 else 1 if t < 15 else 2  # shock, recovery, settled


def collect(twin, seeds):
    rows = []
    for seed in seeds:
        for fault in SLO_FAULTS:
            s = System(seed)
            s.run(400)
            s.overrides = {"replicas": s.levers["replicas"]}
            pre = s.run(25, background=False)
            s.inject(fault)
            seen = pre + s.run(45, background=False)
            if np.mean([slo_breached(x) for x in seen[-10:]]) < 0.5:
                continue
            ctx = pd.DataFrame(seen)
            rec = recommend(twin, ctx, s.events)["recommendation"]
            trig = rec.get("trigger")
            shifts = {} if trig else twin.roots(twin.nowcast(ctx))
            paths = twin.simulate_many(ctx, [rec["do"]], H, 100, 0, shifts)[0]
            f = s.fork()
            if trig:
                f.rollback(trig)
            f.overrides = {**f.overrides, **rec["do"]}
            real = pd.DataFrame(f.run(H, background=False))
            for k in KPIS:
                e = EPS[k]
                y = np.log(real[k].to_numpy() + e)
                lo, mid, hi = (np.log(q + e) for q in np.percentile(paths[..., twin.idx[k]].clip(0), [5, 50, 95], axis=0))
                rows += [(seed, fault, k, phase(t), lo[t], mid[t], hi[t], y[t]) for t in range(H)]
        print("seed", seed, "done", flush=True)
    return pd.DataFrame(rows, columns=["seed", "fault", "kpi", "phase", "lo", "mid", "hi", "y"])


def report(d):
    d = d.assign(inside=(d.y >= d.lo) & (d.y <= d.hi), width=np.exp(d.hi - d.lo))
    out = {"inside_range": round(float(d.inside.mean()), 3)}
    for (k, p), g in d.groupby(["kpi", "phase"]):
        out[f"{k} phase{p}"] = {"inside": round(float(g.inside.mean()), 2), "top/bottom": round(float(g.width.median()), 1)}
    return out


if __name__ == "__main__":
    d = collect(build_twin(0)["twin"], range(801, 809))
    n = int(len(d) / (H * len(KPIS)))
    res = {"n_incidents": n, "simulated_5_to_95_spread": report(d)}
    (Path(__file__).parent / "calibration_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
