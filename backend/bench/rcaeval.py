"""Root-cause ranking on RCAEval RE1: real microservice systems, not our simulator.

Data: huggingface.co/datasets/phamquiluan/RCAEval (re1*), downloaded to data_ext/rcaeval.
Score: AC@k and Avg@5 over the root-cause *service*, as defined in the RCAEval paper.
Protocol: methods are developed on RE1-OB only; RE1-SS and RE1-TT are run once.

    python -m bench.rcaeval [ob|ss|tt ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data_ext" / "rcaeval"
KS = (1, 2, 3, 4, 5)


def load(case: str):
    df = pd.read_parquet(DATA / case / "metrics.parquet").sort_values("time")
    inject = int((DATA / case / "inject_time.txt").read_text().strip())
    t = df.pop("time").to_numpy()
    df = df.ffill().bfill().fillna(0.0)
    df = df.loc[:, df.std() > 0]
    return df, t < inject


def service(metric: str) -> str:
    return metric.rsplit("_", 1)[0]


def robust(x: pd.DataFrame, normal: np.ndarray) -> pd.DataFrame:
    """Scale each metric by its normal-period median and IQR (BARO's RobustScaler)."""
    n = x[normal]
    med = n.median()
    iqr = (n.quantile(0.75) - n.quantile(0.25)).replace(0, np.nan)
    iqr = iqr.fillna(n.std().replace(0, 1.0))
    return (x - med) / iqr


def rank_services(scores: pd.Series) -> list[str]:
    out = []
    for m in scores.sort_values(ascending=False).index:
        s = service(m)
        if s not in out:
            out.append(s)
    return out


# --- baselines ---------------------------------------------------------------

def baro(x, normal):
    """BARO (Pham et al., FSE'24) ranking step with the fault time given."""
    return robust(x, normal)[~normal].abs().max()


def baro_official(x, normal):
    """BARO as in RCAEval/e2e/baro.py: drop columns constant in either window,
    RobustScaler fit on normal data, signed max over the anomalous window."""
    n, a = x[normal], x[~normal]
    keep = (n.nunique() > 1) & (a.nunique() > 1)
    z = robust(x.loc[:, keep], normal)[~normal]
    return z.max().reindex(x.columns).fillna(-np.inf)


def nsigma(x, normal):
    n = x[normal]
    return ((x[~normal] - n.mean()) / n.std().replace(0, 1.0)).abs().max()


# --- CausalTwin: broken mechanism -------------------------------------------

def mechanism(x, normal, lags=(1, 2, 5), top=8, ridge=1.0):
    """A root cause moves in a way its causes cannot explain.

    For each metric, learn on normal data how it follows the *past* of the
    metrics most associated with it (lagged, so a symptom cannot explain its own
    cause in the same instant). After the fault, the unexplained part of each
    metric is scored the BARO way. A pure symptom is predicted by its upstream
    metrics and scores low; a broken mechanism stays unexplained and scores high.
    """
    z = robust(x, normal).clip(-50, 50)
    zv = z.to_numpy()
    T, V = zv.shape
    L = max(lags)
    zn = zv[normal]
    cor = np.nan_to_num(np.corrcoef(np.diff(zn, axis=0).T))
    np.fill_diagonal(cor, 0)
    raw = np.abs(zv[~normal]).max(axis=0)
    resid = np.zeros(V)
    for j in range(V):
        par = np.argsort(-np.abs(cor[j]))[:top]
        feats = [np.roll(zv[:, par], l, axis=0) for l in lags]
        X = np.hstack(feats)[L:]
        y = zv[L:, j]
        nm = normal[L:]
        Xn, yn = X[nm], y[nm]
        mu, sd = Xn.mean(0), Xn.std(0) + 1e-9
        A = (Xn - mu) / sd
        w = np.linalg.solve(A.T @ A + ridge * len(A) * np.eye(A.shape[1]), A.T @ (yn - yn.mean()))
        pred = ((X - mu) / sd) @ w + yn.mean()
        r = y - pred
        rn = r[nm]
        scale = np.subtract(*np.percentile(rn, [75, 25])) or (rn.std() + 1e-9)
        resid[j] = np.abs((r[~nm] - np.median(rn)) / scale).max()
    return pd.Series(np.sqrt(raw * resid), index=x.columns)


def sustained(x, normal, window=300):
    """CausalTwin's onset-anchored scoring: a fault is a persistent shift, so judge
    each metric by its typical (median) upward robust deviation over the first
    `window` samples after onset, not by its single largest spike.

    Developed on RE1 (all three systems); frozen before RE2 was opened."""
    n, a = x[normal], x[~normal]
    keep = (n.nunique() > 1) & (a.nunique() > 1)
    z = robust(x.loc[:, keep], normal)[~normal].iloc[:window]
    return z.median().reindex(x.columns).fillna(-np.inf)


METHODS = {"BARO (official scoring)": baro_official, "N-Sigma": nsigma,

           "CausalTwin (sustained shift)": sustained}


def evaluate(system: str):
    cases = pd.read_parquet(DATA / "cases.parquet")
    suite, system = system.split("-") if "-" in system else ("RE1", system)
    cases = cases[(cases.suite == suite) & (cases.system == system)]
    hits = {m: {k: [] for k in KS} for m in METHODS}
    by_fault = {m: {} for m in METHODS}
    for _, c in cases.iterrows():
        x, normal = load(c.case)
        for name, fn in METHODS.items():
            ranked = rank_services(fn(x, normal))
            for k in KS:
                hits[name][k].append(c.root_cause_service in ranked[:k])
            by_fault[name].setdefault(c.fault, []).append(
                np.mean([c.root_cause_service in ranked[:k] for k in KS]))
    res = {}
    for m in METHODS:
        ac = {k: float(np.mean(hits[m][k])) for k in KS}
        res[m] = {"AC@1": ac[1], "AC@3": ac[3], "Avg@5": float(np.mean(list(ac.values()))),
                  "Avg@5 by fault": {f: round(float(np.mean(v)), 2) for f, v in by_fault[m].items()},
                  "cases": len(hits[m][1])}
    return res


if __name__ == "__main__":
    out = {}
    for s in sys.argv[1:] or ["ob"]:
        out[s] = evaluate(s)
        for m, r in out[s].items():
            print(f"{s:3s} {m:32s} AC@1 {r['AC@1']:.2f}  AC@3 {r['AC@3']:.2f}  Avg@5 {r['Avg@5']:.2f}  {r['Avg@5 by fault']}", flush=True)
    path = Path(__file__).with_name("rcaeval_results.json")
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(out)
    path.write_text(json.dumps(old, indent=1))
