"""CUDA rollouts. Optional: without torch or a GPU the twin uses scikit-learn.

Every boosted tree is flattened into node tensors; a prediction walks all trees
of all ensemble members at once. Noise is drawn exactly as on the CPU path, so
both give the same answer (tests/test_gpu.py).

CAUSALTWIN_DEVICE = auto (default) | cpu | cuda
"""
from __future__ import annotations

import os

import numpy as np

try:
    import torch
except ImportError:
    torch = None


def available() -> bool:
    mode = os.environ.get("CAUSALTWIN_DEVICE", "auto")
    if mode == "cpu":
        return False
    ok = torch is not None and torch.cuda.is_available()
    if mode == "cuda" and not ok:
        raise RuntimeError("CAUSALTWIN_DEVICE=cuda but no CUDA device is usable")
    return ok


class _Var:
    """All ensemble members of one variable's mechanism, as tensors."""

    def __init__(self, members, dev):
        m0, K = members[0], len(members)
        f64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev)
        i64 = lambda a: torch.as_tensor(np.asarray(a, dtype=np.int64), device=dev)
        self.coef, self.bias = f64([m.lin.coef_ for m in members]), f64([m.lin.intercept_ for m in members])
        self.log_idx, self.offs = i64(np.flatnonzero(m0.log_cols)), f64(m0.offsets)
        self.trees = not m0.linear_only
        if not self.trees:
            return
        cols = np.flatnonzero(m0.tree_cols)
        feat, thr, left, right, val, roots, depth, base = [], [], [], [], [], [], 0, 0
        for m in members:
            r = []
            for (tree,) in m.gbm._predictors:
                nd, here = tree.nodes, np.arange(len(tree.nodes))
                leaf = nd["is_leaf"].astype(bool)
                feat.append(cols[np.where(leaf, 0, nd["feature_idx"])])
                thr.append(np.where(leaf, np.inf, nd["num_threshold"]))
                left.append(base + np.where(leaf, here, nd["left"]))  # leaves loop to themselves
                right.append(base + np.where(leaf, here, nd["right"]))
                val.append(nd["value"])
                r.append(base)
                base += len(nd)
                depth = max(depth, int(nd["depth"].max()))
            roots.append(r)
        if len({len(r) for r in roots}) != 1:
            raise ValueError("ensemble members have different tree counts")
        self.feat, self.thr = i64(np.concatenate(feat)), f64(np.concatenate(thr))
        self.left, self.right = i64(np.concatenate(left)), i64(np.concatenate(right))
        self.val, self.roots, self.depth = f64(np.concatenate(val)), i64(roots), depth
        self.bias = self.bias + f64([float(np.ravel(m.gbm._baseline_prediction)[0]) for m in members])

    def predict(self, F, member):
        G = F.clone()
        if len(self.log_idx):
            G[:, self.log_idx] = torch.log(F[:, self.log_idx].clamp(min=0) + self.offs)
        out = (G * self.coef[member]).sum(1) + self.bias[member]
        if self.trees:
            node = self.roots[member]  # (rows, trees)
            for _ in range(self.depth):
                go_left = F.gather(1, self.feat[node]) <= self.thr[node]
                node = torch.where(go_left, self.left[node], self.right[node])
            out = out + self.val[node].sum(1)
        return out


class GpuTwin:
    def __init__(self, twin):
        self.dev = torch.device("cuda")
        self.vars = {v: _Var(ms, self.dev) for v, ms in twin.models.items()}

    @torch.no_grad() if torch is not None else (lambda f: f)
    def rollout(self, twin, ctx, horizon, member, pins, shifts, frozen_cols, scale_cols, noise):
        """noise: (horizon, var, rows). Returns (rows, horizon, var) as numpy."""
        dev, L = self.dev, len(ctx)
        t64 = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
        R = len(member)
        mem = torch.as_tensor(member, device=dev)
        X = torch.empty((L + horizon, len(twin.vars), R), dtype=torch.float64, device=dev)
        X[:L] = t64(ctx)[:, :, None]
        eps = t64(noise)
        pin = {twin.idx[v]: (torch.as_tensor(m, device=dev), t64(np.nan_to_num(x))) for v, (m, x) in pins.items()}
        spec = {v: (torch.as_tensor([l for _, l in s], device=dev),
                    torch.as_tensor([twin.idx[p] for p, _ in s], device=dev)) for v, s in twin.specs.items()}
        for t in range(L, L + horizon):
            X[t] = X[t - 1]
            for i, (m, x) in pin.items():
                X[t, i] = torch.where(m, x, X[t, i])
            for v in twin.order:
                if v in twin.levers:
                    continue
                i, (lags, cols) = twin.idx[v], spec[v]
                F = X[t - lags, cols].T.contiguous()
                if v in shifts:
                    F[:, frozen_cols[v]] = shifts[v]["base"]
                    if v in scale_cols:
                        F[:, scale_cols[v]] *= shifts[v]["scale"]["factor"]
                out = self.vars[v].predict(F, mem) + eps[t - L, i]
                if v in shifts:
                    out = out + shifts[v]["shift"]
                if v in twin.logv:
                    out = torch.exp(out) - twin.offset[v]
                out = out.clamp(twin.lo[i], twin.hi[i])
                if i in pin:
                    out = torch.where(pin[i][0], pin[i][1], out)
                X[t, i] = out
        return X[L:].permute(2, 0, 1).cpu().numpy()
