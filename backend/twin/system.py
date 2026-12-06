"""The live system the twin watches: a small e-commerce microservice platform.

gateway -> api (replicas) -> cache -> db (connection pool)
                          -> job queue -> workers -> db

Nothing here is a regression equation. Latency and failures emerge from
queues filling up, connection pools saturating, timeouts and client retries
feeding load back in (retry storms). The twin only ever sees `step()`'s
telemetry, never this code.

One tick = 5 simulated seconds. Rates are per second.
"""
from __future__ import annotations

import copy
import math

import numpy as np

DT = 5.0  # seconds per tick
TIMEOUT_MS = 1000.0
SIGMA = 0.55  # spread of the per-request latency distribution (lognormal)

# Knobs an operator can turn. Bounds keep the UI and the recommender honest.
LEVERS = {
    "replicas": (2, 20),
    "cache_size_gb": (1.0, 16.0),
    "db_pool_size": (10, 120),
    "retry_limit": (0, 5),
    "workers": (2, 24),
}
DEFAULT_LEVERS = {"replicas": 6, "cache_size_gb": 4.0, "db_pool_size": 30, "retry_limit": 2, "workers": 8}

# Telemetry the twin sees (levers are observed too).
METRICS = [
    "traffic_rps", "api_cpu", "retry_rps", "cache_hit", "db_qps",
    "db_latency_ms", "pool_util", "worker_queue", "p99_latency_ms", "error_rate",
]
VARIABLES = list(LEVERS) + METRICS
EXTERNAL = {"traffic_rps"}  # load that arrives from outside; nobody here controls it
KPIS = ["p99_latency_ms", "error_rate"]
SLO = {"p99_latency_ms": 500.0, "error_rate": 0.02}

# Ground truth, documented for scoring discovery only (summary graph: direct
# effects at any lag). Derived from the mechanics in `step()`.
TRUE_EDGES = {
    ("traffic_rps", "api_cpu"), ("replicas", "api_cpu"), ("retry_rps", "api_cpu"),
    ("error_rate", "retry_rps"), ("retry_limit", "retry_rps"), ("traffic_rps", "retry_rps"),
    ("cache_size_gb", "cache_hit"),
    ("traffic_rps", "db_qps"), ("retry_rps", "db_qps"), ("cache_hit", "db_qps"), ("workers", "db_qps"),
    ("worker_queue", "db_qps"),
    ("db_qps", "db_latency_ms"),
    ("db_qps", "pool_util"), ("db_latency_ms", "pool_util"), ("db_pool_size", "pool_util"),
    ("traffic_rps", "worker_queue"), ("workers", "worker_queue"),
    ("api_cpu", "p99_latency_ms"), ("cache_hit", "p99_latency_ms"), ("db_latency_ms", "p99_latency_ms"),
    ("pool_util", "p99_latency_ms"),
    ("p99_latency_ms", "error_rate"), ("pool_util", "error_rate"),
    ("api_cpu", "replicas"),  # autoscaler: the classic correlation trap
}

# Hidden faults the twin must diagnose. `event` = what shows up in the event
# log (None = silent, as most real faults are).
FAULTS = {
    "bad_deploy": {"event": "deploy", "roots": ["api_cpu"], "desc": "New release halves API throughput"},
    "db_missing_index": {"event": "db_migration", "roots": ["db_latency_ms"], "desc": "Migration dropped an index; DB capacity collapses"},
    "cache_node_loss": {"event": None, "roots": ["cache_hit"], "desc": "A cache node died; effective cache shrinks"},
    "pool_leak": {"event": None, "roots": ["pool_util"], "desc": "Connection leak slowly drains the DB pool"},
    "noisy_neighbor": {"event": None, "roots": ["api_cpu"], "desc": "Co-tenant steals CPU from API hosts"},
    "network_degradation": {"event": None, "roots": ["db_latency_ms"], "desc": "Packet loss adds latency to every DB call"},
    "worker_crash": {"event": None, "roots": ["worker_queue"], "desc": "Most workers crash-loop; jobs back up"},
    "traffic_surge": {"event": None, "roots": ["traffic_rps"], "desc": "Flash sale doubles traffic"},
    # a config push changes a lever (retry_limit) and a hidden client timeout (error mechanism)
    "retry_misconfig": {"event": "config_change", "roots": ["retry_limit", "error_rate"], "desc": "Client config push: timeout 1s->120ms, retries 5"},
}

SLO_FAULTS = [f for f in FAULTS if f != "worker_crash"]  # the silent one never hits users


def _p_exceed(mean_ms: float, threshold: float) -> float:
    """P(latency > threshold) for a lognormal with the given mean."""
    mu = math.log(max(mean_ms, 1e-3)) - SIGMA**2 / 2
    z = (math.log(threshold) - mu) / SIGMA
    return 0.5 * math.erfc(z / math.sqrt(2))


class System:
    def __init__(self, seed: int = 0, levers: dict | None = None, autoscale: bool = True):
        self.rng = np.random.default_rng(seed)
        self.levers = dict(DEFAULT_LEVERS, **(levers or {}))
        self.autoscale = autoscale
        self.t = 0
        self.faults: dict[str, int] = {}  # name -> tick it started
        self.overrides: dict[str, float] = {}  # do(): pinned lever values
        # internal state
        self.backlog = 0.0
        self.retry_next = 0.0
        self.hit = 0.85
        self.worker_queue = 0.0
        self.prev_error = 0.0
        self.leak = 0.0
        self.spike_until = -1
        self.timeout_ms = TIMEOUT_MS
        self.cpu_hist: list[float] = []
        self.events: list[dict] = []

    # --- control surface -------------------------------------------------
    def set_lever(self, name: str, value: float, source: str = "operator") -> None:
        lo, hi = LEVERS[name]
        value = float(np.clip(value, lo, hi))
        if name in ("replicas", "db_pool_size", "retry_limit", "workers"):
            value = round(value)
        else:
            value = round(value, 2)
        self.levers[name] = value
        self.events.append({"t": self.t, "type": "config_change", "detail": f"{name}={value}", "source": source})

    def inject(self, fault: str) -> None:
        self.faults[fault] = self.t
        ev = FAULTS[fault]["event"]
        if fault == "retry_misconfig":
            self.levers["retry_limit"] = 5
            self.timeout_ms = 120.0
        if ev:
            self.events.append({"t": self.t, "type": ev, "detail": "", "source": "change"})

    def rollback(self, event: dict) -> bool:
        """Revert a change event. Only faults that change introduced go away
        (rolling back an innocent deploy fixes nothing, as in real life)."""
        hit = [f for f, t0 in self.faults.items() if t0 == event["t"] and FAULTS[f]["event"] == event["type"]]
        for f in hit:
            del self.faults[f]
            if f == "retry_misconfig":
                self.levers["retry_limit"] = DEFAULT_LEVERS["retry_limit"]
                self.timeout_ms = TIMEOUT_MS
        self.events.append({"t": self.t, "type": "rollback", "detail": f"{event['type']}@{event['t']}", "source": "operator"})
        return bool(hit)

    def clear_faults(self) -> None:
        self.faults.clear()
        self.leak = 0.0
        self.timeout_ms = TIMEOUT_MS

    def fork(self) -> "System":
        """Exact copy (same RNG state) for counterfactual ground truth."""
        return copy.deepcopy(self)

    # --- dynamics ---------------------------------------------------------
    def _random_operations(self) -> None:
        """Background noise of a real platform: harmless deploys, traffic bumps,
        occasional manual config changes. Gives the twin natural variation and
        plenty of red herrings."""
        r = self.rng.random
        # live demo: background noise must never break the shop by itself, or a
        # visitor sees it fail with nobody touching it (it did ~4x/hour)
        demo = getattr(self, "busy_hours", False)
        if r() < 0.004:
            self.events.append({"t": self.t, "type": "deploy", "detail": "routine release", "source": "change"})
        if r() < 0.003:
            self.spike_until = self.t + int(self.rng.integers(20, 60))
            self.events.append({"t": self.t, "type": "traffic_spike", "detail": "", "source": "external"})
        if r() < 0.012 and not self.faults:  # change freeze during incidents
            name = self.rng.choice(["cache_size_gb", "db_pool_size", "workers", "retry_limit"])
            lo, hi = LEVERS[name]
            cur = DEFAULT_LEVERS[name]
            low = 1.0 if demo else 0.6  # demo: only harmless changes (never shrink below the default)
            new = cur * self.rng.uniform(low, 1.6) if name != "retry_limit" else self.rng.integers(1, 3)
            self.set_lever(name, float(np.clip(new, lo, hi)), source="operator")

    def _autoscaler(self, cpu: float) -> None:
        self.cpu_hist.append(cpu)
        del self.cpu_hist[:-6]  # only the last 6 ticks are ever used
        if not self.autoscale or "replicas" in self.overrides or self.t % 6:
            return
        avg = float(np.mean(self.cpu_hist[-6:]))
        rep = self.levers["replicas"]
        if avg > 0.75 and rep < LEVERS["replicas"][1]:
            self.set_lever("replicas", rep + 1, source="autoscaler")
        elif avg < 0.35 and rep > 4:
            self.set_lever("replicas", rep - 1, source="autoscaler")

    def step(self, background: bool = True) -> dict:
        rng, f, L = self.rng, self.faults, dict(self.levers, **self.overrides)
        if background:
            self._random_operations()
            L = dict(self.levers, **self.overrides)

        # traffic: daily-ish cycle + noise + spikes
        base = 420 + 140 * math.sin(2 * math.pi * self.t / 1440)
        if getattr(self, "busy_hours", False):
            # live demo only: stay in the busier half of the day, where faults hurt users
            base = 520 + 40 * math.sin(2 * math.pi * self.t / 1440)
        traffic = base * rng.lognormal(0, 0.06)
        if self.t < self.spike_until:
            traffic *= 1.12 if getattr(self, "busy_hours", False) else 1.4  # demo: a bump, not an outage
        if "traffic_surge" in f:
            traffic *= 2.0

        # API tier: capacity from replicas, degraded by faults
        per_replica = 110.0
        svc_ms = 15.0
        if "bad_deploy" in f:
            per_replica *= 0.45
        if "noisy_neighbor" in f:
            per_replica *= 0.5
        capacity = L["replicas"] * per_replica * rng.lognormal(0, 0.03)
        retries = self.retry_next
        load = traffic + retries
        served = min(load + self.backlog / DT, capacity)
        self.backlog = max(0.0, self.backlog + (load - served) * DT)
        dropped = max(0.0, self.backlog - capacity * 2.0) / DT  # waited past client patience
        self.backlog = min(self.backlog, capacity * 2.0)
        util = min(load / capacity, 0.97)
        cpu = min(1.0, load / capacity)
        api_ms = svc_ms * (1 + util / (1 - util)) + 1000 * self.backlog / max(capacity, 1)

        # cache: hit ratio relaxes toward what the effective size supports
        size = L["cache_size_gb"] * (0.45 if "cache_node_loss" in f else 1.0)
        target = 0.95 * (1 - math.exp(-size / 2.2))
        self.hit += (target - self.hit) * 0.15 + rng.normal(0, 0.004)
        self.hit = float(np.clip(self.hit, 0.0, 0.99))

        # workers / async jobs
        worker_cap = L["workers"] * 20.0 * (0.25 if "worker_crash" in f else 1.0)
        jobs_in = 0.15 * served
        drained = min(self.worker_queue / DT + jobs_in, worker_cap)
        self.worker_queue = max(0.0, self.worker_queue + (jobs_in - drained) * DT)

        # database: queries from cache misses + workers
        db_qps = served * (1 - self.hit) * 1.2 + drained * 0.8
        db_cap = 480.0 * (0.4 if "db_missing_index" in f else 1.0) * rng.lognormal(0, 0.03)
        db_util = min(db_qps / db_cap, 0.985)
        db_ms = 6.0 * (1 + db_util / (1 - db_util)) + (90.0 if "network_degradation" in f else 0.0)
        db_ms *= rng.lognormal(0, 0.04)

        # connection pool (Little's law), with optional leak
        if "pool_leak" in f:
            self.leak = min(0.7, self.leak + 0.01)
        pool = L["db_pool_size"] * (1 - self.leak)
        in_use = db_qps * (db_ms + 60.0) / 1000.0  # connection held for the transaction
        pool_util = in_use / max(pool, 1.0)
        pool_wait_ms = 0.0 if pool_util < 0.9 else min(1500.0, 1200.0 * (pool_util - 0.9) ** 1.5)  # acquire timeout
        pool_fail = float(np.clip((pool_util - 1.0) * 0.6, 0.0, 0.9))

        # end-to-end request latency and failures
        miss = 1 - self.hit
        mean_ms = 4.0 + api_ms + miss * (db_ms * 3 + pool_wait_ms) + 1.5
        p99 = min(4000.0, mean_ms * math.exp(2.326 * SIGMA - SIGMA**2 / 2)) * rng.lognormal(0, 0.03)  # gateway cap
        timeouts = _p_exceed(mean_ms, self.timeout_ms)
        error = 1 - (1 - timeouts) * (1 - miss * pool_fail)
        error = float(np.clip(error + rng.normal(0, 0.0015), 0.0, 1.0))

        # client retries feed back next tick (the retry storm loop)
        failed = served * error + dropped
        error = float(min(1.0, failed / max(load, 1.0)))
        # each client retries at most retry_limit times, so the storm is bounded
        self.retry_next = min(failed * 0.2 * L["retry_limit"], traffic * L["retry_limit"] * 0.3)
        self.prev_error = error

        self._autoscaler(cpu)
        obs = {
            **{k: float(L[k]) for k in LEVERS},
            "traffic_rps": traffic,
            "api_cpu": cpu,
            "retry_rps": retries,
            "cache_hit": self.hit,
            "db_qps": db_qps,
            "db_latency_ms": db_ms,
            "pool_util": pool_util,
            "worker_queue": self.worker_queue,
            "p99_latency_ms": p99,
            "error_rate": error,
        }
        obs["t"] = self.t
        self.t += 1
        return obs

    def run(self, n: int, background: bool = True) -> list[dict]:
        return [self.step(background) for _ in range(n)]


def generate_history(n: int = 4000, seed: int = 0, incidents: bool = True):
    """Telemetry a real platform would have on disk: normal operation with
    past incidents that were eventually resolved. Returns (DataFrame, events)."""
    import pandas as pd

    sys_ = System(seed)
    rng = np.random.default_rng(seed + 1000)
    rows, until = [], -1
    for t in range(n):
        if incidents and not sys_.faults and t > 200 and rng.random() < 0.004:
            sys_.inject(str(rng.choice(list(FAULTS))))
            until = t + int(rng.integers(30, 90))
        if sys_.faults and t >= until:
            sys_.clear_faults()
            sys_.set_lever("retry_limit", DEFAULT_LEVERS["retry_limit"], source="operator")
        rows.append(sys_.step())
    return pd.DataFrame(rows), sys_.events


def slo_breached(obs: dict) -> bool:
    return obs["p99_latency_ms"] > SLO["p99_latency_ms"] or obs["error_rate"] > SLO["error_rate"]
