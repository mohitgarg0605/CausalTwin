"""Runtime: the live system ticking in real time, the twin watching it, and
the closed loop (detect -> diagnose -> recommend -> apply -> verify -> learn)."""
from __future__ import annotations

from dataclasses import replace
import pickle
import random
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from twin.discovery import CausalGraph, score
from twin.experiments import lever_effects, run_canary, verify
from twin.model import Twin
from twin.pipeline import build_twin
from twin.rca import diagnose
from twin.recommend import recommend
from twin.system import (DEFAULT_LEVERS, FAULTS, KPIS, LEVERS, SLO, SLO_FAULTS, TRUE_EDGES, VARIABLES, System,
                         slo_breached)

CACHE = Path(__file__).parent / ".twin_cache.pkl"
BUFFER = 900          # ticks of telemetry kept in memory (75 simulated minutes)
CONTEXT = 90          # ticks the twin looks at when diagnosing / deciding
VERIFY_TICKS = 40     # how long an applied fix is tracked against its prediction
SETTLE = 7            # healthy ticks needed after repaired_t before a new fault


class Service:
    def __init__(self, tick_seconds: float = 1.0, seed: int = 7):
        self.lock = threading.RLock()
        self.tick_seconds = tick_seconds
        self.system = System(seed)
        self.system.busy_hours = True  # live demo keeps traffic where faults visibly hurt
        self.rows: list[dict] = []
        self.version = 1
        self.versions: list[dict] = []
        self.verifications: list[dict] = []
        self.challenges: list[dict] = []
        self.busy: str | None = None
        # the live demo is shared: each page tells its own actions from other visitors'
        self.last_action: dict | None = None
        self.repaired_t = -1  # when an operator last repaired everything
        self._load_twin()
        self.system.run(1)  # warm
        for _ in range(120):  # some live history so the twin has a baseline
            self.rows.append(self.system.step())

    # --- twin lifecycle --------------------------------------------------
    def _load_twin(self) -> None:
        if CACHE.exists():
            built = pickle.loads(CACHE.read_bytes())
        else:
            built = build_twin(0)
            CACHE.write_bytes(pickle.dumps(built))
        self.twin: Twin = built["twin"]
        self.graph = built["graph"]
        self.data: pd.DataFrame = built["data"]
        self.discoverer = built["discoverer"]
        self.telemetry: pd.DataFrame = built["history"]
        self.obs_score = score(self.discoverer.fit(self.telemetry), TRUE_EDGES)
        self._record_version("Initial twin: discovery on 5.5h of telemetry + canary experiments")

    def _record_version(self, note: str) -> None:
        self.versions.append({"version": self.version, "note": note, "t": self.system.t,
                              "score": score(self.graph, TRUE_EDGES),
                              "n_edges": len(self.graph.edges),
                              "n_verified": sum(e.status == "verified" for e in self.graph.edges)})

    # --- live loop ---------------------------------------------------------
    def run_forever(self) -> None:
        while True:
            start = time.time()
            with self.lock:
                obs = self.system.step()
                self.rows.append(obs)
                del self.rows[:-BUFFER]
                # bounded memory on a long-running server (forks copy the whole system)
                if len(self.system.events) > 3000:
                    del self.system.events[:-2000]
                self._update_verifications(obs)
            time.sleep(max(0.0, self.tick_seconds - (time.time() - start)))

    def context(self, n: int = CONTEXT, since_repair: bool = False) -> pd.DataFrame:
        """The last n ticks. since_repair: start at the last operator repair, so an
        earlier, already repaired incident does not pollute the next diagnosis
        (back-to-back use dropped accuracy from 13/16 to 9/16, measured)."""
        with self.lock:
            rows = self.rows[-n:]
            if since_repair:
                rows = [r for r in rows if r["t"] >= self.repaired_t] or rows
            return pd.DataFrame(rows)

    def state(self, since: int = -1) -> dict:
        with self.lock:
            rows = [r for r in self.rows if r["t"] > since][-300:]
            last = self.rows[-1]
            recent = self.rows[-6:]
            return {
                "t": last["t"],
                "rows": rows,
                "events": [e for e in self.system.events if e["t"] > last["t"] - BUFFER
                           and e.get("source") != "autoscaler"][-60:],
                "levers": dict(self.system.levers),
                "slo": SLO,
                "breached": sum(slo_breached(r) for r in recent) >= 3,
                "incident_active": bool(self.system.faults),
                "busy": self.busy,
                "version": self.version,
                "last_action": self.last_action,
            }

    def _act(self, kind: str, client: str | None) -> int:
        seq = (self.last_action or {"seq": 0})["seq"] + 1
        self.last_action = {"seq": seq, "kind": kind, "by": (client or "")[:40]}
        return seq

    # --- break it yourself ------------------------------------------------------
    def _time_to_red(self, fault: str, ticks: int = 120) -> int | None:
        """Seconds until this fault would visibly hurt users (status turns red), checked on a copy."""
        sim = self.system.fork()
        sim.clear_faults()
        sim.inject(fault)
        hist = []
        for t in range(ticks):
            hist.append(slo_breached(sim.step()))
            if sum(hist[-6:]) >= 3:
                return t + 1
        return None

    def inject(self, fault: str | None, client: str | None = None) -> dict:
        # right after a repair, let the shop settle first: the twin needs ~10 healthy
        # seconds as a baseline (back-to-back: 11/16 right without, 13/16 with, = fresh start)
        with self.lock:
            wait = self.repaired_t + SETTLE - self.system.t
        if wait > 0:
            time.sleep(min(wait, SETTLE) * self.tick_seconds)
        with self.lock:
            self._act("inject", client)
            if fault in FAULTS:
                name = fault
            else:
                # a hidden fault should be visible to users; at quiet times some are not
                # prefer faults that will visibly hurt users soon, but keep at least 3
                # options so the hidden fault stays a real guessing game
                # prefer faults users feel within ~20 s, so the button visibly does something
                red = {f: self._time_to_red(f) for f in SLO_FAULTS}
                for limit in (20, 60, 120):
                    pool = [f for f, s in red.items() if s is not None and s <= limit]
                    if len(pool) >= 3:
                        break
                name = random.choice(pool if len(pool) >= 3 else SLO_FAULTS)
            self.system.clear_faults()
            self.system.inject(name)
            ch = {"id": len(self.challenges) + 1, "fault": name, "t": self.system.t,
                  "blind": fault not in FAULTS, "diagnosis": None, "correct": None}
            self.challenges.append(ch)
            return {"id": ch["id"], "t": ch["t"], "blind": ch["blind"],
                    "fault": None if ch["blind"] else name}

    def reset(self, client: str | None = None) -> dict:
        with self.lock:
            self._act("reset", client)
            self.repaired_t = self.system.t + 3  # a few ticks for queues to drain
            self.system.clear_faults()
            self.system.overrides = {}
            # size the fleet for today's traffic (about 65% busy), as it normally is
            load = float(np.mean([r["traffic_rps"] for r in self.rows[-20:]]))
            self.system.set_lever("replicas", max(4, int(np.ceil(load / 72))), source="operator")
            for k, v in DEFAULT_LEVERS.items():
                if k == "replicas":
                    continue
                self.system.set_lever(k, v, source="operator")
            return {"ok": True}

    def scoreboard(self) -> dict:
        done = [c for c in self.challenges if c["correct"] is not None]
        return {"challenges": [self._public(c) for c in self.challenges][-20:],
                "solved": sum(c["correct"] for c in done), "attempted": len(done)}

    def _public(self, c: dict) -> dict:
        reveal = c["diagnosis"] is not None or not c["blind"]
        return {**c, "fault": c["fault"] if reveal else "hidden",
                "fault_desc": FAULTS[c["fault"]]["desc"] if reveal else None}

    # --- diagnose / decide ------------------------------------------------------
    def diagnose(self) -> dict:
        ctx = self.context(since_repair=True)
        with self.lock:
            events = list(self.system.events)
        res = diagnose(self.twin, ctx, events)
        top = res["ranking"][0]["variable"] if res["ranking"] else None
        # an early guess (users not hurt yet) is not graded: only a diagnosis of a real failure counts
        with self.lock:
            red_now = sum(slo_breached(r) for r in self.rows[-6:]) >= 3
            graded = top and (res["severity"] > 0.05 or red_now)  # users are being hurt by this incident
            open_ = [c for c in self.challenges if c["diagnosis"] is None]
            if open_ and graded:
                c = open_[-1]
                c["diagnosis"] = top
                c["diagnosed_after_s"] = round((self.system.t - c["t"]) * self.tick_seconds, 1)
                c["correct"] = top in FAULTS[c["fault"]]["roots"]
                res["challenge"] = self._public(c)
        return res

    def whatif(self, do: dict, horizon: int = 40) -> dict:
        ctx = self.context()
        sims = self.twin.simulate_many(ctx, [{}, do], horizon, n=40, seed=0)
        out = {"horizon": horizon, "t0": int(ctx["t"].iloc[-1]), "evidence": {}}
        for name, paths in zip(("baseline", "intervention"), sims):
            out[name] = {"summary": self.twin.summarize(paths, window=15), "bands": self._bands(paths)}
        for v, val in do.items():
            lo, hi = self.twin.evidence_range(v)
            out["evidence"][v] = {"range": [lo, hi], "inside": lo <= val <= hi}
        return out

    def _bands(self, paths: np.ndarray) -> dict:
        bands = {}
        for k in KPIS + ["api_cpu", "db_latency_ms"]:
            bands[k] = {q: x.round(5).tolist() for q, x in self.twin.band(paths, k).items()}
        return bands

    def recommend(self) -> dict:
        ctx = self.context(since_repair=True)
        with self.lock:
            events = list(self.system.events)
        return recommend(self.twin, ctx, events)

    def replay(self) -> dict:
        """'What if it never happened?' Counterfactual replay of the current
        incident with the root mechanism repaired from the onset."""
        ctx = self.context(since_repair=True)
        broken = self.twin.nowcast(ctx)
        roots = self.twin.roots(broken)
        X = ctx[self.twin.vars].to_numpy(dtype=float)
        onset = self.twin.detect_onset(X)
        U = self.twin.abduce(ctx)
        cf = self.twin.replay(ctx, U, repair={v: 0.0 for v in roots}, start=onset)
        return {"t": ctx["t"].tolist(), "onset_t": int(ctx["t"].iloc[onset]), "repaired": list(roots),
                "actual": {k: ctx[k].round(4).tolist() for k in KPIS},
                "counterfactual": {k: cf[:, self.twin.idx[k]].round(4).tolist() for k in KPIS}}

    # --- apply & verify -------------------------------------------------------------
    def apply(self, do: dict, trigger: dict | None = None, client: str | None = None) -> dict:
        ctx = self.context(since_repair=True)
        shifts = self.twin.roots(self.twin.nowcast(ctx))
        if trigger:  # predicted rollback = the broken mechanism restored
            shifts = {}
        paths = self.twin.simulate_many(ctx, [do], VERIFY_TICKS, n=40, seed=0, shifts=shifts)[0]
        with self.lock:
            self._act("apply", client)
            rolled = self.system.rollback(trigger) if trigger else None
            for k, v in do.items():
                self.system.set_lever(k, v, source="causaltwin")
                if k == "replicas":
                    self.system.overrides["replicas"] = v  # hold it: autoscaler must not undo the fix
            ver = {"id": len(self.verifications) + 1, "t0": self.system.t, "do": do,
                   "rollback": trigger, "rollback_effective": rolled,
                   "predicted": self._bands(paths), "actual": {k: [] for k in KPIS},
                   "done": False}
            self.verifications.append(ver)
        return {"verification_id": ver["id"]}

    def _update_verifications(self, obs: dict) -> None:
        for v in self.verifications:
            if v["done"]:
                continue
            for k in KPIS:
                v["actual"][k].append(obs[k])
            n = len(v["actual"][KPIS[0]])
            if n >= VERIFY_TICKS:
                v["done"] = True
                v.update(self._grade(v))
                threading.Thread(target=self.learn, args=(v,), daemon=True).start()

    def _grade(self, v: dict) -> dict:
        out = {}
        for k in KPIS:
            act = np.array(v["actual"][k])
            med = np.array(v["predicted"][k]["p50"])
            out[k] = {"pred_settled": float(med[-15:].mean()), "actual_settled": float(act[-15:].mean())}
        out["slo_restored"] = bool(np.mean([a > SLO["p99_latency_ms"] for a in v["actual"]["p99_latency_ms"][-15:]]) < 0.2
                                   and np.mean([a > SLO["error_rate"] for a in v["actual"]["error_rate"][-15:]]) < 0.2)
        return {"grade": out}

    def verification(self, vid: int | None = None) -> dict:
        with self.lock:
            if not self.verifications or (vid is not None and not 1 <= vid <= len(self.verifications)):
                return {}
            v = self.verifications[-1] if vid is None else self.verifications[vid - 1]
            return {**v, "track_record": self.track_record()}

    def track_record(self) -> dict:
        done = [v for v in self.verifications if v["done"]]
        if not done:
            return {"n": 0}
        return {"n": len(done), "slo_restored": sum(v["grade"]["slo_restored"] for v in done)}

    # --- learning ------------------------------------------------------------
    def learn(self, verification: dict | None = None) -> None:
        """Fold what just happened (the intervention and its outcome) into the
        twin's data and refit the mechanisms on the current graph."""
        with self.lock:
            if self.busy:
                return
            self.busy = "learning from outcome"
            # only the healthy tail after the fix: learning from the outage itself
            # teaches the twin that broken is normal (it then raises false alarms)
            tail = self.rows[-(VERIFY_TICKS - 15):]
            if any(slo_breached(r) for r in tail):
                self.busy = None
                return
            new = pd.DataFrame(tail)
        try:
            data = pd.concat([self.data, new], ignore_index=True)
            twin = Twin(self.twin.graph, list(LEVERS), KPIS, SLO).fit(data)
            with self.lock:
                self.twin, self.data = twin, data
                self.version += 1
                self._record_version(f"Learned from applied fix #{verification['id']}" if verification else "Refit")
        finally:
            self.busy = None

    def experiment(self) -> dict:
        """Canary experiment on a fork of the live system; verify / orient /
        refute edges."""
        with self.lock:
            if self.busy:
                return {"error": f"busy: {self.busy}"}
            self.busy = "running canary experiment"
            live = self.system.fork()
            if self.system.faults or any(slo_breached(r) for r in self.rows[-20:]):
                self.busy = None
                return {"error": "The system is failing. Experiments only run on a healthy system."}
            rows = pd.DataFrame(self.rows[-20:])
            known = pd.concat([self.data, rows], ignore_index=True)
        try:
            exp, log = run_canary(live, rounds=3, arm_ticks=20, seed=int(time.time()) % 1000)
            before = {e.key(): e.status for e in self.graph.edges}
            graph, report = verify(self.graph, self.discoverer, known, exp, log)
            # A short experiment only settles the lever links it tested, so it updates
            # the map's evidence and nothing else. Redrawing the map or retraining on
            # it made diagnosis worse (77 -> 60 of 108 right, measured).
            tested = {e.key(): e for e in graph.edges if e.status == "verified"}
            edges = [replace(e, status="verified" if e.key() in tested else e.status) for e in self.graph.edges]
            have = {e.key() for e in edges}
            graph = CausalGraph(self.graph.variables, edges + [e for k, e in tested.items() if k not in have],
                                self.graph.memory)
            effects = lever_effects(exp, log)
            with self.lock:
                self.graph = graph
                self.version += 1
                self._record_version(f"Canary experiment: {len(report['verified'])} edges verified, "
                                     f"{len(report['refuted'])} without effect")
            newly = [list(k) for k in report["verified"] if before.get(k) != "verified"]
            return {"verified": [list(k) for k in report["verified"]], "newly_verified": newly,
                    "refuted": [list(k) for k in report["refuted"]],
                    "effects": {L: {m: round(r["effect"], 4) for m, r in ms.items() if r["p"] < 0.01}
                                for L, ms in effects.items()},
                    "arms": len(log), "ticks": len(exp)}
        finally:
            self.busy = None

    def graph_view(self) -> dict:
        g = self.graph
        return {"version": self.version, "variables": VARIABLES, "levers": list(LEVERS), "kpis": KPIS,
                "memory": sorted(g.memory),
                "edges": [{"src": e.src, "dst": e.dst, "lag": e.lag, "strength": round(e.strength, 3),
                           "directed": e.directed, "confidence": e.confidence, "status": e.status} for e in g.edges],
                "versions": self.versions,
                "observational_score": self.obs_score}
