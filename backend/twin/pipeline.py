"""End-to-end: telemetry history -> discovery -> canary experiments -> twin."""
from __future__ import annotations

import pandas as pd

from .discovery import Discoverer
from .experiments import run_canary, verify
from .model import Twin
from .system import KPIS, LEVERS, SLO, VARIABLES, System, generate_history


def build_twin(seed: int = 0, history_len: int = 4000, experiments: bool = True):
    history, events = generate_history(history_len, seed=seed)
    disc = Discoverer(VARIABLES, exogenous=set(LEVERS) | {"traffic_rps"})
    graph = disc.fit(history)
    report, data = None, history
    if experiments:
        live = System(seed + 50)
        live.run(300)
        exp, log = run_canary(live, seed=seed)
        graph, report = verify(graph, disc, history, exp, log)
        data = pd.concat([history, exp], ignore_index=True)
    twin = Twin(graph, list(LEVERS), KPIS, SLO).fit(data, seed=seed)
    return {"twin": twin, "graph": graph, "history": history, "events": events,
            "report": report, "data": data, "discoverer": disc}
