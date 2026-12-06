"""CausalTwin API. Run from backend/:  uvicorn app.main:app --port 8000"""
from __future__ import annotations

import json
import math
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from twin.system import FAULTS, LEVERS

from .service import Service

svc: Service | None = None
STATIC = Path(os.environ.get("STATIC_DIR", Path(__file__).resolve().parents[2] / "frontend" / "dist"))
BENCH = Path(__file__).resolve().parents[1] / "bench" / "results.json"


@asynccontextmanager
async def lifespan(_: FastAPI):
    global svc
    svc = Service(tick_seconds=float(os.environ.get("TICK_SECONDS", "1.0")))
    threading.Thread(target=svc.run_forever, daemon=True).start()
    yield


app = FastAPI(title="CausalTwin", lifespan=lifespan)

CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
       "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'")


@app.middleware("http")
async def security_headers(request, call_next):
    r = await call_next(request)
    h = r.headers
    h["X-Content-Type-Options"] = "nosniff"
    h["X-Frame-Options"] = "DENY"
    h["Referrer-Policy"] = "no-referrer"
    h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    h["Cross-Origin-Opener-Policy"] = "same-origin"
    h["Strict-Transport-Security"] = "max-age=31536000"
    if not request.url.path.startswith(("/docs", "/redoc")):  # Swagger UI loads from a CDN
        h["Content-Security-Policy"] = CSP
    return r


def clean(x):
    """JSON-safe: numpy scalars/arrays, tuples, NaN."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if np.isnan(x) or np.isinf(x) else x
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class InjectReq(BaseModel):
    fault: str | None = None  # None / unknown = random hidden fault
    client: str | None = None  # random id of the browser tab (shared-demo notices)


class ClientReq(BaseModel):
    client: str | None = None


class DoReq(BaseModel):
    do: dict[str, float] = {}
    horizon: int = 40
    trigger: dict | None = None
    client: str | None = None


def _check_levers(do: dict) -> None:
    bad = [k for k in do if k not in LEVERS or not math.isfinite(do[k])]
    if bad:
        raise HTTPException(400, f"unknown levers or invalid values: {bad}")
    for k, v in do.items():  # the API is public: keep every setting inside its allowed range
        lo, hi = LEVERS[k]
        do[k] = min(max(v, lo), hi)


def _check_trigger(trigger: dict | None) -> None:
    if trigger is not None and not (isinstance(trigger.get("t"), int) and isinstance(trigger.get("type"), str)):
        raise HTTPException(400, "trigger needs an integer 't' and a string 'type'")


@app.get("/api/meta")
def meta():
    return clean({"faults": {k: v["desc"] for k, v in FAULTS.items()}, "levers": LEVERS,
                  "tick_seconds": svc.tick_seconds, "simulated_seconds_per_tick": 5})


@app.get("/api/state")
def state(since: int = -1):
    return clean(svc.state(since))


@app.get("/api/graph")
def graph():
    return clean(svc.graph_view())


@app.post("/api/inject")
def inject(req: InjectReq):
    return clean(svc.inject(req.fault, req.client))


@app.post("/api/reset")
def reset(req: ClientReq | None = None):
    return clean(svc.reset(req.client if req else None))


@app.post("/api/diagnose")
def diagnose():
    return clean(svc.diagnose())


@app.post("/api/whatif")
def whatif(req: DoReq):
    _check_levers(req.do)
    return clean(svc.whatif(req.do, max(10, min(req.horizon, 80))))


@app.post("/api/recommend")
def recommend():
    return clean(svc.recommend())


@app.post("/api/apply")
def apply(req: DoReq):
    _check_levers(req.do)
    _check_trigger(req.trigger)
    return clean(svc.apply(req.do, req.trigger, req.client))


@app.get("/api/verification")
def verification(id: int | None = None):
    return clean(svc.verification(id))


@app.post("/api/experiment")
def experiment():
    return clean(svc.experiment())


@app.get("/api/replay")
def replay():
    return clean(svc.replay())


@app.get("/api/scoreboard")
def scoreboard():
    return clean(svc.scoreboard())


@app.get("/api/benchmark")
def benchmark():
    out = json.loads(BENCH.read_text()) if BENCH.exists() else {}
    real = BENCH.with_name("rcaeval_results.json")
    if real.exists():
        out["real_systems"] = json.loads(real.read_text())
    return out


if STATIC.exists():
    app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = (STATIC / path).resolve()
        inside = f.is_relative_to(STATIC.resolve())  # never serve files outside the built app
        return FileResponse(f if path and inside and f.is_file() else STATIC / "index.html")
