import numpy as np
import pytest

from twin.discovery import Discoverer, score
from twin.experiments import lever_effects, run_canary, verify
from twin.system import FAULTS, LEVERS, TRUE_EDGES, VARIABLES, System, generate_history, slo_breached


@pytest.fixture(scope="module")
def history():
    return generate_history(4000, seed=0)[0]


@pytest.fixture(scope="module")
def discoverer():
    return Discoverer(VARIABLES, exogenous=set(LEVERS) | {"traffic_rps"})


def test_normal_operation_is_mostly_healthy():
    rows = System(0).run(2000)
    assert np.mean([slo_breached(r) for r in rows]) < 0.05


@pytest.mark.parametrize("fault", [f for f in FAULTS if f not in ("worker_crash", "noisy_neighbor")])
def test_faults_breach_slo_and_recover(fault):
    s = System(1)
    s.run(300)
    s.inject(fault)
    during = s.run(60)[20:]
    assert np.mean([slo_breached(r) for r in during]) > 0.5, fault
    s.clear_faults()
    s.set_lever("retry_limit", 2)
    after = s.run(150)[-30:]
    assert np.mean([slo_breached(r) for r in after]) < 0.2, fault


def test_fork_is_an_exact_counterfactual():
    a = System(3)
    a.run(100)
    b = a.fork()
    assert a.run(20) == b.run(20)


def test_discovery_beats_chance_and_finds_core_edges(history, discoverer):
    g = discoverer.fit(history)
    s = score(g, TRUE_EDGES)
    assert s["precision"] >= 0.55 and s["skeleton_f1"] >= 0.5
    keys = {e.key() for e in g.edges}
    assert ("error_rate", "retry_rps") in keys and ("traffic_rps", "api_cpu") in keys


def test_canary_experiment_reveals_autoscaler_masked_lever(history):
    live = System(50)
    live.run(300)
    exp, log = run_canary(live, seed=0)
    eff = lever_effects(exp, log)
    # observationally replicas and cpu are ~uncorrelated; the experiment shows the effect
    assert abs(np.corrcoef(history.replicas, history.api_cpu)[0, 1]) < 0.2
    assert eff["replicas"]["api_cpu"]["p"] < 1e-3 and eff["replicas"]["api_cpu"]["effect"] < 0
    assert eff["workers"]["p99_latency_ms"]["p"] > 0.01  # workers don't touch user latency


def test_experiments_improve_the_graph(history, discoverer):
    live = System(50)
    live.run(300)
    g = discoverer.fit(history)
    exp, log = run_canary(live, seed=0)
    g2, report = verify(g, discoverer, history, exp, log)
    before, after = score(g, TRUE_EDGES), score(g2, TRUE_EDGES)
    # experiments orient and prune: fewer structural errors, fewer ambiguous edges
    assert after["shd"] < before["shd"] and after["n_ambiguous"] < before["n_ambiguous"]
    assert after["f1"] >= before["f1"]
    assert any(e.status == "verified" for e in g2.edges)
