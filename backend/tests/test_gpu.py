import numpy as np
import pytest

from twin import gpu
from twin.pipeline import build_twin
from twin.system import System


@pytest.mark.skipif(gpu.torch is None or not gpu.torch.cuda.is_available(), reason="no CUDA device")
def test_gpu_rollouts_match_cpu(monkeypatch):
    import pandas as pd

    twin = build_twin(0, history_len=1500, experiments=False)["twin"]
    s = System(21)
    s.run(400)
    ctx = s.run(25, background=False)
    s.inject("bad_deploy")
    ctx = pd.DataFrame(ctx + s.run(30, background=False))
    shifts = twin.roots(twin.nowcast(ctx))
    dos = [{}, {"replicas": 9}, {"cache_size_gb": 5.0, "retry_limit": 1}]
    out = {}
    for dev in ("cpu", "cuda"):
        monkeypatch.setenv("CAUSALTWIN_DEVICE", dev)
        out[dev] = twin.simulate_many(ctx, dos, 20, 12, 0, shifts)
    np.testing.assert_allclose(out["cuda"], out["cpu"], rtol=1e-6, atol=1e-6)
