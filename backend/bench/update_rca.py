"""Re-score root cause only, on held-out seeds, and store it in results.json."""
import json

from bench.benchmark import OUT, bench_rca, build_twin

r = json.loads(OUT.read_text())
r["root_cause"] = bench_rca(build_twin(0)["twin"], range(901, 907))
OUT.write_text(json.dumps(r, indent=2))
print(json.dumps(r["root_cause"], indent=1))
