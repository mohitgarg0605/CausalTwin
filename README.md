# CausalTwin

**It finds why a system is failing, picks the smallest fix, applies it, and checks whether it worked.**

SNH'26, AI track, challenge SNH-AI-01.

**Live app: https://causaltwin-361518961258.asia-south1.run.app** (short link: [bit.ly/mohitcausaltwin](https://bit.ly/mohitcausaltwin))

## Submission

| Field | Value |
|---|---|
| Registration ID | SNH-FHS959N2 |
| Project ID | SNH-AI-01 |
| Name | Mohit Garg |
| Presentation | [Deck (PDF, Google Drive)](https://drive.google.com/file/d/1YG1i0VHeCbJ-VUS7oalQ4d62w6TYc8MU/view?usp=sharing) |
| Demo video | [youtu.be/NP3fabVklhc](https://youtu.be/NP3fabVklhc) |
| Live app | https://causaltwin-361518961258.asia-south1.run.app (short: [bit.ly/mohitcausaltwin](https://bit.ly/mohitcausaltwin)) |
| Source code | https://github.com/mohitgarg0605/CausalTwin |

## Try it

Open the live app and press **Guided demo** (about 100 seconds), or **Break it** and see if the twin can find a fault it was not told about.

Everyone who opens the page shares one live system, so another visitor may break it while you watch.

## The problem

Ordinary AI can say "this metric moves with the failure". It cannot say "changing this will stop the failure".
In our system, adding servers looks unrelated to CPU load (correlation 0.03), because the autoscaler hides the link. An experiment shows the link is strong.

## How it works

| Step | What happens |
|---|---|
| 1. Watch | A small online-shop system runs live: API, cache, database, job queue. Failures come from real queueing and retries. The twin sees only its metrics and change log, never its code. |
| 2. Map causes | Finds which metric drives which, using lagged conditional-independence tests. |
| 3. Experiment | Changes one setting at a time on a copy of the system. Only these links are marked "proven". |
| 4. Diagnose | Replays the failure with one suspect repaired at a time and measures how much of the failure disappears. |
| 5. Choose a fix | Simulates many fixes, stress-tests them with 25% more traffic, and picks the cheapest that holds. |
| 6. Apply and check | Applies it to the live system and shows prediction against reality. |

## Results

Faults were generated with random seeds not used to tune the code being scored. Run `python -m bench.benchmark` from `backend/` to reproduce.

**Fixing the failure** (29 incidents, one action each, applied to the live system)

| Method | Fixed | Extra cost per hour |
|---|---|---|
| **CausalTwin** | **28 (97%)** | **$0.61** |
| Turn everything to maximum | 29 (100%) | $3.26 |
| Rule: undo the last change, else 20 servers | 19 (66%) | $0.70 |
| Always 20 servers | 14 (48%) | $1.19 |
| Correlation-based ML | 9 (31%) | $0.36 |
| Linear causal twin | 6 (21%) | $0.93 |

Prices are illustrative. An earlier version scored 18 of 24 on a different set, where the rule scored 22.

**Finding the cause** (54 incidents)

| Method | Right first | In top 3 |
|---|---|---|
| **CausalTwin** | **78%** | **93%** |
| Metric that changed most | 52% | 72% |
| Metric most correlated with latency | 30% | 56% |

In app-like conditions, on fresh faults, it was right first in 77 of 108 (71%): 38 of 54 when nine hidden faults were injected one after another, and 39 of 54 for single faults. When the fault was clearly hurting users in those sessions, it was right 23 of 29 times (79%). Earlier versions scored between 59% and 89% on other sets of 27.

**Real systems, outside benchmark** ([RCAEval](https://github.com/phamquiluan/RCAEval): Online Boutique, Sock Shop and Train Ticket running on Kubernetes, with real injected faults)

We ran CausalTwin's onset-anchored scoring on recorded metrics from systems we did not build. A fault is judged as a persistent shift: each metric gets its typical upward deviation over the first 5 minutes after the fault, not its biggest spike. This is one step of the twin, not the whole twin: recorded data has no settings to experiment on or fixes to apply.

The method was developed on RE1 (375 cases), then frozen and run once on RE2 (270 cases it had never seen). Baselines were run by us on the same data and windows. BARO follows the authors' published code.

| RE2, held out (AC@1 / Avg@5) | Online Boutique | Sock Shop | Train Ticket |
|---|---|---|---|
| **CausalTwin** | **0.87 / 0.96** | **0.88 / 0.97** | **0.53 / 0.86** |
| BARO (FSE'24) | 0.73 / 0.92 | 0.83 / 0.94 | 0.36 / 0.74 |
| N-Sigma | 0.88 / 0.96 | 0.82 / 0.93 | 0.50 / 0.75 |

The RCAEval paper reports BARO at 0.80 Avg@5 on RE2 Train Ticket, so CausalTwin's 0.86 beats the published figure too. AC@1 is the share of cases where the right service is named first. Avg@5 averages AC@1 to AC@5. Reproduce with `python -m bench.rcaeval ob ss tt RE2-ob RE2-ss RE2-tt` after downloading the data to `data_ext/rcaeval`.

What did not work: our full "broken mechanism" score (a metric its causes cannot explain) scored well below BARO on RE1 (Avg@5 0.63 vs 0.84 on Online Boutique). It is left out of this result.

## Limits

- The live demo and the fixing results use our own simulated system. Only root-cause ranking was tested on real systems.
- Exact numbers are rough. Reality landed inside the simulated spread only about 61% of the time, so the app claims no interval.
- Using forecasts alone, it picked a working fix in 5 of 11 cases. The stress test and cause map do much of the work.
- The cause map is partial (F1 about 0.49). Arrows between two metrics are working assumptions.
- "Proven" means changing the setting changes the metric, possibly through something in between.
- Connection leaks and network slowdowns are its weakest diagnoses (about half right).
- In change-triggered faults, the bad change is usually the most recent one, which makes "undo it" easier than in real life.

## Run it

```bash
cd frontend && npm ci && npm run build
cd ../backend && pip install -r requirements.txt
uvicorn app.main:app --port 8000      # http://localhost:8000
python -m pytest                      # tests
pip install -r requirements-gpu.txt   # optional: NVIDIA GPU, about 12x faster large simulations
```

The live app runs the `Dockerfile` on Google Cloud Run, as one always-on copy:

```bash
gcloud run deploy causaltwin --source . --region asia-south1 --cpu 2 --memory 2Gi   --min-instances 1 --max-instances 1 --no-cpu-throttling --allow-unauthenticated
```

## Disclosure

- **AI assistance:** built with Claude Code (Anthropic), which wrote much of the code under the author's direction. No AI model is called while the app runs.
- **Libraries:** NumPy, pandas, SciPy, scikit-learn, NetworkX, FastAPI, Uvicorn, PyTorch (optional), React, Vite, React Flow, Recharts.
- **Data:** the demo and fixing results use the simulator in this repository. The real-system test uses the public RCAEval dataset (Pham et al., 2024/2025), which is not stored in this repository.
- **Ideas:** the discovery step follows PCMCI (Runge et al., 2019); counterfactuals follow Pearl's abduction, action, prediction. Both are our own implementations. Public repositories for the same challenge were reviewed for their approach; no code was copied.
