# Dispatch Lab — Sentry Agent Tracing Challenge

An AI agent that routes synthetic parcels to packing services with a local
SmolLM2-135M-Instruct model (ONNX Q4, CPU) and executes a tool per parcel.
The agent was instrumented with Sentry Agent Tracing (sentry-sdk 2.78.0) and a
real run was sent to Sentry project `dispatch-lab`.

## What the traces showed

- 24 routing batches, 192 parcels, 18 distinct model calls (174 cache hits),
  **1259 input tokens / 18 output tokens**, 192 tool calls (`chill` 182,
  `protect` 10, `standard` 0).
- Model-only routing was wrong often: **215/576** parcel labels were attached
  to the wrong ID when replies were joined by position; the fixed join by ID
  had **0/576** wrong IDs.
- Semantically, the tiny model picked the packing service badly: **443/576**
  position-replayed labels were wrong overall, improving to 363/576 for by-ID.
- The Sentry AI Agents dashboard shows 380 spans, 19 LLM calls (18 in the run
  + 1 probe transaction) and 192 tool calls for the experiment.

## Screenshots (Sentry project dispatch-lab)

- `screenshots/sentry-ai-agents-overview.png` — AI Agents Overview,
  LLM Calls by Model (SmolLM2-135M-Instruct), Tokens Used (1277), Tool Calls
  (192: chill 182, protect 10), and the list of agent runs.
- `screenshots/sentry-traces.png` — the 380-span trace list.
- `screenshots/sentry-trace-detail.png`, `screenshots/sentry-trace-03312780.png`
  — trace waterfall / AI Spans view.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r src/requirements.txt
# download the pinned model files (see MODEL-PINS.json in the original project)
export SENTRY_DSN=<your Sentry DSN>
cd src && ../.venv/bin/python -B live_sentry.py run-sentry-1
```

`src/live_sentry.py` sends agent traces to Sentry; `src/lab.py` is the
instrumented DispatchLab; `src/pilot.py` holds the deterministic tools and join.

## Honest limits

- Synthetic data only; no real customers, parcels, printers, or production
  system was touched.
- The model is a 135M-parameter local model; results are not a benchmark of
  larger models and not an estimate of production failure rates.
- The number of wrong labels depends on the deliberately mixed schedules.
- Sentry project: https://hacaton.sentry.io/projects/dispatch-lab/
