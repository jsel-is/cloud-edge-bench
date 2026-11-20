# MEMOIR-MoP (shadow mode)

MEMOIR-MoP is an optional Memory-Conditioned Mixture of Planners. This phase
collects proposals and evidence; it never executes interventions. A real
counterfactual predictor and learned router are deliberately unavailable by
default. No accuracy, causal benefit, or QoS improvement is implied by a proposal.

Verified baseline collection and the gated replica-only predictor are documented
in [the data collection guide](../../../docs/memoir_mop_verified_data.md). They
support real resources, request-level latency windows and executor-linked outcomes
without assigning labels to shadow proposals.

## Integration and compatibility

The manager sends observations to MEMOIR through `ExternalHTTPControllerAdapter`.
The original `/act` path still extracts 21 telemetry/guidance features, calls
Dreamer once, learns from the previous observation, and returns the original
three-action replica decision. The manager's safety validator and Kubernetes
replica executor remain authoritative. Neither executor nor safety contracts
change, and MIND/HPA observation paths are unchanged.

After the original decision, MoP receives an isolated snapshot through a finite
queue (two waiting jobs, one daemon worker). State building, retrieval, routing,
proposals, feasibility, prediction, accounting and JSONL writes run in that worker.
Overload drops jobs and records counters in subsequent decisions. A stuck extension
can occupy one worker but cannot create further workers or stall `/act`. There is
no hard cancellation of a running Python extension. Shutdown may discard queued
shadow work. Snapshot copying adds a small synchronous cost proportional to the
metadata size; embeddings are excluded. Only install trusted planner/predictor
implementations.

When disabled, no MoP worker or artifacts are created. `dreamer.py`, its observation,
policy, training logic and checkpoint format are unchanged. The default LLM prompt
and guidance vector remain unchanged. Existing reward/normalization issues are
outside this extension's scope.

## Files and planners

| File | Responsibility |
| --- | --- |
| `schema.py`, `telemetry.py` | Explicit units, missing values, state snapshots, validated hypotheses and manager forwarding |
| `candidates.py`, `feasibility.py`, `costs.py` | Intervention construction, three-valued checks and accounting |
| `predictor.py` | Trained outcome-model protocol and unavailable default |
| `logger.py` | Append-only strict JSONL serialization |
| `mixture/base.py` | Common `propose(state) -> list[Proposal]` contract |
| `mixture/dreamer_planner.py` | P1: adapts the **already completed** effective Dreamer replica decision; no extra inference/training |
| `mixture/resource_planner.py` | P2: separate CPU/memory request/limit candidates from throttling, pressure and measured usage/headroom; utilization alone is insufficient |
| `mixture/graph_planner.py` | P3: downstream service candidates from dependency reachability plus measured service latency during end-to-end SLA breach; association, not causation |
| `mixture/recovery_planner.py` | P4: maintain proposals for uncertain critical telemetry, cooldown, repetition and oscillation; separate from mandatory safety |
| `mixture/gate.py` | Deterministic routing, trained utility-model protocol, training-record schema and deterministic fallback |
| `mixture/arbiter.py` | Deduplication, provenance, feasibility, prediction validation, uncertainty and cost/SLA selection |
| `mixture/decisions.py` | Optional OpenAI Decisions REST selector; bounded, memory-conditioned shadow judgments with abstention |
| `mixture/orchestrator.py` | Pipeline, bounded asynchronous runner, timings and exception isolation |
| `mixture/memory.py` | Independent intervention/outcome store, retrieval and measured planner statistics |
| `experiments.py` | Experiment configurations and nullable metric schema |

Existing files modified: `controllers/manager.py`, `api/gui/controller_routes.py`, `telemetry/collectors/collector.py`, `papers/memoir/config.py`,
`papers/memoir/server.py`, `papers/memoir/llm_supervisor.py`, and the MEMOIR README.
Tests live in `tests/test_memoir_mop.py`.

## Enable

Set these variables for the MEMOIR process. Also set `CEB_MEMOIR_MOP_ENABLED` in
the GUI/controller-manager process so it forwards structural graph evidence and
unit-bearing measurements. Restart the relevant processes normally.

```bash
export CEB_MEMOIR_MOP_ENABLED=true
export CEB_MEMOIR_MOP_MODE=shadow
export CEB_MEMOIR_MOP_ROUTER=deterministic
export CEB_MEMOIR_MOP_TOP_K=2
make memoir
```

Default: `CEB_MEMOIR_MOP_ENABLED=false`. Only `shadow` mode is accepted. Invalid
MoP startup configuration disables the extension and logs the error while the
original controller continues.

Optional variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CEB_MEMOIR_MOP_ROUTER` | `deterministic` | `deterministic`, `static`, `all`, `learned`, `memory_conditioned` |
| `CEB_MEMOIR_MOP_TOP_K` | `2` | Routing count 1–4; `all` always evaluates four |
| `CEB_MEMOIR_MOP_MEMORY` | `true` | Retrieve/store separate intervention memory |
| `CEB_MEMOIR_MOP_LLM_ASSISTED` | `false` | Optional telemetry-validated hypotheses in existing asynchronous LLM refresh |
| `CEB_MEMOIR_MOP_ARBITRATION` | `cost_aware` | `cost_aware` or `latency_only`; both require valid SLA-effectiveness predictions |
| `CEB_MEMOIR_MOP_SELECTOR` | `predictor` | `predictor` or optional `decisions` shadow selection |

Python `MoPConfig` exposes step sizes (250 millicores, 128 MiB, one replica),
allocation ceilings, cooldown/history window, queue/memory capacities, uncertainty,
temperature and learned utility coefficients. `CostConfig` exposes all cost
coefficients. P1 always preserves the real Dreamer decision rather than substituting
a configured replica step. Other replica candidates use `replica_step`.

Configure an actual SLA through manager config `mop_sla_threshold_ms` or explicit
`metadata.mop.sla_threshold_ms`; MoP does not silently assume the legacy 200 ms proxy
is the experiment's SLA. To collect an isolated new live run, set `CEB_MEMOIR_DATA`
to a new directory (this also gives the legacy controller fresh state). To retain
the current trained controller, keep its data directory: MoP appends exclusively
under its `mop/` subdirectory and never modifies the old memory or checkpoint.

The existing `PUT /api/controllers/config/memoir` accepts `mop_enabled` and a
positive `mop_sla_threshold_ms` for manager-side forwarding. The MEMOIR process
still requires its explicit environment switch to start the shadow worker.

## Optional OpenAI Decisions selection

The [Decisions API guide](https://developers.openai.com/api/docs/guides/decisions)
and [REST reference](https://developers.openai.com/api/reference/resources/decisions/methods/create)
define `POST https://api.openai.com/v1/decisions`. This integration uses `httpx`
(already required), a single `choice` question named `intervention_choice`, and
the documented default model `gpt-6-luna`. It does not use Responses/chat
completions, deploy a locally untrained model, or replace Qwen's supervisor.

Configure `OPENAI_API_KEY` through the agent's environment/secret mechanism, then
set these variables **in the MEMOIR process** alongside the shadow switches above:

```bash
export CEB_MEMOIR_MOP_SELECTOR=decisions
export CEB_MEMOIR_MOP_DECISIONS_MODEL=gpt-6-luna
export CEB_MEMOIR_MOP_DECISIONS_TIMEOUT_SECONDS=5
export CEB_MEMOIR_MOP_DECISIONS_INTERVAL_SECONDS=30
export CEB_MEMOIR_MOP_DECISIONS_MAX_STATE_AGE_SECONDS=60
```

Routing still uses the configured gate; API selection happens after proposals,
deduplication, feasibility and cost accounting. The API receives an `input_json`
evidence bundle: service/node telemetry with explicit units, endpoint P95 and SLA,
dependencies, measured network samples, recent interventions, validated hypotheses,
the completed Dreamer decision, retrieved intervention experiences, and candidate
costs/predictions. Keys, Kubernetes credentials and HTTP error bodies are excluded.
Only established feasible candidates with known nonnegative cost enter the choice
set; `abstain` is always an option. Unknown information stays missing.

Memory conditioning is retrieval, not model training. Both measured successes and
failures may be supplied from verified execution records. Shadow proposals,
unidentified measurements and outcomes later than the state have no success or
measured-outcome label in the API evidence. Prior API choices are stored under
`selection_judgment`; they never become predicted P95, measured outcomes or success.
Verified outcomes must first exist in the separate intervention memory; this
selector does not automatically import arbitrary experiment trial files.

API judgments are logged under `selection` with status `shadow_recommended` or
`no_recommendation`, plus candidate mapping, originating planners, confidence,
probabilities, model/version, token usage and elapsed API time. The unchanged
`arbitration` field retains the strict predictor-based result for comparison.
An API selection can therefore exist while `arbitration` abstains. Its
`evidence_type=unvalidated_model_judgment`, `sla_effectiveness_verified=false`,
`executed=false` and `actual_outcome=null` explicitly describe its evidential status.
Token usage is reported separately from resource-accounting CU. Billed API dollar
cost stays null because invoices/prices are not observed by this integration.

The single existing worker handles requests; `/act` never awaits them. Each API
request has a total deadline and HTTP timeouts, bounded input/response sizes,
at most 32 candidates, no automatic retries, and at most one attempt per configured
interval per agent. Default input/response limits are 64 KiB. Stale states, missing
endpoint P95/SLA/replica telemetry, missing keys, refusal, invalid model/answer/choice/
probability fields, unknown costs, and transport errors abstain with structured
reason codes. A state expiring during inference is rejected. Rate-limited jobs
abstain rather than reusing an old recommendation. No API choice changes the
returned Dreamer action or executes a Kubernetes write.

`CEB_MEMOIR_MOP_DECISIONS_MIN_CONFIDENCE` optionally sets an experimental confidence
threshold (default 0). API confidence is not an empirically calibrated probability
of satisfying the application's SLA; choose thresholds using held-out labels.

For a new isolated live suite, the runner copies the existing Dreamer checkpoint,
preserves source files, and restricts live writes to original MEMOIR frontend
replica actions. Use a **new** output directory:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
  -m experiments.mop_live_suite --selector decisions \
  --output storage/logs/agents/memoir/mop/decisions-study-new \
  --seconds 120 --interval 5
```

The runner checks for `OPENAI_API_KEY` before starting a Decisions study. Existing
`--selector predictor` behavior remains the default. The analysis command reports
API requests, shadow choices, abstention reasons and median API time separately
from the predictor arbiter. These experiments measure judgments and overhead;
shadow recommendations alone cannot establish action effectiveness or QoS gains.

## State and evidence contract

Observers may supply `observation.metadata.mop`, or the collector may supply
`telemetry["mop"]` for manager forwarding. Physical fields use explicit suffixes:

```json
{
  "services": [{
    "name": "frontend", "replicas": 2,
    "cpu_utilization_pct": 70, "memory_utilization_pct": 60,
    "cpu_request_millicores": 500, "cpu_limit_millicores": 1000,
    "memory_request_mib": 512, "memory_limit_mib": 1024,
    "cpu_usage_millicores": 350, "memory_usage_mib": 300,
    "cpu_throttled_ratio": 0.2, "memory_pressure": false,
    "p95_latency_ms": 140, "request_rate_rps": 25,
    "workload_change_ratio": 0.1,
    "placement_counts": {"edge-1": 2}, "eligible_nodes": ["edge-1"]
  }],
  "nodes": [{
    "name": "edge-1", "allocatable_cpu_millicores": 4000,
    "allocatable_memory_mib": 8192,
    "cpu_headroom_millicores": 1500, "memory_headroom_mib": 2048,
    "cpu_usage_headroom_millicores": 2000, "memory_usage_headroom_mib": 3000
  }],
  "dependencies": [],
  "p95_latency_ms": 160, "sla_threshold_ms": 200,
  "recent_interventions": []
}
```

This is an illustrative input contract, not a measured experiment. Allocations
and usage are **per replica, summed across containers**, and must describe a
homogeneous deployment. Headroom is node-wide. Request headroom means allocatable
minus reserved requests; usage headroom means allocatable minus measured usage.
`placement_counts` must cover every replica for vertical increases. `eligible_nodes`
must already reflect scheduling constraints. No scheduler feasibility is inferred
from normalized node percentages. Units are millicores (1000 = one core), MiB
(1024² bytes), milliseconds, requests/second, and UTC Unix seconds. Zero is a
valid measurement; absent, negative and nonfinite telemetry becomes `None`.

The manager forwards the existing graph's `service_call` endpoints. Synthetic edge
features are ignored. It converts **service-labelled** Prometheus `latency_p95`
(seconds) to milliseconds and request rate to requests/second, without substituting
P50/P99. Legacy utilization is forwarded only when live measurement provenance is
present. Existing collectors do not reliably distinguish missing requests from
zero or limits from fallback requests, so MoP leaves those physical fields missing.
End-to-end P95 is forwarded from identified traffic-generator measurements or the
explicit MoP contract; the legacy aggregate SLA summary may substitute P50, so it
is not sufficient in the manager adapter. Direct `/act` clients can still supply
the existing `metadata.sla.p95_latency_ms` contract when it is a measured P95.

The existing network-prober matrix acquisition also publishes a measured sidecar:
`telemetry.network_probe_measurements` -> `metadata.mop.network_latency_samples`
-> `InterventionState.network_latency_samples` -> decision logs and intervention
memory. It reuses the same Prometheus query, without a second acquisition. Samples
contain `source_node`, `destination_node`, `probe_duration_ms`, `measured_at` (UTC
seconds, or null), `source="network-prober"` and
`statistic="single_probe_duration"`. Explicit MoP payloads may supply the same list.
Invalid, negative, nonfinite, future-dated and mislabelled samples are excluded;
valid measured zeros are retained. Timestamps are preserved so future models can
apply freshness policies. Query failure clears the sidecar instead of reusing old
samples. An exporter with the expected `source`/`destination` labels must actually
be running for this acquisition to supply data.

The legacy matrix and graph inputs remain unchanged for existing controllers.
Their doubled `rtt_ms` values are derived, so MoP does not treat those as measured
RTT or read normalized graph feature vectors as measurements. Probe duration is
neither endpoint P95 nor an estimate of how a CPU/memory/replica change will affect
latency. It is retained as network evidence for inspection and future predictors;
it does not independently trigger service scaling or satisfy the arbiter's SLA
effectiveness check.

Resolving the strict predictor arbiter's `no_recommendation` requires three independent pieces:
observed telemetry sufficient to establish candidate feasibility and cost, a
measured endpoint P95/SLA contract, and an outcome predictor trained/validated on
identified interventions with measured subsequent outcomes. Forwarding a matrix
repairs observation coverage but cannot substitute for the third requirement.

Recent intervention entries contain `service`, `kind`, `timestamp`, `executed`.
The manager supplies a bounded history of accepted active replica patches after
MoP metadata forwarding starts. Dry runs, rejected actions and MoP recommendations
are excluded. This history is not durable across manager restarts. An empty
supplied history differs from unavailable history, which is logged as missing.

The optional LLM extension adds `bottleneck_hypotheses` alongside existing guidance:
suspected bottleneck, affected service, `supporting_telemetry_evidence` entries
(`service`, exact state `metric`, measured `value`), recommended planner IDs and
explanation. Every evidence value must match supplied telemetry, with evidence for
the affected service. Hypotheses are checked again against the decision snapshot.
They add only a small routing priority; they cannot establish feasibility,
counterfactual effectiveness, or permission to execute.

## Routing, feasibility and selection

Deterministic priorities: recovery evidence = 5, throttling/pressure or downstream
latency evidence or rapid workload change = 4, baseline Dreamer availability = 1.
Validated optional LLM suggestions add 0.5. Stable tie order is Dreamer, Resource,
Graph, Recovery. Select top K. Static routing uses a configured fixed order; all
routing runs all four. Routing scores are not success probabilities.

Learned routing requires an injected `GateModel` marked trained. Its estimates
must include all four planners. Utilities are
`P(success) - lambda_cost * expected_cost_cu - lambda_time * expected_time_ms`,
followed by stable temperature softmax. Coefficients therefore carry inverse CU
and inverse milliseconds. `learned` omits retrieved memory from the model input;
`memory_conditioned` supplies it. Missing/untrained/invalid/erroring models fall
back to deterministic routing. No model is trained or auto-loaded by this change.

Feasibility is `feasible`, `infeasible`, or `unknown`. Replica increases need
requests plus eligible-node headroom. Vertical request increases need complete
placement, request <= limit, and reservation headroom on every affected node.
Limit increases require configured ceilings, placements, measured usage and
physical usage headroom sufficient for worst-case newly allowed use. Decreases
must retain positive allocations, valid request/limit ordering, and enough
allocation for measured usage. Multi-node packing is deliberately conservative.

The arbiter deduplicates on kind, service, magnitude and request/limit dimension;
all originating planner IDs survive. It rejects infeasible/unknown actions,
unavailable/untrained/invalid/stale/wrong-scope predictions, SLA breaches and unknown
costs. Mean predicted end-to-end P95 is inflated by `uncertainty_multiplier * std`
when supplied, and any supplied calibrated upper bound is also enforced. This is
not a statistical SLA guarantee without a calibrated model. Uncertainty omitted
by a future model is logged as missing rather than invented.

Among accepted actions, cost-aware selection minimizes:

`lambda_resource * resource_cu + lambda_disruption * disruption_cu + lambda_operation * operation_cu`.

Resource cost covers the resulting requested CPU cores, memory GiB and replicas
over a fixed hour horizon across **all observed services**, so graph-targeted and
target-service actions use the same accounting baseline. Default core-hour and
GiB-hour prices are each 1 CU; replica-hour price is zero; horizon and lambdas are
1. Default non-maintain disruption/operation prices are 1/0.1 CU; maintain is zero.
These are configurable accounting assumptions, not measured disruption. Limit
increases do not silently increase charged requests. Calibrate prices and disruption
coefficients for a paper. `latency_only` chooses minimum conservative predicted
latency, retaining feasibility and SLA constraints, and logs costs where known.

## Artifacts, outcomes and experiments

Append-only files under `CEB_MEMOIR_DATA`:

* `mop/decisions.jsonl`: state/missing fields, retrieval summaries, selected planners,
  routing reasons/scores/weights/fallback, proposals/evidence, deduplicated candidate
  feasibility/prediction/cost/rejections, recommendation, timings, versions, full
  policy/cost configuration, shadow status and overload counters.
* `mop/intervention_memory.jsonl`: proposal and externally verified outcome records,
  independent of the old FAISS `memory.json`. Bounded RAM retention is by recency,
  not quality, so failed interventions remain available for learning. The JSONL
  audit itself grows over time.

Durations use a monotonic clock. Queue delay is measured separately from worker
processing and does not use the observation's wall timestamp. Worker processing
includes initialization/state building and memory storage, but excludes writing
its own decision log. Per-planner timings measure adapter work; the original
Dreamer inference duration is reported separately because P1 reuses that result.

Condensed example of the **expected default abstention** (the complete log contains
the state, all proposals and all candidate evaluations):

```json
{
  "experiment_id": "example",
  "shadow_mode": true,
  "selected_planners": ["resource", "dreamer"],
  "predictor_version": "unavailable-v1",
  "gate_version": "deterministic-v1",
  "arbitration": {
    "status": "no_recommendation",
    "recommendation": null,
    "reason": "No candidate has established feasibility and valid SLA effectiveness evidence"
  },
  "executed_by_mop": false,
  "actual_outcome": null
}
```

Shadow records always have `executed=false`, `success=null`, `actual_outcome=null`.
They cannot be relabelled successful from later telemetry. For controlled external
experiments, register a separate non-shadow `InterventionExperience` with a verified
execution ID, then attach `MeasuredOutcome` through `record_outcome`. Failed and
successful outcomes are retained; errors are computed only from matching measured
P95 and predictions. Retrieval uses shared observed features without imputing
zeros, and hides future measured outcomes during historical replay. Planner stats
count measured, executed trials separately from proposals. Aggregate stats are
descriptive and contain selection bias; they are not a learned causal gate.

`experiment_config` prepares original MEMOIR, static, all-planner, learned,
memory-conditioned, LLM-assisted, and deterministic arms; each supports top-1/2/4
and cost-aware/latency-only arbitration. `GateTrainingRecord` includes execution,
measured labels and optional selection propensity. `ExperimentMetrics` and
`MeasuredOutcome` support P95, SLA violations, resource consumption, costs, routing
and planner overhead, prediction error, planner-selection regret, recovery time
and oscillations. Unmeasured error/regret/recovery metrics remain null. The current
shadow logs cannot establish performance improvements or planner-selection regret
for unexecuted alternatives. Existing offline simulator results are not suitable
labels for real CPU/memory interventions without additional validated dynamics.

Recommended next experiment: collect paired baseline/shadow runs with identical
workload traces, compare top-1/2/4 and all-planner routing coverage, overhead,
feasibility-unknown rates and abstention reasons. First add reliable per-replica
requests/limits, throttling, memory pressure, physical node reservation/usage
headroom, endpoint P95 and execution acknowledgements. Then design controlled
intervention trials with measured outcomes and held-out traces to train/calibrate
an outcome model; only afterward evaluate routing and cost/QoS benefit.

## Validation

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_memoir_mop.py tests/test_memoir.py tests/test_memoir_scalability.py \
  tests/test_controller_encoding.py tests/test_controller_targets.py \
  tests/test_latency_metrics.py tests/test_graph.py tests/test_workload_view.py
```

The MoP tests also compare real Dreamer decisions, replay sizes and trained weights
with shadow enabled/disabled, test asynchronous overload/error isolation, and check
that MIND/HPA metadata remains unchanged. No live resource interventions or LLM
requests are required by these tests.
