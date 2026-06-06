# Customer-Success AI Workflow (Simulation)

A runnable, end-to-end simulation of an AI-assisted **B2B SaaS Customer Success**
function. It walks a CSM's day through seven stages, from a morning health
review of the whole book of business down to routing individual escalations —
with per-stage token and cost accounting throughout.

> **Status: live.** All seven stages are fully implemented and make real
> Anthropic API calls, routed through `utils/llm.py` (`call_structured`), which
> constrains each response to a JSON schema and records token usage per stage on
> a shared `TokenTracker`. A final deterministic `evaluator` step runs structural
> and referential quality checks over every stage's output — no model calls, no
> token cost. Running the workflow requires an `ANTHROPIC_API_KEY`.

## Workflow stages

| # | Stage | Module | What it does | Model |
|---|-------|--------|--------------|-------|
| 1 | Account health review | `workflow/account_review.py` | Triage every account's health signals into a status | Haiku 4.5 |
| 2 | Prioritization | `workflow/prioritization.py` | Rank the worklist by urgency × value | Haiku 4.5 |
| 3 | Inbound issue handling | `workflow/issue_handler.py` | Triage tickets, then draft customer responses | Haiku 4.5 + Sonnet 4.6 |
| 4 | Check-in support | `workflow/checkin_support.py` | Build prep packs (agenda, talking points) for scheduled check-ins | Sonnet 4.6 |
| 5 | Output quality review | `workflow/quality_review.py` | Score junior CSM drafts against the quality standards | Sonnet 4.6 |
| 6 | Intervention planning | `workflow/intervention_planner.py` | Draft targeted plans for at-risk accounts | Sonnet 4.6 |
| 7 | Escalation routing | `workflow/escalation_router.py` | Route escalation-worthy items to the right owner | Haiku 4.5 |
| — | Quality evaluation | `workflow/evaluator.py` | Deterministic structural / referential checks over all outputs | _none (code only)_ |

### Model routing strategy

Two models, assigned by task type (per the project spec):

- **Claude Haiku 4.5** (`claude-haiku-4-5`) — **triage / classification**.
  High-volume, structured, low-stakes-per-item work: health triage, ranking,
  ticket classification, escalation routing. **$1.00 / 1M input, $5.00 / 1M output.**
- **Claude Sonnet 4.6** (`claude-sonnet-4-6`) — **complex reasoning / drafting**.
  Customer-facing prose and nuanced judgement: response drafting, check-in prep,
  quality evaluation, intervention planning. **$3.00 / 1M input, $15.00 / 1M output.**

Stage 3 (`issue_handler`) deliberately uses **both** — Haiku to triage each
ticket, Sonnet to draft the reply — to demonstrate intra-stage routing.

### Prioritization integrity guard

Early multi-run testing surfaced an intermittent failure in stage 2
(`prioritization`): on some runs the model would invent an account ID that was
never in the input (e.g. `A019`/`A020`) and emit one extra ranked entry,
tripping the `prioritization.coverage` and `prioritization.known_accounts`
evaluator checks. The model was reliable at *ordering* the worklist but not at
*membership*.

This is fixed in two layers in `workflow/prioritization.py`:

1. **Prompt** — explicit output rules: rank only the provided accounts, reuse
   each `account_id` verbatim, include every account exactly once, and never
   invent IDs.
2. **Deterministic reconciliation** — the stage no longer trusts the model's
   membership blindly. It reconciles the response against the exact set of
   accounts it was asked to rank: invented IDs and duplicates are dropped (the
   model's ordering is preserved), and any account the model omitted is appended
   with a priority defaulted from its health status. The ranked worklist is
   therefore guaranteed to cover the input set exactly, regardless of model
   behaviour.

## Project layout

```
cs-ai-workflow/
├── main.py                       # single entry point — runs all 7 stages
├── workflow/                     # one module per stage
│   ├── account_review.py
│   ├── prioritization.py
│   ├── issue_handler.py
│   ├── checkin_support.py
│   ├── quality_review.py
│   ├── intervention_planner.py
│   ├── escalation_router.py
│   └── evaluator.py              # deterministic post-run quality checks
├── utils/
│   ├── llm.py                    # Anthropic Messages API wrapper (structured output + usage)
│   └── token_tracker.py          # per-stage token + cost accounting
├── data/                         # synthetic input CSVs (provided)
├── outputs/                      # stage results written here as JSON (RUN_OUTPUT_DIR overrides)
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.10+.

```bash
cd cs-ai-workflow

# (recommended) create a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

The stages make live Anthropic API calls, so an API key is required:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
# or put it in a .env file and load it with python-dotenv
```

Data loading, the cost tracker, and the `evaluator` step use only the standard
library — but stages 1–7 will not run without a key.

## Run

```bash
python main.py
```

You'll see each stage execute, its output written to `outputs/<stage>.json`, a
token/cost summary table, and a quality-evaluation report. A full run over the
18-account sample book costs roughly **$0.50** and produces something like:

```
============================================================================
TOKEN USAGE & COST SUMMARY
============================================================================
Stage                   Model(s)                   Input    Output    Cost (USD)
----------------------------------------------------------------------------
account_review          haiku-4.5                 14,497     3,035        0.0297
prioritization          haiku-4.5                  4,027     1,063        0.0093
issue_handler           haiku-4.5, sonnet-4.6     12,517     5,225        0.0943
checkin_support         sonnet-4.6                 7,670     8,012        0.1432
quality_review          sonnet-4.6                 6,431     5,035        0.0948
intervention_planner    sonnet-4.6                 8,802     6,025        0.1168
escalation_router       haiku-4.5                 12,932       700        0.0164
----------------------------------------------------------------------------
TOTAL                                             66,876    29,095        0.5045
============================================================================
```

followed by the `evaluator` report — coverage, valid-enum, non-empty, and
referential checks per stage (exact counts vary run to run, since the numbers
come from live model output). The run exits non-zero if any hard check fails
(e.g. a stage references an account ID that isn't in `accounts.csv`).

### Repeated runs

`main.py` writes to `outputs/` by default; set `RUN_OUTPUT_DIR` to send a run's
artifacts to a different folder — useful for comparing runs side by side:

```bash
RUN_OUTPUT_DIR="outputs/run_3" python main.py
```

## How a stage works

Every stage builds a system prompt, a user message, and a JSON schema, then
hands them to one helper — `utils/llm.py:call_structured` — which owns all the
SDK boilerplate:

```python
result = call_structured(
    stage=STAGE,          # for the cost summary
    model=MODEL,          # HAIKU or SONNET, per the routing strategy
    system=SYSTEM_PROMPT,
    user=prompt,
    schema=_SCHEMA,       # response is constrained to this JSON Schema
    tracker=tracker,      # usage recorded here automatically
    max_tokens=512,
)
```

Internally it calls the Messages API with `output_config.format` (structured
outputs, so the response parses cleanly as JSON), then records usage:

```python
response = client.messages.create(
    model=model, max_tokens=max_tokens, system=system,
    messages=[{"role": "user", "content": user}],
    output_config={"format": {"type": "json_schema", "schema": schema}},
)
tracker.record_usage(stage, model, response.usage)   # input/output tokens + cost
```

`record_usage` reads `input_tokens` / `output_tokens` straight off the SDK's
`response.usage`, applies the per-model pricing, and rolls it into the stage's
running total. Centralizing the call here keeps the seven stage modules focused
on prompt-building and data-shaping.

## Quality evaluation

After the seven stages, `workflow/evaluator.py` runs a deterministic pass over
all the outputs — no model, no tokens. It asserts the properties the workflow is
supposed to guarantee: **coverage** (every input row produced an output row),
**valid enums** (statuses, priorities, severities, verdicts, destinations),
**non-empty** required fields, **referential** integrity (account IDs exist in
`accounts.csv`), and **cross-stage** consistency (drafts exist exactly where
triage asked for one; every flagged escalation got routed; plans target the
high-priority band). Hard-check failures make `main.py` exit non-zero; soft
expectations surface as warnings. The full report is also written to
`outputs/evaluation.json`.

## Input data

Synthetic CSVs in `data/`:

| File | Rows | Feeds |
|------|------|-------|
| `accounts.csv` | book of business: health scores, renewal, contract value, NPS | stages 1, 2, 3, 4, 6 |
| `usage_events.csv` | per-account usage / adoption signals | stage 1 |
| `support_tickets.csv` | inbound tickets: severity, sentiment, status | stages 3, 7 |
| `call_notes.csv` | prior call summaries, goals, follow-ups | stages 4, 6 |
| `scheduled_checkins.csv` | upcoming check-ins and topics | stage 4 |
| `junior_outputs.csv` | junior CSM drafts to be reviewed | stage 5 |
| `quality_standards.csv` | the review rubric (QS001–QS006) | stage 5 |
```
