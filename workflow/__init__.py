"""Customer-success workflow stages.

Each module exposes a ``run(...)`` function and ``STAGE`` / ``MODEL`` constants.
The stages are designed to run in order; later stages consume the output of
earlier ones (see main.py for the orchestration).

  1. account_review        - daily account health review        (Haiku)
  2. prioritization        - rank the worklist                  (Haiku)
  3. issue_handler         - triage + draft ticket responses    (Haiku + Sonnet)
  4. checkin_support       - prep packs for scheduled check-ins (Sonnet)
  5. quality_review        - score junior outputs vs standards  (Sonnet)
  6. intervention_planner  - plans for at-risk accounts         (Sonnet)
  7. escalation_router     - route escalations to owners        (Haiku)

A final ``evaluator`` step runs deterministic quality checks over the seven
stages' outputs; it makes no model calls and records no token usage.
"""

from . import (
    account_review,
    checkin_support,
    escalation_router,
    evaluator,
    intervention_planner,
    issue_handler,
    prioritization,
    quality_review,
)

__all__ = [
    "account_review",
    "prioritization",
    "issue_handler",
    "checkin_support",
    "quality_review",
    "intervention_planner",
    "escalation_router",
    "evaluator",
]
