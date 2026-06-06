"""Stage 6 — Targeted intervention planning.

For the high-priority / at-risk accounts surfaced by prioritization, drafts a
concrete intervention plan: the objective, the play (e.g. executive outreach,
adoption push, renewal save), owner, sequenced steps, and timing — grounded in
the account's health signals and recent call history.

Model: Claude Sonnet 4.6 — multi-factor planning and customer-ready drafting.
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import SONNET, TokenTracker

STAGE = "intervention_planner"
MODEL = SONNET

# Only plan interventions for accounts at or above this priority.
PLAN_PRIORITIES = {"P0", "P1"}

SYSTEM_PROMPT = (
    "You are a customer-success strategist building an intervention plan for a "
    "high-priority account. Using the health assessment, the priority/value "
    "context, and recent call history, produce a focused plan: a clear "
    "objective, the play to run, a sequenced list of owner-tagged steps, the "
    "primary owner, and the timing. Be concrete and grounded in the specific "
    "signals — no generic 'engage the customer' filler."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "objective": {"type": "string"},
        "play": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "string"}},
        "owner": {"type": "string"},
        "timing": {"type": "string"},
    },
    "required": ["objective", "play", "steps", "owner", "timing"],
    "additionalProperties": False,
}


def run(
    ranked: list[dict[str, Any]],
    assessments: list[dict[str, Any]],
    call_notes: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Draft intervention plans for high-priority accounts.

    Args:
        ranked: output of prioritization (ranked worklist)
        assessments: output of account_review (per-account signals)
        call_notes: rows from call_notes.csv (recent history)
        tracker: shared token/cost tracker

    Returns:
        {"plans": [{account_id, objective, play, steps, owner, timing, ...}]}
    """
    assessment_by_id = {a["account_id"]: a for a in assessments}
    notes_by_account: dict[str, list[dict[str, Any]]] = {}
    for note in call_notes:
        notes_by_account.setdefault(note["account_id"], []).append(note)

    # Prioritization is live, so target the high-priority band. Fall back to the
    # full list only if nothing landed in P0/P1.
    targets = [
        r for r in ranked if r.get("priority") in PLAN_PRIORITIES
    ] or ranked

    plans: list[dict[str, Any]] = []
    for target in targets:
        assessment = assessment_by_id.get(target["account_id"], {})
        notes = notes_by_account.get(target["account_id"], [])

        user = (
            "PRIORITY CONTEXT:\n"
            f"{json.dumps(target, indent=2)}\n\n"
            "HEALTH ASSESSMENT:\n"
            f"{json.dumps(assessment, indent=2)}\n\n"
            "RECENT CALL NOTES:\n"
            f"{json.dumps(notes, indent=2)}"
        )
        result = call_structured(
            stage=STAGE,
            model=MODEL,
            system=SYSTEM_PROMPT,
            user=user,
            schema=_SCHEMA,
            tracker=tracker,
            max_tokens=1536,
        )

        plans.append(
            {
                "account_id": target["account_id"],
                "account_name": target.get("account_name", ""),
                "priority": target.get("priority", ""),
                "objective": result["objective"],
                "play": result["play"],
                "steps": result["steps"],
                "owner": result["owner"],
                "timing": result["timing"],
            }
        )

    return {"plans": plans}
