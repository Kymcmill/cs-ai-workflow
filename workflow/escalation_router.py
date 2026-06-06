"""Stage 7 — Escalation routing.

Final stage. Looks across the handled issues and account assessments for items
that need escalation, and routes each to the right destination (e.g. Support
Engineering, Renewals/Account Exec, Product, CSM Manager) with a reason and an
urgency level.

Model: Claude Haiku 4.5 — routing is a classification task: map a flagged item
to a destination + urgency. The reasoning about whether to escalate already
happened upstream (issue triage, intervention planning).
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import HAIKU, TokenTracker

STAGE = "escalation_router"
MODEL = HAIKU

# Reference set of routing destinations the router maps onto.
DESTINATIONS = (
    "Support Engineering",
    "Renewals / Account Exec",
    "Product",
    "CSM Manager",
    "Executive Sponsor",
)

SYSTEM_PROMPT = (
    "You are an escalation router for a customer-success team. An upstream "
    "triage step has already flagged the ticket below for escalation. Your job "
    "is to route it: pick the single best destination owner, set an urgency "
    "level, and give a one-line reason. Choose the destination strictly from the "
    "allowed list.\n\n"
    "Destinations:\n"
    "  Support Engineering     — technical defects, recurring/blocking failures\n"
    "  Renewals / Account Exec — renewal or churn risk, commercial concerns\n"
    "  Product                 — missing capability, roadmap/feature gaps\n"
    "  CSM Manager             — relationship/coverage issues needing oversight\n"
    "  Executive Sponsor       — executive-level dissatisfaction or strategic risk"
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "destination": {"type": "string", "enum": list(DESTINATIONS)},
        "urgency": {
            "type": "string",
            "enum": ["LOW", "MEDIUM", "HIGH", "URGENT"],
        },
        "reason": {"type": "string"},
    },
    "required": ["destination", "urgency", "reason"],
    "additionalProperties": False,
}


def run(
    handled_issues: list[dict[str, Any]],
    assessments: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Route escalation-worthy items to owners.

    Args:
        handled_issues: output of issue_handler (triaged tickets)
        assessments: output of account_review (per-account signals)
        tracker: shared token/cost tracker

    Returns:
        {"routings": [{source, account_id, destination, urgency, reason, ...}]}
    """
    assessment_by_id = {a["account_id"]: a for a in assessments}

    routings: list[dict[str, Any]] = []
    for issue in handled_issues:
        triage = issue.get("triage", {})
        # Only route what triage flagged for escalation.
        if not triage.get("escalate"):
            continue

        assessment = assessment_by_id.get(issue.get("account_id", ""), {})
        user = (
            "FLAGGED TICKET:\n"
            f"{json.dumps(issue, indent=2)}\n\n"
            "ACCOUNT HEALTH ASSESSMENT:\n"
            f"{json.dumps(assessment, indent=2)}"
        )
        result = call_structured(
            stage=STAGE,
            model=MODEL,
            system=SYSTEM_PROMPT,
            user=user,
            schema=_SCHEMA,
            tracker=tracker,
            max_tokens=384,
        )

        routings.append(
            {
                "source": "support_ticket",
                "source_id": issue.get("ticket_id", ""),
                "account_id": issue.get("account_id", ""),
                "account_name": issue.get("account_name", ""),
                "destination": result["destination"],
                "urgency": result["urgency"],
                "reason": result["reason"],
            }
        )

    return {"routings": routings}
