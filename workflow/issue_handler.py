"""Stage 3 — Inbound issue handling.

Processes open support tickets in two steps:
  1. Triage / classify each ticket (severity validation, category, sentiment).
  2. Draft a customer-facing response for the tickets that warrant one.

Models: this stage uses BOTH models, which is why it's a good illustration of
the routing strategy.
  - Triage/classification  -> Claude Haiku 4.5  (fast, cheap, structured)
  - Response drafting       -> Claude Sonnet 4.6 (customer-facing prose)
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import HAIKU, SONNET, TokenTracker

STAGE = "issue_handler"
TRIAGE_MODEL = HAIKU
DRAFT_MODEL = SONNET

TRIAGE_SYSTEM = (
    "You are a support-triage classifier for a B2B SaaS customer-success team. "
    "Given one support ticket and its account context, classify it. Confirm or "
    "correct the frontline severity based on the issue described. Decide whether "
    "the customer needs a CSM-drafted response, and whether the ticket should be "
    "escalated beyond first-line support (e.g. recurring/blocking technical "
    "failure, executive-sponsor frustration, or renewal-threatening impact). "
    "Give a one-line escalation reason (empty string if not escalating)."
)

DRAFT_SYSTEM = (
    "You are a senior customer-success manager writing a direct reply to a "
    "customer about their open support ticket. Be empathetic, specific, and "
    "concrete: acknowledge the issue, state what is being done and by whom, and "
    "give a clear next step or timeframe. No fluff, no over-promising. Ground the "
    "reply in the account context and the issue details provided."
)

_TRIAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string"},
        "severity": {
            "type": "string",
            "enum": ["low", "medium", "high", "critical"],
        },
        "sentiment": {"type": "string"},
        "needs_response": {"type": "boolean"},
        "escalate": {"type": "boolean"},
        "escalation_reason": {"type": "string"},
    },
    "required": [
        "category",
        "severity",
        "sentiment",
        "needs_response",
        "escalate",
        "escalation_reason",
    ],
    "additionalProperties": False,
}

_DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"draft_response": {"type": "string"}},
    "required": ["draft_response"],
    "additionalProperties": False,
}


def _account_context(account: dict[str, Any]) -> str:
    """Subset of account fields useful for triage/drafting."""
    keys = (
        "account_name",
        "segment",
        "contract_value",
        "renewal_date",
        "current_health_score",
        "csm_owner",
    )
    return json.dumps({k: account.get(k, "") for k in keys}, indent=2)


def run(
    support_tickets: list[dict[str, Any]],
    accounts: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Triage tickets and draft responses.

    Args:
        support_tickets: rows from support_tickets.csv
        accounts: rows from accounts.csv (for account context)
        tracker: shared token/cost tracker

    Returns:
        {"handled": [{ticket_id, account_id, triage, draft_response, ...}, ...]}
    """
    accounts_by_id = {a["account_id"]: a for a in accounts}

    handled: list[dict[str, Any]] = []
    for ticket in support_tickets:
        account = accounts_by_id.get(ticket["account_id"], {})
        context = _account_context(account)

        # Step 1 — triage (Haiku).
        triage = call_structured(
            stage=STAGE,
            model=TRIAGE_MODEL,
            system=TRIAGE_SYSTEM,
            user=(
                "ACCOUNT CONTEXT:\n"
                f"{context}\n\n"
                "SUPPORT TICKET:\n"
                f"{json.dumps(ticket, indent=2)}"
            ),
            schema=_TRIAGE_SCHEMA,
            tracker=tracker,
            max_tokens=384,
        )

        # Step 2 — draft a reply (Sonnet), only when triage says one is needed.
        draft_response = ""
        if triage["needs_response"]:
            draft = call_structured(
                stage=STAGE,
                model=DRAFT_MODEL,
                system=DRAFT_SYSTEM,
                user=(
                    "ACCOUNT CONTEXT:\n"
                    f"{context}\n\n"
                    "SUPPORT TICKET:\n"
                    f"{json.dumps(ticket, indent=2)}\n\n"
                    f"TRIAGE: category={triage['category']}, "
                    f"severity={triage['severity']}, "
                    f"sentiment={triage['sentiment']}"
                ),
                schema=_DRAFT_SCHEMA,
                tracker=tracker,
                max_tokens=1024,
            )
            draft_response = draft["draft_response"]

        handled.append(
            {
                "ticket_id": ticket["ticket_id"],
                "account_id": ticket["account_id"],
                "account_name": account.get("account_name", ""),
                "triage": {
                    "category": triage["category"],
                    "severity": triage["severity"],
                    "sentiment": triage["sentiment"],
                    "needs_response": triage["needs_response"],
                    "escalate": triage["escalate"],
                    "escalation_reason": triage["escalation_reason"],
                },
                "draft_response": draft_response,
            }
        )

    return {"handled": handled}
