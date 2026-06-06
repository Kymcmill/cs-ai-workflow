"""Stage 1 — Daily account health review.

Scans every account's health signals (health score trend, usage trend, open
ticket volume, NPS, renewal proximity) and produces a per-account health
assessment: a status classification plus the signals that drove it.

Model: Claude Haiku 4.5 — this is high-volume triage/classification across the
full book of business, so the cheaper, faster model fits. Complex narrative
reasoning is deferred to later stages (prioritization, intervention planning).
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import HAIKU, TokenTracker

STAGE = "account_review"
MODEL = HAIKU

SYSTEM_PROMPT = (
    "You are a B2B SaaS customer-success analyst doing a daily account health "
    "triage. Given one account's CRM record and its recent product-usage "
    "events, classify the account's health and name the concrete signals that "
    "drove your call. Be terse and specific — cite numbers (score moves, ticket "
    "counts, usage direction), not vague impressions. Reserve CRITICAL for "
    "accounts with multiple severe signals or an imminent at-risk renewal."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["HEALTHY", "WATCH", "AT_RISK", "CRITICAL"],
        },
        "signals": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["status", "signals", "summary"],
    "additionalProperties": False,
}


def run(
    accounts: list[dict[str, Any]],
    usage_events: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Produce a health assessment per account.

    Args:
        accounts: rows from accounts.csv
        usage_events: rows from usage_events.csv (joined on account_id)
        tracker: shared token/cost tracker

    Returns:
        {"assessments": [{account_id, account_name, status, signals, ...}, ...]}
    """
    usage_by_account: dict[str, list[dict[str, Any]]] = {}
    for event in usage_events:
        usage_by_account.setdefault(event["account_id"], []).append(event)

    assessments: list[dict[str, Any]] = []
    for account in accounts:
        events = usage_by_account.get(account["account_id"], [])
        user = (
            "ACCOUNT RECORD:\n"
            f"{json.dumps(account, indent=2)}\n\n"
            "RECENT USAGE EVENTS:\n"
            f"{json.dumps(events, indent=2)}"
        )
        result = call_structured(
            stage=STAGE,
            model=MODEL,
            system=SYSTEM_PROMPT,
            user=user,
            schema=_SCHEMA,
            tracker=tracker,
            max_tokens=512,
        )
        assessments.append(
            {
                "account_id": account["account_id"],
                "account_name": account.get("account_name", ""),
                "status": result["status"],
                "signals": result["signals"],
                "summary": result["summary"],
            }
        )

    return {"assessments": assessments}
