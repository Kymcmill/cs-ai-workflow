"""Stage 4 — Customer check-in support.

For each upcoming scheduled check-in, assembles a prep pack: relevant account
context, prior call history and open follow-ups, the topics to cover, and a
drafted agenda / talking points the CSM can walk in with.

Model: Claude Sonnet 4.6 — this is drafting work that must weave together
history and goals into coherent, customer-ready prose.
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import SONNET, TokenTracker

STAGE = "checkin_support"
MODEL = SONNET

SYSTEM_PROMPT = (
    "You are a customer-success manager preparing for an upcoming customer "
    "check-in. Using the account context, the prior call history, and the "
    "topics to cover, produce a prep pack: a concise agenda, a set of concrete "
    "talking points (anchored to the customer's goals and any open risks), and "
    "the list of open follow-ups carried forward from previous calls. Be "
    "specific and customer-ready — the CSM should be able to walk in with this."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "agenda": {"type": "string"},
        "talking_points": {"type": "array", "items": {"type": "string"}},
        "open_follow_ups": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["agenda", "talking_points", "open_follow_ups"],
    "additionalProperties": False,
}


def _account_context(account: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "account_name",
        "segment",
        "contract_value",
        "renewal_date",
        "current_health_score",
        "product_usage_trend",
        "expansion_signal",
        "csm_owner",
    )
    return {k: account.get(k, "") for k in keys}


def run(
    scheduled_checkins: list[dict[str, Any]],
    accounts: list[dict[str, Any]],
    call_notes: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Build a prep pack per scheduled check-in.

    Args:
        scheduled_checkins: rows from scheduled_checkins.csv
        accounts: rows from accounts.csv (for account context)
        call_notes: rows from call_notes.csv (prior calls + open follow-ups)
        tracker: shared token/cost tracker

    Returns:
        {"prep_packs": [{checkin_id, account_id, agenda, talking_points, ...}]}
    """
    accounts_by_id = {a["account_id"]: a for a in accounts}
    notes_by_account: dict[str, list[dict[str, Any]]] = {}
    for note in call_notes:
        notes_by_account.setdefault(note["account_id"], []).append(note)

    prep_packs: list[dict[str, Any]] = []
    for checkin in scheduled_checkins:
        account = accounts_by_id.get(checkin["account_id"], {})
        notes = notes_by_account.get(checkin["account_id"], [])

        user = (
            "ACCOUNT CONTEXT:\n"
            f"{json.dumps(_account_context(account), indent=2)}\n\n"
            "SCHEDULED CHECK-IN:\n"
            f"{json.dumps(checkin, indent=2)}\n\n"
            "PRIOR CALL NOTES:\n"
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

        prep_packs.append(
            {
                "checkin_id": checkin["checkin_id"],
                "account_id": checkin["account_id"],
                "account_name": account.get("account_name", ""),
                "scheduled_date": checkin.get("scheduled_date", ""),
                "checkin_type": checkin.get("checkin_type", ""),
                "topics_to_cover": checkin.get("topics_to_cover", ""),
                "agenda": result["agenda"],
                "talking_points": result["talking_points"],
                "open_follow_ups": result["open_follow_ups"],
            }
        )

    return {"prep_packs": prep_packs}
