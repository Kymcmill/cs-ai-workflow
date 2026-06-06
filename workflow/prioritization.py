"""Stage 2 — Prioritization.

Takes the health assessments from stage 1, weighs them against business context
(contract value, renewal proximity, expansion signal), and produces a ranked
worklist so the CSM knows which accounts to act on first today.

Model: Claude Haiku 4.5 — scoring and ranking is a lightweight, structured task
that does not need the larger model. The whole book is ranked in a single call
so the model can compare accounts against each other.
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import HAIKU, TokenTracker

STAGE = "prioritization"
MODEL = HAIKU

SYSTEM_PROMPT = (
    "You are a customer-success lead triaging today's worklist. You are given "
    "every account's health assessment plus its business context (contract "
    "value, renewal date, expansion signal). Assign each account a priority and "
    "a one-line reason, then return them sorted most-urgent-first.\n\n"
    "Priority bands:\n"
    "  P0 — act today; renewal/churn risk is imminent or revenue at stake is high\n"
    "  P1 — act this week; clear risk or a time-bound expansion opportunity\n"
    "  P2 — monitor; minor or non-urgent signals\n"
    "  P3 — healthy; no action needed\n\n"
    "Weigh urgency (health status) against value (contract size, renewal "
    "proximity). A CRITICAL low-value account and a WATCH account with a large "
    "renewal next month can both be high priority.\n\n"
    "STRICT OUTPUT RULES:\n"
    "  - Rank ONLY the accounts given to you. Do not invent accounts.\n"
    "  - Use each provided account_id verbatim, exactly as written. Never make "
    "up an account_id that is not in the input.\n"
    "  - Include every provided account exactly once — no omissions, no "
    "duplicates. The number of ranked entries must equal the number of accounts "
    "you were given."
)

# Health status -> priority band, used only as a fallback when the model fails
# to rank an account that was in the input.
_FALLBACK_PRIORITY = {
    "CRITICAL": "P0",
    "AT_RISK": "P1",
    "WATCH": "P2",
    "HEALTHY": "P3",
}

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ranked": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["P0", "P1", "P2", "P3"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["account_id", "priority", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["ranked"],
    "additionalProperties": False,
}


def run(
    assessments: list[dict[str, Any]],
    accounts: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Rank accounts by urgency × value.

    Args:
        assessments: output of account_review (list of per-account assessments)
        accounts: rows from accounts.csv (for contract_value, renewal_date, ...)
        tracker: shared token/cost tracker

    Returns:
        {"ranked": [{rank, account_id, priority, reason, ...}, ...]}
    """
    accounts_by_id = {a["account_id"]: a for a in accounts}

    # Compact, model-facing view: the assessment plus the few business fields
    # that drive prioritization.
    worklist = [
        {
            "account_id": a["account_id"],
            "account_name": a.get("account_name", ""),
            "status": a.get("status", ""),
            "signals": a.get("signals", []),
            "contract_value": accounts_by_id.get(a["account_id"], {}).get(
                "contract_value", ""
            ),
            "renewal_date": accounts_by_id.get(a["account_id"], {}).get(
                "renewal_date", ""
            ),
            "expansion_signal": accounts_by_id.get(a["account_id"], {}).get(
                "expansion_signal", ""
            ),
        }
        for a in assessments
    ]

    user = (
        "Today's date is 2026-06-06.\n\n"
        "ACCOUNTS TO PRIORITIZE:\n"
        f"{json.dumps(worklist, indent=2)}"
    )
    result = call_structured(
        stage=STAGE,
        model=MODEL,
        system=SYSTEM_PROMPT,
        user=user,
        schema=_SCHEMA,
        tracker=tracker,
        max_tokens=4096,
    )

    # Reconcile the model's ranking against the exact set of accounts we asked
    # it to rank. The model can hallucinate an account_id that was never in the
    # input, rank the same account twice, or drop one — all of which break the
    # worklist's coverage guarantee. We trust the model's *ordering* but enforce
    # the *membership* deterministically.
    known = {w["account_id"]: w for w in worklist}
    by_id = {item["account_id"]: item for item in result["ranked"]}

    reconciled: list[dict[str, Any]] = []
    seen: set[str] = set()
    # Keep the model's order, dropping invented ids and duplicates.
    for item in result["ranked"]:
        aid = item["account_id"]
        if aid not in known or aid in seen:
            continue
        seen.add(aid)
        reconciled.append(item)
    # Append any provided account the model failed to rank, preserving input
    # order, defaulting its priority from the health status.
    for aid, w in known.items():
        if aid in seen:
            continue
        seen.add(aid)
        reconciled.append(
            {
                "account_id": aid,
                "priority": _FALLBACK_PRIORITY.get(w.get("status", ""), "P2"),
                "reason": "Not ranked by model; priority defaulted from health status.",
            }
        )

    # Re-join the priority/reason onto local data and stamp the rank from the
    # reconciled most-urgent-first ordering.
    ranked: list[dict[str, Any]] = []
    for index, item in enumerate(reconciled, start=1):
        account = accounts_by_id.get(item["account_id"], {})
        ranked.append(
            {
                "rank": index,
                "account_id": item["account_id"],
                "account_name": account.get("account_name", ""),
                "priority": item["priority"],
                "contract_value": account.get("contract_value", ""),
                "renewal_date": account.get("renewal_date", ""),
                "reason": item["reason"],
            }
        )

    return {"ranked": ranked}
