"""Stage 5 — Output quality review.

Reviews drafts produced by junior CSMs against the defined quality standards
(quality_standards.csv). For each output, scores it on the standards it claims
to meet, flags gaps, and proposes concrete revisions.

Model: Claude Sonnet 4.6 — judging prose against nuanced rubric criteria (risk
accuracy, escalation judgment, follow-up continuity) is evaluative reasoning,
not simple classification.
"""

from __future__ import annotations

import json
from typing import Any

from utils.llm import call_structured
from utils.token_tracker import SONNET, TokenTracker

STAGE = "quality_review"
MODEL = SONNET

SYSTEM_PROMPT = (
    "You are a customer-success quality reviewer. A junior CSM produced the "
    "draft below and tagged it with the quality standards it is meant to meet. "
    "Evaluate the draft against EACH provided standard's description and return "
    "a verdict (PASS / NEEDS_WORK / FAIL) with a short, specific comment per "
    "standard. Then give an overall verdict (APPROVED / REVISE / REJECT), list "
    "the concrete gaps, and write an improved revision of the draft that would "
    "meet the standards. Judge the substance against the standards, not surface "
    "polish."
)

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "standards_evaluated": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "standard_id": {"type": "string"},
                    "verdict": {
                        "type": "string",
                        "enum": ["PASS", "NEEDS_WORK", "FAIL"],
                    },
                    "comment": {"type": "string"},
                },
                "required": ["standard_id", "verdict", "comment"],
                "additionalProperties": False,
            },
        },
        "overall": {
            "type": "string",
            "enum": ["APPROVED", "REVISE", "REJECT"],
        },
        "gaps": {"type": "array", "items": {"type": "string"}},
        "suggested_revision": {"type": "string"},
    },
    "required": ["standards_evaluated", "overall", "gaps", "suggested_revision"],
    "additionalProperties": False,
}


def run(
    junior_outputs: list[dict[str, Any]],
    quality_standards: list[dict[str, Any]],
    tracker: TokenTracker,
) -> dict[str, Any]:
    """Score junior outputs against quality standards.

    Args:
        junior_outputs: rows from junior_outputs.csv
        quality_standards: rows from quality_standards.csv (the rubric)
        tracker: shared token/cost tracker

    Returns:
        {"reviews": [{output_id, account_id, scores, gaps, revision, ...}, ...]}
    """
    standards_by_id = {s["standard_id"]: s for s in quality_standards}

    reviews: list[dict[str, Any]] = []
    for output in junior_outputs:
        claimed = [
            sid
            for sid in str(output.get("quality_standard_ids", "")).split(";")
            if sid
        ]
        # The exact rubric text for each standard this draft claims to meet.
        rubric = [
            {
                "standard_id": sid,
                "standard_name": standards_by_id.get(sid, {}).get(
                    "standard_name", ""
                ),
                "description": standards_by_id.get(sid, {}).get(
                    "description", ""
                ),
            }
            for sid in claimed
        ]

        user = (
            "JUNIOR OUTPUT:\n"
            f"{json.dumps(output, indent=2)}\n\n"
            "QUALITY STANDARDS TO EVALUATE AGAINST:\n"
            f"{json.dumps(rubric, indent=2)}"
        )
        result = call_structured(
            stage=STAGE,
            model=MODEL,
            system=SYSTEM_PROMPT,
            user=user,
            schema=_SCHEMA,
            tracker=tracker,
            max_tokens=2048,
        )

        # Re-attach the standard names locally so the output is self-describing.
        standards_evaluated = [
            {
                "standard_id": ev["standard_id"],
                "standard_name": standards_by_id.get(ev["standard_id"], {}).get(
                    "standard_name", ""
                ),
                "verdict": ev["verdict"],
                "comment": ev["comment"],
            }
            for ev in result["standards_evaluated"]
        ]

        reviews.append(
            {
                "output_id": output["output_id"],
                "account_id": output.get("account_id", ""),
                "output_type": output.get("output_type", ""),
                "standards_evaluated": standards_evaluated,
                "overall": result["overall"],
                "gaps": result["gaps"],
                "suggested_revision": result["suggested_revision"],
            }
        )

    return {"reviews": reviews}
