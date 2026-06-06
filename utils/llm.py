"""Thin wrapper around the Anthropic Messages API for the workflow stages.

Every stage describes *what* it wants — a system prompt, the user content, and a
JSON schema for the answer — and gets back a parsed dict, with token usage
already recorded against the stage on the shared ``TokenTracker``.

Centralizing the call shape here keeps the seven stage modules focused on
prompt-building and data-shaping rather than SDK boilerplate, and guarantees
that usage accounting is never forgotten on a call.

Structured outputs (``output_config.format``) are used so the model is
constrained to the schema and the response parses cleanly with ``json.loads``.
Both project models — claude-haiku-4-5 and claude-sonnet-4-6 — support them.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import anthropic

from utils.token_tracker import TokenTracker


@lru_cache(maxsize=1)
def _client() -> anthropic.Anthropic:
    """Lazily construct a shared client (reads ANTHROPIC_API_KEY from env)."""
    return anthropic.Anthropic()


def call_structured(
    *,
    stage: str,
    model: str,
    system: str,
    user: str,
    schema: dict[str, Any],
    tracker: TokenTracker,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Make one schema-constrained call and record its token usage.

    Args:
        stage: workflow stage name (for the cost summary).
        model: exact Anthropic model ID (utils.token_tracker.HAIKU / SONNET).
        system: system prompt.
        user: user-turn content.
        schema: JSON Schema the response must conform to.
        tracker: shared token/cost tracker — usage is recorded here.
        max_tokens: output cap for this call.

    Returns:
        The parsed JSON object conforming to ``schema``.
    """
    response = _client().messages.create(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
    )
    tracker.record_usage(stage, model, response.usage)
    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)
