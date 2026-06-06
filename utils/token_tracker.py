"""Token usage and cost tracking for the customer-success workflow.

Every workflow stage routes its model calls through a single ``TokenTracker``
instance. The tracker accumulates input tokens, output tokens, and dollar cost
per stage (a stage may call more than one model), then prints a summary table
at the end of the run.

Pricing is per 1,000,000 tokens, taken from the model spec for this project:

    claude-haiku-4-5   $1.00 input / $5.00 output   (triage / classification)
    claude-sonnet-4-6  $3.00 input / $15.00 output  (complex reasoning / drafting)
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

# --- Model identifiers -------------------------------------------------------
# Exact Anthropic model ID strings. Do not append date suffixes.
HAIKU = "claude-haiku-4-5"
SONNET = "claude-sonnet-4-6"

# --- Pricing, USD per 1,000,000 tokens ---------------------------------------
MODEL_PRICING: dict[str, dict[str, float]] = {
    HAIKU: {"input": 1.00, "output": 5.00},
    SONNET: {"input": 3.00, "output": 15.00},
}

_PER_MILLION = 1_000_000


def cost_for(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return the USD cost of a single call for ``model``."""
    if model not in MODEL_PRICING:
        raise KeyError(
            f"Unknown model {model!r}. Known models: {sorted(MODEL_PRICING)}"
        )
    price = MODEL_PRICING[model]
    return (
        input_tokens / _PER_MILLION * price["input"]
        + output_tokens / _PER_MILLION * price["output"]
    )


@dataclass
class StageUsage:
    """Accumulated usage for a single workflow stage."""

    stage: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    models: set[str] = field(default_factory=set)
    calls: int = 0


class TokenTracker:
    """Accumulates token usage and cost per workflow stage.

    Usage:
        tracker = TokenTracker()
        # after an Anthropic API call:
        tracker.record_usage("account_review", HAIKU, response.usage)
        # or with raw counts:
        tracker.record("account_review", HAIKU, input_tokens=1200, output_tokens=400)
        ...
        tracker.print_summary()
    """

    def __init__(self) -> None:
        self._stages: dict[str, StageUsage] = defaultdict(
            lambda: StageUsage(stage="")
        )

    def record(
        self,
        stage: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Record raw token counts for a stage and return the call's cost."""
        call_cost = cost_for(model, input_tokens, output_tokens)
        usage = self._stages[stage]
        usage.stage = stage
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens
        usage.cost += call_cost
        usage.models.add(model)
        usage.calls += 1
        return call_cost

    def record_usage(self, stage: str, model: str, usage: Any) -> float:
        """Record usage from an Anthropic response ``usage`` object.

        ``usage`` is expected to expose ``input_tokens`` and ``output_tokens``
        (as returned by ``response.usage`` from the Anthropic SDK).
        """
        return self.record(
            stage,
            model,
            input_tokens=getattr(usage, "input_tokens", 0),
            output_tokens=getattr(usage, "output_tokens", 0),
        )

    @property
    def total_input_tokens(self) -> int:
        return sum(u.input_tokens for u in self._stages.values())

    @property
    def total_output_tokens(self) -> int:
        return sum(u.output_tokens for u in self._stages.values())

    @property
    def total_cost(self) -> float:
        return sum(u.cost for u in self._stages.values())

    def print_summary(self) -> None:
        """Print a per-stage summary table with totals."""
        header = (
            f"{'Stage':<24}{'Model(s)':<22}"
            f"{'Input':>10}{'Output':>10}{'Cost (USD)':>14}"
        )
        rule = "-" * len(header)
        print("\n" + "=" * len(header))
        print("TOKEN USAGE & COST SUMMARY")
        print("=" * len(header))
        print(header)
        print(rule)

        for stage in self._stages.values():
            models = ", ".join(sorted(_short(m) for m in stage.models)) or "-"
            print(
                f"{stage.stage:<24}{models:<22}"
                f"{stage.input_tokens:>10,}{stage.output_tokens:>10,}"
                f"{stage.cost:>14.4f}"
            )

        print(rule)
        print(
            f"{'TOTAL':<24}{'':<22}"
            f"{self.total_input_tokens:>10,}{self.total_output_tokens:>10,}"
            f"{self.total_cost:>14.4f}"
        )
        print("=" * len(header) + "\n")


def _short(model: str) -> str:
    """Compact model label for the summary table."""
    return {HAIKU: "haiku-4.5", SONNET: "sonnet-4.6"}.get(model, model)
