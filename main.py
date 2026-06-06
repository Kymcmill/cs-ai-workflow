"""Customer-success AI workflow simulation — single entry point.

Runs the full daily CSM workflow end-to-end over the synthetic data in data/:

  1. account_review        Daily account health review
  2. prioritization        Rank the worklist
  3. issue_handler         Triage inbound tickets + draft responses
  4. checkin_support       Prep packs for scheduled check-ins
  5. quality_review        Score junior outputs against quality standards
  6. intervention_planner  Intervention plans for at-risk accounts
  7. escalation_router     Route escalations to the right owners

After the seven stages, a deterministic ``evaluator`` step runs structural and
referential quality checks over all the outputs (no model calls, no token cost)
and exits non-zero if any hard check fails.

Stage results are written to outputs/ as JSON (overridable via the
RUN_OUTPUT_DIR environment variable), and a token-usage / cost summary plus a
quality-evaluation report are printed at the end.

Each stage makes real Anthropic API calls (Haiku 4.5 for triage/classification,
Sonnet 4.6 for reasoning/drafting) routed through utils.llm.call_structured,
which records token usage per stage on the shared TokenTracker.

Requires ANTHROPIC_API_KEY in the environment (or a local .env).

Usage:
    python main.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import os

from utils.token_tracker import TokenTracker
from workflow import (
    account_review,
    checkin_support,
    escalation_router,
    evaluator,
    intervention_planner,
    issue_handler,
    prioritization,
    quality_review,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
# Output directory is overridable via RUN_OUTPUT_DIR so the same entry point can
# write each repeated run into its own folder (e.g. outputs/run_3). A relative
# value is resolved against the project root; defaults to outputs/.
OUTPUT_DIR = Path(os.environ.get("RUN_OUTPUT_DIR") or (ROOT / "outputs"))
if not OUTPUT_DIR.is_absolute():
    OUTPUT_DIR = ROOT / OUTPUT_DIR


def load_csv(name: str) -> list[dict[str, Any]]:
    """Load a CSV from data/ into a list of dict rows."""
    path = DATA_DIR / name
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_data() -> dict[str, list[dict[str, Any]]]:
    """Load every CSV the workflow needs, keyed by short name."""
    return {
        "accounts": load_csv("accounts.csv"),
        "usage_events": load_csv("usage_events.csv"),
        "support_tickets": load_csv("support_tickets.csv"),
        "call_notes": load_csv("call_notes.csv"),
        "scheduled_checkins": load_csv("scheduled_checkins.csv"),
        "junior_outputs": load_csv("junior_outputs.csv"),
        "quality_standards": load_csv("quality_standards.csv"),
    }


def save_output(name: str, result: dict[str, Any]) -> None:
    """Write a stage result to outputs/<name>.json."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"{name}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"  -> wrote {path.relative_to(ROOT)}")


def main() -> None:
    # Optional: load ANTHROPIC_API_KEY from a local .env if python-dotenv is
    # installed. The key may also already be exported in the environment.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    print("Customer-Success AI Workflow — simulation run\n")
    data = load_data()
    tracker = TokenTracker()

    # --- 1. Daily account health review -----------------------------------
    print("[1/7] account_review")
    review = account_review.run(data["accounts"], data["usage_events"], tracker)
    save_output("account_review", review)

    # --- 2. Prioritization -------------------------------------------------
    print("[2/7] prioritization")
    priorities = prioritization.run(
        review["assessments"], data["accounts"], tracker
    )
    save_output("prioritization", priorities)

    # --- 3. Inbound issue handling -----------------------------------------
    print("[3/7] issue_handler")
    issues = issue_handler.run(
        data["support_tickets"], data["accounts"], tracker
    )
    save_output("issue_handler", issues)

    # --- 4. Customer check-in support --------------------------------------
    print("[4/7] checkin_support")
    checkins = checkin_support.run(
        data["scheduled_checkins"],
        data["accounts"],
        data["call_notes"],
        tracker,
    )
    save_output("checkin_support", checkins)

    # --- 5. Output quality review ------------------------------------------
    print("[5/7] quality_review")
    quality = quality_review.run(
        data["junior_outputs"], data["quality_standards"], tracker
    )
    save_output("quality_review", quality)

    # --- 6. Targeted intervention planning ---------------------------------
    print("[6/7] intervention_planner")
    interventions = intervention_planner.run(
        priorities["ranked"],
        review["assessments"],
        data["call_notes"],
        tracker,
    )
    save_output("intervention_planner", interventions)

    # --- 7. Escalation routing ---------------------------------------------
    print("[7/7] escalation_router")
    escalations = escalation_router.run(
        issues["handled"], review["assessments"], tracker
    )
    save_output("escalation_router", escalations)

    # --- Quality evaluation (deterministic, no model calls) ----------------
    print("[eval] evaluator")
    evaluation = evaluator.evaluate(
        data,
        {
            "account_review": review,
            "prioritization": priorities,
            "issue_handler": issues,
            "checkin_support": checkins,
            "quality_review": quality,
            "intervention_planner": interventions,
            "escalation_router": escalations,
        },
    )
    save_output("evaluation", evaluation)

    # --- Summaries ---------------------------------------------------------
    tracker.print_summary()
    evaluator.print_report(evaluation)

    if not evaluation["summary"]["ok"]:
        raise SystemExit(
            f"Quality evaluation failed: {evaluation['summary']['failed']} "
            f"check(s) did not pass."
        )


if __name__ == "__main__":
    main()
