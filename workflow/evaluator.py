"""Stage 8 — Output quality evaluation (deterministic, no model calls).

A lightweight, code-only sanity check over the seven stages' outputs. It does
NOT call a model and records no token usage — it asserts the structural and
referential properties the workflow is supposed to guarantee:

  * coverage      — every input row produced an output row (all accounts
                    assessed and ranked, all tickets handled, etc.)
  * valid enums   — statuses, priorities, severities, verdicts, destinations,
                    and urgencies are all drawn from their allowed sets
  * non-empty     — required free-text fields (summaries, reasons, drafts,
                    agendas, revisions, plans) actually got filled in
  * referential   — account IDs referenced downstream exist in accounts.csv
  * cross-stage   — drafts exist exactly where triage asked for one; every
                    triage-flagged escalation got routed; plans target the
                    high-priority band prioritization surfaced

Each check appends a structured result. The stage passes only if no check
reports a failure; warnings (soft expectations) don't fail the run.
"""

from __future__ import annotations

from typing import Any

STAGE = "evaluator"

# Allowed value sets, mirrored from the producing stages' schemas.
_STATUSES = {"HEALTHY", "WATCH", "AT_RISK", "CRITICAL"}
_PRIORITIES = {"P0", "P1", "P2", "P3"}
_SEVERITIES = {"low", "medium", "high", "critical"}
_REVIEW_VERDICTS = {"PASS", "NEEDS_WORK", "FAIL"}
_OVERALL_VERDICTS = {"APPROVED", "REVISE", "REJECT"}
_DESTINATIONS = {
    "Support Engineering",
    "Renewals / Account Exec",
    "Product",
    "CSM Manager",
    "Executive Sponsor",
}
_URGENCIES = {"LOW", "MEDIUM", "HIGH", "URGENT"}
_PLAN_PRIORITIES = {"P0", "P1"}


class _Checker:
    """Accumulates per-check results across the evaluation."""

    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def record(
        self, name: str, ok: bool, detail: str, *, severity: str = "fail"
    ) -> None:
        """Record one check. ``severity`` is 'fail' (hard) or 'warn' (soft)."""
        self.checks.append(
            {
                "check": name,
                "status": "PASS" if ok else severity.upper(),
                "detail": detail,
            }
        )

    def expect(self, name: str, ok: bool, detail: str) -> None:
        self.record(name, ok, detail, severity="fail")

    def prefer(self, name: str, ok: bool, detail: str) -> None:
        self.record(name, ok, detail, severity="warn")


def _truthy(value: Any) -> bool:
    """A required free-text/list field counts as present if it's non-empty."""
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return value is not None


def evaluate(data: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    """Run all quality checks over the in-memory stage outputs.

    Args:
        data: the loaded input CSVs, keyed by short name (as in main.load_data).
        results: stage outputs keyed by stage name (account_review,
            prioritization, issue_handler, checkin_support, quality_review,
            intervention_planner, escalation_router).

    Returns:
        {"checks": [...], "summary": {"total", "passed", "failed", "warnings",
        "ok"}}.
    """
    c = _Checker()
    account_ids = {a["account_id"] for a in data["accounts"]}

    _check_account_review(c, data, results, account_ids)
    _check_prioritization(c, data, results, account_ids)
    _check_issue_handler(c, data, results, account_ids)
    _check_checkin_support(c, data, results, account_ids)
    _check_quality_review(c, data, results, account_ids)
    _check_intervention_planner(c, results, account_ids)
    _check_escalation_router(c, results, account_ids)

    failed = sum(1 for x in c.checks if x["status"] == "FAIL")
    warnings = sum(1 for x in c.checks if x["status"] == "WARN")
    passed = sum(1 for x in c.checks if x["status"] == "PASS")
    return {
        "checks": c.checks,
        "summary": {
            "total": len(c.checks),
            "passed": passed,
            "failed": failed,
            "warnings": warnings,
            "ok": failed == 0,
        },
    }


def _check_account_review(c, data, results, account_ids) -> None:
    assessments = results["account_review"]["assessments"]
    c.expect(
        "account_review.coverage",
        len(assessments) == len(data["accounts"]),
        f"{len(assessments)} assessments for {len(data['accounts'])} accounts",
    )
    bad_status = [a["account_id"] for a in assessments if a["status"] not in _STATUSES]
    c.expect(
        "account_review.valid_status",
        not bad_status,
        "all statuses in allowed set"
        if not bad_status
        else f"invalid status: {bad_status}",
    )
    no_summary = [a["account_id"] for a in assessments if not _truthy(a["summary"])]
    c.expect(
        "account_review.non_empty_summary",
        not no_summary,
        "every assessment has a summary"
        if not no_summary
        else f"empty summary: {no_summary}",
    )
    # Signals can legitimately be sparse for a pristine HEALTHY account, so an
    # empty signal list is a soft warning rather than a hard failure.
    no_signals = [a["account_id"] for a in assessments if not _truthy(a["signals"])]
    c.prefer(
        "account_review.has_signals",
        not no_signals,
        "every assessment cites signals"
        if not no_signals
        else f"no signals cited: {no_signals}",
    )
    unknown = [a["account_id"] for a in assessments if a["account_id"] not in account_ids]
    c.expect(
        "account_review.known_accounts",
        not unknown,
        "all account_ids known" if not unknown else f"unknown: {unknown}",
    )


def _check_prioritization(c, data, results, account_ids) -> None:
    ranked = results["prioritization"]["ranked"]
    c.expect(
        "prioritization.coverage",
        len(ranked) == len(data["accounts"]),
        f"{len(ranked)} ranked for {len(data['accounts'])} accounts",
    )
    ids = [r["account_id"] for r in ranked]
    c.expect(
        "prioritization.no_duplicates",
        len(ids) == len(set(ids)),
        "no account ranked twice"
        if len(ids) == len(set(ids))
        else "duplicate account_ids in ranking",
    )
    ranks = [r.get("rank") for r in ranked]
    c.expect(
        "prioritization.contiguous_ranks",
        ranks == list(range(1, len(ranked) + 1)),
        "ranks are 1..N in order"
        if ranks == list(range(1, len(ranked) + 1))
        else f"ranks not contiguous: {ranks}",
    )
    bad = [r["account_id"] for r in ranked if r["priority"] not in _PRIORITIES]
    c.expect(
        "prioritization.valid_priority",
        not bad,
        "all priorities valid" if not bad else f"invalid priority: {bad}",
    )
    empty = [r["account_id"] for r in ranked if not _truthy(r.get("reason"))]
    c.expect(
        "prioritization.non_empty_reason",
        not empty,
        "every ranking has a reason" if not empty else f"empty reason: {empty}",
    )
    # Catches hallucinated/invented account IDs the model may rank.
    unknown = [r["account_id"] for r in ranked if r["account_id"] not in account_ids]
    c.expect(
        "prioritization.known_accounts",
        not unknown,
        "all ranked account_ids known" if not unknown else f"unknown: {unknown}",
    )


def _check_issue_handler(c, data, results, account_ids) -> None:
    handled = results["issue_handler"]["handled"]
    c.expect(
        "issue_handler.coverage",
        len(handled) == len(data["support_tickets"]),
        f"{len(handled)} handled for {len(data['support_tickets'])} tickets",
    )
    bad_sev = [h["ticket_id"] for h in handled if h["triage"]["severity"] not in _SEVERITIES]
    c.expect(
        "issue_handler.valid_severity",
        not bad_sev,
        "all severities valid" if not bad_sev else f"invalid severity: {bad_sev}",
    )
    # A draft must exist exactly when triage said one was needed.
    missing = [
        h["ticket_id"]
        for h in handled
        if h["triage"]["needs_response"] and not _truthy(h["draft_response"])
    ]
    c.expect(
        "issue_handler.draft_when_needed",
        not missing,
        "drafts present wherever needs_response is true"
        if not missing
        else f"missing draft: {missing}",
    )
    stray = [
        h["ticket_id"]
        for h in handled
        if not h["triage"]["needs_response"] and _truthy(h["draft_response"])
    ]
    c.prefer(
        "issue_handler.no_stray_draft",
        not stray,
        "no drafts where none were requested"
        if not stray
        else f"draft present but needs_response false: {stray}",
    )
    no_reason = [
        h["ticket_id"]
        for h in handled
        if h["triage"]["escalate"] and not _truthy(h["triage"]["escalation_reason"])
    ]
    c.expect(
        "issue_handler.escalation_reason",
        not no_reason,
        "every escalation has a reason"
        if not no_reason
        else f"escalate=true with empty reason: {no_reason}",
    )
    unknown = [h["account_id"] for h in handled if h["account_id"] not in account_ids]
    c.expect(
        "issue_handler.known_accounts",
        not unknown,
        "all account_ids known" if not unknown else f"unknown: {unknown}",
    )


def _check_checkin_support(c, data, results, account_ids) -> None:
    packs = results["checkin_support"]["prep_packs"]
    c.expect(
        "checkin_support.coverage",
        len(packs) == len(data["scheduled_checkins"]),
        f"{len(packs)} packs for {len(data['scheduled_checkins'])} check-ins",
    )
    empty = [
        p["checkin_id"]
        for p in packs
        if not _truthy(p["agenda"]) or not _truthy(p["talking_points"])
    ]
    c.expect(
        "checkin_support.non_empty",
        not empty,
        "every pack has agenda + talking points"
        if not empty
        else f"empty agenda/talking_points: {empty}",
    )
    unknown = [p["account_id"] for p in packs if p["account_id"] not in account_ids]
    c.expect(
        "checkin_support.known_accounts",
        not unknown,
        "all account_ids known" if not unknown else f"unknown: {unknown}",
    )


def _check_quality_review(c, data, results, account_ids) -> None:
    reviews = results["quality_review"]["reviews"]
    c.expect(
        "quality_review.coverage",
        len(reviews) == len(data["junior_outputs"]),
        f"{len(reviews)} reviews for {len(data['junior_outputs'])} outputs",
    )
    bad_overall = [r["output_id"] for r in reviews if r["overall"] not in _OVERALL_VERDICTS]
    c.expect(
        "quality_review.valid_overall",
        not bad_overall,
        "all overall verdicts valid"
        if not bad_overall
        else f"invalid overall: {bad_overall}",
    )
    bad_per = [
        r["output_id"]
        for r in reviews
        for ev in r["standards_evaluated"]
        if ev["verdict"] not in _REVIEW_VERDICTS
    ]
    c.expect(
        "quality_review.valid_standard_verdict",
        not bad_per,
        "all per-standard verdicts valid"
        if not bad_per
        else f"invalid per-standard verdict: {sorted(set(bad_per))}",
    )
    empty = [r["output_id"] for r in reviews if not _truthy(r["suggested_revision"])]
    c.expect(
        "quality_review.non_empty_revision",
        not empty,
        "every review has a suggested revision"
        if not empty
        else f"empty revision: {empty}",
    )


def _check_intervention_planner(c, results, account_ids) -> None:
    plans = results["intervention_planner"]["plans"]
    c.expect(
        "intervention_planner.non_empty",
        bool(plans),
        f"{len(plans)} plans produced" if plans else "no plans produced",
    )
    incomplete = [
        p["account_id"]
        for p in plans
        if not all(
            _truthy(p.get(f))
            for f in ("objective", "play", "steps", "owner", "timing")
        )
    ]
    c.expect(
        "intervention_planner.complete_plans",
        not incomplete,
        "every plan has objective/play/steps/owner/timing"
        if not incomplete
        else f"incomplete plans: {incomplete}",
    )
    off_band = [p["account_id"] for p in plans if p.get("priority") not in _PLAN_PRIORITIES]
    # Soft: the planner falls back to the full list if nothing is P0/P1.
    c.prefer(
        "intervention_planner.high_priority_only",
        not off_band,
        "all plans target the P0/P1 band"
        if not off_band
        else f"plans outside P0/P1 (fallback path?): {off_band}",
    )
    unknown = [p["account_id"] for p in plans if p["account_id"] not in account_ids]
    c.expect(
        "intervention_planner.known_accounts",
        not unknown,
        "all account_ids known" if not unknown else f"unknown: {unknown}",
    )


def _check_escalation_router(c, results, account_ids) -> None:
    routings = results["escalation_router"]["routings"]
    flagged = sum(
        1
        for h in results["issue_handler"]["handled"]
        if h["triage"].get("escalate")
    )
    c.expect(
        "escalation_router.routes_all_flagged",
        len(routings) == flagged,
        f"{len(routings)} routings for {flagged} triage-flagged escalations",
    )
    bad_dest = [r.get("source_id") for r in routings if r["destination"] not in _DESTINATIONS]
    c.expect(
        "escalation_router.valid_destination",
        not bad_dest,
        "all destinations in allowed set"
        if not bad_dest
        else f"invalid destination: {bad_dest}",
    )
    bad_urg = [r.get("source_id") for r in routings if r["urgency"] not in _URGENCIES]
    c.expect(
        "escalation_router.valid_urgency",
        not bad_urg,
        "all urgencies valid" if not bad_urg else f"invalid urgency: {bad_urg}",
    )
    empty = [r.get("source_id") for r in routings if not _truthy(r.get("reason"))]
    c.expect(
        "escalation_router.non_empty_reason",
        not empty,
        "every routing has a reason" if not empty else f"empty reason: {empty}",
    )
    unknown = [r["account_id"] for r in routings if r["account_id"] not in account_ids]
    c.expect(
        "escalation_router.known_accounts",
        not unknown,
        "all account_ids known" if not unknown else f"unknown: {unknown}",
    )


def print_report(report: dict[str, Any]) -> None:
    """Print the evaluation as a table, mirroring the cost-summary style."""
    checks = report["checks"]
    summary = report["summary"]

    name_w = max((len(x["check"]) for x in checks), default=24)
    name_w = max(name_w, len("Check"))
    header = f"{'Check':<{name_w}}  {'Result':<7}  Detail"
    rule = "-" * max(len(header), 76)

    print("\n" + "=" * len(rule))
    print("OUTPUT QUALITY EVALUATION")
    print("=" * len(rule))
    print(header)
    print(rule)
    for x in checks:
        print(f"{x['check']:<{name_w}}  {x['status']:<7}  {x['detail']}")
    print(rule)
    verdict = "PASS" if summary["ok"] else "FAIL"
    print(
        f"{verdict}  —  {summary['passed']}/{summary['total']} passed, "
        f"{summary['failed']} failed, {summary['warnings']} warning(s)"
    )
    print("=" * len(rule) + "\n")
