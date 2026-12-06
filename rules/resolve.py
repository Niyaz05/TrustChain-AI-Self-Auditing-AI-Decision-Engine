"""Cross-policy conflict resolution and deterministic code decision labeling."""

import re
from typing import Any, Dict, List, Optional

from rules.schemas import (
    ApplicantProfile,
    CheckResult,
    ExtractedRule,
    PolicyOutcome,
    ResolutionResult,
)

CONFLICT_POLICY = "prefer_newer"


def _policy_stem(source: str) -> str:
    base = source.split("#", 1)[0].strip().lower()
    stem = re.sub(r"\.(?:txt|md|pdf)$", "", base)
    prev = None
    while prev != stem:
        prev = stem
        stem = re.sub(r"([_-]v?\d+(?:\.\d+)?|[_-]\d{4}(?:-\d{2}-\d{2})?)$", "", stem)
        stem = stem.strip("_- ")
    return stem


def _outcome_for_checks(
    checks: List[CheckResult], profile: ApplicantProfile
) -> str:
    """Compute policy-level outcome: missing proof -> ESCALATE, hard fail -> REJECT, else APPROVE."""
    proof_checks = [c for c in checks if c.metric == "income_proof_required"]
    hard_checks = [c for c in checks if c.metric != "income_proof_required"]

    if not profile.has_income_proof or any(not c.passed for c in proof_checks):
        # If a hard non-proof rule clearly fails AND we have verifiable numbers, check if hard fail
        # Wait: per spec, missing required evidence (e.g., no proof of income) -> ESCALATE
        if any(c.result_value is None for c in hard_checks) or not profile.has_income_proof:
            return "ESCALATE"
        return "ESCALATE"

    if any(not c.passed for c in hard_checks):
        return "REJECT"
    return "APPROVE"


def resolve(
    profile: ApplicantProfile,
    rules: List[ExtractedRule],
    checks: List[CheckResult],
    evidence_items: List[Dict[str, Any]],
    *,
    conflict_policy: str = CONFLICT_POLICY,
) -> ResolutionResult:
    """Compare policy-version outcomes, emit conflicts, prefer newer, and determine code_label."""
    rules_by_policy: Dict[str, List[ExtractedRule]] = {}
    for r in rules:
        rules_by_policy.setdefault(r.policy_source, []).append(r)

    checks_by_policy: Dict[str, List[CheckResult]] = {}
    for c in checks:
        checks_by_policy.setdefault(c.policy_source, []).append(c)

    policy_outcomes: List[PolicyOutcome] = []
    for p_src, p_checks in checks_by_policy.items():
        p_rules = rules_by_policy.get(p_src, [])
        p_date = p_checks[0].policy_date
        ev_ids = sorted({r.evidence_id for r in p_rules})
        lbl = _outcome_for_checks(p_checks, profile)
        policy_outcomes.append(
            PolicyOutcome(
                policy_source=p_src,
                policy_date=p_date,
                evidence_ids=ev_ids,
                label=lbl,  # type: ignore[arg-type]
                checks=p_checks,
            )
        )

    # Sort policy outcomes chronologically (newest last)
    policy_outcomes.sort(key=lambda po: (po.policy_date or "", po.policy_source))

    conflicts: List[Dict[str, Any]] = list(profile.discrepancy_conflicts)
    missing_info: List[str] = []
    confidence_cap: Optional[float] = None

    if not profile.has_income_proof:
        missing_info.append("Verified proof of income (payslip or tax return)")

    if conflicts:
        confidence_cap = 0.65

    # Compare policies sharing the same policy stem (e.g., lending_policy_v1 vs v2)
    all_text_joined = " ".join(
        str(ev.get("text") or ev.get("content") or "").lower() for ev in evidence_items
    )

    for i in range(len(policy_outcomes)):
        for j in range(i + 1, len(policy_outcomes)):
            older = policy_outcomes[i]
            newer = policy_outcomes[j]
            if _policy_stem(older.policy_source) != _policy_stem(newer.policy_source):
                continue
            if older.label != newer.label:
                ev_a = older.evidence_ids[0] if older.evidence_ids else older.policy_source
                ev_b = newer.evidence_ids[0] if newer.evidence_ids else newer.policy_source
                conflicts.append(
                    {
                        "evidence_a": ev_a,
                        "evidence_b": ev_b,
                        "description": (
                            f"Policy version conflict: {older.policy_source} ({older.policy_date or 'unknown'}) "
                            f"yields {older.label}, whereas {newer.policy_source} ({newer.policy_date or 'unknown'}) "
                            f"yields {newer.label}. Preferring newer policy ({conflict_policy})."
                        ),
                        "detected_by": "code",
                    }
                )
                confidence_cap = 0.65

                old_stem_clean = older.policy_source.split("#", 1)[0]
                superseded_mentioned = (
                    "supersede" in all_text_joined and old_stem_clean.lower() in all_text_joined
                )
                if not superseded_mentioned:
                    missing_info.append(
                        f"Formal confirmation that {old_stem_clean} is superseded"
                    )

    if policy_outcomes:
        applicable = (
            policy_outcomes[-1]
            if conflict_policy == "prefer_newer"
            else policy_outcomes[0]
        )
        code_label = applicable.label
        applicable_policy = applicable.policy_source
        applicable_date = applicable.policy_date
        applicable_checks = applicable.checks
    else:
        code_label = "ESCALATE" if not profile.has_income_proof else "APPROVE"
        applicable_policy = "none"
        applicable_date = None
        applicable_checks = checks

    return ResolutionResult(
        applicable_policy=applicable_policy,
        applicable_policy_date=applicable_date,
        code_label=code_label,  # type: ignore[arg-type]
        conflicts=conflicts,
        missing_info=missing_info,
        confidence_cap=confidence_cap,
        policy_outcomes=policy_outcomes,
        checks=applicable_checks,
    )
