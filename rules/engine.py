"""Deterministic arithmetic & threshold rules evaluation engine."""

from typing import Dict, List

from rules.schemas import ApplicantProfile, CheckResult, ExtractedRule


def evaluate(
    profile: ApplicantProfile, rules: List[ExtractedRule]
) -> List[CheckResult]:
    """Evaluate verified policy rules against an ApplicantProfile using exact arithmetic."""
    results: List[CheckResult] = []

    for idx, rule in enumerate(rules, start=1):
        cid = f"CHK_{idx}"
        src = rule.policy_source
        pdate = rule.policy_date

        if rule.metric == "dti_max":
            inc = profile.monthly_income
            debt = profile.monthly_debt
            thresh = rule.value
            cond_note = ""
            if (
                rule.condition_metric == "credit_score"
                and rule.condition_threshold is not None
                and rule.condition_value is not None
                and profile.credit_score is not None
                and profile.credit_score >= rule.condition_threshold
            ):
                thresh = rule.condition_value
                cond_note = f" (conditional limit {thresh:g}% for score >= {rule.condition_threshold:g})"

            if inc is not None and inc > 0 and debt is not None:
                dti_pct = round((debt / inc) * 100.0, 2)
                passed = dti_pct <= thresh
            else:
                dti_pct = None
                passed = False

            results.append(
                CheckResult(
                    check_id=cid,
                    name=f"DTI Ratio Check{cond_note}",
                    metric="dti_max",
                    formula="(monthly_debt / monthly_income) * 100",
                    inputs={
                        "monthly_debt": {
                            "value": debt,
                            "evidence_id": profile.field_sources.get("monthly_debt", {}).get("evidence_id"),
                        },
                        "monthly_income": {
                            "value": inc,
                            "evidence_id": profile.field_sources.get("monthly_income", {}).get("evidence_id"),
                        },
                    },
                    threshold=thresh,
                    result_value=dti_pct,
                    passed=passed,
                    policy_source=src,
                    policy_date=pdate,
                    computed_by="code",
                )
            )

        elif rule.metric == "ltv_max":
            loan = profile.loan_amount
            prop = profile.property_value
            if loan is not None and prop is not None and prop > 0:
                ltv_pct = round((loan / prop) * 100.0, 2)
                passed = ltv_pct <= rule.value
            else:
                ltv_pct = None
                passed = False

            results.append(
                CheckResult(
                    check_id=cid,
                    name="Loan-to-Value (LTV) Check",
                    metric="ltv_max",
                    formula="(loan_amount / property_value) * 100",
                    inputs={
                        "loan_amount": {
                            "value": loan,
                            "evidence_id": profile.field_sources.get("loan_amount", {}).get("evidence_id"),
                        },
                        "property_value": {
                            "value": prop,
                            "evidence_id": profile.field_sources.get("property_value", {}).get("evidence_id"),
                        },
                    },
                    threshold=rule.value,
                    result_value=ltv_pct,
                    passed=passed,
                    policy_source=src,
                    policy_date=pdate,
                    computed_by="code",
                )
            )

        elif rule.metric == "credit_score_min":
            score = profile.credit_score
            passed = score is not None and score >= rule.value
            results.append(
                CheckResult(
                    check_id=cid,
                    name="Minimum Credit Score Check",
                    metric="credit_score_min",
                    formula="credit_score >= threshold",
                    inputs={
                        "credit_score": {
                            "value": score,
                            "evidence_id": profile.field_sources.get("credit_score", {}).get("evidence_id"),
                        }
                    },
                    threshold=rule.value,
                    result_value=score,
                    passed=passed,
                    policy_source=src,
                    policy_date=pdate,
                    computed_by="code",
                )
            )

        elif rule.metric == "employment_years_min":
            yrs = profile.employment_years
            passed = yrs is not None and yrs >= rule.value
            results.append(
                CheckResult(
                    check_id=cid,
                    name="Employment Tenure Check",
                    metric="employment_years_min",
                    formula="employment_years >= threshold",
                    inputs={
                        "employment_years": {
                            "value": yrs,
                            "evidence_id": profile.field_sources.get("employment_years", {}).get("evidence_id"),
                        }
                    },
                    threshold=rule.value,
                    result_value=yrs,
                    passed=passed,
                    policy_source=src,
                    policy_date=pdate,
                    computed_by="code",
                )
            )

        elif rule.metric == "income_proof_required":
            req_cnt = int(rule.value)
            actual_cnt = profile.payslip_count if not profile.has_tax_return else max(req_cnt, profile.payslip_count)
            passed = profile.has_income_proof and (profile.has_tax_return or profile.payslip_count >= req_cnt)
            results.append(
                CheckResult(
                    check_id=cid,
                    name="Verified Income Proof Check",
                    metric="income_proof_required",
                    formula="payslip_count >= threshold or tax_return",
                    inputs={
                        "payslip_count": {"value": profile.payslip_count, "evidence_id": None},
                        "has_tax_return": {"value": profile.has_tax_return, "evidence_id": None},
                    },
                    threshold=float(req_cnt),
                    result_value=float(actual_cnt),
                    passed=passed,
                    policy_source=src,
                    policy_date=pdate,
                    computed_by="code",
                )
            )

    return results
