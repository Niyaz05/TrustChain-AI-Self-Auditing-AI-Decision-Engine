"""Plain-language applicant-facing reasons rendered deterministically from templates."""

from typing import List

from rules.schemas import ApplicantProfile, CheckResult

DISCLAIMER = (
    "Disclaimer: This decision is automated decision support for human review, "
    "not a final legal or regulatory compliance determination."
)


def generate_applicant_reasons(
    checks: List[CheckResult],
    profile: ApplicantProfile,
    code_label: str,
) -> List[str]:
    """Generate plain-language reasons from passed/failed code checks using templates."""
    reasons: List[str] = []

    for chk in checks:
        p_label = chk.policy_source.split("#", 1)[0]
        p_year = f" ({chk.policy_date[:4]})" if chk.policy_date else ""
        if chk.metric == "dti_max":
            if chk.result_value is None:
                reasons.append(
                    f"Debt-to-income ratio could not be computed due to missing income or debt figures ({p_label}{p_year})."
                )
            elif chk.passed:
                reasons.append(
                    f"Debt-to-income ratio {chk.result_value:.1f}% is within the {chk.threshold:g}% limit in {p_label}{p_year}."
                )
            else:
                reasons.append(
                    f"Debt-to-income ratio {chk.result_value:.1f}% exceeds the {chk.threshold:g}% limit in {p_label}{p_year}."
                )

        elif chk.metric == "credit_score_min":
            if chk.result_value is None:
                reasons.append(f"Credit score was missing for {p_label}{p_year}.")
            elif chk.passed:
                reasons.append(
                    f"Credit score {int(chk.result_value)} meets the minimum {int(chk.threshold)} requirement in {p_label}{p_year}."
                )
            else:
                reasons.append(
                    f"Credit score {int(chk.result_value)} is below the minimum {int(chk.threshold)} required in {p_label}{p_year}."
                )

        elif chk.metric == "ltv_max":
            if chk.result_value is None:
                reasons.append(f"Loan-to-value ratio could not be verified for {p_label}{p_year}.")
            elif chk.passed:
                reasons.append(
                    f"Loan-to-value ratio {chk.result_value:.1f}% is within the {chk.threshold:g}% limit in {p_label}{p_year}."
                )
            else:
                reasons.append(
                    f"Loan-to-value ratio {chk.result_value:.1f}% exceeds the {chk.threshold:g}% limit in {p_label}{p_year}."
                )

        elif chk.metric == "employment_years_min":
            if chk.result_value is None:
                reasons.append(f"Employment tenure was missing for {p_label}{p_year}.")
            elif chk.passed:
                reasons.append(
                    f"Employment tenure of {chk.result_value:g} year(s) meets the {chk.threshold:g}-year minimum in {p_label}{p_year}."
                )
            else:
                reasons.append(
                    f"Employment tenure of {chk.result_value:g} year(s) is below the {chk.threshold:g}-year minimum in {p_label}{p_year}."
                )

        elif chk.metric == "income_proof_required":
            if chk.passed:
                reasons.append(
                    f"Verified proof of income was provided as required by {p_label}{p_year}."
                )
            else:
                reasons.append(
                    f"Required verified proof of income (payslip or tax return) is missing under {p_label}{p_year}."
                )

    if not profile.has_income_proof and not any("proof of income" in r.lower() for r in reasons):
        reasons.append("Required verified proof of income (payslip or tax return) is missing.")

    if code_label == "APPROVE" and not reasons:
        reasons.append("All applicable underwriting thresholds passed.")
    elif code_label == "ESCALATE":
        reasons.append("Application escalated for human officer review due to missing required verification.")

    reasons.append(DISCLAIMER)
    return reasons
