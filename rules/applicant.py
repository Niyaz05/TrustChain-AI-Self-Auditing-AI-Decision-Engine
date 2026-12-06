"""Applicant profile parser with document discrepancy and missing-proof detection."""

import re
from typing import Any, Dict, List, Optional, Tuple

from rules.schemas import ApplicantProfile


_KV_PATTERNS: Dict[str, List[str]] = {
    "monthly_income": [
        r"(?:verified_)?monthly_income\s*:\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"declared_income\s*:\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"gross\s+monthly\s+pay\s*(?:is|:)\s*\$?\s*([\d,]+(?:\.\d+)?)",
    ],
    "monthly_debt": [
        r"monthly_debt\s*:\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"total\s+monthly\s+debt\s*(?:obligations)?\s*(?:is|:)\s*\$?\s*([\d,]+(?:\.\d+)?)",
    ],
    "credit_score": [
        r"credit_score\s*:\s*(\d{3})",
        r"fico\s*(?:score)?\s*(?:is|:)\s*(\d{3})",
    ],
    "loan_amount": [
        r"loan_amount\s*:\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"requested\s+loan\s*(?:amount)?\s*(?:is|:)\s*\$?\s*([\d,]+(?:\.\d+)?)",
    ],
    "property_value": [
        r"property_value\s*:\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"appraised\s+property\s+value\s*(?:is|:)\s*\$?\s*([\d,]+(?:\.\d+)?)",
    ],
    "employment_years": [
        r"employment_years\s*:\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s+years\s+of\s+(?:continuous\s+)?employment",
    ],
}


def _parse_float(raw: str) -> float:
    return float(raw.replace(",", "").strip())


def _source_priority(source: str) -> int:
    """Rank verified documents (payslip/bank/credit) above self-declared application_form."""
    low = source.lower()
    if "payslip" in low:
        return 4
    if "bank_statement" in low or "tax_return" in low:
        return 3
    if "credit_report" in low:
        return 3
    if "application_form" in low:
        return 1
    return 2


def parse_applicant(docs: List[Dict[str, Any]]) -> ApplicantProfile:
    """Parse structured key:value and prose applicant fields with discrepancy detection."""
    field_candidates: Dict[str, List[Tuple[float, str, str, int]]] = {}
    payslip_incomes: List[Tuple[float, str, str]] = []
    form_incomes: List[Tuple[float, str, str]] = []
    payslip_count = 0
    has_tax_return = False
    applicant_id = "unknown"

    for doc in docs:
        ev_id = str(doc.get("id") or "")
        source = str(doc.get("source") or "unknown")
        text = str(doc.get("text") or doc.get("content") or "")
        low_src = source.lower()
        low_txt = text.lower()
        prio = _source_priority(source)

        # Skip pure policy documents
        if "policy" in low_src or "regulatory" in low_src or "guideline" in low_src:
            continue

        m_app = re.search(r"applicant_id\s*:\s*(\S+)", text, re.IGNORECASE)
        if m_app:
            applicant_id = m_app.group(1).strip()

        if "payslip" in low_src or "payslip_count:" in low_txt:
            m_cnt = re.search(r"payslip_count\s*:\s*(\d+)", text, re.IGNORECASE)
            payslip_count += int(m_cnt.group(1)) if m_cnt else 1
        if "tax_return" in low_src or "tax return attached: yes" in low_txt:
            has_tax_return = True

        for field, patterns in _KV_PATTERNS.items():
            for pat in patterns:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    val = _parse_float(m.group(1))
                    field_candidates.setdefault(field, []).append(
                        (val, source, ev_id, prio)
                    )
                    if field == "monthly_income":
                        if "payslip" in low_src or "bank_statement" in low_src:
                            payslip_incomes.append((val, source, ev_id))
                        elif "application_form" in low_src:
                            form_incomes.append((val, source, ev_id))
                    break

    chosen: Dict[str, Optional[float]] = {}
    field_sources: Dict[str, Dict[str, Any]] = {}
    for field, cands in field_candidates.items():
        # Highest source priority first (payslip/bank over self-declared form)
        best = max(cands, key=lambda item: item[3])
        chosen[field] = best[0]
        field_sources[field] = {
            "value": best[0],
            "source": best[1],
            "evidence_id": best[2],
            "priority": best[3],
        }

    declared_income = form_incomes[0][0] if form_incomes else None
    verified_income = payslip_incomes[0][0] if payslip_incomes else None
    discrepancy_conflicts: List[Dict[str, Any]] = []

    if declared_income is not None and verified_income is not None and verified_income > 0:
        pct_diff = abs(declared_income - verified_income) / verified_income
        if pct_diff > 0.10:
            form_val, form_src, form_eid = form_incomes[0]
            pay_val, pay_src, pay_eid = payslip_incomes[0]
            discrepancy_conflicts.append(
                {
                    "evidence_a": form_eid,
                    "evidence_b": pay_eid,
                    "description": (
                        f"Applicant income discrepancy (>10%): {form_src} declares "
                        f"${form_val:,.0f}/mo whereas verified {pay_src} shows "
                        f"${pay_val:,.0f}/mo ({pct_diff * 100:.1f}% difference). "
                        f"Using higher-reliability {pay_src}."
                    ),
                    "detected_by": "code",
                }
            )

    return ApplicantProfile(
        applicant_id=applicant_id,
        monthly_income=chosen.get("monthly_income"),
        declared_income=declared_income,
        verified_income=verified_income,
        monthly_debt=chosen.get("monthly_debt"),
        credit_score=chosen.get("credit_score"),
        loan_amount=chosen.get("loan_amount"),
        property_value=chosen.get("property_value"),
        employment_years=chosen.get("employment_years"),
        has_income_proof=(payslip_count > 0 or has_tax_return),
        payslip_count=payslip_count,
        has_tax_return=has_tax_return,
        field_sources=field_sources,
        discrepancy_conflicts=discrepancy_conflicts,
    )
