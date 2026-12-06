"""Helper to load synthetic loan policies and applicant L1-L5 case bundles."""

from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOAN_DATA_DIR = PROJECT_ROOT / "data" / "sample_docs" / "loan"

LOAN_CASE_META: Dict[str, Dict[str, str]] = {
    "L1": {
        "title": "L1 · Clean Approval",
        "subtitle": "Income $8,000, debt $1,800 (DTI 22.5%), FICO 760, LTV 70%, 5 yrs",
        "demonstrates": "Clean pass under both 2022 v1 and 2025 v2 policies with zero conflicts.",
    },
    "L2": {
        "title": "L2 · Policy-Version Conflict",
        "subtitle": "Income $5,000, debt $2,100 (DTI 42%), FICO 710, LTV 75%, 3 yrs",
        "demonstrates": "2022 v1 (max 40% DTI -> REJECT) vs 2025 v2 (max 45% DTI -> APPROVE); newer policy preferred, confidence capped.",
    },
    "L3": {
        "title": "L3 · Clear Rejection",
        "subtitle": "Income $4,500, debt $2,400 (DTI 53.3%), FICO 610, LTV 90%, 1.5 yrs",
        "demonstrates": "Hard threshold failures under both policies with plain-language applicant decline reasons.",
    },
    "L4": {
        "title": "L4 · Missing Income Proof",
        "subtitle": "Self-declared $7,500 income, FICO 740, no payslip attached",
        "demonstrates": "Deterministic escalation (ESCALATE) when required verified proof of income is absent.",
    },
    "L5": {
        "title": "L5 · Misleading Application Form",
        "subtitle": "Form declares $9,000 vs payslip $5,200; debt $2,500 (verified DTI 48.1%)",
        "demonstrates": "Code discrepancy detector flags >10% income mismatch, trusts payslip, and rejects.",
    },
}


def load_loan_case(case_id: str) -> Dict[str, Any]:
    """Load policy documents + applicant L1..L5 documents as E1..Ek context items."""
    cid = case_id.strip().upper()
    if cid not in LOAN_CASE_META:
        raise ValueError(f"Unknown loan case '{case_id}'. Expected L1..L5.")

    context: List[Dict[str, Any]] = []
    idx = 1

    policy_specs = [
        ("lending_policy_v1.txt", "2022-03-01", 0.72),
        ("lending_policy_v2.txt", "2025-02-10", 0.94),
        ("regulatory_guidelines.md", "2025-01-05", 0.96),
    ]
    for fname, date_str, rel in policy_specs:
        fp = LOAN_DATA_DIR / fname
        if fp.exists():
            context.append(
                {
                    "id": f"E{idx}",
                    "source": fname,
                    "date": date_str,
                    "reliability": rel,
                    "text": fp.read_text(encoding="utf-8").strip(),
                }
            )
            idx += 1

    app_dir = LOAN_DATA_DIR / "applicants" / cid
    rel_map = {
        "application_form.txt": 0.65,
        "payslip.txt": 0.96,
        "bank_statement.txt": 0.94,
        "credit_report.txt": 0.95,
    }
    for fp in sorted(app_dir.iterdir()):
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8").strip()
        # Extract Date: line if present
        date_val = "2025-04-15"
        for line in text.splitlines():
            if line.lower().startswith("date:"):
                date_val = line.split(":", 1)[1].strip()
                break
        context.append(
            {
                "id": f"E{idx}",
                "source": f"{cid}/{fp.name}",
                "date": date_val,
                "reliability": rel_map.get(fp.name, 0.8),
                "text": text,
            }
        )
        idx += 1

    meta = LOAN_CASE_META[cid]
    return {
        "id": cid,
        "domain": "loan",
        "title": meta["title"],
        "subtitle": meta["subtitle"],
        "demonstrates": meta["demonstrates"],
        "query": f"Should loan application #{cid} be approved?",
        "context": context,
    }
