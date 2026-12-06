"""Pydantic v2 schemas for rule extraction, verification, applicant profiles, and checks."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


RuleMetric = Literal[
    "dti_max",
    "credit_score_min",
    "ltv_max",
    "employment_years_min",
    "income_proof_required",
]


class ExtractedRule(BaseModel):
    """A quantitative policy rule extracted from text and verified against its source quote."""

    rule_id: str
    policy_source: str
    policy_date: Optional[str] = None
    evidence_id: str
    metric: RuleMetric
    value: float
    condition: Optional[str] = None
    condition_metric: Optional[str] = None
    condition_op: Optional[str] = None
    condition_threshold: Optional[float] = None
    condition_value: Optional[float] = None
    quote: str
    extracted_by: Literal["llm", "regex"] = "llm"


class RejectedRule(BaseModel):
    """An extracted rule rejected during deterministic quote/value verification."""

    rule_id: str
    policy_source: str
    evidence_id: str
    metric: str
    value: Any = None
    quote: str = ""
    reason: str


class ApplicantProfile(BaseModel):
    """Structured applicant financial facts parsed from submitted documents."""

    applicant_id: str = "unknown"
    monthly_income: Optional[float] = None
    declared_income: Optional[float] = None
    verified_income: Optional[float] = None
    monthly_debt: Optional[float] = None
    credit_score: Optional[float] = None
    loan_amount: Optional[float] = None
    property_value: Optional[float] = None
    employment_years: Optional[float] = None
    has_income_proof: bool = False
    payslip_count: int = 0
    has_tax_return: bool = False
    field_sources: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    discrepancy_conflicts: List[Dict[str, Any]] = Field(default_factory=list)


class CheckResult(BaseModel):
    """Exact arithmetic/threshold evaluation computed deterministically by Python code."""

    check_id: str
    name: str
    metric: str
    formula: str
    inputs: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    threshold: float
    result_value: Optional[float] = None
    passed: bool
    policy_source: str
    policy_date: Optional[str] = None
    computed_by: Literal["code"] = "code"


class PolicyOutcome(BaseModel):
    """Aggregated evaluation outcome for a single policy version."""

    policy_source: str
    policy_date: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    label: Literal["APPROVE", "REJECT", "ESCALATE"]
    checks: List[CheckResult] = Field(default_factory=list)


class ResolutionResult(BaseModel):
    """Resolved cross-policy outcome, conflicts, missing info, and confidence cap."""

    applicable_policy: str
    applicable_policy_date: Optional[str] = None
    code_label: Literal["APPROVE", "REJECT", "ESCALATE"]
    conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    missing_info: List[str] = Field(default_factory=list)
    confidence_cap: Optional[float] = None
    policy_outcomes: List[PolicyOutcome] = Field(default_factory=list)
    checks: List[CheckResult] = Field(default_factory=list)
