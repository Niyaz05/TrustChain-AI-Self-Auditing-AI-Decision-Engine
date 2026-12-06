"""Pydantic v2 data schemas for TrustChain AI decisions, evidence, and usage."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


DecisionLabel = Literal["APPROVE", "REJECT", "ESCALATE"]


class EvidenceItem(BaseModel):
    """A single piece of source-attributed evidence used in a decision."""

    id: str = Field(..., description="Unique evidence identifier such as E1 or E2.")
    content: str = Field(..., description="Textual content of the evidence item.")
    source: str = Field(..., description="Originating document or source identifier.")
    reliability: float = Field(
        ..., ge=0.0, le=1.0, description="Source reliability score between 0 and 1."
    )
    timestamp: Optional[str] = Field(
        default=None, description="Optional publication or effective date string."
    )


class Conflict(BaseModel):
    """A detected contradiction between two pieces of evidence."""

    evidence_a: str = Field(..., description="ID of the first conflicting evidence item.")
    evidence_b: str = Field(..., description="ID of the second conflicting evidence item.")
    description: str = Field(..., description="Explanation of how the two items conflict.")


class DecisionOutput(BaseModel):
    """Structured output returned by the TrustChain decision engine."""

    decision: str = Field(..., description="Final decision statement.")
    decision_label: DecisionLabel = Field(
        ...,
        description="Machine-comparable decision label: APPROVE, REJECT, or ESCALATE.",
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Calibrated decision confidence between 0 and 1."
    )
    domain: str = Field(
        default="general",
        description="Decision domain used for category grouping and calibration.",
    )
    reasoning_path: List[str] = Field(
        default_factory=list,
        description="Ordered reasoning steps referencing evidence IDs.",
    )
    evidence: List[EvidenceItem] = Field(
        default_factory=list,
        description="Evidence items used to arrive at the decision.",
    )
    conflicts: List[Conflict] = Field(
        default_factory=list,
        description="Detected contradictions among evidence items.",
    )
    missing_info: List[str] = Field(
        default_factory=list,
        description="Information gaps that limit certainty.",
    )
    policy_constraints: List[str] = Field(
        default_factory=list,
        description="Policy rules or constraints applied to the decision.",
    )
    usage: Dict[str, Any] = Field(
        default_factory=dict,
        description="LLM token usage, latency, retry count, and estimation flag.",
    )

    @field_validator("decision_label", mode="before")
    @classmethod
    def _normalize_label(cls, value: Any) -> Any:
        """Normalize case/whitespace on decision_label while preserving strict validation."""
        if isinstance(value, str):
            upper = value.strip().upper()
            if upper in ("APPROVE", "APPROVED"):
                return "APPROVE"
            if upper in ("REJECT", "REJECTED", "DENY", "DENIED"):
                return "REJECT"
            if upper in ("ESCALATE", "ESCALATED", "REVIEW", "MANUAL_REVIEW"):
                return "ESCALATE"
        return value
