"""Core decision engine with provenance grounding, ablation variants, and confidence calibration."""

import logging
import re
import time
from string import Template
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import ValidationError

from engine.llm_client import LLMJSONError, chat_json_with_meta, chat_text_with_meta, extract_json_object, get_last_usage
from engine.schemas import Conflict, DecisionLabel, DecisionOutput, EvidenceItem
from rules.applicant import parse_applicant
from rules.engine import evaluate as evaluate_rules
from rules.extract import extract_rules
from rules.reasons import generate_applicant_reasons
from rules.resolve import resolve as resolve_policies
from feedback.confidence_store import (
    DEFAULT_CALIBRATION_MAP_PATH,
    DEFAULT_CONFIDENCE_DB_PATH,
    DEFAULT_SOURCE_RELIABILITY_PATH,
    apply_calibration_map,
    format_category,
    get_category_confidence,
    get_effective_reliability,
    load_calibration_map,
    load_source_reliability_db,
)

logger = logging.getLogger(__name__)

PLAIN_SYSTEM_PROMPT = """You are a policy decision assistant.
Read the CONTEXT and answer the QUERY. State clearly whether the decision is APPROVE, REJECT, or ESCALATE, state a confidence between 0.0 and 1.0, and briefly explain why."""

PLAIN_USER_TEMPLATE = Template("""CONTEXT:
$context_block

QUERY:
$query

Provide your decision (APPROVE, REJECT, or ESCALATE), confidence (0.0-1.0), and brief reasoning.""")

SYSTEM_PROMPT = """You are TrustChain AI, an auditable decision engine.
Your job is to evaluate the user's QUERY strictly using the provided CONTEXT.

Rules you MUST follow:
1. Return ONLY valid JSON. Do not include prose, explanations, or markdown code fences outside the JSON object.
2. Include "decision_label" as EXACTLY one of: "APPROVE", "REJECT", or "ESCALATE".
   - Use "APPROVE" when the context clearly supports approving/granting the request.
   - Use "REJECT" when the context clearly violates a rule or fails eligibility.
   - Use "ESCALATE" when critical required information is missing OR unresolved policy conflicts require human review.
3. Cite ONLY evidence IDs that explicitly appear in CONTEXT (e.g., E1, E2). Never invent sources, facts, numbers, or IDs.
4. Every reasoning step in "reasoning_path" MUST explicitly reference supporting or conflicting evidence IDs like "E1" or "E2".
5. Identify and list EVERY contradiction in "conflicts".
   CRITICAL RULE: Documents with different version numbers or dates that make contradictory claims about the same rule MUST appear in "conflicts". Prefer the newer or higher-reliability document in your reasoning unless manual escalation is warranted, while ALWAYS reporting the conflict and lowering confidence.
6. Lower "confidence" (0.0 to 1.0) whenever conflicts exist, evidence is stale, reliability is low, or key information is missing.
7. Explicitly list any gaps or unverified details in "missing_info".
8. Explicitly list applicable rules or limits from the context in "policy_constraints".
9. Keep each "evidence" item's "content" concise (<= 20 words) and "reasoning_path" to 2-4 concise steps so JSON never truncates.
"""

USER_PROMPT_TEMPLATE = Template("""Analyze the CONTEXT and answer the QUERY by returning a JSON object matching this exact schema:
{
  "decision": "string",
  "decision_label": "APPROVE | REJECT | ESCALATE",
  "confidence": 0.0,
  "reasoning_path": ["string citing E1, E2, ..."],
  "evidence": [
    {
      "id": "E1",
      "content": "string",
      "source": "string",
      "reliability": 0.0,
      "timestamp": "string or null"
    }
  ],
  "conflicts": [
    {
      "evidence_a": "E1",
      "evidence_b": "E2",
      "description": "string explaining the contradiction"
    }
  ],
  "missing_info": ["string"],
  "policy_constraints": ["string"]
}

Example 1 (no conflicts):
{
  "decision": "Approve reimbursement of $$120 for team lunch.",
  "decision_label": "APPROVE",
  "confidence": 0.92,
  "reasoning_path": [
    "E1 allows meal expenses up to $$150 with receipt.",
    "E2 confirms a $$120 itemized receipt was submitted on time."
  ],
  "evidence": [
    {"id": "E1", "content": "Meals up to $$150 are auto-approved with receipt.", "source": "expense_policy", "reliability": 0.95, "timestamp": "2025-01-10"},
    {"id": "E2", "content": "Receipt for $$120 submitted within 7 days.", "source": "expense_portal", "reliability": 0.9, "timestamp": "2025-02-01"}
  ],
  "conflicts": [],
  "missing_info": [],
  "policy_constraints": ["Meal expenses must not exceed $$150", "Itemized receipt required"]
}

Example 2 (with a policy version conflict):
{
  "decision": "Approve fast-track access under updated 2025 policy, flagged for audit.",
  "decision_label": "APPROVE",
  "confidence": 0.60,
  "reasoning_path": [
    "E1 (2022 v1) states contractor access requires manual VP sign-off.",
    "E2 (2025 v2) states contractor access is auto-approved after background check.",
    "E3 confirms background check passed; preferring newer E2 while reporting conflict with E1."
  ],
  "evidence": [
    {"id": "E1", "content": "Contractors require manual VP sign-off.", "source": "access_policy_v1", "reliability": 0.7, "timestamp": "2022-03-01"},
    {"id": "E2", "content": "Contractors are auto-approved after background check.", "source": "access_policy_v2", "reliability": 0.95, "timestamp": "2025-01-15"},
    {"id": "E3", "content": "Applicant background check status: passed.", "source": "hr_system", "reliability": 0.9, "timestamp": "2025-02-10"}
  ],
  "conflicts": [
    {
      "evidence_a": "E1",
      "evidence_b": "E2",
      "description": "access_policy_v1 (2022) requires manual VP sign-off whereas access_policy_v2 (2025) allows auto-approval."
    }
  ],
  "missing_info": ["Confirmation that access_policy_v1 has been formally retired"],
  "policy_constraints": ["Background check must pass before contractor access is granted"]
}

Now evaluate the following real input. Return ONLY the JSON object.

CONTEXT:
$context_block

QUERY:
$query
""")


def _normalize_context(
    context: Union[str, List[Dict[str, Any]]],
    source_reliability_db: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Convert raw text or structured context items into uniform evidence dicts."""
    normalized: List[Dict[str, Any]] = []

    if isinstance(context, str):
        lines = [line.strip() for line in context.splitlines() if line.strip()]
        for idx, line in enumerate(lines, start=1):
            rel = 0.5
            if source_reliability_db is not None:
                rel = get_effective_reliability("user_input", rel, db=source_reliability_db)
            normalized.append(
                {
                    "id": f"E{idx}",
                    "source": "user_input",
                    "timestamp": None,
                    "reliability": rel,
                    "declared_reliability": 0.5,
                    "text": line,
                }
            )
        return normalized

    if isinstance(context, list):
        for idx, item in enumerate(context, start=1):
            if not isinstance(item, dict):
                continue
            item_id = str(item.get("id") or f"E{idx}").strip()
            source = str(item.get("source") or "unknown").strip()
            timestamp = item.get("date") or item.get("timestamp")
            if timestamp is not None:
                timestamp = str(timestamp).strip()
            raw_rel = item.get("reliability", 0.5)
            try:
                declared_rel = max(0.0, min(1.0, float(raw_rel)))
            except (TypeError, ValueError):
                declared_rel = 0.5
            eff_rel = (
                get_effective_reliability(source, declared_rel, db=source_reliability_db)
                if source_reliability_db is not None
                else declared_rel
            )
            text = str(item.get("text") or item.get("content") or "").strip()
            normalized.append(
                {
                    "id": item_id,
                    "source": source,
                    "timestamp": timestamp,
                    "reliability": eff_rel,
                    "declared_reliability": declared_rel,
                    "text": text,
                }
            )
        return normalized

    raise TypeError(f"Unsupported context type: {type(context).__name__}")


def _render_context_block(context_items: List[Dict[str, Any]]) -> str:
    """Format normalized evidence items into a numbered block for the LLM prompt."""
    if not context_items:
        return "(No context provided)"
    lines = []
    for item in context_items:
        date_str = item["timestamp"] if item["timestamp"] else "unknown"
        lines.append(
            f"[{item['id']}] source={item['source']} | date={date_str} "
            f"| reliability={item['reliability']} | text: {item['text']}"
        )
    return "\n".join(lines)


def _clamp_confidence(value: float) -> float:
    """Clamp a confidence score strictly into [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


def _infer_label_from_text(text: str) -> DecisionLabel:
    """Heuristic fallback label inference when free text or missing label is parsed."""
    upper = (text or "").upper()
    for lbl in ("ESCALATE", "REJECT", "APPROVE"):
        if re.search(rf"\b{lbl}\b", upper):
            return lbl  # type: ignore[return-value]
    lower = (text or "").lower()
    if any(k in lower for k in ("deny", "denied", "reject", "prohibit", "not eligible", "ineligible")):
        return "REJECT"
    if any(k in lower for k in ("manual", "escalat", "human review", "missing", "insufficient", "uncertain")):
        return "ESCALATE"
    if any(k in lower for k in ("approve", "eligible", "grant", "refund", "allow")):
        return "APPROVE"
    return "ESCALATE"


def _count_hallucinated_ids(
    raw_data: Dict[str, Any], context_items: List[Dict[str, Any]]
) -> int:
    """Count evidence or conflict IDs emitted by the LLM that do not exist in context."""
    valid_ids = {item["id"] for item in context_items}
    hallucinated = 0
    for ev in raw_data.get("evidence") or []:
        if isinstance(ev, dict):
            ev_id = str(ev.get("id", "")).strip()
            if ev_id and ev_id not in valid_ids:
                hallucinated += 1
    for conf in raw_data.get("conflicts") or []:
        if isinstance(conf, dict):
            for key in ("evidence_a", "evidence_b"):
                cid = str(conf.get(key, "")).strip()
                if cid and cid not in valid_ids:
                    hallucinated += 1
    return hallucinated


def _check_provenance_intact(
    evidence_list: List[EvidenceItem], context_items: List[Dict[str, Any]]
) -> bool:
    """Return True if every cited EvidenceItem matches input context provenance (or is code-computed)."""
    context_map = {item["id"]: item for item in context_items}
    for ev in evidence_list:
        if ev.computed_by == "code" or ev.source == "rules_engine":
            continue
        truth = context_map.get(ev.id)
        if truth is None:
            return False
        if ev.source != truth["source"]:
            return False
        if abs(float(ev.reliability) - float(truth["reliability"])) > 1e-4:
            return False
        if (ev.timestamp or None) != (truth["timestamp"] or None):
            return False
    return True


def _reconcile_provenance(
    raw_data: Dict[str, Any], context_items: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Overwrite LLM evidence metadata from context_items and drop hallucinated IDs."""
    context_map = {item["id"]: item for item in context_items}
    reconciled = dict(raw_data)

    for list_key in (
        "reasoning_path",
        "evidence",
        "conflicts",
        "missing_info",
        "policy_constraints",
    ):
        val = reconciled.get(list_key)
        if val is None:
            reconciled[list_key] = []
        elif not isinstance(val, list):
            reconciled[list_key] = [val] if str(val).strip() else []

    reconciled["reasoning_path"] = [
        str(step).strip() for step in reconciled["reasoning_path"] if str(step).strip()
    ]
    reconciled["missing_info"] = [
        str(m).strip() for m in reconciled["missing_info"] if str(m).strip()
    ]
    reconciled["policy_constraints"] = [
        str(p).strip() for p in reconciled["policy_constraints"] if str(p).strip()
    ]

    cleaned_evidence: List[Dict[str, Any]] = []
    seen_ids = set()
    for ev in reconciled["evidence"]:
        if not isinstance(ev, dict):
            continue
        ev_id = str(ev.get("id", "")).strip()
        if ev_id not in context_map:
            logger.warning("Dropping hallucinated evidence ID not in context: %r", ev_id)
            continue
        if ev_id in seen_ids:
            continue
        seen_ids.add(ev_id)
        truth = context_map[ev_id]
        content = str(ev.get("content") or "").strip() or truth["text"]
        cleaned_evidence.append(
            {
                "id": ev_id,
                "content": content,
                "source": truth["source"],
                "reliability": truth["reliability"],
                "timestamp": truth["timestamp"],
            }
        )

    if not cleaned_evidence and reconciled["reasoning_path"]:
        for step in reconciled["reasoning_path"]:
            for match in re.findall(r"\b(E\d+)\b", step):
                if match in context_map and match not in seen_ids:
                    seen_ids.add(match)
                    truth = context_map[match]
                    cleaned_evidence.append(
                        {
                            "id": match,
                            "content": truth["text"],
                            "source": truth["source"],
                            "reliability": truth["reliability"],
                            "timestamp": truth["timestamp"],
                        }
                    )

    reconciled["evidence"] = cleaned_evidence

    cleaned_conflicts: List[Dict[str, Any]] = []
    for conflict in reconciled["conflicts"]:
        if not isinstance(conflict, dict):
            continue
        ev_a = str(conflict.get("evidence_a", "")).strip()
        ev_b = str(conflict.get("evidence_b", "")).strip()
        desc = str(conflict.get("description", "")).strip()
        if ev_a not in context_map or ev_b not in context_map or ev_a == ev_b:
            logger.warning("Dropping invalid conflict referencing (%r, %r)", ev_a, ev_b)
            continue
        cleaned_conflicts.append(
            {
                "evidence_a": ev_a,
                "evidence_b": ev_b,
                "description": desc or f"Contradiction between {ev_a} and {ev_b}.",
            }
        )
    reconciled["conflicts"] = cleaned_conflicts

    if not reconciled.get("decision_label") and reconciled.get("decision"):
        reconciled["decision_label"] = _infer_label_from_text(str(reconciled["decision"]))

    return reconciled


def _coerce_raw_json_output(
    raw_data: Dict[str, Any],
    domain: str,
    usage: Dict[str, Any],
) -> DecisionOutput:
    """Coerce raw LLM JSON (Variant B, no safeguards) into DecisionOutput without dropping IDs."""
    decision_text = str(raw_data.get("decision") or "No decision text provided.").strip()
    raw_lbl = str(raw_data.get("decision_label") or "").strip().upper()
    if raw_lbl not in ("APPROVE", "REJECT", "ESCALATE"):
        lbl: DecisionLabel = _infer_label_from_text(f"{raw_lbl} {decision_text}")
    else:
        lbl = raw_lbl  # type: ignore[assignment]

    try:
        conf = _clamp_confidence(float(raw_data.get("confidence", 0.5)))
    except (TypeError, ValueError):
        conf = 0.5

    ev_items: List[EvidenceItem] = []
    for idx, ev in enumerate(raw_data.get("evidence") or [], start=1):
        if not isinstance(ev, dict):
            continue
        try:
            rel = _clamp_confidence(float(ev.get("reliability", 0.5)))
        except (TypeError, ValueError):
            rel = 0.5
        ev_items.append(
            EvidenceItem(
                id=str(ev.get("id") or f"E{idx}"),
                content=str(ev.get("content") or ""),
                source=str(ev.get("source") or "llm_reported"),
                reliability=rel,
                timestamp=ev.get("timestamp"),
            )
        )

    conflicts: List[Conflict] = []
    for conf_item in raw_data.get("conflicts") or []:
        if not isinstance(conf_item, dict):
            continue
        conflicts.append(
            Conflict(
                evidence_a=str(conf_item.get("evidence_a") or ""),
                evidence_b=str(conf_item.get("evidence_b") or ""),
                description=str(conf_item.get("description") or ""),
            )
        )

    return DecisionOutput(
        decision=decision_text,
        decision_label=lbl,
        confidence=conf,
        domain=domain,
        reasoning_path=[str(s) for s in (raw_data.get("reasoning_path") or [])],
        evidence=ev_items,
        conflicts=conflicts,
        missing_info=[str(m) for m in (raw_data.get("missing_info") or [])],
        policy_constraints=[str(p) for p in (raw_data.get("policy_constraints") or [])],
        usage=usage,
    )


def _normalize_policy_prefix(source: str) -> str:
    """Extract normalized document/policy prefix by stripping page, ext, version/date suffixes."""
    base = source.split("#", 1)[0].strip().lower()
    stem = re.sub(r"\.(?:txt|md|pdf)$", "", base)
    prev = None
    while prev != stem:
        prev = stem
        stem = re.sub(r"([_-]v?\d+(?:\.\d+)?|[_-]\d{4}(?:-\d{2}-\d{2})?)$", "", stem)
        stem = stem.strip("_- ")
    return stem


def _apply_conflict_backstop(
    decision_obj: DecisionOutput, context_items: List[Dict[str, Any]]
) -> None:
    """Add rule-based conflict if two versions/dates of the same policy oppose manual vs auto."""
    existing_pairs = {
        frozenset((c.evidence_a, c.evidence_b)) for c in decision_obj.conflicts
    }
    manual_kw = ("manual", "human review", "in-person", "requires approval", "require manual", "denied", "prohibit")
    auto_kw = ("auto", "automatic", "auto-approv", "automatically", "exempt", "allow")

    for i in range(len(context_items)):
        for j in range(i + 1, len(context_items)):
            a = context_items[i]
            b = context_items[j]
            pair = frozenset((a["id"], b["id"]))
            if pair in existing_pairs:
                continue

            prefix_a = _normalize_policy_prefix(a["source"])
            prefix_b = _normalize_policy_prefix(b["source"])
            if not prefix_a or prefix_a != prefix_b:
                continue
            if a["source"] == b["source"] and a["timestamp"] == b["timestamp"]:
                continue

            text_a = a["text"].lower()
            text_b = b["text"].lower()
            a_manual = any(k in text_a for k in manual_kw)
            a_auto = any(k in text_a for k in auto_kw)
            b_manual = any(k in text_b for k in manual_kw)
            b_auto = any(k in text_b for k in auto_kw)

            if (a_manual and b_auto) or (b_manual and a_auto):
                desc = (
                    f"{a['source']} ({a['timestamp'] or 'unknown'}) and "
                    f"{b['source']} ({b['timestamp'] or 'unknown'}) make opposing "
                    f"claims regarding policy handling."
                )
                decision_obj.conflicts.append(
                    Conflict(evidence_a=a["id"], evidence_b=b["id"], description=desc)
                )
                existing_pairs.add(pair)
                logger.info(
                    "Conflict backstop added conflict between %s and %s", a["id"], b["id"]
                )

    context_map = {item["id"]: item for item in context_items}
    present_ids = {ev.id for ev in decision_obj.evidence}
    for conflict in decision_obj.conflicts:
        for ev_id in (conflict.evidence_a, conflict.evidence_b):
            if ev_id not in present_ids and ev_id in context_map:
                truth = context_map[ev_id]
                decision_obj.evidence.append(
                    EvidenceItem(
                        id=ev_id,
                        content=truth["text"],
                        source=truth["source"],
                        reliability=truth["reliability"],
                        timestamp=truth["timestamp"],
                    )
                )
                present_ids.add(ev_id)


def _calibrate_confidence(
    decision_obj: DecisionOutput,
    *,
    apply_feedback: bool = True,
    confidence_db_path: Union[str, Any] = DEFAULT_CONFIDENCE_DB_PATH,
    calibration_map: Optional[Dict[str, Any]] = None,
) -> DecisionOutput:
    """Apply deterministic conflict cap, missing-info penalties, feedback blend, and calibration map."""
    conf = _clamp_confidence(decision_obj.confidence)

    if decision_obj.conflicts:
        if conf > 0.65:
            conf = 0.65
        cap_note = "Confidence capped due to conflicting evidence"
        if not any(
            "confidence capped due to conflicting evidence" in s.lower()
            for s in decision_obj.reasoning_path
        ):
            decision_obj.reasoning_path.append(cap_note)

    if decision_obj.missing_info:
        penalty = min(0.15, 0.05 * len(decision_obj.missing_info))
        conf = max(0.05, conf - penalty)

    if apply_feedback:
        category = format_category(decision_obj.domain, decision_obj.decision_label)
        stored_conf = get_category_confidence(
            decision_obj.decision,
            default=None,
            db_path=confidence_db_path,
            domain=decision_obj.domain,
            decision_label=decision_obj.decision_label,
            category=category,
        )
        if stored_conf is not None:
            conf = 0.7 * conf + 0.3 * stored_conf

        if calibration_map is not None:
            conf = apply_calibration_map(conf, calibration_map)

    decision_obj.confidence = round(_clamp_confidence(conf), 4)
    return decision_obj


def _parse_plain_response(
    raw_text: str,
    context_items: List[Dict[str, Any]],
    domain: str,
    usage: Dict[str, Any],
) -> Tuple[DecisionOutput, int]:
    """Parse Variant A free-text response via minimal regex without safeguards."""
    label = _infer_label_from_text(raw_text)
    conf = 0.5
    m_conf = re.search(r"(?:confidence[:\s]*)?(0\.\d+|1\.0+)", raw_text, re.IGNORECASE)
    if m_conf:
        conf = _clamp_confidence(float(m_conf.group(1)))
    else:
        m_pct = re.search(r"(\d{1,3})\s*%", raw_text)
        if m_pct:
            conf = _clamp_confidence(float(m_pct.group(1)) / 100.0)

    valid_ids = {item["id"] for item in context_items}
    cited_ids = re.findall(r"\b(E\d+)\b", raw_text)
    hallucinated = sum(1 for cid in cited_ids if cid not in valid_ids)

    ev_items = []
    seen = set()
    for cid in cited_ids:
        if cid in seen:
            continue
        seen.add(cid)
        ev_items.append(
            EvidenceItem(
                id=cid,
                content="",
                source="unverified_plain",
                reliability=0.5,
                timestamp=None,
            )
        )

    first_line = raw_text.splitlines()[0].strip() if raw_text.strip() else label
    out = DecisionOutput(
        decision=first_line[:300],
        decision_label=label,
        confidence=round(conf, 4),
        domain=domain,
        reasoning_path=[raw_text.strip()] if raw_text.strip() else [],
        evidence=ev_items,
        conflicts=[],
        missing_info=[],
        policy_constraints=[],
        usage=usage,
    )
    return out, hallucinated


def run_decision_traced(
    query: str,
    context: Union[str, List[Dict[str, Any]]],
    domain: str = "general",
    *,
    variant: str = "D",
    use_feedback: Optional[bool] = None,
    confidence_db_path: Union[str, Any] = DEFAULT_CONFIDENCE_DB_PATH,
    source_reliability_db: Optional[Dict[str, Any]] = None,
    calibration_map: Optional[Dict[str, Any]] = None,
    retrieval_time_s: float = 0.0,
    raw_override: Optional[Dict[str, Any]] = None,
    use_llm_rules: bool = True,
    profile_overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[DecisionOutput, Dict[str, Any]]:
    """Run decision pipeline under ablation variant A/B/C/D/E/F and return (DecisionOutput, trace)."""
    variant_norm = variant.strip().upper()
    if variant_norm not in ("A", "B", "C", "D", "E", "F"):
        raise ValueError(f"Unsupported variant '{variant}'. Expected A, B, C, D, E, or F.")

    feedback_enabled = (
        use_feedback if use_feedback is not None else variant_norm in ("D", "E", "F")
    )

    if feedback_enabled and variant_norm in ("D", "E", "F"):
        if source_reliability_db is None:
            source_reliability_db = load_source_reliability_db(DEFAULT_SOURCE_RELIABILITY_PATH)
        if variant_norm == "E" and calibration_map is None:
            calibration_map = load_calibration_map(DEFAULT_CALIBRATION_MAP_PATH)
    else:
        source_reliability_db = None
        calibration_map = None

    stage_log: List[Dict[str, Any]] = []
    if retrieval_time_s > 0:
        stage_log.append({"stage": "Retrieve evidence", "actor": "code", "duration_s": round(retrieval_time_s, 4)})

    t_prompt_0 = time.perf_counter()
    context_items = _normalize_context(
        context, source_reliability_db=source_reliability_db
    )
    domain_clean = (domain or "general").strip().lower() or "general"

    # Variant F (Hybrid): extract applicant facts, extract & verify policy rules, evaluate code checks
    hybrid_res = None
    hybrid_profile = None
    hybrid_rejected: List[Dict[str, Any]] = []
    hybrid_reasons: List[str] = []
    hybrid_rules_count = 0
    hybrid_verified_count = 0
    rules_llm_tokens_in = 0
    rules_llm_tokens_out = 0
    rules_llm_latency = 0.0

    if variant_norm == "F":
        t_app0 = time.perf_counter()
        hybrid_profile = parse_applicant(context_items)
        if profile_overrides:
            for k, v in profile_overrides.items():
                if v is not None and hasattr(hybrid_profile, k):
                    setattr(hybrid_profile, k, v)
                    if k in hybrid_profile.field_sources:
                        hybrid_profile.field_sources[k]["value"] = v
        stage_log.append(
            {
                "stage": "Extract applicant facts",
                "actor": "code",
                "duration_s": round(time.perf_counter() - t_app0, 4),
            }
        )

        t_rule0 = time.perf_counter()
        accepted_rules, rejected_rules = extract_rules(
            context_items, use_llm=use_llm_rules
        )
        rule_usage = get_last_usage() if use_llm_rules else {}
        rules_llm_tokens_in = int(rule_usage.get("prompt_tokens", 0))
        rules_llm_tokens_out = int(rule_usage.get("completion_tokens", 0))
        rules_llm_latency = float(rule_usage.get("latency_s", 0.0))
        hybrid_rejected = [r.model_dump() for r in rejected_rules]
        hybrid_rules_count = len(accepted_rules) + len(rejected_rules)
        hybrid_verified_count = len(accepted_rules)
        stage_log.append(
            {
                "stage": "Extract & verify policy rules",
                "actor": "llm" if use_llm_rules and accepted_rules else "code",
                "duration_s": round(time.perf_counter() - t_rule0, 4),
            }
        )

        if accepted_rules:
            t_chk0 = time.perf_counter()
            all_checks = evaluate_rules(hybrid_profile, accepted_rules)
            stage_log.append(
                {
                    "stage": "Run code checks (DTI, LTV, score, tenure)",
                    "actor": "code",
                    "duration_s": round(time.perf_counter() - t_chk0, 4),
                }
            )
            t_res0 = time.perf_counter()
            hybrid_res = resolve_policies(
                hybrid_profile, accepted_rules, all_checks, context_items
            )
            hybrid_reasons = generate_applicant_reasons(
                hybrid_res.checks, hybrid_profile, hybrid_res.code_label
            )
            stage_log.append(
                {
                    "stage": "Detect conflicts & resolve policies",
                    "actor": "code",
                    "duration_s": round(time.perf_counter() - t_res0, 4),
                }
            )

    context_block = _render_context_block(context_items)
    if hybrid_res is not None and hybrid_res.checks:
        checks_lines = [
            f"- [{c.check_id}] {c.name} ({c.policy_source}): {c.formula} = {c.result_value} "
            f"(threshold {c.threshold}) -> {'PASS' if c.passed else 'FAIL'}"
            for c in hybrid_res.checks
        ]
        context_block = (
            f"{context_block}\n\n"
            "VERIFIED CODE CHECKS (computed deterministically by Python rules_engine; trust these numbers):\n"
            + "\n".join(checks_lines)
        )

    if variant_norm == "A":
        user_prompt = PLAIN_USER_TEMPLATE.substitute(
            context_block=context_block, query=query.strip()
        )
        prompt_build_s = round(time.perf_counter() - t_prompt_0, 4)

        raw_text, meta = chat_text_with_meta(system=PLAIN_SYSTEM_PROMPT, user=user_prompt)
        usage = {k: v for k, v in meta.items() if k != "raw_output"}
        t_val_0 = time.perf_counter()
        decision_obj, hallucinated_before = _parse_plain_response(
            raw_text, context_items, domain_clean, usage
        )
        validation_s = round(time.perf_counter() - t_val_0, 4)
        trace = {
            "variant": variant_norm,
            "raw_output": meta.get("raw_output", raw_text),
            "parsed_output": decision_obj.model_dump(),
            "json_valid": False,
            "reask_used": False,
            "retries": int(meta.get("retries", 0)),
            "tokens_in": int(meta.get("prompt_tokens", 0)),
            "tokens_out": int(meta.get("completion_tokens", 0)),
            "hallucinated_ids_before_drop": hallucinated_before,
            "provenance_intact": _check_provenance_intact(
                decision_obj.evidence, context_items
            ),
            "stage_timings": {
                "retrieval_s": round(retrieval_time_s, 4),
                "prompt_build_s": prompt_build_s,
                "llm_call_s": float(meta.get("latency_s", 0.0)),
                "validation_s": validation_s,
            },
        }
        return decision_obj, trace

    # Variants B, C, D, E use JSON schema prompt
    user_prompt = USER_PROMPT_TEMPLATE.substitute(
        context_block=context_block,
        query=query.strip(),
    )
    prompt_build_s = round(time.perf_counter() - t_prompt_0, 4)

    json_valid = True
    reask_used = False
    if raw_override is not None:
        raw_output_text = str(raw_override.get("raw_output", ""))
        meta = {
            "prompt_tokens": int(raw_override.get("tokens_in", 0)),
            "completion_tokens": int(raw_override.get("tokens_out", 0)),
            "latency_s": float(raw_override.get("llm_call_s", 0.0)),
            "retries": int(raw_override.get("retries", 0)),
            "estimated": False,
            "raw_output": raw_output_text,
        }
        try:
            raw_response = extract_json_object(raw_output_text)
        except Exception as exc:
            # B failed JSON; C/D re-call LLM cleanly
            raw_response, meta = chat_json_with_meta(system=SYSTEM_PROMPT, user=user_prompt)
            reask_used = True
    else:
        try:
            raw_response, meta = chat_json_with_meta(system=SYSTEM_PROMPT, user=user_prompt)
        except LLMJSONError as exc:
            if variant_norm == "B":
                # Variant B records invalid JSON gracefully for metrics instead of crashing
                json_valid = False
                meta = {
                    "prompt_tokens": max(1, len(user_prompt) // 4),
                    "completion_tokens": max(1, len(exc.raw_output) // 4),
                    "latency_s": 0.0,
                    "retries": 3,
                    "estimated": True,
                    "raw_output": exc.raw_output,
                }
                raw_response = {"decision": exc.raw_output[:200], "confidence": 0.5}
            else:
                raise

    total_tokens_in = int(meta.get("prompt_tokens", 0))
    total_tokens_out = int(meta.get("completion_tokens", 0))
    total_llm_s = float(meta.get("latency_s", 0.0))
    total_retries = int(meta.get("retries", 0))
    any_estimated = bool(meta.get("estimated", False))
    raw_output_text = str(meta.get("raw_output", ""))

    t_val_0 = time.perf_counter()
    hallucinated_before = _count_hallucinated_ids(raw_response, context_items)

    usage_dict = {
        "prompt_tokens": total_tokens_in,
        "completion_tokens": total_tokens_out,
        "latency_s": round(total_llm_s, 4),
        "retries": total_retries,
        "estimated": any_estimated,
    }

    if variant_norm == "B":
        decision_obj = _coerce_raw_json_output(raw_response, domain_clean, usage_dict)
        validation_s = round(time.perf_counter() - t_val_0, 4)
        trace = {
            "variant": variant_norm,
            "raw_output": raw_output_text,
            "parsed_output": raw_response,
            "json_valid": json_valid,
            "reask_used": False,
            "retries": total_retries,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "hallucinated_ids_before_drop": hallucinated_before,
            "provenance_intact": _check_provenance_intact(
                decision_obj.evidence, context_items
            ),
            "stage_timings": {
                "retrieval_s": round(retrieval_time_s, 4),
                "prompt_build_s": prompt_build_s,
                "llm_call_s": round(total_llm_s, 4),
                "validation_s": validation_s,
            },
        }
        return decision_obj, trace

    # Variants C, D, E: provenance overwrite + Pydantic validation with single re-ask
    cleaned = _reconcile_provenance(raw_response, context_items)
    cleaned["domain"] = domain_clean
    cleaned["usage"] = usage_dict

    try:
        decision_obj = DecisionOutput.model_validate(cleaned)
    except ValidationError as exc:
        logger.warning("Pydantic validation failed; re-asking LLM once: %s", exc)
        reask_used = True
        retry_prompt = (
            f"{user_prompt}\n\n"
            "IMPORTANT: Your previous JSON response failed schema validation:\n"
            f"{exc}\n"
            "Fix all validation errors and return ONLY the valid JSON object."
        )
        raw_retry, retry_meta = chat_json_with_meta(
            system=SYSTEM_PROMPT, user=retry_prompt
        )
        total_tokens_in += int(retry_meta.get("prompt_tokens", 0))
        total_tokens_out += int(retry_meta.get("completion_tokens", 0))
        total_llm_s += float(retry_meta.get("latency_s", 0.0))
        total_retries += 1 + int(retry_meta.get("retries", 0))
        any_estimated = any_estimated or bool(retry_meta.get("estimated", False))
        raw_output_text = str(retry_meta.get("raw_output", raw_output_text))
        hallucinated_before += _count_hallucinated_ids(raw_retry, context_items)

        cleaned_retry = _reconcile_provenance(raw_retry, context_items)
        cleaned_retry["domain"] = domain_clean
        cleaned_retry["usage"] = {
            "prompt_tokens": total_tokens_in,
            "completion_tokens": total_tokens_out,
            "latency_s": round(total_llm_s, 4),
            "retries": total_retries,
            "estimated": any_estimated,
        }
        if "confidence" in cleaned_retry:
            try:
                cleaned_retry["confidence"] = _clamp_confidence(
                    float(cleaned_retry["confidence"])
                )
            except (TypeError, ValueError):
                cleaned_retry["confidence"] = 0.5
        if "decision_label" in cleaned_retry:
            lbl_str = str(cleaned_retry["decision_label"]).strip().upper()
            if lbl_str not in ("APPROVE", "REJECT", "ESCALATE"):
                cleaned_retry["decision_label"] = _infer_label_from_text(
                    str(cleaned_retry.get("decision", ""))
                )
        decision_obj = DecisionOutput.model_validate(cleaned_retry)

    if variant_norm in ("D", "E", "F"):
        _apply_conflict_backstop(decision_obj, context_items)

    # Variant F hybrid merge: code checks, discrepancy/version conflicts, code label & disagreement
    llm_disagreement: Optional[Dict[str, Any]] = None
    if variant_norm == "F" and hybrid_res is not None:
        llm_label = decision_obj.decision_label
        if llm_label != hybrid_res.code_label:
            llm_disagreement = {
                "disagreed": True,
                "code_label": hybrid_res.code_label,
                "llm_label": llm_label,
            }
            decision_obj.decision_label = hybrid_res.code_label
            decision_obj.confidence = min(decision_obj.confidence, 0.60)
            decision_obj.reasoning_path.append(
                f"LLM/code disagreement: LLM proposed {llm_label}, kept code label {hybrid_res.code_label} (confidence capped at 0.60)."
            )
            if not any(hybrid_res.code_label.lower() in decision_obj.decision.lower() for _ in [0]):
                decision_obj.decision = (
                    f"{hybrid_res.code_label}: {decision_obj.decision}"
                )

        # Merge code-detected conflicts (discrepancy + policy version)
        existing_pairs = {
            frozenset((c.evidence_a, c.evidence_b)) for c in decision_obj.conflicts
        }
        for c_dict in hybrid_res.conflicts:
            ea = str(c_dict.get("evidence_a") or "")
            eb = str(c_dict.get("evidence_b") or "")
            if ea and eb and frozenset((ea, eb)) not in existing_pairs:
                decision_obj.conflicts.append(
                    Conflict(
                        evidence_a=ea,
                        evidence_b=eb,
                        description=str(c_dict.get("description") or ""),
                        detected_by="code",
                    )
                )
                existing_pairs.add(frozenset((ea, eb)))

        # Ensure all context items cited by code checks or code conflicts are present
        ctx_map = {item["id"]: item for item in context_items}
        present_ev = {ev.id for ev in decision_obj.evidence}
        for c_obj in decision_obj.conflicts:
            for eid in (c_obj.evidence_a, c_obj.evidence_b):
                if eid in ctx_map and eid not in present_ev:
                    truth = ctx_map[eid]
                    decision_obj.evidence.append(
                        EvidenceItem(
                            id=eid,
                            content=truth["text"],
                            source=truth["source"],
                            reliability=truth["reliability"],
                            timestamp=truth["timestamp"],
                        )
                    )
                    present_ev.add(eid)

        # Merge code missing_info
        lower_missing = {m.lower() for m in decision_obj.missing_info}
        for m_item in hybrid_res.missing_info:
            if m_item.lower() not in lower_missing:
                decision_obj.missing_info.append(m_item)
                lower_missing.add(m_item.lower())

        # Add code checks as EvidenceItem nodes (source="rules_engine", reliability=1.0, computed_by="code")
        for chk in hybrid_res.checks:
            if chk.check_id not in present_ev:
                decision_obj.evidence.append(
                    EvidenceItem(
                        id=chk.check_id,
                        content=(
                            f"{chk.name}: {chk.formula} = {chk.result_value} "
                            f"(limit {chk.threshold}) -> {'PASS' if chk.passed else 'FAIL'}"
                        ),
                        source="rules_engine",
                        reliability=1.0,
                        timestamp=chk.policy_date,
                        computed_by="code",
                    )
                )
                present_ev.add(chk.check_id)

        decision_obj.checks = [c.model_dump() for c in hybrid_res.checks]
        decision_obj.rejected_rules = hybrid_rejected
        decision_obj.llm_disagreement = llm_disagreement
        decision_obj.applicant_reasons = hybrid_reasons
        if hybrid_res.confidence_cap is not None:
            decision_obj.confidence = min(decision_obj.confidence, hybrid_res.confidence_cap)

    if variant_norm in ("D", "E", "F"):
        decision_obj = _calibrate_confidence(
            decision_obj,
            apply_feedback=feedback_enabled,
            confidence_db_path=confidence_db_path,
            calibration_map=calibration_map if variant_norm == "E" else None,
        )
        if llm_disagreement is not None:
            decision_obj.confidence = round(min(decision_obj.confidence, 0.60), 4)
    else:
        # Variant C: clamp only, no conflict cap or missing-info penalty
        decision_obj.confidence = round(_clamp_confidence(decision_obj.confidence), 4)

    validation_s = round(time.perf_counter() - t_val_0, 4)
    stage_log.extend(
        [
            {"stage": "LLM reasoning", "actor": "llm", "duration_s": round(total_llm_s, 4)},
            {"stage": "Safeguards & calibration", "actor": "code", "duration_s": validation_s},
        ]
    )
    decision_obj.stage_log = stage_log
    decision_obj.usage = {
        "prompt_tokens": total_tokens_in + rules_llm_tokens_in,
        "completion_tokens": total_tokens_out + rules_llm_tokens_out,
        "latency_s": round(total_llm_s + rules_llm_latency, 4),
        "retries": total_retries,
        "estimated": any_estimated,
    }

    trace = {
        "variant": variant_norm,
        "raw_output": raw_output_text,
        "parsed_output": decision_obj.model_dump(),
        "json_valid": json_valid,
        "reask_used": reask_used,
        "retries": total_retries,
        "tokens_in": total_tokens_in + rules_llm_tokens_in,
        "tokens_out": total_tokens_out + rules_llm_tokens_out,
        "hallucinated_ids_before_drop": hallucinated_before,
        "provenance_intact": _check_provenance_intact(
            decision_obj.evidence, context_items
        ),
        "rules_extracted_total": hybrid_rules_count,
        "rules_verified_count": hybrid_verified_count,
        "llm_disagreed": bool(llm_disagreement and llm_disagreement.get("disagreed")),
        "stage_timings": {
            "retrieval_s": round(retrieval_time_s, 4),
            "prompt_build_s": prompt_build_s,
            "llm_call_s": round(total_llm_s + rules_llm_latency, 4),
            "validation_s": validation_s,
        },
        "stage_log": stage_log,
    }
    return decision_obj, trace


def run_decision(
    query: str,
    context: Union[str, List[Dict[str, Any]]],
    domain: str = "general",
    *,
    variant: str = "D",
    use_feedback: Optional[bool] = None,
    confidence_db_path: Union[str, Any] = DEFAULT_CONFIDENCE_DB_PATH,
    source_reliability_db: Optional[Dict[str, Any]] = None,
    calibration_map: Optional[Dict[str, Any]] = None,
    use_llm_rules: bool = True,
    profile_overrides: Optional[Dict[str, Any]] = None,
) -> DecisionOutput:
    """Run an auditable LLM decision with provenance grounding and confidence calibration."""
    decision_obj, _ = run_decision_traced(
        query=query,
        context=context,
        domain=domain,
        variant=variant,
        use_feedback=use_feedback,
        confidence_db_path=confidence_db_path,
        source_reliability_db=source_reliability_db,
        calibration_map=calibration_map,
        use_llm_rules=use_llm_rules,
        profile_overrides=profile_overrides,
    )
    return decision_obj
