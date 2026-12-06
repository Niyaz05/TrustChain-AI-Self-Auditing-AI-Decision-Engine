"""Policy rule extraction with verbatim quote + numeric value verification."""

import hashlib
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from engine.llm_client import chat_json_with_meta
from rules.schemas import ExtractedRule, RejectedRule

logger = logging.getLogger(__name__)

_EXTRACTION_CACHE: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}

RULE_EXTRACT_SYSTEM = """You extract quantitative lending policy rules into strict JSON.
For each rule in the policy chunks, output:
- evidence_id: exact ID from context (e.g. "E1")
- metric: one of "dti_max", "credit_score_min", "ltv_max", "employment_years_min", "income_proof_required"
- value: numeric threshold (percentage as e.g. 40 or 45, score as e.g. 650, years as e.g. 2, proof count as e.g. 1 or 3)
- condition: optional conditional string if a higher/different threshold applies (e.g. "dti up to 50% if score >= 720"), else null
- quote: EXACT verbatim substring copied character-for-character from that evidence chunk containing the numeric value.

Return ONLY JSON: {"rules": [...]}"""


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _number_tokens(val: float) -> List[str]:
    """Return string representations of a float that may appear in prose."""
    tokens = {str(val)}
    if float(val).is_integer():
        tokens.add(str(int(val)))
    else:
        tokens.add(f"{val:g}")
    return sorted(tokens, key=len, reverse=True)


def verify_rule_against_chunk(
    raw_rule: Dict[str, Any],
    context_map: Dict[str, Dict[str, Any]],
    rule_idx: int,
) -> Tuple[Optional[ExtractedRule], Optional[RejectedRule]]:
    """Verify quote is a substring of the cited chunk AND value appears in the quote."""
    ev_id = str(raw_rule.get("evidence_id") or "").strip()
    metric = str(raw_rule.get("metric") or "").strip()
    quote = str(raw_rule.get("quote") or "").strip()
    raw_val = raw_rule.get("value")
    rule_id = str(raw_rule.get("rule_id") or f"RULE_{rule_idx}")

    chunk = context_map.get(ev_id)
    if chunk is None:
        return None, RejectedRule(
            rule_id=rule_id,
            policy_source=str(raw_rule.get("policy_source") or "unknown"),
            evidence_id=ev_id or "UNKNOWN",
            metric=metric or "unknown",
            value=raw_val,
            quote=quote,
            reason=f"evidence_id '{ev_id}' not found in context",
        )

    policy_source = str(chunk.get("source") or "unknown")
    policy_date = chunk.get("date") or chunk.get("timestamp")
    chunk_text = str(chunk.get("text") or chunk.get("content") or "")

    if not quote or _normalize_ws(quote) not in _normalize_ws(chunk_text):
        return None, RejectedRule(
            rule_id=rule_id,
            policy_source=policy_source,
            evidence_id=ev_id,
            metric=metric,
            value=raw_val,
            quote=quote,
            reason=f"quote not found in {ev_id}",
        )

    try:
        val_float = float(raw_val)
    except (TypeError, ValueError):
        return None, RejectedRule(
            rule_id=rule_id,
            policy_source=policy_source,
            evidence_id=ev_id,
            metric=metric,
            value=raw_val,
            quote=quote,
            reason=f"non-numeric rule value {raw_val!r}",
        )

    quote_norm = _normalize_ws(quote)
    num_found = any(
        re.search(rf"(?<![\d.]){re.escape(tok)}(?![\d.])", quote_norm)
        for tok in _number_tokens(val_float)
    )
    if not num_found:
        return None, RejectedRule(
            rule_id=rule_id,
            policy_source=policy_source,
            evidence_id=ev_id,
            metric=metric,
            value=val_float,
            quote=quote,
            reason=f"value {val_float:g} not found in quote for {ev_id}",
        )

    if metric not in (
        "dti_max",
        "credit_score_min",
        "ltv_max",
        "employment_years_min",
        "income_proof_required",
    ):
        return None, RejectedRule(
            rule_id=rule_id,
            policy_source=policy_source,
            evidence_id=ev_id,
            metric=metric,
            value=val_float,
            quote=quote,
            reason=f"unsupported metric '{metric}'",
        )

    # Parse optional conditional DTI override (e.g. "50% if credit score >= 720")
    cond_str = raw_rule.get("condition")
    cond_metric = raw_rule.get("condition_metric")
    cond_op = raw_rule.get("condition_op")
    cond_thresh = raw_rule.get("condition_threshold")
    cond_val = raw_rule.get("condition_value")
    if cond_str and cond_thresh is None:
        m_cond = re.search(
            r"(\d+(?:\.\d+)?)\s*%.*?(?:score|credit\s*score)\s*(?:>=|at least|of)\s*(\d{3})",
            str(cond_str),
            re.IGNORECASE,
        )
        if m_cond:
            cond_val = float(m_cond.group(1))
            cond_metric = "credit_score"
            cond_op = ">="
            cond_thresh = float(m_cond.group(2))

    return (
        ExtractedRule(
            rule_id=rule_id,
            policy_source=policy_source,
            policy_date=str(policy_date) if policy_date else None,
            evidence_id=ev_id,
            metric=metric,  # type: ignore[arg-type]
            value=val_float,
            condition=str(cond_str) if cond_str else None,
            condition_metric=cond_metric,
            condition_op=cond_op,
            condition_threshold=float(cond_thresh) if cond_thresh is not None else None,
            condition_value=float(cond_val) if cond_val is not None else None,
            quote=quote,
            extracted_by=str(raw_rule.get("extracted_by") or "llm"),  # type: ignore[arg-type]
        ),
        None,
    )


def regex_extract_rules(evidence_items: List[Dict[str, Any]]) -> List[ExtractedRule]:
    """Deterministic regex extractor for lending policy chunks (fallback & --dry-run)."""
    extracted: List[ExtractedRule] = []
    idx = 1

    for ev in evidence_items:
        ev_id = str(ev.get("id") or "")
        source = str(ev.get("source") or "")
        text = str(ev.get("text") or ev.get("content") or "")
        date_val = ev.get("date") or ev.get("timestamp")
        lower_src = source.lower()
        lower_txt = text.lower()

        # Skip pure applicant fact documents
        if any(
            k in lower_src
            for k in ("application_form", "payslip", "bank_statement", "credit_report")
        ):
            continue
        if "monthly_income:" in lower_txt or "declared_income:" in lower_txt:
            continue

        # 1. DTI max (+ optional conditional threshold like "50% if credit score >= 720")
        m_dti = re.search(
            r"(?:max(?:imum)?\s+dti|debt-to-income(?:\s+ratio)?(?:\s+limit|\s+must\s+not\s+exceed)?)\s*(?:of|:|<=|is|up to)?\s*(\d+(?:\.\d+)?)\s*%([^\n.;]*)",
            text,
            re.IGNORECASE,
        )
        if m_dti:
            val = float(m_dti.group(1))
            tail = m_dti.group(2) or ""
            quote = m_dti.group(0).strip()
            cond_str = None
            cond_metric = None
            cond_op = None
            cond_thresh = None
            cond_val = None
            m_cond = re.search(
                r"(\d+(?:\.\d+)?)\s*%.*?(?:credit\s*score|score)\s*(?:>=|at least|of)\s*(\d{3})",
                tail,
                re.IGNORECASE,
            )
            if m_cond:
                cond_val = float(m_cond.group(1))
                cond_metric = "credit_score"
                cond_op = ">="
                cond_thresh = float(m_cond.group(2))
                cond_str = f"DTI up to {cond_val:g}% if credit score >= {cond_thresh:g}"
            extracted.append(
                ExtractedRule(
                    rule_id=f"R_DTI_{idx}",
                    policy_source=source,
                    policy_date=str(date_val) if date_val else None,
                    evidence_id=ev_id,
                    metric="dti_max",
                    value=val,
                    condition=cond_str,
                    condition_metric=cond_metric,
                    condition_op=cond_op,
                    condition_threshold=cond_thresh,
                    condition_value=cond_val,
                    quote=quote,
                    extracted_by="regex",
                )
            )
            idx += 1

        # 2. Min credit score (ignore conditional clauses like "if credit score >= 720")
        text_no_cond = re.sub(r"\([^)]*credit\s*score[^)]*\)", "", text, flags=re.IGNORECASE)
        m_score = re.search(
            r"(?:min(?:imum)?\s+credit\s+score)\s*(?:of|:|>=|is)?\s*(\d{3})",
            text_no_cond,
            re.IGNORECASE,
        )
        if m_score:
            extracted.append(
                ExtractedRule(
                    rule_id=f"R_SCORE_{idx}",
                    policy_source=source,
                    policy_date=str(date_val) if date_val else None,
                    evidence_id=ev_id,
                    metric="credit_score_min",
                    value=float(m_score.group(1)),
                    quote=m_score.group(0).strip(),
                    extracted_by="regex",
                )
            )
            idx += 1

        # 3. Max LTV
        m_ltv = re.search(
            r"(?:max(?:imum)?\s+ltv|loan-to-value(?:\s+limit)?)\s*(?:of|:|<=|is)?\s*(\d+(?:\.\d+)?)\s*%",
            text,
            re.IGNORECASE,
        )
        if m_ltv:
            extracted.append(
                ExtractedRule(
                    rule_id=f"R_LTV_{idx}",
                    policy_source=source,
                    policy_date=str(date_val) if date_val else None,
                    evidence_id=ev_id,
                    metric="ltv_max",
                    value=float(m_ltv.group(1)),
                    quote=m_ltv.group(0).strip(),
                    extracted_by="regex",
                )
            )
            idx += 1

        # 4. Min employment years
        m_emp = re.search(
            r"(?:min(?:imum)?\s+employment(?:\s+tenure)?|employment\s+(?:of|at\s+least|minimum))\s*(?:of|:|>=)?\s*(\d+(?:\.\d+)?)\s*year",
            text,
            re.IGNORECASE,
        )
        if m_emp:
            extracted.append(
                ExtractedRule(
                    rule_id=f"R_EMP_{idx}",
                    policy_source=source,
                    policy_date=str(date_val) if date_val else None,
                    evidence_id=ev_id,
                    metric="employment_years_min",
                    value=float(m_emp.group(1)),
                    quote=m_emp.group(0).strip(),
                    extracted_by="regex",
                )
            )
            idx += 1

        # 5. Income proof required (e.g. "at least 1 official payslip required" or "3 payslips or a tax return")
        m_proof = re.search(
            r"income\s+proof[^\n.;]*?(\d+)\s+(?:official\s+)?payslip[^\n.;]*",
            text,
            re.IGNORECASE,
        )
        if m_proof:
            extracted.append(
                ExtractedRule(
                    rule_id=f"R_PROOF_{idx}",
                    policy_source=source,
                    policy_date=str(date_val) if date_val else None,
                    evidence_id=ev_id,
                    metric="income_proof_required",
                    value=float(m_proof.group(1)),
                    quote=m_proof.group(0).strip(),
                    extracted_by="regex",
                )
            )
            idx += 1

    return extracted


def extract_rules(
    evidence_items: List[Dict[str, Any]],
    *,
    use_llm: bool = True,
) -> Tuple[List[ExtractedRule], List[RejectedRule]]:
    """Extract policy rules via LLM + quote/value verification, with regex fallback."""
    context_map = {str(ev.get("id")): ev for ev in evidence_items if ev.get("id")}
    accepted: List[ExtractedRule] = []
    rejected: List[RejectedRule] = []

    if use_llm:
        policy_lines = []
        for ev in evidence_items:
            src = str(ev.get("source") or "").lower()
            txt = str(ev.get("text") or ev.get("content") or "")
            if any(k in src for k in ("application_form", "payslip", "bank_statement", "credit_report")):
                continue
            policy_lines.append(
                f"[{ev['id']}] source={ev.get('source')} | date={ev.get('date') or ev.get('timestamp')} | text: {txt}"
            )

        if policy_lines:
            cache_key = hashlib.md5("\n".join(policy_lines).encode("utf-8")).hexdigest()
            if cache_key in _EXTRACTION_CACHE:
                cached_acc, cached_rej = _EXTRACTION_CACHE[cache_key]
                accepted = [ExtractedRule(**r) for r in cached_acc]
                rejected = [RejectedRule(**r) for r in cached_rej]
            else:
                user_prompt = (
                    "Extract all quantitative lending policy rules from these chunks.\n\n"
                    + "\n".join(policy_lines)
                )
                try:
                    raw_json, _ = chat_json_with_meta(
                        system=RULE_EXTRACT_SYSTEM, user=user_prompt, max_retries=2
                    )
                    raw_rules = raw_json.get("rules") or []
                    for idx, rr in enumerate(raw_rules, start=1):
                        if not isinstance(rr, dict):
                            continue
                        rr_copy = dict(rr)
                        rr_copy["extracted_by"] = "llm"
                        ok_rule, bad_rule = verify_rule_against_chunk(rr_copy, context_map, idx)
                        if ok_rule is not None:
                            accepted.append(ok_rule)
                        elif bad_rule is not None:
                            rejected.append(bad_rule)
                    _EXTRACTION_CACHE[cache_key] = (
                        [r.model_dump() for r in accepted],
                        [r.model_dump() for r in rejected],
                    )
                except Exception as exc:
                    logger.warning("LLM rule extraction failed, using regex fallback: %s", exc)

    # Supplement any missing policy metrics deterministically via regex fallback
    regex_rules = regex_extract_rules(evidence_items)
    existing_keys = {(r.policy_source, r.metric) for r in accepted}
    for rr in regex_rules:
        key = (rr.policy_source, rr.metric)
        if key not in existing_keys:
            accepted.append(rr)
            existing_keys.add(key)

    return accepted, rejected
