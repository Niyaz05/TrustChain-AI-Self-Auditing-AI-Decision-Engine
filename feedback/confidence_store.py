"""Outcome feedback, Beta source reliability learning, binned calibration, and error attribution."""

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from audit.audit import DEFAULT_AUDIT_LOG_PATH, get_audit_record, update_audit_record
from engine.llm_client import chat_text_with_meta

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIDENCE_DB_PATH = PROJECT_ROOT / "data" / "confidence_db.json"
DEFAULT_SOURCE_RELIABILITY_PATH = PROJECT_ROOT / "data" / "source_reliability.json"
DEFAULT_CALIBRATION_MAP_PATH = PROJECT_ROOT / "data" / "calibration_map.json"
DEFAULT_PRIOR_CONFIDENCE = 0.7

ATTRIBUTION_SYSTEM_PROMPT = """You are an AI audit reviewer performing root-cause error attribution.
Given the audit trail of an incorrect decision, identify which evidence items were misleading, stale, or wrongly weighted, and explain why concisely.
Return ONLY a valid JSON object with the keys:
{"misleading_evidence_ids": ["E1"], "explanation": "short explanation"}"""

VERBALIZE_SYSTEM_PROMPT = """You are a concise AI audit assistant.
Given the top suspect evidence IDs flagged by a graph traversal algorithm for an incorrect decision, write a 1-2 sentence explanation of why those suspects likely misled the decision."""


def format_category(domain: str, decision_label: str) -> str:
    """Build deterministic category key as '<domain>:<LABEL>'."""
    dom = (domain or "general").strip().lower() or "general"
    lbl = (decision_label or "ESCALATE").strip().upper() or "ESCALATE"
    return f"{dom}:{lbl}"


def extract_category(
    decision_text: str,
    domain: str = "general",
    decision_label: Optional[str] = None,
) -> str:
    """Derive category key '<domain>:<decision_label>' (inferring label if omitted)."""
    if decision_label:
        return format_category(domain, decision_label)
    lowered = (decision_text or "").lower()
    if any(w in lowered for w in ("reject", "deny", "denied", "prohibit", "not eligible")):
        inferred = "REJECT"
    elif any(w in lowered for w in ("escalate", "manual review", "human review", "uncertain")):
        inferred = "ESCALATE"
    elif any(w in lowered for w in ("approve", "eligible", "grant", "refund", "yes")):
        inferred = "APPROVE"
    else:
        inferred = "ESCALATE"
    return format_category(domain, inferred)


def _load_json_dict(path: Path) -> Dict[str, Any]:
    """Load a JSON dictionary file safely, returning {} if missing or invalid."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load JSON dict at %s: %s", path, exc)
        return {}


def _save_json_dict(data: Dict[str, Any], path: Path) -> None:
    """Atomically write a JSON dictionary to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".store_tmp_", suffix=".json"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
            json.dump(data, tmp_fh, indent=2, ensure_ascii=False)
            tmp_fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def load_confidence_db(
    db_path: Union[str, Path] = DEFAULT_CONFIDENCE_DB_PATH,
) -> Dict[str, Any]:
    """Load the per-category confidence JSON database."""
    return _load_json_dict(Path(db_path))


def _read_entry_confidence(entry: Any) -> Optional[float]:
    """Extract numeric confidence from either a dict entry or raw float."""
    if isinstance(entry, dict) and "confidence" in entry:
        try:
            return float(entry["confidence"])
        except (TypeError, ValueError):
            return None
    if isinstance(entry, (int, float)):
        return float(entry)
    return None


def get_category_confidence(
    decision_text: str = "",
    default: Optional[float] = DEFAULT_PRIOR_CONFIDENCE,
    db_path: Union[str, Path] = DEFAULT_CONFIDENCE_DB_PATH,
    *,
    domain: str = "general",
    decision_label: Optional[str] = None,
    category: Optional[str] = None,
) -> Optional[float]:
    """Return the stored confidence for a decision's category, or default if unseen."""
    db = load_confidence_db(db_path=db_path)
    key = category or extract_category(
        decision_text, domain=domain, decision_label=decision_label
    )
    if key not in db:
        return default
    val = _read_entry_confidence(db[key])
    return val if val is not None else default


# ---------------------------------------------------------------------------
# Per-source Beta(alpha, beta) reliability learning
# ---------------------------------------------------------------------------

def load_source_reliability_db(
    path: Union[str, Path] = DEFAULT_SOURCE_RELIABILITY_PATH,
) -> Dict[str, Any]:
    """Load per-source Beta(alpha, beta) reliability records."""
    return _load_json_dict(Path(path))


def get_effective_reliability(
    source: str,
    declared_reliability: float,
    db: Optional[Dict[str, Any]] = None,
    db_path: Union[str, Path] = DEFAULT_SOURCE_RELIABILITY_PATH,
) -> float:
    """Blend Beta posterior mean with declared reliability when history exists for source."""
    store = db if db is not None else load_source_reliability_db(path=db_path)
    entry = store.get(source)
    if not isinstance(entry, dict):
        return round(max(0.0, min(1.0, float(declared_reliability))), 4)

    alpha = float(entry.get("alpha", 2.0))
    beta = float(entry.get("beta", 2.0))
    if alpha + beta <= 0:
        return round(max(0.0, min(1.0, float(declared_reliability))), 4)
    posterior_mean = alpha / (alpha + beta)
    blended = 0.6 * float(declared_reliability) + 0.4 * posterior_mean
    return round(max(0.05, min(0.99, blended)), 4)


def update_source_reliability(
    sources: List[str],
    is_positive: bool,
    db_path: Union[str, Path] = DEFAULT_SOURCE_RELIABILITY_PATH,
) -> Dict[str, Any]:
    """Update Beta(alpha, beta) counts for the given sources."""
    path = Path(db_path)
    db = _load_json_dict(path)
    for src in sorted({s for s in sources if s}):
        entry = db.get(src, {"alpha": 2.0, "beta": 2.0, "updates": 0})
        alpha = float(entry.get("alpha", 2.0))
        beta = float(entry.get("beta", 2.0))
        updates = int(entry.get("updates", 0))
        if is_positive:
            alpha += 1.0
        else:
            beta += 1.0
        mean = alpha / (alpha + beta)
        db[src] = {
            "alpha": round(alpha, 4),
            "beta": round(beta, 4),
            "posterior_mean": round(mean, 4),
            "updates": updates + 1,
        }
    _save_json_dict(db, path)
    return db


# ---------------------------------------------------------------------------
# Post-hoc 5-bin histogram confidence calibration
# ---------------------------------------------------------------------------

def fit_calibration_map(
    confidences: List[float],
    outcomes: List[bool],
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Fit a pure-Python histogram-binning calibration map from stated confidence to accuracy."""
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length.")
    bins: List[Dict[str, Any]] = []
    width = 1.0 / n_bins

    for idx in range(n_bins):
        low = round(idx * width, 6)
        high = round((idx + 1) * width, 6)
        in_bin: List[float] = []
        for conf, out in zip(confidences, outcomes):
            c = max(0.0, min(1.0, float(conf)))
            if idx == n_bins - 1:
                match = low <= c <= high
            else:
                match = low <= c < high
            if match:
                in_bin.append(1.0 if out else 0.0)

        midpoint = round((low + high) / 2.0, 4)
        if in_bin:
            cal_val = round(sum(in_bin) / len(in_bin), 4)
        else:
            cal_val = midpoint
        bins.append(
            {
                "bin": idx,
                "low": low,
                "high": high,
                "count": len(in_bin),
                "calibrated": cal_val,
            }
        )

    return {"n_bins": n_bins, "samples": len(confidences), "bins": bins}


def apply_calibration_map(
    confidence: float,
    cal_map: Optional[Dict[str, Any]],
) -> float:
    """Map a stated confidence through a fitted histogram-binning calibration map."""
    c = max(0.0, min(1.0, float(confidence)))
    if not cal_map or not cal_map.get("bins"):
        return round(c, 4)
    bins = cal_map["bins"]
    for idx, b in enumerate(bins):
        low = float(b["low"])
        high = float(b["high"])
        if idx == len(bins) - 1:
            if low <= c <= high:
                return round(float(b["calibrated"]), 4)
        elif low <= c < high:
            return round(float(b["calibrated"]), 4)
    return round(c, 4)


def save_calibration_map(
    cal_map: Dict[str, Any],
    path: Union[str, Path] = DEFAULT_CALIBRATION_MAP_PATH,
) -> None:
    """Persist calibration map JSON to disk."""
    _save_json_dict(cal_map, Path(path))


def load_calibration_map(
    path: Union[str, Path] = DEFAULT_CALIBRATION_MAP_PATH,
) -> Optional[Dict[str, Any]]:
    """Load calibration map JSON from disk, or None if missing."""
    p = Path(path)
    if not p.exists():
        return None
    data = _load_json_dict(p)
    return data if data.get("bins") else None


# ---------------------------------------------------------------------------
# Dual Error Attribution: LLM-only vs Graph-based
# ---------------------------------------------------------------------------

def attribute_error_llm(record: Dict[str, Any]) -> Dict[str, Any]:
    """LLM-only attribution: send the full audit trail to Gemma and ask for suspects."""
    evidence_summary = record.get("evidence") or record.get("evidence_graph", {}).get("nodes", [])
    user_prompt = (
        "This decision turned out to be INCORRECT.\n"
        f"Query: {record.get('input_query')}\n"
        f"Decision: {record.get('decision')} (label={record.get('decision_label')})\n"
        f"Evidence: {json.dumps(evidence_summary, ensure_ascii=False)}\n"
        f"Reasoning Path: {json.dumps(record.get('reasoning_path', []), ensure_ascii=False)}\n"
        f"Conflicts Detected: {json.dumps(record.get('conflicts_detected', []), ensure_ascii=False)}\n\n"
        "Which evidence was misleading or wrongly weighted, and why? "
        'Return JSON: {"misleading_evidence_ids": [...], "explanation": "..."}'
    )
    try:
        raw, meta = chat_text_with_meta(system=ATTRIBUTION_SYSTEM_PROMPT, user=user_prompt)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        suspects: List[str] = []
        explanation = cleaned
        if start != -1 and end > start:
            parsed = json.loads(cleaned[start : end + 1])
            raw_ids = parsed.get("misleading_evidence_ids", [])
            suspects = [str(i).strip() for i in raw_ids if str(i).strip()]
            explanation = str(parsed.get("explanation", "")).strip() or cleaned
        summary = (
            f"Misleading evidence: [{', '.join(suspects) if suspects else 'None specified'}] - {explanation}"
        )
        return {
            "method": "llm",
            "suspects": suspects,
            "explanation": explanation,
            "summary": summary,
            "prompt_tokens": int(meta.get("prompt_tokens", 0)),
            "completion_tokens": int(meta.get("completion_tokens", 0)),
            "total_tokens": int(meta.get("prompt_tokens", 0))
            + int(meta.get("completion_tokens", 0)),
            "latency_s": float(meta.get("latency_s", 0.0)),
        }
    except Exception as exc:
        logger.warning("LLM error attribution failed: %s", exc)
        msg = f"Attribution unavailable: {exc}"
        return {
            "method": "llm",
            "suspects": [],
            "explanation": msg,
            "summary": msg,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_s": 0.0,
        }


def _parse_year_or_date(ts: Optional[str]) -> Optional[str]:
    """Normalize ISO date or year string for chronological comparison."""
    if not ts:
        return None
    m = re.search(r"(\d{4}-\d{2}-\d{2}|\d{4})", str(ts))
    return m.group(1) if m else None


def attribute_error_graph(
    record: Dict[str, Any],
    verbalize_with_llm: bool = False,
) -> Dict[str, Any]:
    """Deterministic graph-based error attribution walking backwards from DECISION."""
    graph_data = record.get("evidence_graph", {})
    nodes = {n.get("id"): n for n in graph_data.get("nodes", []) if isinstance(n, dict) and n.get("id")}
    edges = [e for e in graph_data.get("edges", []) if isinstance(e, dict)]

    # Build evidence metadata lookup from record["evidence"] + graph nodes
    ev_meta: Dict[str, Dict[str, Any]] = {}
    for ev in record.get("evidence", []):
        if isinstance(ev, dict) and ev.get("id"):
            ev_meta[str(ev["id"])] = dict(ev)
    for nid, n in nodes.items():
        if str(nid).startswith("E") and (n.get("node_type") == "evidence" or "source" in n):
            ev_meta.setdefault(str(nid), {})
            ev_meta[str(nid)].setdefault("id", str(nid))
            if n.get("source"):
                ev_meta[str(nid)].setdefault("source", n.get("source"))
            if n.get("reliability") is not None:
                ev_meta[str(nid)].setdefault("reliability", float(n.get("reliability")))
            if n.get("timestamp") is not None:
                ev_meta[str(nid)].setdefault("timestamp", n.get("timestamp"))

    # Predecessors map from graph edges (excluding bidirectional conflict edges)
    preds: Dict[str, List[str]] = {}
    conflict_partners: Dict[str, List[str]] = {}
    for edge in edges:
        src = str(edge.get("source", ""))
        dst = str(edge.get("target", ""))
        is_conflict = edge.get("edge_type") == "conflict" or bool(edge.get("dashes"))
        if is_conflict:
            conflict_partners.setdefault(src, []).append(dst)
            conflict_partners.setdefault(dst, []).append(src)
        else:
            preds.setdefault(dst, []).append(src)

    # Also include conflicts_detected from record
    for c in record.get("conflicts_detected", []):
        if isinstance(c, dict):
            a = str(c.get("evidence_a", ""))
            b = str(c.get("evidence_b", ""))
            if a and b:
                conflict_partners.setdefault(a, []).append(b)
                conflict_partners.setdefault(b, []).append(a)

    # Walk backwards from DECISION through reasoning nodes
    direct_to_decision = preds.get("DECISION", [])
    final_reasoning_nodes = [n for n in direct_to_decision if not n.startswith("E")]
    cited_in_final_step: set[str] = set()
    for fn in final_reasoning_nodes:
        for p in preds.get(fn, []):
            if p in ev_meta:
                cited_in_final_step.add(p)
    # If evidence linked straight to DECISION (empty reasoning path)
    for p in direct_to_decision:
        if p in ev_meta:
            cited_in_final_step.add(p)

    # BFS backwards from DECISION to collect all reachable cited evidence
    visited = set()
    queue = ["DECISION"]
    cited_anywhere: set[str] = set()
    while queue:
        cur = queue.pop(0)
        if cur in visited:
            continue
        visited.add(cur)
        for p in preds.get(cur, []):
            if p in ev_meta:
                cited_anywhere.add(p)
            if p not in visited:
                queue.append(p)

    # Fallback: if graph edges didn't link reasoning to evidence, include all evidence
    candidates = sorted(cited_anywhere) if cited_anywhere else sorted(ev_meta.keys())

    scored: List[Dict[str, Any]] = []
    for ev_id in candidates:
        meta = ev_meta.get(ev_id, {})
        reliability = float(meta.get("reliability", 0.5))
        ts_self = _parse_year_or_date(meta.get("timestamp") or meta.get("date"))
        partners = set(conflict_partners.get(ev_id, []))

        score = 0.0
        reasons: List[str] = []

        if partners:
            score += 1.0
            reasons.append(f"in_conflict_with={sorted(partners)}")
            # Check if stale relative to any conflicting partner
            is_stale = False
            for partner_id in partners:
                ts_other = _parse_year_or_date(
                    ev_meta.get(partner_id, {}).get("timestamp")
                    or ev_meta.get(partner_id, {}).get("date")
                )
                if ts_self and ts_other and ts_self < ts_other:
                    is_stale = True
                    break
            if is_stale:
                score += 1.0
                reasons.append("stale_vs_conflicting_source")

        low_rel_term = round(max(0.0, 1.0 - reliability), 4)
        score += low_rel_term
        if low_rel_term > 0:
            reasons.append(f"low_reliability_penalty={low_rel_term:.2f}")

        if ev_id in cited_in_final_step:
            score += 1.0
            reasons.append("cited_in_final_decision_step")
        elif ev_id in cited_anywhere:
            score += 0.25
            reasons.append("cited_in_reasoning_chain")

        scored.append(
            {
                "id": ev_id,
                "source": meta.get("source", "unknown"),
                "score": round(score, 4),
                "reasons": reasons,
            }
        )

    scored.sort(key=lambda item: (-item["score"], item["id"]))
    suspects = [item["id"] for item in scored]

    explanation = ""
    prompt_tokens = 0
    completion_tokens = 0
    latency_s = 0.0

    if scored:
        top = scored[0]
        deterministic_note = (
            f"Top suspect {top['id']} ({top['source']}, score={top['score']:.2f}: "
            f"{', '.join(top['reasons'])})."
        )
    else:
        deterministic_note = "No evidence nodes present in graph."

    if verbalize_with_llm and scored:
        try:
            top_slice = scored[:2]
            user_prompt = (
                f"Decision ({record.get('decision_label')}): {record.get('decision')}\n"
                f"Top graph suspects: {json.dumps(top_slice, ensure_ascii=False)}\n"
                "Summarize why these evidence items likely misled the decision."
            )
            text, llm_meta = chat_text_with_meta(
                system=VERBALIZE_SYSTEM_PROMPT, user=user_prompt
            )
            prompt_tokens = int(llm_meta.get("prompt_tokens", 0))
            completion_tokens = int(llm_meta.get("completion_tokens", 0))
            latency_s = float(llm_meta.get("latency_s", 0.0))
            explanation = text or deterministic_note
        except Exception as exc:
            logger.debug("Graph attribution LLM verbalization failed: %s", exc)
            explanation = deterministic_note
    else:
        explanation = deterministic_note

    return {
        "method": "graph",
        "suspects": suspects,
        "ranked": scored,
        "explanation": explanation,
        "summary": f"Graph suspects: [{', '.join(suspects[:2])}] - {explanation}",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_s": latency_s,
    }


def update_confidence(
    decision_id: str,
    outcome: bool,
    db_path: Union[str, Path] = DEFAULT_CONFIDENCE_DB_PATH,
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
    source_db_path: Union[str, Path] = DEFAULT_SOURCE_RELIABILITY_PATH,
) -> None:
    """Update category moving average, Beta source reliability, and dual error attribution."""
    record = get_audit_record(decision_id, log_path=log_path)
    if record is None:
        raise ValueError(f"Audit record not found for decision_id={decision_id}")

    category = record.get("category") or extract_category(
        str(record.get("decision", "")),
        domain=str(record.get("domain", "general")),
        decision_label=record.get("decision_label"),
    )
    db = load_confidence_db(db_path=db_path)

    existing = db.get(category)
    old_conf = _read_entry_confidence(existing)
    if old_conf is None:
        old_conf = DEFAULT_PRIOR_CONFIDENCE
    prev_updates = int(existing.get("updates", 0)) if isinstance(existing, dict) else 0

    target = 1.0 if outcome else 0.0
    new_conf = round(0.8 * old_conf + 0.2 * target, 4)

    db[category] = {
        "confidence": new_conf,
        "updates": prev_updates + 1,
        "last_outcome": bool(outcome),
    }
    _save_json_dict(db, Path(db_path))

    attribution_llm: Optional[Dict[str, Any]] = None
    attribution_graph: Optional[Dict[str, Any]] = None
    attribution_text: Optional[str] = None

    ev_by_id = {
        str(ev.get("id")): str(ev.get("source"))
        for ev in record.get("evidence", [])
        if isinstance(ev, dict)
        and ev.get("id")
        and ev.get("source")
        and ev.get("source") != "rules_engine"
        and ev.get("computed_by") != "code"
    }

    if outcome is True:
        # Reward all supporting evidence sources with alpha += 1
        update_source_reliability(list(ev_by_id.values()), is_positive=True, db_path=source_db_path)
    else:
        # Run BOTH attribution methods
        attribution_llm = attribute_error_llm(record)
        attribution_graph = attribute_error_graph(record, verbalize_with_llm=False)
        attribution_text = (
            f"LLM: {attribution_llm['summary']} | Graph: {attribution_graph['summary']}"
        )

        # Penalize blamed sources (prefer LLM-identified IDs if valid, else top graph suspect)
        blamed_ids = [
            eid for eid in attribution_llm.get("suspects", []) if eid in ev_by_id
        ]
        if not blamed_ids and attribution_graph.get("suspects"):
            top_id = attribution_graph["suspects"][0]
            if top_id in ev_by_id:
                blamed_ids = [top_id]
        blamed_sources = [ev_by_id[eid] for eid in blamed_ids if eid in ev_by_id]
        if blamed_sources:
            update_source_reliability(
                blamed_sources, is_positive=False, db_path=source_db_path
            )

    update_audit_record(
        decision_id,
        log_path=log_path,
        outcome=bool(outcome),
        post_decision_confidence=new_conf,
        error_attribution=attribution_text,
        error_attribution_llm=attribution_llm,
        error_attribution_graph=attribution_graph,
    )
