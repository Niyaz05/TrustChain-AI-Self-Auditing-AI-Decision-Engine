"""Cross-decision evidence lineage index and impact analysis."""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

from audit.audit import DEFAULT_AUDIT_LOG_PATH, load_all_audit_records
from engine.llm_client import chat_text_with_meta

logger = logging.getLogger(__name__)


def build_lineage_index(
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
) -> Dict[str, Any]:
    """Build a bipartite index mapping evidence source -> decision_ids from audit_log.jsonl."""
    records = load_all_audit_records(log_path=log_path)
    source_to_decisions: Dict[str, List[str]] = {}
    decision_to_sources: Dict[str, List[str]] = {}
    decisions_by_id: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        did = str(rec.get("decision_id", "")).strip()
        if not did:
            continue
        decisions_by_id[did] = rec
        sources: Set[str] = set()
        for ev in rec.get("evidence", []):
            if isinstance(ev, dict) and ev.get("source"):
                sources.add(str(ev["source"]))
        # Also inspect serialized graph nodes in case legacy records stored sources there
        for node in rec.get("evidence_graph", {}).get("nodes", []):
            if isinstance(node, dict) and node.get("node_type") == "evidence" and node.get("source"):
                sources.add(str(node["source"]))

        sorted_sources = sorted(sources)
        decision_to_sources[did] = sorted_sources
        for src in sorted_sources:
            source_to_decisions.setdefault(src, []).append(did)

    return {
        "source_to_decisions": source_to_decisions,
        "decision_to_sources": decision_to_sources,
        "decisions_by_id": decisions_by_id,
    }


def impact_of_source(
    source: str,
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
) -> List[Dict[str, Any]]:
    """Return every past decision record summary that relied on the given evidence source."""
    index = build_lineage_index(log_path=log_path)
    decision_ids = index["source_to_decisions"].get(source, [])
    impacted: List[Dict[str, Any]] = []
    for did in decision_ids:
        rec = index["decisions_by_id"].get(did, {})
        impacted.append(
            {
                "decision_id": did,
                "timestamp": rec.get("timestamp"),
                "domain": rec.get("domain", "general"),
                "decision_label": rec.get("decision_label"),
                "decision": rec.get("decision"),
                "confidence_at_decision": rec.get("confidence_at_decision"),
                "outcome": rec.get("outcome"),
                "input_query": rec.get("input_query"),
            }
        )
    return impacted


def impact_of_source_llm_baseline(
    source: str,
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
    max_records: Optional[int] = None,
) -> Dict[str, Any]:
    """No-graph baseline: scan audit records with the LLM to find decisions relying on source."""
    records = load_all_audit_records(log_path=log_path)
    if max_records is not None and max_records > 0:
        records = records[:max_records]
    t0 = time.perf_counter()
    matched_ids: List[str] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    llm_calls = 0

    system = (
        "You inspect an audit record and answer ONLY YES or NO: "
        "did the target evidence source appear in the decision's evidence?"
    )

    for rec in records:
        did = str(rec.get("decision_id", "")).strip()
        if not did:
            continue
        user = (
            f"Target source: {source}\n"
            f"Audit record: {json.dumps({'decision_id': did, 'decision': rec.get('decision'), 'evidence': rec.get('evidence', [])}, ensure_ascii=False)}\n"
            "Answer YES or NO."
        )
        reply, meta = chat_text_with_meta(system=system, user=user)
        llm_calls += 1
        total_prompt_tokens += int(meta.get("prompt_tokens", 0))
        total_completion_tokens += int(meta.get("completion_tokens", 0))
        if "YES" in reply.upper():
            matched_ids.append(did)

    return {
        "source": source,
        "decision_ids": matched_ids,
        "records_scanned": len(records),
        "llm_calls": llm_calls,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "latency_s": round(time.perf_counter() - t0, 4),
    }
