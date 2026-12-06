"""JSONL audit trail construction, persistence, lookup, and atomic updates."""

import json
import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import networkx as nx

from engine.schemas import DecisionOutput

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_LOG_PATH = PROJECT_ROOT / "data" / "audit_log.jsonl"


def _json_safe(value: Any) -> Any:
    """Recursively convert graph attributes or objects into JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        if hasattr(value, "item"):
            return value.item()
        return value
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _serialize_graph(graph: nx.DiGraph) -> Dict[str, List[Dict[str, Any]]]:
    """Extract JSON-serializable nodes and edges lists from a NetworkX DiGraph."""
    nodes = [
        {"id": str(node_id), **{str(k): _json_safe(v) for k, v in attrs.items()}}
        for node_id, attrs in graph.nodes(data=True)
    ]
    edges = [
        {
            "source": str(src),
            "target": str(dst),
            **{str(k): _json_safe(v) for k, v in attrs.items()},
        }
        for src, dst, attrs in graph.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


def build_audit_record(
    query: str, decision: DecisionOutput, graph: nx.DiGraph
) -> Dict[str, Any]:
    """Construct a complete, JSON-serializable audit record with graph size accounting."""
    category = f"{decision.domain}:{decision.decision_label}"
    record: Dict[str, Any] = {
        "decision_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "domain": decision.domain,
        "category": category,
        "input_query": query,
        "decision": decision.decision,
        "decision_label": decision.decision_label,
        "confidence_at_decision": decision.confidence,
        "evidence": [ev.model_dump() for ev in decision.evidence],
        "evidence_graph": _serialize_graph(graph),
        "reasoning_path": list(decision.reasoning_path),
        "conflicts_detected": [c.model_dump() for c in decision.conflicts],
        "missing_info": list(decision.missing_info),
        "policy_constraints": list(decision.policy_constraints),
        "checks": _json_safe(decision.checks),
        "rejected_rules": _json_safe(decision.rejected_rules),
        "llm_disagreement": _json_safe(decision.llm_disagreement),
        "applicant_reasons": list(decision.applicant_reasons),
        "stage_log": _json_safe(decision.stage_log),
        "usage": _json_safe(decision.usage),
        "outcome": None,
        "post_decision_confidence": None,
        "error_attribution": None,
        "error_attribution_llm": None,
        "error_attribution_graph": None,
    }

    no_graph = {k: v for k, v in record.items() if k != "evidence_graph"}
    bytes_without_graph = len(json.dumps(no_graph, ensure_ascii=False).encode("utf-8"))
    bytes_with_graph = len(json.dumps(record, ensure_ascii=False).encode("utf-8"))
    record["audit_bytes_without_graph"] = bytes_without_graph
    record["audit_bytes_with_graph"] = bytes_with_graph
    return record


def append_audit_record(
    record: Dict[str, Any],
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
) -> None:
    """Append a single audit record as a JSON line to the audit log."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_safe(record), ensure_ascii=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    logger.debug("Appended audit record %s to %s", record.get("decision_id"), path)


def load_all_audit_records(
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
) -> List[Dict[str, Any]]:
    """Read all valid JSONL audit records from disk."""
    path = Path(log_path)
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSONL line in %s", path)
                continue
            if isinstance(rec, dict):
                records.append(rec)
    return records


def get_audit_record(
    decision_id: str,
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
) -> Optional[Dict[str, Any]]:
    """Retrieve an audit record by decision_id from the JSONL log, or None if missing."""
    for record in load_all_audit_records(log_path=log_path):
        if record.get("decision_id") == decision_id:
            return record
    return None


def update_audit_record(
    decision_id: str,
    log_path: Union[str, Path] = DEFAULT_AUDIT_LOG_PATH,
    **fields: Any,
) -> Optional[Dict[str, Any]]:
    """Atomically update fields on an existing audit record via temp file + os.replace."""
    path = Path(log_path)
    if not path.exists():
        logger.warning("Audit log does not exist at %s", path)
        return None

    updated_record: Optional[Dict[str, Any]] = None
    lines_out: List[str] = []

    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            if record.get("decision_id") == decision_id:
                for key, val in fields.items():
                    record[key] = _json_safe(val)
                updated_record = record
            lines_out.append(json.dumps(record, ensure_ascii=False))

    if updated_record is None:
        logger.warning("decision_id %s not found in %s", decision_id, path)
        return None

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".audit_tmp_", suffix=".jsonl"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
            for item in lines_out:
                tmp_fh.write(item + "\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return updated_record
