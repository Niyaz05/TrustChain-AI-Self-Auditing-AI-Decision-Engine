"""NetworkX directed graph builder for TrustChain AI evidence, code checks, and reasoning."""

import logging
import re
from typing import Set

import networkx as nx

from engine.schemas import DecisionOutput

logger = logging.getLogger(__name__)


def _add_unique_node(graph: nx.DiGraph, node_id: str, **attrs: object) -> bool:
    """Add a node only if its ID does not already exist in the graph."""
    if node_id in graph:
        logger.warning("Duplicate node ID skipped: %s", node_id)
        return False
    graph.add_node(node_id, **attrs)
    return True


def _decision_color(confidence: float) -> str:
    """Return node color based on calibrated confidence thresholds."""
    if confidence >= 0.7:
        return "#27AE60"
    if confidence >= 0.4:
        return "#F39C12"
    return "#E74C3C"


def build_graph(decision: DecisionOutput) -> nx.DiGraph:
    """Build a directed evidence -> code-checks -> reasoning -> DECISION graph."""
    graph = nx.DiGraph()

    # 1. Add evidence nodes (and distinct teal hexagon nodes for code checks)
    evidence_ids: Set[str] = set()
    code_check_ids: Set[str] = set()

    for item in decision.evidence:
        is_code = item.computed_by == "code" or item.source == "rules_engine"
        title = f"[{item.source}] {item.content}\nReliability: {item.reliability}"
        if is_code:
            added = _add_unique_node(
                graph,
                item.id,
                label=item.id,
                title=f"[CODE CHECK] {item.content}",
                color="#14B8A6",
                shape="hexagon",
                size=24.0,
                node_type="code_check",
                source=item.source,
                reliability=float(item.reliability),
                timestamp=item.timestamp,
                computed_by="code",
            )
            if added:
                code_check_ids.add(item.id)
                evidence_ids.add(item.id)
        else:
            added = _add_unique_node(
                graph,
                item.id,
                label=item.id,
                title=title,
                color="#4A90D9",
                shape="ellipse",
                size=float(15.0 + item.reliability * 20.0),
                node_type="evidence",
                source=item.source,
                reliability=float(item.reliability),
                timestamp=item.timestamp,
            )
            if added:
                evidence_ids.add(item.id)

    # Wire input evidence -> code_check nodes using decision.checks inputs
    for chk in decision.checks:
        if not isinstance(chk, dict):
            continue
        chk_id = str(chk.get("check_id") or "")
        if chk_id in code_check_ids:
            for inp_info in (chk.get("inputs") or {}).values():
                if isinstance(inp_info, dict):
                    src_eid = str(inp_info.get("evidence_id") or "")
                    if src_eid in evidence_ids and src_eid != chk_id:
                        graph.add_edge(
                            src_eid,
                            chk_id,
                            color="#14B8A6",
                            width=1.5,
                            edge_type="code_input",
                        )

    # 2. Add conflict edges and thicken borders on conflicting evidence nodes
    for conflict in decision.conflicts:
        ev_a = conflict.evidence_a
        ev_b = conflict.evidence_b
        if ev_a not in graph or ev_b not in graph:
            logger.warning(
                "Skipping conflict edge (%s <-> %s): unknown evidence node.",
                ev_a,
                ev_b,
            )
            continue
        graph.nodes[ev_a]["borderWidth"] = 3
        graph.nodes[ev_b]["borderWidth"] = 3
        graph.add_edge(
            ev_a,
            ev_b,
            color="#E74C3C",
            width=3.0,
            dashes=True,
            arrows="to;from",
            title=conflict.description,
            edge_type="conflict",
        )

    # 3. Add reasoning step nodes, evidence/check->reasoning links, and reasoning chain
    reasoning_ids = []
    for idx, step in enumerate(decision.reasoning_path, start=1):
        r_id = f"R{idx}"
        if _add_unique_node(
            graph,
            r_id,
            label=r_id,
            title=step,
            color="#8C8C8C",
            shape="box",
            size=12,
            node_type="reasoning",
        ):
            reasoning_ids.append(r_id)

        referenced = set(re.findall(r"(?:CHK_\d+|E\d+)", step))
        for ev_id in sorted(referenced):
            if ev_id in evidence_ids:
                edge_col = "#14B8A6" if ev_id in code_check_ids else "#AAAAAA"
                graph.add_edge(ev_id, r_id, color=edge_col, width=1.5, edge_type="support")

    for idx in range(len(reasoning_ids) - 1):
        graph.add_edge(
            reasoning_ids[idx],
            reasoning_ids[idx + 1],
            color="#AAAAAA",
            width=1.0,
            edge_type="chain",
        )

    # 4. Add decision node and connect final reasoning step (or evidence fallback)
    decision_id = "DECISION"
    _add_unique_node(
        graph,
        decision_id,
        label=f"DECISION\n[{decision.decision_label}]",
        title=(
            f"[{decision.decision_label}] ({decision.domain}) "
            f"Decision: {decision.decision}\nConfidence: {decision.confidence}"
        ),
        shape="diamond",
        size=40,
        color=_decision_color(decision.confidence),
        node_type="decision",
        decision_label=decision.decision_label,
        domain=decision.domain,
    )

    if reasoning_ids:
        graph.add_edge(
            reasoning_ids[-1],
            decision_id,
            color="#27AE60",
            width=2.0,
            edge_type="conclusion",
        )
        # Also attach any unlinked code checks to R1/DECISION so code checks never float disconnected
        for chk_id in sorted(code_check_ids):
            if graph.out_degree(chk_id) == 0:
                graph.add_edge(
                    chk_id,
                    reasoning_ids[0],
                    color="#14B8A6",
                    width=1.5,
                    edge_type="support",
                )
    else:
        for ev_id in sorted(evidence_ids):
            graph.add_edge(
                ev_id,
                decision_id,
                color="#27AE60",
                width=2.0,
                edge_type="conclusion",
            )

    return graph
