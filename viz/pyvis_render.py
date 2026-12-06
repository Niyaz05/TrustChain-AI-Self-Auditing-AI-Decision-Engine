"""PyVis HTML rendering for TrustChain AI evidence graphs."""

import json
from typing import Any, List, Optional

import networkx as nx
from pyvis.network import Network


def _to_json_safe(value: Any) -> Any:
    """Convert tuple, set, numpy, or other non-JSON scalars into JSON-safe Python types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        if hasattr(value, "item"):
            return value.item()
        return value
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def _sanitize_graph(
    graph: nx.DiGraph,
    highlight_ids: Optional[List[str]] = None,
) -> nx.DiGraph:
    """Return a copy of the graph with JSON-serializable attributes and optional highlights."""
    highlight_set = set(highlight_ids or [])
    clean = nx.DiGraph()
    for node_id, attrs in graph.nodes(data=True):
        safe_attrs = {str(k): _to_json_safe(v) for k, v in attrs.items()}
        nid = str(node_id)
        if nid in highlight_set:
            safe_attrs["color"] = {
                "background": safe_attrs.get("color", "#4A90D9"),
                "border": "#F59E0B",
                "highlight": {"background": "#F59E0B", "border": "#FDE68A"},
            }
            safe_attrs["borderWidth"] = 5
            safe_attrs["title"] = f"[ATTRIBUTION SUSPECT] {safe_attrs.get('title', '')}"
        clean.add_node(nid, **safe_attrs)
    for src, dst, attrs in graph.edges(data=True):
        safe_attrs = {str(k): _to_json_safe(v) for k, v in attrs.items()}
        clean.add_edge(str(src), str(dst), **safe_attrs)
    return clean


def render_graph(
    graph: nx.DiGraph,
    *,
    dark: bool = False,
    highlight_ids: Optional[List[str]] = None,
    height: str = "460px",
) -> str:
    """Render a NetworkX DiGraph to an interactive PyVis HTML string in memory."""
    safe_graph = _sanitize_graph(graph, highlight_ids=highlight_ids)
    bgcolor = "#0F172A" if dark else "#FFFFFF"
    font_color = "#E5E7EB" if dark else "#333333"
    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor=bgcolor,
        font_color=font_color,
    )
    net.from_nx(safe_graph)

    options = {
        "physics": {
            "enabled": True,
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": -8000,
                "springLength": 200,
                "springConstant": 0.04,
            },
        },
        "edges": {
            "smooth": {
                "enabled": True,
                "type": "curvedCW",
            }
        },
        "interaction": {
            "hover": True,
            "tooltipDelay": 100,
        },
    }
    net.set_options(json.dumps(options))
    return net.generate_html()
