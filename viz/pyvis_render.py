"""PyVis HTML rendering for TrustChain AI evidence graphs."""

import json
import math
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
                "background": safe_attrs.get("color", "#8FB4FF"),
                "border": "#F5B942",
                "highlight": {"background": "#F5B942", "border": "#FFE2A8"},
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
    bgcolor = "#11151C" if dark else "#FFFFFF"
    font_color = "#D5DCE6" if dark else "#333333"
    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor=bgcolor,
        font_color=font_color,
    )
    # A deterministic layout keeps the graph stable across reruns and avoids
    # physics drift that can push nodes outside the visible canvas.
    if safe_graph.number_of_nodes() > 1:
        spring_k = 2.2 / math.sqrt(safe_graph.number_of_nodes())
        pos = nx.spring_layout(safe_graph, seed=42, k=spring_k, iterations=400)
        for nid, (px, py) in pos.items():
            safe_graph.nodes[nid]["x"] = float(px * 600)
            safe_graph.nodes[nid]["y"] = float(py * 600)

    net.from_nx(safe_graph)

    # Halo the node labels so they stay legible where edges cross them.
    for node in net.nodes:
        node.setdefault("font", {})
        node["font"].update(
            {
                "face": "Inter, -apple-system, Segoe UI, sans-serif",
                "size": 12,
                "color": font_color,
                "strokeWidth": 3,
                "strokeColor": bgcolor,
            }
        )

    options = {
        "physics": {"enabled": False},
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
    html = net.generate_html()

    # PyVis ships light-theme Bootstrap chrome. Override it so the canvas sits
    # flush inside the app's dark surface, and fit the view whenever the iframe
    # gets a real size so wide graphs are not clipped at the edges.
    border = "#2A303A" if dark else "#E2E6EC"
    theme_css = f"""
    <style>
      html, body {{ background: {bgcolor}; margin: 0; }}
      .card {{ background: {bgcolor}; border: 1px solid {border}; border-radius: 12px; }}
      #mynetwork {{ border: 1px solid {border}; border-radius: 12px; }}
    </style>
    """
    fit_js = """
    <script>
      (function () {
        var tries = 0;
        function settle() {
          if (typeof network === "undefined" || !network) {
            if (tries++ < 40) return setTimeout(settle, 100);
            return;
          }
          var lastW = 0;
          var lastH = 0;
          function freeze() {
            var canvas = document.getElementById("mynetwork");
            if (!canvas) return;
            var w = canvas.clientWidth;
            var h = canvas.clientHeight;
            if (!w || !h) return; // Streamlit keeps inactive tabs at 0x0
            network.setOptions({ physics: false });
            if (w !== lastW || h !== lastH) {
              lastW = w;
              lastH = h;
              network.fit({ animation: false });
            }
          }
          network.once("stabilizationIterationsDone", freeze);
          network.once("stabilized", freeze);
          setTimeout(freeze, 250);
          setTimeout(freeze, 2500);
          // Re-fit when the iframe becomes visible (hidden tabs report 0x0)
          // or when Streamlit resizes the component.
          if (window.ResizeObserver) {
            new ResizeObserver(function () {
              requestAnimationFrame(freeze);
            }).observe(document.getElementById("mynetwork"));
          }
          window.addEventListener("resize", freeze);
        }
        if (document.readyState === "complete") settle();
        else window.addEventListener("load", settle);
      })();
    </script>
    """
    html = html.replace("</head>", theme_css + "</head>")
    html = html.replace("</body>", fit_js + "</body>")
    return html
