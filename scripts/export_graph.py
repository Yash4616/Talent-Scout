"""Export the compiled graph as Mermaid to docs/graph.mmd (rendered in the README)."""

from pathlib import Path

from talent_scout.graph.builder import build_graph

# LangGraph's Mermaid sets a light node fill but no text colour, so a dark-themed viewer
# (GitHub dark mode, mermaid.live) draws light text on light boxes. Give every node class an
# explicit dark text colour and a visible fill, so the diagram reads on any background.
STYLES = {
    "classDef default fill:#f2f0ff,line-height:1.2": (
        "classDef default fill:#f2f0ff,stroke:#5A6478,color:#1C2536,line-height:1.2"
    ),
    "classDef first fill-opacity:0": "classDef first fill:#d9def7,stroke:#5A6478,color:#1C2536",
    "classDef last fill:#bfb6fc": "classDef last fill:#bfb6fc,stroke:#5A6478,color:#1C2536",
}

text = build_graph().get_graph().draw_mermaid()
for old, new in STYLES.items():
    if old not in text:
        raise SystemExit(f"LangGraph's Mermaid output changed; update STYLES ({old!r} not found)")
    text = text.replace(old, new)

out = Path(__file__).resolve().parents[1] / "docs" / "graph.mmd"
out.write_text(text, encoding="utf-8")
print(f"written {out}")
