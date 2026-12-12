"""Export the compiled graph as Mermaid to docs/graph.mmd (rendered in the README)."""

from pathlib import Path

from talent_scout.graph.builder import build_graph

out = Path(__file__).resolve().parents[1] / "docs" / "graph.mmd"
out.write_text(build_graph().get_graph().draw_mermaid(), encoding="utf-8")
print(f"written {out}")
