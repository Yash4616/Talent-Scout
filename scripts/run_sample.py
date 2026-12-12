"""Generate the two required sample runs into samples/ using the real APIs.

    uv run python scripts/run_sample.py clear       # "Data Analyst, Bangalore": no pause expected
    uv run python scripts/run_sample.py ambiguous   # "Engineer, Texas": triggers the clarify pause

The ambiguous run answers each question by its field (role / location) from the scripted
answers below; a question about any other field gets the agent's own suggested default. The
questions themselves are generated live, and both they and the answers are saved in
questions.md. If the agent asks something the scripted answers don't fit, run the CLI
interactively instead: `uv run talent-scout "Engineer, Texas" --no-review-plan`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from talent_scout.session import ScoutSession, build_app, missing_keys, write_run

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    "clear": ("Data Analyst, Bangalore", {}, "data_analyst_bangalore"),
    "ambiguous": (
        "Engineer, Texas",
        {"role": "Software engineer", "location": "Austin"},
        "engineer_texas",
    ),
}


def main(which: str) -> int:
    if missing_keys():
        print("Missing keys:", ", ".join(missing_keys()))
        return 3
    request, answers, folder = SAMPLES[which]
    graph, make_context = build_app()
    session = ScoutSession(graph, make_context(review_plan=False))
    result = session.start(
        request, user_id=f"sample-{which}", on_event=lambda node, _: print("  -", node)
    )
    while result.status == "needs_input":
        qs = result.interrupt["questions"]
        reply = {q["id"]: answers.get(q["field"], q.get("default_assumption", "")) for q in qs}
        for q in qs:
            print(f"Q: {q['question']} -> A: {reply[q['id']]}")
        result = session.resume(reply)
    if result.status != "done":
        print("Run did not finish:", result.status, result.values.get("abort_reason"))
        return 1
    out = write_run(result.values, ROOT / "samples" / folder)
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "clear"))
