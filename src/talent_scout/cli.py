"""Command-line interface.

    talent-scout "Data Analyst, Bangalore"
    talent-scout "Engineer, Texas" --answer "Software" --answer "Austin" --no-review-plan

Pauses are answered interactively, or from --answer values (consumed in order) for scripted runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from talent_scout.session import NODE_LABELS, ScoutSession, build_app, missing_keys, write_run


def _progress(node: str, update: dict) -> None:
    label = NODE_LABELS.get(node, node)
    extra = ""
    if node == "run_tools" and update.get("postings") is not None:
        extra = f" (+{len(update['postings'])} new)"
    if node == "process_postings":
        extra = f" ({len(update.get('relevant_ids', []))} relevant)"
    print(f"  - {label}{extra}", flush=True)


def _ask(prompt: str, scripted: list[str]) -> str:
    if scripted:
        answer = scripted.pop(0)
        print(f"{prompt}{answer}   [scripted]")
        return answer
    try:
        return input(prompt)
    except EOFError:
        return ""


def _answer_interrupt(payload: dict, scripted: list[str]):
    if payload["type"] == "clarify":
        print(f"\nI need a little more detail (round {payload['round']}):")
        answers = {}
        for q in payload["questions"]:
            opts = f"  options: {', '.join(q['options'])}" if q["options"] else ""
            print(f"\n  {q['question']}\n  why: {q['why']}{opts}")
            answers[q["id"]] = _ask("  > ", scripted)
        return answers
    if payload["type"] == "review_plan":
        plan = payload["plan"]
        if payload.get("error"):
            print(f"\n  ! {payload['error']}")
        print("\nProposed search plan:")
        for k in (
            "title_variants",
            "exclude_terms",
            "where",
            "distance_km",
            "max_days_old",
            "target_postings",
        ):
            print(f"  {k}: {plan[k]}")
        reply = _ask(
            "Approve? [Enter = yes / 'cancel' / JSON of changes, e.g. {\"max_days_old\": 14}] > ",
            scripted,
        ).strip()
        if reply.startswith("{"):
            try:
                return {"action": "edit", "changes": json.loads(reply)}
            except json.JSONDecodeError as exc:
                return {"action": "edit", "changes": {"_invalid_json": str(exc)}}
        return reply or "approve"
    raise ValueError(f"unknown interrupt {payload['type']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="talent-scout",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("request", nargs="?", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--user", default="cli-user", help="user id for remembered preferences")
    ap.add_argument("--thread", help="resume an existing thread id")
    ap.add_argument("--answer", action="append", default=[], help="scripted answer (repeatable)")
    review = ap.add_mutually_exclusive_group()
    review.add_argument("--review-plan", dest="review", action="store_true", default=None)
    review.add_argument("--no-review-plan", dest="review", action="store_false")
    ap.add_argument("--out", default="runs", help="directory for brief.json / brief.md")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    # httpx logs full request URLs at INFO, and Adzuna takes its key as a query parameter
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # Windows consoles and redirected output default to cp1252, which can't print "₹" or "→"
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    missing = missing_keys()
    if missing:
        print("Missing required keys in .env: " + ", ".join(missing) + " (see .env.example)")
        return 3
    if args.thread and args.request:
        print("Use --thread alone to resume a run; a new request needs a new thread.")
        return 2
    graph, make_context = build_app()
    session = ScoutSession(graph, make_context(args.review), thread_id=args.thread)
    print(f"thread: {session.thread_id}")
    if args.thread:
        result = session.current()
        request = result.values.get("raw_request") or "run"
        if not result.values:
            print(f"No run found for thread {args.thread}.")
            return 2
    else:
        request = args.request or input("Hiring request (role, location): ").strip()
        result = session.start(request, args.user, _progress)
    if result.status == "incomplete":
        print("This run was interrupted before it finished; continuing from its last step.")
        result = session.continue_run(_progress)
    scripted = list(args.answer)
    while result.status == "needs_input":
        result = session.resume(_answer_interrupt(result.interrupt, scripted), _progress)

    if result.status == "aborted":
        print(f"\nStopped: {result.values.get('abort_reason') or 'the run ended without a brief'}")
        return 2
    if result.status == "cancelled":
        print("\nCancelled at plan review.")
        return 1
    slug = re.sub(r"[^a-z0-9]+", "_", request.lower()).strip("_")[:60] or "run"
    out = write_run(result.values, Path(args.out) / f"{slug}_{session.thread_id[:8]}")
    print("\n" + result.values["brief_markdown"])
    print(f"Saved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
