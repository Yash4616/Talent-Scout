"""Shared result log for the live evals; conftest turns it into docs/eval_results.md."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Record:
    suite: str
    case: str
    passed: bool
    detail: str


RECORDS: list[Record] = []


def record(suite: str, case: str, passed: bool, detail: str = "") -> None:
    RECORDS.append(Record(suite, case, passed, detail))
