"""Phase 0: inspect real Adzuna responses before any parsing code is written.

Saves raw JSON to tests/fixtures/adzuna/ and prints the facts the design depends on:
description length (is it a truncated snippet?), salary field coverage, salary_is_predicted
values, location.area shape, contract fields and posting dates.

Usage:  uv run python scripts/probe_adzuna.py
Cost:   4 Adzuna calls.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from talent_scout.config import get_settings  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "adzuna"

QUERIES = [
    ("in", {"what": "data analyst", "where": "Bangalore"}, "in_data_analyst_bangalore"),
    ("us", {"what": "engineer", "where": "Texas"}, "us_engineer_texas"),
    ("us", {"what": "software engineer", "where": "Austin, Texas"}, "us_software_engineer_austin"),
    ("gb", {"what": "underwater welder", "where": "Aberdeen"}, "gb_niche_underwater_welder"),
]


def fetch(country: str, params: dict, page: int = 1) -> httpx.Response:
    s = get_settings()
    if not (s.adzuna_app_id and s.adzuna_app_key):
        sys.exit("ADZUNA_APP_ID / ADZUNA_APP_KEY missing from .env")
    url = f"{s.adzuna_base_url}/{country}/search/{page}"
    query = {
        "app_id": s.adzuna_app_id,
        "app_key": s.adzuna_app_key,
        "results_per_page": 50,
        "content-type": "application/json",
        **params,
    }
    return httpx.get(url, params=query, timeout=s.http_timeout_s)


def summarise(name: str, data: dict) -> None:
    results = data.get("results", [])
    print(f"\n=== {name}: count={data.get('count')} returned={len(results)}")
    if not results:
        return
    print("top-level keys of one result:", sorted(results[0].keys()))
    desc_lens = [len(r.get("description", "")) for r in results]
    print(
        f"description length: min={min(desc_lens)} median={statistics.median(desc_lens)} "
        f"max={max(desc_lens)}  (a hard ceiling suggests truncated snippets)"
    )
    with_min = sum(1 for r in results if r.get("salary_min") is not None)
    with_max = sum(1 for r in results if r.get("salary_max") is not None)
    print(
        f"salary_min present: {with_min}/{len(results)}  salary_max present: {with_max}/{len(results)}"
    )
    print(
        "salary_is_predicted values:", Counter(str(r.get("salary_is_predicted")) for r in results)
    )
    print("contract_time:", Counter(str(r.get("contract_time")) for r in results))
    print("contract_type:", Counter(str(r.get("contract_type")) for r in results))
    sal = [
        (r.get("salary_min"), r.get("salary_max"), r.get("salary_is_predicted"))
        for r in results
        if r.get("salary_min") is not None
    ][:8]
    print("sample salaries (min, max, predicted):", sal)
    print("sample location.area:", [r.get("location", {}).get("area") for r in results[:3]])
    print("sample created:", [r.get("created") for r in results[:3]])
    print("sample titles:", [r.get("title") for r in results[:5]])


def main() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for country, params, name in QUERIES:
        resp = fetch(country, params)
        print(
            f"\n[{name}] HTTP {resp.status_code}; rate-limit headers:",
            {k: v for k, v in resp.headers.items() if "limit" in k.lower() or "retry" in k.lower()},
        )
        if resp.status_code != 200:
            print(resp.text[:500])
            continue
        data = resp.json()
        # Adzuna puts the app_id in every redirect_url (utm_source); keep it out of the repo
        text = json.dumps(data, indent=2)
        if get_settings().adzuna_app_id:
            text = text.replace(get_settings().adzuna_app_id, "REDACTED")
        (FIXTURES / f"{name}.json").write_text(text, encoding="utf-8")
        summarise(name, data)


if __name__ == "__main__":
    main()
