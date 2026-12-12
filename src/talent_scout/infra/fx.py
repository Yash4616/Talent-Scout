"""Currency conversion for when the user wants pay in a currency other than the market's own.

Uses the Frankfurter API (ECB reference rates, no key). On any failure it returns None and the
brief keeps the local currency and says so. A run is never blocked on FX.
"""

from __future__ import annotations

import httpx

from talent_scout.schemas.stats import FxNote

FRANKFURTER_URLS = (
    "https://api.frankfurter.dev/v1/latest",
    "https://api.frankfurter.app/latest",
)


def get_rate(from_ccy: str, to_ccy: str, timeout_s: float = 10.0) -> FxNote | None:
    if from_ccy == to_ccy:
        return None
    # Parameter names differ between API versions (unverified which is current: Phase 0 check),
    # so both spellings are tried.
    param_styles = ({"base": from_ccy, "symbols": to_ccy}, {"from": from_ccy, "to": to_ccy})
    for url, params in ((u, p) for u in FRANKFURTER_URLS for p in param_styles):
        try:
            resp = httpx.get(url, params=params, timeout=timeout_s)
            resp.raise_for_status()
            data = resp.json()
            rate = float(data["rates"][to_ccy])
            return FxNote(
                from_currency=from_ccy,
                to_currency=to_ccy,
                rate=rate,
                rate_date=str(data.get("date", "")),
                source="ECB via frankfurter",
            )
        except (httpx.HTTPError, KeyError, ValueError, TypeError):
            continue
    return None
