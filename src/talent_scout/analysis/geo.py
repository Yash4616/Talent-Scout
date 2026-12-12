"""Country support and location heuristics for the Adzuna API.

Adzuna serves a fixed set of country endpoints; a request outside them cannot be researched, so
that becomes a clarifying question rather than a failed run.
"""

from __future__ import annotations

# Adzuna country endpoint -> (display name, local currency)
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}

US_STATES = {
    "alabama",
    "alaska",
    "arizona",
    "arkansas",
    "california",
    "colorado",
    "connecticut",
    "delaware",
    "florida",
    "georgia",
    "hawaii",
    "idaho",
    "illinois",
    "indiana",
    "iowa",
    "kansas",
    "kentucky",
    "louisiana",
    "maine",
    "maryland",
    "massachusetts",
    "michigan",
    "minnesota",
    "mississippi",
    "missouri",
    "montana",
    "nebraska",
    "nevada",
    "new hampshire",
    "new jersey",
    "new mexico",
    "new york",
    "north carolina",
    "north dakota",
    "ohio",
    "oklahoma",
    "oregon",
    "pennsylvania",
    "rhode island",
    "south carolina",
    "south dakota",
    "tennessee",
    "texas",
    "utah",
    "vermont",
    "virginia",
    "washington",
    "west virginia",
    "wisconsin",
    "wyoming",
}

# Single-word roles that span unrelated occupations; used only when the LLM is unavailable.
GENERIC_ROLES = {
    "engineer",
    "manager",
    "analyst",
    "developer",
    "consultant",
    "associate",
    "specialist",
    "technician",
    "designer",
    "officer",
    "assistant",
    "executive",
    "coordinator",
    "nurse",
    "teacher",
    "driver",
    "operator",
    "scientist",
    "architect",
    "administrator",
}


def is_supported_country(code: str | None) -> bool:
    return bool(code) and code.lower() in ADZUNA_COUNTRIES


def country_name(code: str) -> str:
    return ADZUNA_COUNTRIES[code.lower()][0]


def local_currency(code: str) -> str:
    return ADZUNA_COUNTRIES[code.lower()][1]


def supported_country_list() -> str:
    return ", ".join(name for name, _ in sorted(ADZUNA_COUNTRIES.values()))
