"""Text normalisation and the verbatim-evidence check used to reject hallucinated extractions."""

from __future__ import annotations

import re
import unicodedata

_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {ord("‘"): "'", ord("’"): "'", ord("“"): '"', ord("”"): '"'}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_DASHES).translate(_QUOTES)
    return " ".join(text.lower().split())


def contains_verbatim(evidence: str | None, source: str) -> bool:
    """True if `evidence` appears in `source`, ignoring case, whitespace and quote/dash styles.

    Evidence shorter than 2 characters is rejected: it would match almost anything.
    """
    if not evidence:
        return False
    needle = normalize(evidence).strip(" .,;:…\"'()")
    if len(needle) < 2:
        return False
    return needle in normalize(source)


def tokens(text: str) -> set[str]:
    """Lowercase word tokens with a naive plural strip ('analysts' -> 'analyst')."""
    out = set()
    for tok in re.findall(r"[a-z0-9+#]+", normalize(text)):
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.add(tok)
    return out
