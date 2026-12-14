"""Versioned prompts. Bump PROMPT_VERSION whenever any prompt text changes: it is written into
every brief's run notes and is part of the extraction cache key (so stale cached extractions from
an older prompt are never reused)."""

PROMPT_VERSION = "2026-12-14.14"
