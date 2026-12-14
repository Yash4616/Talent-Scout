"""Versioned prompts. Bump PROMPT_VERSION whenever any prompt text changes: it is written into
every brief's run notes and the eval report. Cached extractions are keyed separately, by a hash of
the extraction prompt itself (graph/nodes/analysis.py, EXTRACTION_VERSION), so a change to another
prompt leaves them valid."""

PROMPT_VERSION = "2026-12-14.16"
