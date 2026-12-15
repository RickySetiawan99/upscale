"""Adobe Stock safe filename normalization and uniqueness helpers."""

from __future__ import annotations

import re
from pathlib import Path

_REDUNDANT_SUFFIX_RE = re.compile(r"(?:_upscaled|_enhanced|_optimized|_adobe|_v\d+)+$", re.IGNORECASE)


def slugify_stem(raw_stem: str) -> str:
    """Convert any file stem into clean ASCII lowercase alphanumeric + hyphen/underscore."""
    cleaned = _REDUNDANT_SUFFIX_RE.sub("", raw_stem.strip())
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-_")
    return (cleaned or "asset").lower()


def normalize_adobe_filename(
    original_name: str,
    new_ext: str,
    used_names: set[str] | None = None,
    max_len: int = 30,
) -> str:
    """Return a clean filename guaranteed to fit within Adobe Stock's <= 30 char limit.

    Both the exported media file and CSV Filename column must use this exact return value.
    """
    ext = new_ext.lower() if new_ext.startswith(".") else f".{new_ext.lower()}"
    stem = slugify_stem(Path(original_name).stem)

    max_stem_len = max(1, max_len - len(ext))
    base_stem = stem[:max_stem_len].rstrip("-_") or "asset"
    candidate = f"{base_stem}{ext}"

    if used_names is None:
        return candidate

    lower_used = {u.lower() for u in used_names}
    if candidate.lower() not in lower_used:
        used_names.add(candidate)
        return candidate

    counter = 2
    while True:
        suffix = f"-{counter:02d}"
        avail = max(1, max_stem_len - len(suffix))
        trimmed = base_stem[:avail].rstrip("-_") or "a"
        candidate = f"{trimmed}{suffix}{ext}"
        if candidate.lower() not in lower_used:
            used_names.add(candidate)
            return candidate
        counter += 1
