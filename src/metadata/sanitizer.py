"""Strict Adobe Stock & Vecteezy metadata sanitizer and batch overlap checker."""

from __future__ import annotations

import re

from src.config import ADOBE_MAX_KEYWORDS, ADOBE_MAX_TITLE_LEN, ADOBE_RECOMMENDED_TITLE_LEN
from src.metadata.taxonomy import (
    ADOBE_CATEGORIES,
    FORBIDDEN_AI_PATTERNS,
    FORBIDDEN_BRAND_WORDS,
    SPAM_GENERIC_WORDS,
)


def _strip_forbidden_text(text: str) -> str:
    cleaned = text
    for pat in FORBIDDEN_AI_PATTERNS:
        cleaned = pat.sub("", cleaned)
    # Remove trademark words when standalone
    for brand in FORBIDDEN_BRAND_WORDS:
        cleaned = re.sub(rf"\b{re.escape(brand)}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.-_")
    return cleaned


def sanitize_title_adobe(raw_title: str, fallback: str = "Commercial Visual Asset") -> str:
    """Enforce Adobe Stock rules: no commas, no AI/brand words, <= 200 chars."""
    title = _strip_forbidden_text(raw_title or "")
    # Adobe Stock CSV rule: remove commas inside titles so CSV columns/review never trip
    title = title.replace(",", " ")
    title = re.sub(r"[\r\n\t]+", " ", title)
    title = re.sub(r"\s{2,}", " ", title).strip(" -|")
    if len(title) > ADOBE_MAX_TITLE_LEN:
        title = title[:ADOBE_MAX_TITLE_LEN].rsplit(" ", 1)[0].strip()
    return title or fallback


def sanitize_keywords(
    raw_keywords: list[str] | str,
    *,
    is_vector_eps: bool = False,
    max_keywords: int = ADOBE_MAX_KEYWORDS,
) -> list[str]:
    """Deduplicate (case-insensitive), remove spam/AI/brand terms, clamp <= 49 keywords."""
    if isinstance(raw_keywords, str):
        items = [k.strip() for k in raw_keywords.split(",") if k.strip()]
    else:
        items = [str(k).strip() for k in raw_keywords if str(k).strip()]

    cleaned: list[str] = []
    seen = set()
    for kw in items:
        low = kw.lower().strip(" .!?;:\"'")
        if not low or len(low) < 2:
            continue
        if any(pat.search(low) for pat in FORBIDDEN_AI_PATTERNS):
            continue
        if low in FORBIDDEN_BRAND_WORDS or low in SPAM_GENERIC_WORDS:
            continue
        # Do not tag raster JPG/PNG/MP4 with misleading "vector" or "eps" keywords
        if not is_vector_eps and low in {"vector", "eps", "svg", "illustrator", "bezier"}:
            continue
        if low not in seen:
            seen.add(low)
            cleaned.append(low)
        if len(cleaned) >= max_keywords:
            break

    return cleaned


def sanitize_asset_metadata(
    raw: dict,
    filename: str,
    *,
    is_vector_eps: bool = False,
) -> dict:
    """Return compliant Adobe Stock & Vecteezy metadata record plus validation warnings."""
    cat = str(raw.get("category_adobe_id") or "8").strip()
    if cat not in ADOBE_CATEGORIES:
        cat = "8"

    title_adobe = sanitize_title_adobe(raw.get("title_adobe") or "")
    title_vecteezy = sanitize_title_adobe(raw.get("title_vecteezy") or title_adobe)
    description = _strip_forbidden_text(raw.get("description") or title_adobe).replace("\n", " ").strip()
    keywords = sanitize_keywords(raw.get("keywords") or [], is_vector_eps=is_vector_eps)

    warnings: list[str] = []
    if len(filename) > 30:
        warnings.append(f"Filename '{filename}' exceeds Adobe Stock 30-char limit ({len(filename)})")
    if len(title_adobe) > ADOBE_RECOMMENDED_TITLE_LEN:
        warnings.append(f"Title length {len(title_adobe)} > {ADOBE_RECOMMENDED_TITLE_LEN} recommended chars")
    if len(keywords) < 10:
        warnings.append(f"Only {len(keywords)} keywords (15-45 recommended for discoverability)")

    return {
        "filename": filename,
        "title_adobe": title_adobe,
        "title_vecteezy": title_vecteezy,
        "description": description[:250],
        "category_adobe_id": cat,
        "category_name": ADOBE_CATEGORIES[cat],
        "keywords": keywords,
        "releases": str(raw.get("releases") or "").strip(),
        "source": raw.get("source") or "offline_local",
        "warnings": warnings,
    }


def _collect_repeated_patterns(items: list[dict]) -> list[dict]:
    """Detect batch-wide repeated title prefixes/suffixes or identical keyword tails (>= 3 items)."""
    if len(items) < 3:
        return []

    suffix_groups: dict[str, list[str]] = {}
    prefix_groups: dict[str, list[str]] = {}
    tail_groups: dict[tuple[str, ...], list[str]] = {}

    for it in items:
        meta = it.get("metadata") or {}
        fname = it.get("filename") or str(it.get("id", ""))
        words = [w for w in re.split(r"\W+", (meta.get("title_adobe") or "").lower()) if w]
        if len(words) >= 4:
            suf = " ".join(words[-3:])
            pre = " ".join(words[:3])
            suffix_groups.setdefault(suf, []).append(fname)
            prefix_groups.setdefault(pre, []).append(fname)

        kws = [k.lower() for k in (meta.get("keywords") or []) if k]
        if len(kws) >= 10:
            tail = tuple(kws[-6:])
            tail_groups.setdefault(tail, []).append(fname)

    pattern_alerts: list[dict] = []
    min_repeat = max(3, int(len(items) * 0.25))

    for phrase, fnames in suffix_groups.items():
        if len(fnames) >= min_repeat:
            pattern_alerts.append(
                {
                    "type": "template_title_suffix",
                    "pattern": phrase,
                    "count": len(fnames),
                    "filenames": fnames,
                    "message": (
                        f"{len(fnames)} items end titles with '{phrase}' — vary title endings to avoid spam flags"
                    ),
                }
            )

    for phrase, fnames in prefix_groups.items():
        if len(fnames) >= min_repeat:
            pattern_alerts.append(
                {
                    "type": "template_title_prefix",
                    "pattern": phrase,
                    "count": len(fnames),
                    "filenames": fnames,
                    "message": (
                        f"{len(fnames)} items start titles with '{phrase}' — vary phrasing across batch"
                    ),
                }
            )

    for tail, fnames in tail_groups.items():
        if len(fnames) >= min_repeat:
            preview = ", ".join(tail[:4])
            pattern_alerts.append(
                {
                    "type": "keyword_tail",
                    "pattern": preview,
                    "count": len(fnames),
                    "filenames": fnames,
                    "message": (
                        f"{len(fnames)} items end with identical keyword tail ({preview}...) — customize trailing keywords"
                    ),
                }
            )

    return pattern_alerts


def check_batch_metadata_similarity(items: list[dict], jaccard_threshold: float = 0.72) -> list[dict]:
    """Detect similar pairs and batch-wide repetitive title/keyword templates."""
    alerts: list[dict] = []
    for i in range(len(items)):
        mi = items[i].get("metadata") or {}
        kw_i = {k.lower() for k in (mi.get("keywords") or [])[:20]}
        ti = {w for w in re.split(r"\W+", (mi.get("title_adobe") or "").lower()) if len(w) > 2}

        for j in range(i + 1, len(items)):
            mj = items[j].get("metadata") or {}
            kw_j = {k.lower() for k in (mj.get("keywords") or [])[:20]}
            tj = {w for w in re.split(r"\W+", (mj.get("title_adobe") or "").lower()) if len(w) > 2}

            kw_sim = len(kw_i & kw_j) / max(1, len(kw_i | kw_j))
            title_sim = len(ti & tj) / max(1, len(ti | tj))
            score = max(kw_sim, title_sim)
            if score >= jaccard_threshold:
                alerts.append(
                    {
                        "type": "pairwise",
                        "a_id": items[i]["id"],
                        "b_id": items[j]["id"],
                        "a_filename": items[i]["filename"],
                        "b_filename": items[j]["filename"],
                        "similarity": round(score, 2),
                        "message": f"Metadata overlap {score * 100:.0f}% between {items[i]['filename']} and {items[j]['filename']}",
                    }
                )

    alerts.extend(_collect_repeated_patterns(items))
    return alerts
