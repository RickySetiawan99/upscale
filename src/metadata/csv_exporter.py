"""Official Adobe Stock and Vecteezy CSV exporters."""

from __future__ import annotations

import csv
from pathlib import Path

ADOBE_HEADER = ["Filename", "Title", "Keywords", "Category", "Releases"]
VECTEEZY_HEADER = ["Filename", "Title", "Description", "Keywords", "License", "Id"]


def write_adobe_stock_csv(
    items: list[dict],
    out_path: Path,
    *,
    approved_only: bool = True,
) -> Path:
    """Export official Adobe Stock contributor CSV (UTF-8, max 49 keywords)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected = [it for it in items if (it.get("approved", True) or not approved_only)]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(ADOBE_HEADER)
        for it in selected:
            meta = it.get("metadata") or {}
            kws = ", ".join((meta.get("keywords") or [])[:49])
            writer.writerow(
                [
                    it["filename"],
                    meta.get("title_adobe", it["filename"]),
                    kws,
                    meta.get("category_adobe_id", "8"),
                    meta.get("releases", ""),
                ]
            )
    return out_path


def _interleave_for_waves(items: list[dict]) -> list[dict]:
    """Spread items across categories/leading terms so sequential waves avoid clumping similar themes."""
    buckets: dict[str, list[dict]] = {}
    for it in items:
        meta = it.get("metadata") or {}
        cat = str(meta.get("category_adobe_id") or "8")
        lead = ((meta.get("title_adobe") or it.get("filename") or "").split() or [""])[0].lower()
        key = f"{cat}:{lead}"
        buckets.setdefault(key, []).append(it)

    queues = list(buckets.values())
    ordered: list[dict] = []
    while queues:
        next_queues: list[list[dict]] = []
        for q in queues:
            ordered.append(q[0])
            if len(q) > 1:
                next_queues.append(q[1:])
        queues = next_queues
    return ordered


def write_adobe_stock_csv_waves(
    items: list[dict],
    out_dir: Path,
    *,
    wave_size: int = 12,
    approved_only: bool = True,
) -> list[Path]:
    """Split approved items into staggered wave CSVs so batches are submitted gradually."""
    selected = [it for it in items if (it.get("approved", True) or not approved_only)]
    if not selected:
        return []

    chunk_size = max(1, int(wave_size))
    interleaved = _interleave_for_waves(selected)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear stale wave files before regenerating
    for old_file in out_dir.glob("Adobe_Stock_Wave_*.csv"):
        old_file.unlink(missing_ok=True)

    written: list[Path] = []
    for wave_idx in range(0, len(interleaved), chunk_size):
        chunk = interleaved[wave_idx : wave_idx + chunk_size]
        wave_num = (wave_idx // chunk_size) + 1
        wave_path = out_dir / f"Adobe_Stock_Wave_{wave_num:02d}.csv"
        write_adobe_stock_csv(chunk, wave_path, approved_only=False)
        written.append(wave_path)
    return written


def write_vecteezy_csv(
    items: list[dict],
    out_path: Path,
    *,
    approved_only: bool = True,
    license_type: str = "Pro",
) -> Path:
    """Export official Vecteezy contributor CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    selected = [it for it in items if (it.get("approved", True) or not approved_only)]

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(VECTEEZY_HEADER)
        for it in selected:
            meta = it.get("metadata") or {}
            kws = ", ".join((meta.get("keywords") or [])[:49])
            writer.writerow(
                [
                    it["filename"],
                    meta.get("title_vecteezy", meta.get("title_adobe", it["filename"])),
                    meta.get("description", meta.get("title_adobe", "")),
                    kws,
                    license_type,
                    "",
                ]
            )
    return out_path
