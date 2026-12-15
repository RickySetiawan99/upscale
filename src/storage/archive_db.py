"""Persistent SQLite Portfolio Archive (data/portfolio.db) — NEVER deleted by 30-min temp cleanup."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import imagehash
from PIL import Image

from src.config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, get_settings
from src.engines.video_pipeline import extract_keyframes


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_image_hashes(path: Path) -> tuple[str, str]:
    """Return hex strings for (phash, dhash) composited safely onto neutral background if RGBA."""
    with Image.open(path) as im:
        if im.mode == "RGBA":
            bg = Image.new("RGB", im.size, (128, 128, 128))
            bg.paste(im, mask=im.getchannel("A"))
            rgb = bg
        else:
            rgb = im.convert("RGB")
        return str(imagehash.phash(rgb)), str(imagehash.dhash(rgb))


def compute_video_hashes(path: Path) -> tuple[str, str, list[str]]:
    """Extract keyframes temporarily and compute primary + per-keyframe pHash/dHash."""
    with tempfile.TemporaryDirectory() as tmp:
        res = extract_keyframes(path, Path(tmp))
        kf_paths = [Path(p) for p in res.get("keyframes", [])]
        if not kf_paths:
            return "", "", []
        kf_phashes: list[str] = []
        primary_dhash = ""
        for idx, kf in enumerate(kf_paths):
            ph, dh = compute_image_hashes(kf)
            kf_phashes.append(ph)
            if idx == 0:
                primary_dhash = dh
        mid_ph = kf_phashes[len(kf_phashes) // 2]
        return mid_ph, primary_dhash, kf_phashes


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or get_settings().db_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path | None = None) -> Path:
    """Idempotently initialize portfolio_assets schema (non-destructive)."""
    target = db_path or get_settings().db_path
    with _connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS portfolio_assets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                source_path TEXT,
                media_type TEXT NOT NULL,
                sha256 TEXT UNIQUE NOT NULL,
                phash TEXT,
                dhash TEXT,
                keyframe_phashes TEXT,
                clip_embedding BLOB,
                title TEXT,
                keywords TEXT,
                batch_label TEXT,
                status TEXT NOT NULL DEFAULT 'uploaded',
                quality_score REAL DEFAULT 0.0,
                created_at TEXT NOT NULL
            );
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_portfolio_status ON portfolio_assets(status);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_portfolio_phash ON portfolio_assets(phash);")
    return target


def upsert_asset(record: dict, db_path: Path | None = None) -> None:
    """Insert or update a portfolio asset record keyed by sha256."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    kf_json = json.dumps(record.get("keyframe_phashes") or [])
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO portfolio_assets (
                filename, source_path, media_type, sha256, phash, dhash,
                keyframe_phashes, clip_embedding, title, keywords, batch_label,
                status, quality_score, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET
                filename=excluded.filename,
                status=excluded.status,
                batch_label=COALESCE(excluded.batch_label, portfolio_assets.batch_label),
                title=COALESCE(excluded.title, portfolio_assets.title),
                keywords=COALESCE(excluded.keywords, portfolio_assets.keywords),
                quality_score=excluded.quality_score;
            """,
            (
                record["filename"],
                record.get("source_path"),
                record.get("media_type", "image"),
                record["sha256"],
                record.get("phash", ""),
                record.get("dhash", ""),
                kf_json,
                record.get("clip_embedding"),
                record.get("title", ""),
                record.get("keywords", ""),
                record.get("batch_label", "manual"),
                record.get("status", "uploaded"),
                float(record.get("quality_score", 0.0)),
                now,
            ),
        )


def list_uploaded_assets(db_path: Path | None = None) -> list[dict]:
    """Return all assets marked as uploaded for duplicate checking."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio_assets WHERE status = 'uploaded' ORDER BY id DESC"
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        try:
            item["keyframe_phashes"] = json.loads(item.get("keyframe_phashes") or "[]")
        except json.JSONDecodeError:
            item["keyframe_phashes"] = []
        out.append(item)
    return out


def get_archive_stats(db_path: Path | None = None) -> dict:
    """Return counts of archived assets grouped by status and media_type."""
    init_db(db_path)
    with _connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM portfolio_assets").fetchone()[0]
        uploaded = conn.execute(
            "SELECT COUNT(*) FROM portfolio_assets WHERE status = 'uploaded'"
        ).fetchone()[0]
        images = conn.execute(
            "SELECT COUNT(*) FROM portfolio_assets WHERE status = 'uploaded' AND media_type = 'image'"
        ).fetchone()[0]
        videos = conn.execute(
            "SELECT COUNT(*) FROM portfolio_assets WHERE status = 'uploaded' AND media_type = 'video'"
        ).fetchone()[0]
    return {
        "total": total,
        "uploaded": uploaded,
        "images": images,
        "videos": videos,
    }


def _read_metadata_csv_map(folder: Path) -> dict[str, dict]:
    meta_map: dict[str, dict] = {}
    for csv_file in list(folder.rglob("*.csv")):
        try:
            with open(csv_file, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    fn = (row.get("Filename") or "").strip()
                    if fn:
                        meta_map[fn] = {
                            "title": (row.get("Title") or "").strip(),
                            "keywords": (row.get("Keywords") or "").strip(),
                        }
        except Exception:
            continue
    return meta_map


def import_folder(
    folder_path: Path,
    batch_label: str = "imported",
    status: str = "uploaded",
    db_path: Path | None = None,
) -> dict:
    """Index all JPG/PNG/WEBP/MP4/MOV assets under folder_path into SQLite archive."""
    folder = Path(folder_path).resolve()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    init_db(db_path)
    meta_map = _read_metadata_csv_map(folder)
    imported = 0
    errors: list[str] = []

    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
            continue
        if "_keyframes" in p.parts:
            continue

        try:
            sha = compute_sha256(p)
            if ext in VIDEO_EXTENSIONS:
                ph, dh, kf_phs = compute_video_hashes(p)
                media_type = "video"
            else:
                ph, dh = compute_image_hashes(p)
                kf_phs = []
                media_type = "image"

            meta = meta_map.get(p.name, {})
            upsert_asset(
                {
                    "filename": p.name,
                    "source_path": str(p),
                    "media_type": media_type,
                    "sha256": sha,
                    "phash": ph,
                    "dhash": dh,
                    "keyframe_phashes": kf_phs,
                    "title": meta.get("title", ""),
                    "keywords": meta.get("keywords", ""),
                    "batch_label": batch_label or p.parent.name,
                    "status": status,
                    "quality_score": 85.0,
                },
                db_path=db_path,
            )
            imported += 1
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")

    return {"imported": imported, "errors": errors, "stats": get_archive_stats(db_path)}
