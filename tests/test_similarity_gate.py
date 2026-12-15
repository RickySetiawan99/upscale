"""Tests for Similarity Gate and persistent SQLite Portfolio Archive."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageEnhance

from src.gates.similarity_gate import analyze_batch_similarity
from src.storage.archive_db import get_archive_stats, import_folder, init_db


def test_similarity_gate_clusters_near_duplicate_and_checks_archive(sample_4k_jpg: Path, tmp_path: Path):
    db_path = tmp_path / "portfolio.db"
    init_db(db_path)

    # Create a near-duplicate (slightly darker) and a distinct solid/gradient image
    dup_path = tmp_path / "dup_variant.jpg"
    with Image.open(sample_4k_jpg) as im:
        ImageEnhance.Brightness(im).enhance(0.96).save(dup_path, format="JPEG", quality=92)

    distinct_path = tmp_path / "distinct.jpg"
    Image.new("RGB", (2400, 1800), (20, 180, 90)).save(distinct_path, format="JPEG", quality=92)

    items = [
        {
            "id": "a1",
            "filename": "photo_sharp.jpg",
            "output_path": str(sample_4k_jpg),
            "media_type": "image",
            "quality": {"status": "PASS", "score": 96.0},
        },
        {
            "id": "a2",
            "filename": "photo_dup.jpg",
            "output_path": str(dup_path),
            "media_type": "image",
            "quality": {"status": "WARN", "score": 80.0},
        },
        {
            "id": "a3",
            "filename": "distinct.jpg",
            "output_path": str(distinct_path),
            "media_type": "image",
            "quality": {"status": "PASS", "score": 92.0},
        },
    ]

    summary = analyze_batch_similarity(items, db_path=db_path)
    assert len(summary["clusters"]) == 1
    assert items[0]["approved"] is True
    assert items[1]["recommended_action"] == "skip_similar"
    assert items[1]["approved"] is False
    assert items[2]["approved"] is True

    # Import sharp image into uploaded archive, then test a new batch containing dup
    archive_dir = tmp_path / "uploaded_batch"
    archive_dir.mkdir()
    (archive_dir / "photo_sharp.jpg").write_bytes(sample_4k_jpg.read_bytes())
    imp = import_folder(archive_dir, batch_label="batch-01", db_path=db_path)
    assert imp["imported"] == 1
    assert get_archive_stats(db_path)["uploaded"] == 1

    batch2 = [
        {
            "id": "b1",
            "filename": "dup_variant.jpg",
            "output_path": str(dup_path),
            "media_type": "image",
            "quality": {"status": "PASS", "score": 95.0},
        }
    ]
    summary2 = analyze_batch_similarity(batch2, db_path=db_path)
    assert summary2["archive_duplicate_count"] == 1
    assert batch2[0]["recommended_action"] == "skip_archive_duplicate"
    assert batch2[0]["approved"] is False
