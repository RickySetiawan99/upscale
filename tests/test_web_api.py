"""End-to-end Flask Web API tests (capabilities, async job upload, curation, CSV, ZIP, templates)."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

from src.web.app import create_app


def test_health_capabilities_and_templates():
    app = create_app(testing=True)
    client = app.test_client()

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert b"clearFileQueue();" in r_index.data

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "ok"

    r_caps = client.get("/api/capabilities")
    assert r_caps.status_code == 200
    caps = r_caps.get_json()
    assert "upscayl_bin_ready" in caps
    assert "ffmpeg_ready" in caps
    assert "active_metadata_provider" in caps

    r_ad = client.get("/download-template/adobe")
    assert r_ad.status_code == 200
    assert b"Filename,Title,Keywords,Category,Releases" in r_ad.data

    r_vec = client.get("/download-template/vecteezy")
    assert r_vec.status_code == 200
    assert b"Filename,Title,Description,Keywords,License,Id" in r_vec.data


def test_async_job_workflow_inline_edit_and_zip(sample_small_rgb_png: Path, sample_small_rgba_png: Path, tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from src.storage import archive_db

    test_db = tmp_path / "portfolio.db"
    monkeypatch.setattr(archive_db, "get_settings", lambda: SimpleNamespace(db_path=test_db))

    app = create_app(testing=True)
    client = app.test_client()

    with open(sample_small_rgb_png, "rb") as f1, open(sample_small_rgba_png, "rb") as f2:
        data = {
            "files": [
                (io.BytesIO(f1.read()), "winter_banner.png"),
                (io.BytesIO(f2.read()), "gift_cutout.png"),
            ],
            "engine_mode": "smart_ai",
            "metadata_provider": "offline",
            "include_vecteezy": "true",
        }
    r_sub = client.post("/api/jobs", data=data, content_type="multipart/form-data")
    assert r_sub.status_code == 202
    job_id = r_sub.get_json()["job_id"]

    # Poll until async job completes
    job = None
    for _ in range(120):
        r_poll = client.get(f"/api/jobs/{job_id}")
        assert r_poll.status_code == 200
        job = r_poll.get_json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.25)

    assert job and job["status"] == "done", f"Job failed: {job}"
    items = job["result"]["items"]
    assert len(items) == 2

    # Inline edit first item's title & verify comma stripping + CSV regeneration
    first_id = items[0]["id"]
    r_patch = client.patch(
        f"/api/jobs/{job_id}/assets/{first_id}",
        json={"title_adobe": "Crisp Winter Scene, No Comma Allowed", "category_adobe_id": "11"},
    )
    assert r_patch.status_code == 200
    patched_item = next(i for i in r_patch.get_json()["result"]["items"] if i["id"] == first_id)
    assert "," not in patched_item["metadata"]["title_adobe"]
    assert patched_item["metadata"]["category_adobe_id"] == "11"

    # Download Adobe CSV & ZIP
    r_csv = client.get(f"/download-csv/{job_id}/adobe")
    assert r_csv.status_code == 200
    assert b"Crisp Winter Scene No Comma Allowed" in r_csv.data

    r_zip = client.get(f"/download-zip/{job_id}")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.data)) as zf:
        names = zf.namelist()
        assert "Adobe_Stock_Metadata.csv" in names
        assert "Vecteezy_Metadata.csv" in names
        assert len(names) >= 4

    # Verify ZIP download automatically archived approved items
    job_after_zip = client.get(f"/api/jobs/{job_id}").get_json()
    assert job_after_zip["result"]["archived_uploaded"] is True
    assert job_after_zip["result"]["archived_batch_label"] == f"batch-{job_id}"
    assert archive_db.get_archive_stats(test_db)["uploaded"] == 2

    # Cleanup batch
    client.post(f"/api/delete-batch/{job_id}")


def test_purge_expired_batches_after_10_minutes(tmp_path: Path, monkeypatch):
    import os
    from types import SimpleNamespace

    from src.config import get_settings
    from src.web.jobs import JobManager

    assert get_settings().batch_ttl_minutes == 10

    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    expired_dir = storage_dir / "batch_expired"
    fresh_dir = storage_dir / "batch_fresh"
    active_dir = storage_dir / "batch_active"
    for d in (expired_dir, fresh_dir, active_dir):
        d.mkdir()
        (d / "dummy.txt").write_text("x", encoding="utf-8")

    now = time.time()
    os.utime(expired_dir, (now - 610, now - 610))  # > 10 minutes
    os.utime(fresh_dir, (now - 540, now - 540))      # < 10 minutes
    os.utime(active_dir, (now - 610, now - 610))    # > 10 minutes, but active

    monkeypatch.setattr(
        "src.web.jobs.get_settings",
        lambda: SimpleNamespace(storage_dir=storage_dir, batch_ttl_minutes=10),
    )

    mgr = JobManager(max_workers=1)
    mgr._jobs["batch_active"] = {"status": "running"}
    removed = mgr.purge_expired_batches()

    assert removed == 1
    assert not expired_dir.exists()
    assert fresh_dir.exists()
    assert active_dir.exists()
