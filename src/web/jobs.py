"""ThreadPoolExecutor async job manager + safe 10-min cleanup for storage/ only."""

from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import get_settings
from src.pipeline import process_batch_files, regenerate_batch_csvs


class JobManager:
    """Manages async batch jobs and persists batch_state.json in storage/<batch_id>/."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="stock-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._cleanup_started = False

    def start_cleanup_daemon(self) -> None:
        with self._lock:
            if self._cleanup_started:
                return
            self._cleanup_started = True
        t = threading.Thread(target=self._cleanup_loop, daemon=True)
        t.start()

    def _cleanup_loop(self) -> None:
        while True:
            try:
                self.purge_expired_batches()
            except Exception:
                pass
            time.sleep(60)

    def purge_expired_batches(self) -> int:
        """Delete expired folders inside storage/ ONLY; never touches data/portfolio.db."""
        settings = get_settings()
        ttl_secs = settings.batch_ttl_minutes * 60
        now = time.time()
        removed = 0
        if not settings.storage_dir.exists():
            return 0

        with self._lock:
            active_ids = {
                jid
                for jid, j in self._jobs.items()
                if j.get("status") in ("queued", "running")
            }

        for entry in settings.storage_dir.iterdir():
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            if entry.name in active_ids:
                continue
            try:
                if now - entry.stat().st_mtime > ttl_secs:
                    shutil.rmtree(entry, ignore_errors=True)
                    with self._lock:
                        self._jobs.pop(entry.name, None)
                    removed += 1
            except OSError:
                continue
        return removed

    def submit_job(
        self,
        batch_id: str,
        batch_dir: Path,
        input_files: list[tuple[Path, str]],
        options: dict,
    ) -> dict:
        job_state = {
            "job_id": batch_id,
            "status": "queued",
            "step": "queued",
            "current": 0,
            "total": len(input_files),
            "message": f"Queued {len(input_files)} asset(s)",
            "error": None,
            "result": None,
            "created_at": time.time(),
        }
        with self._lock:
            self._jobs[batch_id] = job_state
        self._save_state(batch_dir, job_state)
        self._executor.submit(self._run_job, batch_id, batch_dir, input_files, options)
        return dict(job_state)

    def _save_state(self, batch_dir: Path, state: dict) -> None:
        try:
            (batch_dir / "batch_state.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _run_job(
        self,
        batch_id: str,
        batch_dir: Path,
        input_files: list[tuple[Path, str]],
        options: dict,
    ) -> None:
        with self._lock:
            self._jobs[batch_id]["status"] = "running"
            self._jobs[batch_id]["step"] = "starting"

        def on_progress(info: dict) -> None:
            with self._lock:
                job = self._jobs.get(batch_id)
                if job:
                    job["step"] = info.get("step", job["step"])
                    job["current"] = info.get("current", job["current"])
                    job["total"] = info.get("total", job["total"])
                    job["message"] = info.get("message", job["message"])

        try:
            result = process_batch_files(input_files, batch_dir, options, progress_cb=on_progress)
            with self._lock:
                job = self._jobs[batch_id]
                job["status"] = "done"
                job["step"] = "ready"
                job["result"] = result
                job["message"] = f"Processed {len(result['items'])} asset(s)"
                snapshot = dict(job)
            self._save_state(batch_dir, snapshot)
        except Exception as exc:
            with self._lock:
                job = self._jobs[batch_id]
                job["status"] = "failed"
                job["step"] = "failed"
                job["error"] = str(exc)
                job["message"] = f"Failed: {exc}"
                snapshot = dict(job)
            self._save_state(batch_dir, snapshot)

    def get_job(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return dict(job)

        # Fallback: load persisted state from storage/<job_id>/batch_state.json
        state_file = get_settings().storage_dir / job_id / "batch_state.json"
        if state_file.exists():
            try:
                loaded = json.loads(state_file.read_text(encoding="utf-8"))
                with self._lock:
                    self._jobs[job_id] = loaded
                return dict(loaded)
            except Exception:
                return None
        return None

    def update_job_state(self, job_id: str, mutate_fn) -> dict | None:
        """Atomically mutate job result, regenerate CSVs, and persist batch_state.json."""
        settings = get_settings()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                state_file = settings.storage_dir / job_id / "batch_state.json"
                if not state_file.exists():
                    return None
                job = json.loads(state_file.read_text(encoding="utf-8"))
                self._jobs[job_id] = job

            if not job.get("result"):
                return None

            mutate_fn(job["result"])
            regenerate_batch_csvs(job["result"])
            snapshot = dict(job)
        self._save_state(Path(snapshot["result"]["work_dir"]), snapshot)
        return snapshot

    def new_batch_dir(self) -> tuple[str, Path]:
        batch_id = uuid.uuid4().hex[:10]
        batch_dir = get_settings().storage_dir / batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)
        return batch_id, batch_dir


_MANAGER = JobManager()


def get_job_manager() -> JobManager:
    return _MANAGER
