"""Flask application factory and REST/UI routes for Stock Studio."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from src.config import IMAGE_EXTENSIONS, SUPPORTED_EXTENSIONS, VIDEO_EXTENSIONS, get_settings
from src.engines import upscayl_ncnn, vector_eps, video_pipeline
from src.gates.similarity_gate import is_clip_ready
from src.metadata.generator import (
    build_manual_chat_prompt,
    detect_ollama_status,
    parse_manual_json_import,
)
from src.metadata.sanitizer import sanitize_asset_metadata
from src.metadata.taxonomy import ADOBE_CATEGORIES
from src.storage import archive_db
from src.web.jobs import get_job_manager


def _parse_bool(val: object, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def create_app(*, testing: bool = False) -> Flask:
    settings = get_settings()
    app = Flask(__name__, template_folder=str(settings.templates_dir))
    app.config["MAX_CONTENT_LENGTH"] = settings.max_batch_bytes
    app.config["TESTING"] = testing

    archive_db.init_db()
    manager = get_job_manager()
    if not testing:
        manager.start_cleanup_daemon()

    @app.errorhandler(413)
    def handle_413(_err):
        limit_mb = settings.max_batch_bytes // (1024 * 1024)
        return jsonify({"error": f"Total upload size exceeds {limit_mb} MB server limit."}), 413

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "upscayl_bin_ready": upscayl_ncnn.is_available(),
                "ffmpeg_ready": video_pipeline.is_ffmpeg_available(),
            }
        )

    @app.route("/api/capabilities")
    def capabilities():
        ollama = detect_ollama_status(settings.ollama_url)
        vec_ok, vec_msg = vector_eps.is_vector_available()
        arch = archive_db.get_archive_stats()
        active_meta = (
            f"Ollama Vision ({ollama['default_vision_model']})"
            if ollama["running"] and ollama["default_vision_model"]
            else "Offline Local Analyzer (Zero API Key)"
        )
        return jsonify(
            {
                "upscayl_bin_ready": upscayl_ncnn.is_available(),
                "ncnn_models": upscayl_ncnn.list_models(),
                "recommended_models": [
                    {"id": mid, "label": label} for mid, label in upscayl_ncnn.RECOMMENDED_MODELS
                ],
                "ffmpeg_ready": video_pipeline.is_ffmpeg_available(),
                "vector_eps_ready": vec_ok,
                "vector_eps_note": vec_msg,
                "ollama_ready": ollama["running"],
                "ollama_vision_models": ollama["vision_models"],
                "clip_ready": is_clip_ready(),
                "archive": arch,
                "active_metadata_provider": active_meta,
                "adobe_categories": ADOBE_CATEGORIES,
                "limits": {
                    "max_files": settings.max_files_per_batch,
                    "max_image_mb": settings.max_image_file_bytes // (1024 * 1024),
                    "max_video_mb": settings.max_video_file_bytes // (1024 * 1024),
                    "max_batch_mb": settings.max_batch_bytes // (1024 * 1024),
                    "max_filename_len": settings.adobe_max_filename_len,
                },
            }
        )

    @app.route("/api/jobs", methods=["POST"])
    @app.route("/api/upscale", methods=["POST"])
    def submit_batch():
        files = request.files.getlist("files") or request.files.getlist("images") or request.files.getlist("file")
        valid_files = [f for f in files if f and f.filename]
        if not valid_files:
            return jsonify({"error": "No files uploaded."}), 400
        if len(valid_files) > settings.max_files_per_batch:
            return jsonify({"error": f"Maximum {settings.max_files_per_batch} files per batch."}), 400

        batch_id, batch_dir = manager.new_batch_dir()
        upload_dir = batch_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_inputs: list[tuple[Path, str]] = []

        for idx, file_storage in enumerate(valid_files, start=1):
            orig_name = Path(file_storage.filename).name
            ext = Path(orig_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                shutil.rmtree(batch_dir, ignore_errors=True)
                return jsonify({"error": f"Unsupported file '{orig_name}'. Allowed: JPG, PNG, WEBP, MP4, MOV."}), 400

            dest = upload_dir / f"{idx:02d}_{orig_name}"
            file_storage.save(dest)
            max_bytes = settings.max_video_file_bytes if ext in VIDEO_EXTENSIONS else settings.max_image_file_bytes
            if dest.stat().st_size > max_bytes:
                shutil.rmtree(batch_dir, ignore_errors=True)
                mb = max_bytes // (1024 * 1024)
                return jsonify({"error": f"File '{orig_name}' exceeds {mb} MB limit."}), 400
            saved_inputs.append((dest, orig_name))

        options = {
            "engine_mode": request.form.get("engine_mode", "smart_ai"),
            "ncnn_model": request.form.get("ncnn_model", "upscayl-standard-4x"),
            "scale": float(request.form.get("scale", 2.0)),
            "max_mp": float(request.form.get("max_mp", settings.target_max_mp)),
            "output_format": request.form.get("output_format", "auto"),
            "clean_alpha": _parse_bool(request.form.get("clean_alpha"), True),
            "edge_smooth": request.form.get("edge_smooth", "medium"),
            "denoise_level": request.form.get("denoise_level", "low"),
            "sharpen_level": request.form.get("sharpen_level", "low"),
            "generate_eps": _parse_bool(request.form.get("generate_eps"), False),
            "vector_preset": request.form.get("vector_preset", "logo_icon"),
            "video_mode": request.form.get("video_mode", "smart_optimize"),
            "video_bitrate_mbps": int(request.form.get("video_bitrate_mbps", settings.target_video_bitrate_mbps)),
            "strip_audio": _parse_bool(request.form.get("strip_audio"), True),
            "upscale_sub_1080p": _parse_bool(request.form.get("upscale_sub_1080p"), False),
            "generate_metadata": _parse_bool(request.form.get("generate_metadata"), True),
            "metadata_provider": request.form.get("metadata_provider", settings.metadata_provider),
            "include_vecteezy": _parse_bool(request.form.get("include_vecteezy"), True),
        }

        job_state = manager.submit_job(batch_id, batch_dir, saved_inputs, options)
        return jsonify(job_state), 202

    @app.route("/api/jobs/<job_id>")
    def get_job(job_id: str):
        job = manager.get_job(job_id)
        if not job:
            return jsonify({"error": "Job not found or expired."}), 404
        return jsonify(job)

    @app.route("/api/jobs/<job_id>/assets/<asset_id>", methods=["PATCH"])
    def patch_asset(job_id: str, asset_id: str):
        payload = request.get_json(silent=True) or {}

        def _mutate(result: dict) -> None:
            for it in result.get("items", []):
                if it["id"] != asset_id:
                    continue
                if "approved" in payload:
                    it["approved"] = bool(payload["approved"])
                if any(
                    k in payload
                    for k in ("title_adobe", "title_vecteezy", "description", "keywords", "category_adobe_id", "releases")
                ):
                    cur = dict(it.get("metadata") or {})
                    for key in ("title_adobe", "title_vecteezy", "description", "keywords", "category_adobe_id", "releases"):
                        if key in payload:
                            cur[key] = payload[key]
                    cur["source"] = "edited"
                    has_eps_ok = bool(it.get("eps") and it["eps"].get("success"))
                    it["metadata"] = sanitize_asset_metadata(
                        cur,
                        filename=it["filename"],
                        is_vector_eps=has_eps_ok,
                    )
                break

        updated = manager.update_job_state(job_id, _mutate)
        if not updated:
            return jsonify({"error": "Job or asset not found."}), 404
        return jsonify(updated)

    @app.route("/api/jobs/<job_id>/clusters/<cluster_id>/keep-best", methods=["POST"])
    def keep_best_in_cluster(job_id: str, cluster_id: str):
        def _mutate(result: dict) -> None:
            for it in result.get("items", []):
                if it.get("cluster_id") == cluster_id:
                    it["approved"] = it.get("cluster_winner_id") == it["id"]

        updated = manager.update_job_state(job_id, _mutate)
        if not updated:
            return jsonify({"error": "Job not found."}), 404
        return jsonify(updated)

    @app.route("/api/jobs/<job_id>/prompt-export")
    def prompt_export(job_id: str):
        job = manager.get_job(job_id)
        if not job or not job.get("result"):
            return jsonify({"error": "Job not ready."}), 404
        prompt_text = build_manual_chat_prompt(job["result"].get("items", []))
        return jsonify({"prompt": prompt_text})

    @app.route("/api/jobs/<job_id>/import-metadata-json", methods=["POST"])
    def import_metadata_json(job_id: str):
        payload = request.get_json(silent=True) or {}
        raw_text = payload.get("raw_json", "")
        if not raw_text:
            return jsonify({"error": "No JSON provided."}), 400
        try:
            mapping = parse_manual_json_import(raw_text)
        except Exception as exc:
            return jsonify({"error": f"Invalid JSON: {exc}"}), 400

        applied_count = 0

        def _mutate(result: dict) -> None:
            nonlocal applied_count
            for it in result.get("items", []):
                entry = mapping.get(it["filename"]) or mapping.get(it["orig_filename"])
                if not entry:
                    continue
                has_eps_ok = bool(it.get("eps") and it["eps"].get("success"))
                it["metadata"] = sanitize_asset_metadata(
                    entry,
                    filename=it["filename"],
                    is_vector_eps=has_eps_ok,
                )
                applied_count += 1

        updated = manager.update_job_state(job_id, _mutate)
        if not updated:
            return jsonify({"error": "Job not found."}), 404
        return jsonify({"applied": applied_count, "job": updated})

    def _archive_approved_items(job_id: str, result: dict, batch_label: str) -> int:
        count = 0
        for it in result.get("items", []):
            if not it.get("approved"):
                continue
            fp = it.get("fingerprint") or {}
            meta = it.get("metadata") or {}
            archive_db.upsert_asset(
                {
                    "filename": it["filename"],
                    "source_path": it["output_path"],
                    "media_type": it.get("media_type", "image"),
                    "sha256": fp.get("sha256") or archive_db.compute_sha256(Path(it["output_path"])),
                    "phash": fp.get("phash", ""),
                    "dhash": fp.get("dhash", ""),
                    "keyframe_phashes": fp.get("keyframe_phashes", []),
                    "title": meta.get("title_adobe", ""),
                    "keywords": ", ".join(meta.get("keywords", [])),
                    "batch_label": batch_label,
                    "status": "uploaded",
                    "quality_score": float((it.get("quality") or {}).get("score", 90.0)),
                }
            )
            count += 1

        def _mark(res: dict) -> None:
            res["archived_uploaded"] = True
            res["archived_batch_label"] = batch_label

        manager.update_job_state(job_id, _mark)
        return count

    @app.route("/api/jobs/<job_id>/mark-uploaded", methods=["POST"])
    def mark_job_uploaded(job_id: str):
        payload = request.get_json(silent=True) or {}
        batch_label = (payload.get("batch_label") or f"batch-{job_id}").strip()
        job = manager.get_job(job_id)
        if not job or not job.get("result"):
            return jsonify({"error": "Job not ready."}), 404

        count = _archive_approved_items(job_id, job["result"], batch_label)
        updated = manager.get_job(job_id)
        return jsonify({"saved": count, "archive": archive_db.get_archive_stats(), "job": updated})

    @app.route("/preview/<batch_id>/<kind>/<path:filename>")
    def preview_file(batch_id: str, kind: str, filename: str):
        sub_map = {"orig": "orig", "out": "out", "keyframes": "keyframes"}
        sub = sub_map.get(kind)
        if not sub:
            return jsonify({"error": "Invalid preview kind"}), 400
        target = (settings.storage_dir / batch_id / sub / Path(filename).name).resolve()
        root = (settings.storage_dir / batch_id).resolve()
        if not str(target).startswith(str(root)) or not target.exists():
            return jsonify({"error": "Preview file not found"}), 404
        return send_file(target)

    @app.route("/download/<batch_id>/<path:filename>")
    def download_single(batch_id: str, filename: str):
        safe_name = Path(filename).name
        out_path = settings.storage_dir / batch_id / "out" / safe_name
        eps_path = settings.storage_dir / batch_id / "eps" / safe_name
        target = out_path if out_path.exists() else eps_path
        if not target.exists():
            return jsonify({"error": "File not found"}), 404
        return send_file(target, as_attachment=True, download_name=safe_name)

    @app.route("/download-csv/<batch_id>/<platform>")
    def download_csv(batch_id: str, platform: str):
        job = manager.get_job(batch_id)
        if not job or not job.get("result"):
            return jsonify({"error": "Batch not found"}), 404
        csv_key = "adobe_csv" if platform == "adobe" else "vecteezy_csv"
        csv_path = job["result"].get(csv_key)
        if not csv_path or not Path(csv_path).exists():
            return jsonify({"error": f"{platform} CSV not generated"}), 404
        return send_file(csv_path, as_attachment=True, download_name=Path(csv_path).name, mimetype="text/csv")

    @app.route("/download-zip/<batch_id>")
    def download_zip(batch_id: str):
        job = manager.get_job(batch_id)
        if not job or not job.get("result"):
            return jsonify({"error": "Batch not found"}), 404
        result = job["result"]
        work_dir = Path(result["work_dir"])
        zip_path = work_dir / f"StockStudio_{batch_id}.zip"

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for it in result.get("items", []):
                if not it.get("approved", True):
                    continue
                p = Path(it["output_path"])
                if p.exists():
                    zf.write(p, arcname=p.name)
                eps_info = it.get("eps") or {}
                if eps_info.get("success") and eps_info.get("output_eps"):
                    ep = Path(eps_info["output_eps"])
                    if ep.exists():
                        zf.write(ep, arcname=ep.name)
            for key in ("adobe_csv", "vecteezy_csv"):
                cp = result.get(key)
                if cp and Path(cp).exists():
                    zf.write(cp, arcname=Path(cp).name)
            for wp in result.get("adobe_csv_waves") or []:
                wp_path = Path(wp)
                if wp_path.exists():
                    zf.write(wp_path, arcname=f"waves/{wp_path.name}")

        batch_label = result.get("archived_batch_label") or f"batch-{batch_id}"
        _archive_approved_items(batch_id, result, batch_label)

        return send_file(zip_path, as_attachment=True, download_name=zip_path.name)

    @app.route("/download-template/<platform>")
    def download_template(platform: str):
        if platform == "adobe":
            p = settings.templates_dir / "Sample_Adobe_Stock_CSV_upload.csv"
        elif platform == "vecteezy":
            p = settings.templates_dir / "Sample_Vecteezy_CSV_upload.csv"
        else:
            return jsonify({"error": "Unknown template"}), 404
        if not p.exists():
            return jsonify({"error": "Template file missing"}), 404
        return send_file(p, as_attachment=True, download_name=p.name, mimetype="text/csv")

    @app.route("/api/delete-batch/<batch_id>", methods=["POST"])
    def delete_batch(batch_id: str):
        target = (settings.storage_dir / batch_id).resolve()
        if str(target).startswith(str(settings.storage_dir.resolve())) and target.exists():
            shutil.rmtree(target, ignore_errors=True)
        return jsonify({"deleted": True})

    @app.route("/api/archive/stats")
    def archive_stats():
        return jsonify(archive_db.get_archive_stats())

    @app.route("/api/archive/import-folder", methods=["POST"])
    def archive_import_folder():
        payload = request.get_json(silent=True) or {}
        folder = (payload.get("folder_path") or "").strip()
        label = (payload.get("batch_label") or "").strip()
        if not folder:
            return jsonify({"error": "folder_path is required"}), 400
        try:
            res = archive_db.import_folder(Path(folder), batch_label=label or Path(folder).name)
            return jsonify(res)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    return app
