"""Unified batch processing pipeline shared by Async Web Jobs and CLI."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Callable

from src.config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, get_settings
from src.engines import image_pipeline, vector_eps, video_pipeline
from src.filenames import normalize_adobe_filename
from src.gates.quality_gate import evaluate_asset_quality
from src.gates.similarity_gate import analyze_batch_similarity
from src.metadata.csv_exporter import write_adobe_stock_csv, write_adobe_stock_csv_waves, write_vecteezy_csv
from src.metadata.generator import generate_asset_metadata
from src.metadata.sanitizer import check_batch_metadata_similarity


def _sync_adobe_wave_csvs(items: list[dict], work_dir: Path, wave_size: int = 12) -> list[str]:
    """Generate wave CSV splits under work_dir/waves when approved count exceeds wave_size."""
    waves_dir = work_dir / "waves"
    approved_count = sum(1 for it in items if it.get("approved", True))
    if approved_count <= wave_size:
        if waves_dir.exists():
            shutil.rmtree(waves_dir, ignore_errors=True)
        return []
    paths = write_adobe_stock_csv_waves(items, waves_dir, wave_size=wave_size, approved_only=True)
    return [str(p) for p in paths]


def _extract_title_phrases(title: str) -> list[str]:
    words = [w.lower() for w in title.split() if len(w) > 2]
    phrases: list[str] = []
    if len(words) >= 3:
        phrases.append(" ".join(words[-3:]))
        phrases.append(" ".join(words[:3]))
    return phrases


def process_batch_files(
    input_files: list[tuple[Path, str]],
    work_dir: Path,
    options: dict | None = None,
    *,
    db_path: Path | None = None,
    progress_cb: Callable[[dict], None] | None = None,
) -> dict:
    """Process a batch of images/videos end-to-end (media -> quality -> similarity -> metadata -> CSVs)."""
    settings = get_settings()
    opts = options or {}

    engine_mode = opts.get("engine_mode", "smart_ai")
    ncnn_model = opts.get("ncnn_model", "upscayl-standard-4x")
    scale = float(opts.get("scale", 2.0))
    max_mp = float(opts.get("max_mp", settings.target_max_mp))
    output_format = opts.get("output_format", "auto")
    clean_alpha = bool(opts.get("clean_alpha", True))
    edge_smooth = opts.get("edge_smooth", "medium")
    denoise_level = opts.get("denoise_level", "low")
    sharpen_level = opts.get("sharpen_level", "low")
    generate_eps = bool(opts.get("generate_eps", False))
    vector_preset = opts.get("vector_preset", "logo_icon")

    video_mode = opts.get("video_mode", "smart_optimize")
    video_bitrate_mbps = int(opts.get("video_bitrate_mbps", settings.target_video_bitrate_mbps))
    strip_audio = bool(opts.get("strip_audio", True))
    upscale_sub_1080p = bool(opts.get("upscale_sub_1080p", False))

    generate_meta = bool(opts.get("generate_metadata", True))
    metadata_provider = opts.get("metadata_provider") or settings.metadata_provider
    include_vecteezy = bool(opts.get("include_vecteezy", True))

    out_dir = work_dir / "out"
    orig_dir = work_dir / "orig"
    kf_dir = work_dir / "keyframes"
    eps_dir = work_dir / "eps"
    out_dir.mkdir(parents=True, exist_ok=True)
    orig_dir.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    items: list[dict] = []
    failed: list[dict] = []
    total = len(input_files)

    def _emit(step: str, idx: int, msg: str) -> None:
        if progress_cb:
            progress_cb({"step": step, "current": idx, "total": total, "message": msg})

    for idx, (src_path, orig_name) in enumerate(input_files, start=1):
        ext = src_path.suffix.lower()
        asset_id = uuid.uuid4().hex[:8]
        _emit("processing_media", idx, f"Processing {orig_name} ({idx}/{total})")

        try:
            # Snapshot original copy cleanly inside orig_dir for Before/After UI preview
            safe_orig_name = f"{idx:02d}_{Path(orig_name).name}"
            orig_copy = orig_dir / safe_orig_name
            if src_path.resolve() != orig_copy.resolve():
                shutil.copy2(src_path, orig_copy)

            if ext in VIDEO_EXTENSIONS:
                target_name = normalize_adobe_filename(
                    orig_name,
                    ".mp4",
                    used_names,
                    max_len=settings.adobe_max_filename_len,
                )
                target_path = out_dir / target_name
                proc = video_pipeline.process_video(
                    orig_copy,
                    target_path,
                    mode=video_mode,
                    target_bitrate_mbps=video_bitrate_mbps,
                    strip_audio=strip_audio,
                    upscale_sub_1080p=upscale_sub_1080p,
                    ncnn_model=ncnn_model,
                    keyframe_dir=kf_dir,
                    progress_cb=lambda m: _emit("processing_media", idx, m),
                )
                eps_info = None
                visual_for_meta = Path(proc["contact_sheet"]) if proc.get("contact_sheet") else None
                preview_frame = (
                    Path(proc["keyframes"][len(proc["keyframes"]) // 2]).name
                    if proc.get("keyframes")
                    else None
                )
            elif ext in IMAGE_EXTENSIONS:
                preview_has_alpha = False
                if output_format == "auto":
                    from PIL import Image

                    with Image.open(orig_copy) as im:
                        preview_has_alpha = image_pipeline.image_has_transparency(im)
                    resolved_ext = ".png" if preview_has_alpha else ".jpg"
                elif output_format.lower() == "png":
                    resolved_ext = ".png"
                else:
                    resolved_ext = ".jpg"

                target_name = normalize_adobe_filename(
                    orig_name,
                    resolved_ext,
                    used_names,
                    max_len=settings.adobe_max_filename_len,
                )
                target_path = out_dir / target_name
                proc = image_pipeline.process_image(
                    orig_copy,
                    target_path,
                    engine_mode=engine_mode,
                    ncnn_model=ncnn_model,
                    scale=scale,
                    max_mp=max_mp,
                    output_format=output_format,
                    clean_alpha=clean_alpha,
                    edge_smooth=edge_smooth,
                    denoise_level=denoise_level,
                    sharpen_level=sharpen_level,
                )
                eps_info = None
                if generate_eps:
                    eps_dir.mkdir(parents=True, exist_ok=True)
                    eps_info = vector_eps.convert_to_eps(
                        proc["output_path"],
                        eps_dir / Path(proc["filename"]).stem,
                        preset=vector_preset,
                    )
                visual_for_meta = Path(proc["output_path"])
                preview_frame = proc["filename"]
            else:
                failed.append({"filename": orig_name, "error": f"Unsupported extension '{ext}'"})
                continue

            _emit("quality_gate", idx, f"Quality Gate: {proc['filename']}")
            quality = evaluate_asset_quality(Path(proc["output_path"]))
            # Merge any pipeline-level warnings into quality warnings cleanly
            for w in proc.get("warnings", []):
                if w not in quality["warnings"]:
                    quality["warnings"].append(w)

            item = {
                "id": asset_id,
                "orig_filename": orig_name,
                "orig_stored_name": safe_orig_name,
                "filename": proc["filename"],
                "output_path": proc["output_path"],
                "media_type": proc["media_type"],
                "format": proc["format"],
                "orig_w": proc["orig_w"],
                "orig_h": proc["orig_h"],
                "final_w": proc["final_w"],
                "final_h": proc["final_h"],
                "orig_mp": proc.get("orig_mp"),
                "final_mp": proc.get("final_mp"),
                "fps": proc.get("fps"),
                "duration": proc.get("duration"),
                "bitrate_mbps": proc.get("bitrate_mbps"),
                "upscaled": proc["upscaled"],
                "engine_used": proc["engine_used"],
                "has_alpha": proc["has_alpha"],
                "size_bytes": proc["size_bytes"],
                "keyframes": proc.get("keyframes", []),
                "contact_sheet": proc.get("contact_sheet"),
                "preview_frame": preview_frame,
                "eps": eps_info,
                "quality": quality,
                "_visual_for_meta": str(visual_for_meta) if visual_for_meta else None,
            }
            items.append(item)
        except Exception as exc:
            failed.append({"filename": orig_name, "error": str(exc)})

    if items:
        _emit("similarity_gate", total, "Checking batch & portfolio similarity...")
        sim_summary = analyze_batch_similarity(items, db_path=db_path)

        if generate_meta:
            used_title_phrases: list[str] = []
            for idx, it in enumerate(items, start=1):
                _emit("metadata", idx, f"Generating metadata for {it['filename']} ({idx}/{len(items)})")
                vpath = Path(it["_visual_for_meta"]) if it.get("_visual_for_meta") else Path(it["output_path"])
                has_eps_ok = bool(it.get("eps") and it["eps"].get("success"))
                meta = generate_asset_metadata(
                    vpath,
                    target_filename=it["filename"],
                    orig_filename=it["orig_filename"],
                    provider=metadata_provider,
                    is_video=(it["media_type"] == "video"),
                    has_alpha=bool(it["has_alpha"]),
                    has_eps=has_eps_ok,
                    avoid_title_phrases=used_title_phrases,
                )
                it["metadata"] = meta
                for ph in _extract_title_phrases(meta.get("title_adobe") or ""):
                    if ph not in used_title_phrases:
                        used_title_phrases.append(ph)
        else:
            for it in items:
                it["metadata"] = None

        meta_overlap_alerts = check_batch_metadata_similarity(items) if generate_meta else []
    else:
        sim_summary = {"clip_enabled": False, "clusters": [], "archive_duplicate_count": 0, "similar_skipped_count": 0}
        meta_overlap_alerts = []

    for it in items:
        it.pop("_visual_for_meta", None)

    adobe_csv = None
    adobe_csv_waves: list[str] = []
    vecteezy_csv = None
    if items and generate_meta:
        adobe_csv = str(write_adobe_stock_csv(items, work_dir / "Adobe_Stock_Metadata.csv", approved_only=True))
        adobe_csv_waves = _sync_adobe_wave_csvs(items, work_dir)
        if include_vecteezy:
            vecteezy_csv = str(write_vecteezy_csv(items, work_dir / "Vecteezy_Metadata.csv", approved_only=True))

    _emit("ready", total, "Batch ready for review & export")

    return {
        "work_dir": str(work_dir),
        "items": items,
        "failed": failed,
        "similarity": sim_summary,
        "metadata_overlap_alerts": meta_overlap_alerts,
        "adobe_csv": adobe_csv,
        "adobe_csv_waves": adobe_csv_waves,
        "vecteezy_csv": vecteezy_csv,
        "include_vecteezy": include_vecteezy,
        "archived_uploaded": False,
    }


def regenerate_batch_csvs(batch_data: dict) -> None:
    """Recompute overlap alerts and regenerate approved Adobe Stock / Vecteezy CSVs after inline edits."""
    work_dir = Path(batch_data["work_dir"])
    items = batch_data.get("items", [])
    if not items:
        return
    if any(it.get("metadata") for it in items):
        batch_data["metadata_overlap_alerts"] = check_batch_metadata_similarity(items)
        batch_data["adobe_csv"] = str(
            write_adobe_stock_csv(items, work_dir / "Adobe_Stock_Metadata.csv", approved_only=True)
        )
        batch_data["adobe_csv_waves"] = _sync_adobe_wave_csvs(items, work_dir)
        if batch_data.get("include_vecteezy", True):
            batch_data["vecteezy_csv"] = str(
                write_vecteezy_csv(items, work_dir / "Vecteezy_Metadata.csv", approved_only=True)
            )
