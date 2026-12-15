"""Video & motion pipeline powered by ffprobe, ffmpeg 8 (H.264 20Mbps CBR bt709), and optional NCNN frame upscaler."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from PIL import Image

from src.config import (
    ADOBE_ALLOWED_VIDEO_CODECS,
    ADOBE_ALLOWED_VIDEO_FPS,
    ADOBE_MAX_VIDEO_DURATION,
    ADOBE_MIN_VIDEO_DURATION,
)
from src.engines import upscayl_ncnn


def is_ffmpeg_available() -> bool:
    return bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def nearest_standard_fps(fps: float) -> float:
    """Snap any frame rate to the closest Adobe Stock standard FPS."""
    if fps <= 0:
        return 30.0
    return min(ADOBE_ALLOWED_VIDEO_FPS, key=lambda std: abs(std - fps))


def probe_video(path: Path) -> dict:
    """Inspect video container and stream metadata with ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,bit_rate,duration,pix_fmt,color_space",
        "-show_entries",
        "format=duration,bit_rate,size",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path.name}: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    vstreams = [s for s in streams if s.get("codec_type") == "video"]
    if not vstreams:
        raise RuntimeError(f"No video stream found in {path.name}")

    astreams = [s for s in streams if s.get("codec_type") == "audio"]
    v = vstreams[0]
    fmt = data.get("format", {})

    r_fps = _parse_rate(v.get("r_frame_rate"))
    avg_fps = _parse_rate(v.get("avg_frame_rate")) or r_fps
    is_vfr = bool(r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) > 0.15)

    w = int(v.get("width") or 0)
    h = int(v.get("height") or 0)
    dur = float(v.get("duration") or fmt.get("duration") or 0.0)
    br = int(v.get("bit_rate") or fmt.get("bit_rate") or 0)
    size_bytes = int(fmt.get("size") or path.stat().st_size)

    return {
        "codec": (v.get("codec_name") or "").lower(),
        "width": w,
        "height": h,
        "r_fps": round(r_fps, 3),
        "avg_fps": round(avg_fps, 3),
        "is_vfr": is_vfr,
        "duration": round(dur, 3),
        "bit_rate": br,
        "bitrate_mbps": round(br / 1_000_000, 2) if br else 0.0,
        "pix_fmt": (v.get("pix_fmt") or "").lower(),
        "color_space": (v.get("color_space") or "").lower(),
        "has_audio": len(astreams) > 0,
        "size_bytes": size_bytes,
    }


def extract_keyframes(
    video_path: Path,
    out_dir: Path,
    fractions: tuple[float, ...] = (0.2, 0.5, 0.8),
) -> dict:
    """Extract representative PNG keyframes + 3-panel contact sheet JPEG for Vision/Similarity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe_video(video_path)
    duration = max(info["duration"], 1.0)
    stem = video_path.stem
    keyframes: list[Path] = []

    for idx, frac in enumerate(fractions, start=1):
        ts = min(max(0.05, duration * frac), max(0.05, duration - 0.1))
        kf_path = out_dir / f"{stem}_kf{idx}.png"
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{ts:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            str(kf_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode == 0 and kf_path.exists():
            keyframes.append(kf_path)

    # Fallback frame 0 if seek extraction failed on short clips
    if not keyframes:
        kf_path = out_dir / f"{stem}_kf1.png"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(video_path), "-frames:v", "1", str(kf_path)],
            capture_output=True,
            timeout=60,
        )
        if kf_path.exists():
            keyframes.append(kf_path)

    contact_sheet = out_dir / f"{stem}_contact.jpg"
    if keyframes:
        thumbs: list[Image.Image] = []
        target_h = 240
        for p in keyframes:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                ratio = target_h / float(max(1, rgb.height))
                thumbs.append(rgb.resize((max(1, int(rgb.width * ratio)), target_h), Image.Resampling.LANCZOS))

        total_w = sum(t.width for t in thumbs)
        sheet = Image.new("RGB", (total_w, target_h), (0, 0, 0))
        x = 0
        for t in thumbs:
            sheet.paste(t, (x, 0))
            x += t.width
        if total_w > 1152:
            scale = 1152 / float(total_w)
            sheet = sheet.resize((1152, max(1, int(target_h * scale))), Image.Resampling.LANCZOS)
        sheet.save(contact_sheet, format="JPEG", quality=90)

    return {
        "keyframes": [str(p) for p in keyframes],
        "contact_sheet": str(contact_sheet) if contact_sheet.exists() else None,
        "probe": info,
    }


def _needs_reencode(info: dict, strip_audio: bool, force_reencode: bool) -> bool:
    if force_reencode:
        return True
    if info["codec"] not in ADOBE_ALLOWED_VIDEO_CODECS:
        return True
    if info["is_vfr"]:
        return True
    if not any(abs(info["r_fps"] - std) <= 0.05 for std in ADOBE_ALLOWED_VIDEO_FPS):
        return True
    if info["pix_fmt"] not in ("yuv420p", "yuvj420p"):
        return True
    if info["bit_rate"] and info["bit_rate"] < 15_000_000:
        return True
    if strip_audio and info["has_audio"]:
        return True
    if info["color_space"] and info["color_space"] not in ("bt709", ""):
        return True
    return False


def _upscale_frames_sub_1080p(
    input_path: Path,
    output_path: Path,
    orig_w: int,
    orig_h: int,
    std_fps: float,
    bitrate_mbps: int,
    strip_audio: bool,
    ncnn_model: str,
    progress_cb: Callable[[str], None] | None = None,
) -> None:
    """Opt-in AI upscale for < 1080p videos via upscayl-bin frame folder + ffmpeg reassembly."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        frames_in = tmp_dir / "frames_in"
        frames_out = tmp_dir / "frames_out"
        frames_in.mkdir()
        frames_out.mkdir()

        if progress_cb:
            progress_cb("Extracting frames for <1080p AI upscale")
        extract_cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-fps_mode", "cfr", "-r", f"{std_fps}",
            str(frames_in / "frame_%06d.png"),
        ]
        res = subprocess.run(extract_cmd, capture_output=True, text=True, timeout=300)
        if res.returncode != 0:
            raise RuntimeError(f"Frame extraction failed: {res.stderr.strip()}")

        if progress_cb:
            progress_cb("Running upscayl-bin on extracted video frames")
        upscayl_ncnn.upscale_file(
            frames_in,
            frames_out,
            model=ncnn_model,
            scale=4,
            fmt="png",
            timeout=900,
        )

        # Target 1920x1080 or 1080x1920 cleanly (even dimensions)
        if orig_w >= orig_h:
            scale_filter = "scale=1920:-2:flags=lanczos,pad=1920:max(1080\\,ih):0:(oh-ih)/2:black"
        else:
            scale_filter = "scale=-2:1920:flags=lanczos,pad=max(1080\\,iw):1920:(ow-iw)/2:black"

        if progress_cb:
            progress_cb("Reassembling upscaled video at Adobe Stock 20Mbps CBR")
        reassemble_cmd = [
            "ffmpeg", "-y",
            "-framerate", f"{std_fps}",
            "-i", str(frames_out / "frame_%06d.png"),
            "-vf", scale_filter,
            "-c:v", "libx264",
            "-profile:v", "high",
            "-level:v", "4.2",
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-fps_mode", "cfr",
            "-r", f"{std_fps}",
            "-b:v", f"{bitrate_mbps}M",
            "-minrate", f"{bitrate_mbps}M",
            "-maxrate", f"{bitrate_mbps}M",
            "-bufsize", f"{bitrate_mbps * 2}M",
            "-movflags", "+faststart",
            "-an",
            str(output_path),
        ]
        res2 = subprocess.run(reassemble_cmd, capture_output=True, text=True, timeout=600)
        if res2.returncode != 0:
            raise RuntimeError(f"FFmpeg reassembly failed: {res2.stderr.strip()}")


def process_video(
    input_path: Path,
    output_path: Path,
    *,
    mode: str = "smart_optimize",
    target_bitrate_mbps: int = 20,
    strip_audio: bool = True,
    upscale_sub_1080p: bool = False,
    ncnn_model: str = upscayl_ncnn.DEFAULT_PHOTO_MODEL,
    keyframe_dir: Path | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """Optimize video for Adobe Stock (20Mbps CBR H.264 High L4.2 bt709) + extract keyframes."""
    if not is_ffmpeg_available():
        raise RuntimeError("ffmpeg/ffprobe not found in PATH")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_path = output_path.with_suffix(".mp4")
    info = probe_video(input_path)
    orig_w, orig_h = info["width"], info["height"]
    std_fps = nearest_standard_fps(info["avg_fps"] or info["r_fps"])
    warnings: list[str] = []

    if info["duration"] < ADOBE_MIN_VIDEO_DURATION or info["duration"] > ADOBE_MAX_VIDEO_DURATION:
        warnings.append(
            f"Video duration {info['duration']:.2f}s is outside Adobe Stock 5-60s range; not trimming automatically"
        )

    is_sub_1080p = min(orig_w, orig_h) < 1080 or max(orig_w, orig_h) < 1920
    engine_used = "ffmpeg:copy"

    if is_sub_1080p and upscale_sub_1080p and upscayl_ncnn.is_available():
        _upscale_frames_sub_1080p(
            input_path,
            final_path,
            orig_w,
            orig_h,
            std_fps,
            target_bitrate_mbps,
            strip_audio,
            ncnn_model,
            progress_cb=progress_cb,
        )
        engine_used = f"upscayl-video:{ncnn_model}"
    else:
        if is_sub_1080p and upscale_sub_1080p and not upscayl_ncnn.is_available():
            warnings.append("upscayl-bin unavailable for <1080p video upscale; optimizing with ffmpeg")

        force_reencode = mode == "force_reencode"
        if _needs_reencode(info, strip_audio=strip_audio, force_reencode=force_reencode):
            if progress_cb:
                progress_cb(f"Transcoding {input_path.name} to {target_bitrate_mbps}Mbps CBR H.264 bt709")
            cmd = [
                "ffmpeg", "-y",
                "-i", str(input_path),
                "-c:v", "libx264",
                "-profile:v", "high",
                "-level:v", "4.2",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-fps_mode", "cfr",
                "-r", f"{std_fps}",
                "-b:v", f"{target_bitrate_mbps}M",
                "-minrate", f"{target_bitrate_mbps}M",
                "-maxrate", f"{target_bitrate_mbps}M",
                "-bufsize", f"{target_bitrate_mbps * 2}M",
                "-movflags", "+faststart",
            ]
            if strip_audio:
                cmd.append("-an")
            else:
                cmd.extend(["-c:a", "aac", "-b:a", "192k"])
            cmd.append(str(final_path))
            engine_used = f"ffmpeg:cbr_{target_bitrate_mbps}m"
        else:
            if progress_cb:
                progress_cb(f"Stream-copying compliant video {input_path.name}")
            cmd = ["ffmpeg", "-y", "-i", str(input_path), "-c", "copy", "-movflags", "+faststart"]
            if strip_audio:
                cmd.append("-an")
            cmd.append(str(final_path))
            engine_used = "ffmpeg:remux"

        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {res.stderr.strip()}")

    final_info = probe_video(final_path)
    kf_dir = keyframe_dir or (final_path.parent / "_keyframes")
    kf_data = extract_keyframes(final_path, kf_dir)

    return {
        "media_type": "video",
        "output_path": str(final_path),
        "filename": final_path.name,
        "format": "mp4",
        "orig_w": orig_w,
        "orig_h": orig_h,
        "final_w": final_info["width"],
        "final_h": final_info["height"],
        "fps": final_info["r_fps"],
        "duration": final_info["duration"],
        "bitrate_mbps": final_info["bitrate_mbps"],
        "upscaled": engine_used.startswith("upscayl-video"),
        "engine_used": engine_used,
        "has_alpha": False,
        "size_bytes": final_path.stat().st_size,
        "keyframes": kf_data["keyframes"],
        "contact_sheet": kf_data["contact_sheet"],
        "probe": final_info,
        "warnings": warnings,
    }
