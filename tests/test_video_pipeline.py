"""Tests for Video Pipeline (ffprobe, 20Mbps CBR bt709 re-encode, 3-keyframe extraction)."""

from __future__ import annotations

from pathlib import Path

from src.engines.video_pipeline import is_ffmpeg_available, probe_video, process_video


def test_ffmpeg_available():
    assert is_ffmpeg_available()


def test_video_pipeline_optimizes_to_20mbps_cbr_bt709_and_keyframes(sample_mp4_1080p: Path, tmp_path: Path):
    out_video = tmp_path / "motion_opt.mp4"
    kf_dir = tmp_path / "keyframes"

    res = process_video(
        sample_mp4_1080p,
        out_video,
        mode="smart_optimize",
        target_bitrate_mbps=20,
        strip_audio=True,
        keyframe_dir=kf_dir,
    )

    assert Path(res["output_path"]).exists()
    assert res["final_w"] == 1920
    assert res["final_h"] == 1080
    assert res["fps"] == 30.0
    assert res["bitrate_mbps"] >= 15.0
    assert len(res["keyframes"]) == 3
    assert res["contact_sheet"] and Path(res["contact_sheet"]).exists()

    probed = probe_video(Path(res["output_path"]))
    assert probed["codec"] == "h264"
    assert probed["pix_fmt"] == "yuv420p"
    assert probed["color_space"] == "bt709"
    assert probed["has_audio"] is False
