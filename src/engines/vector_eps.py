"""Optional Raster-to-EPS PostScript vector converter (vtracer + cairosvg/SVG fallback)."""

from __future__ import annotations

import os
from pathlib import Path
from PIL import Image

try:
    import vtracer
except ImportError:
    vtracer = None

try:
    import cairosvg
    _CAIRO_ERROR = ""
except (ImportError, OSError) as exc:
    cairosvg = None
    _CAIRO_ERROR = str(exc)


PRESETS = {
    "logo_icon": {
        "name": "Logo & Flat Icon",
        "desc": "Palet warna minimalis, garis tegas, anchor point sedikit, file EPS ringan",
        "filter_speckle": 10,
        "color_precision": 5,
        "layer_difference": 24,
        "corner_threshold": 60,
        "length_threshold": 4.0,
        "path_precision": 2,
    },
    "sticker_silhouette": {
        "name": "Sticker & Silhouette",
        "desc": "Kontur tebal, siluet rata, anti-gerigi, cocok untuk stiker & badge",
        "filter_speckle": 8,
        "color_precision": 6,
        "layer_difference": 20,
        "corner_threshold": 50,
        "length_threshold": 4.0,
        "path_precision": 2,
    },
    "illustration": {
        "name": "Detailed Illustration",
        "desc": "Detail bertingkat, shading kurva halus, palet warna seimbang",
        "filter_speckle": 4,
        "color_precision": 7,
        "layer_difference": 16,
        "corner_threshold": 60,
        "length_threshold": 3.5,
        "path_precision": 2,
    },
    "complex": {
        "name": "Complex Graphic / Scenery",
        "desc": "Spektrum warna kaya untuk grafis multi-layer",
        "filter_speckle": 2,
        "color_precision": 8,
        "layer_difference": 10,
        "corner_threshold": 70,
        "length_threshold": 3.0,
        "path_precision": 2,
    },
}


def is_vector_available() -> tuple[bool, str]:
    """Return availability status and human-readable reason."""
    if vtracer is None:
        return False, "vtracer not installed"
    if cairosvg is None:
        return False, f"cairosvg unavailable (install system cairo or uv sync --extra vector): {_CAIRO_ERROR}"
    return True, "EPS (vtracer + cairosvg) ready"


def convert_to_eps(
    input_path: str | Path,
    output_eps_path: str | Path,
    preset: str = "logo_icon",
    max_trace_dim: int = 1600,
) -> dict:
    """Convert raster image to PostScript EPS (or SVG fallback if cairosvg is absent)."""
    if vtracer is None:
        return {"success": False, "error": "vtracer is not installed"}

    p_config = PRESETS.get(preset, PRESETS["logo_icon"])
    out_eps = Path(output_eps_path).with_suffix(".eps")
    out_eps.parent.mkdir(parents=True, exist_ok=True)
    temp_svg = out_eps.with_suffix(".temp.svg")
    temp_trace_img: Path | None = None

    try:
        trace_source = str(input_path)
        with Image.open(input_path) as img:
            w, h = img.size
            if max(w, h) > max_trace_dim:
                scale_ratio = max_trace_dim / float(max(w, h))
                new_w = max(1, int(w * scale_ratio))
                new_h = max(1, int(h * scale_ratio))
                temp_trace_img = out_eps.with_suffix(".trace_tmp.png")
                img.resize((new_w, new_h), Image.Resampling.LANCZOS).save(temp_trace_img, format="PNG")
                trace_source = str(temp_trace_img)

        vtracer.convert_image_to_svg_py(
            trace_source,
            str(temp_svg),
            colormode="color",
            hierarchical="stacked",
            mode="spline",
            filter_speckle=p_config["filter_speckle"],
            color_precision=p_config["color_precision"],
            layer_difference=p_config["layer_difference"],
            corner_threshold=p_config["corner_threshold"],
            length_threshold=p_config["length_threshold"],
            max_iterations=10,
            splice_threshold=45,
            path_precision=p_config["path_precision"],
        )

        if cairosvg is None:
            svg_out = out_eps.with_suffix(".svg")
            temp_svg.replace(svg_out)
            return {
                "success": True,
                "output_eps": str(svg_out),
                "filename": svg_out.name,
                "preset": preset,
                "preset_name": p_config["name"],
                "format": "svg_fallback",
                "warning": f"cairosvg unavailable; exported SVG instead ({_CAIRO_ERROR})",
                "file_size": f"{os.path.getsize(svg_out) / 1024:.1f} KB",
            }

        cairosvg.svg2eps(url=str(temp_svg), write_to=str(out_eps))
        size_bytes = os.path.getsize(out_eps)
        size_mb = size_bytes / (1024 * 1024)
        return {
            "success": True,
            "output_eps": str(out_eps),
            "filename": out_eps.name,
            "preset": preset,
            "preset_name": p_config["name"],
            "format": "eps",
            "file_size": f"{size_mb:.2f} MB" if size_mb >= 0.01 else f"{size_bytes / 1024:.1f} KB",
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}
    finally:
        if temp_svg.exists():
            try:
                temp_svg.unlink()
            except OSError:
                pass
        if temp_trace_img and temp_trace_img.exists():
            try:
                temp_trace_img.unlink()
            except OSError:
                pass
