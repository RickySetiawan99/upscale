"""CLI entrypoint `stock-studio` for serving the web UI, setting up upscayl-bin, importing archives, and batch processing."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from src.config import SUPPORTED_EXTENSIONS, get_settings
from src.pipeline import process_batch_files
from src.storage import archive_db


def _cmd_serve(args: argparse.Namespace) -> int:
    from src.web.app import create_app

    s = get_settings()
    app = create_app()
    host = args.host or s.host
    port = args.port or s.port
    print(f"Stock Studio running at http://{host}:{port}")
    app.run(host=host, port=port, debug=False)
    return 0


def _cmd_setup_engine(args: argparse.Namespace) -> int:
    from scripts.setup_upscayl_bin import install_binary, install_models

    binary = install_binary(force=args.force)
    models = install_models(force=args.force)
    print(f"Ready: {binary} | Models: {', '.join(models)}")
    return 0


def _cmd_import_archive(args: argparse.Namespace) -> int:
    res = archive_db.import_folder(Path(args.folder), batch_label=args.label or Path(args.folder).name)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_process(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out).resolve()
    if not in_dir.exists() or not in_dir.is_dir():
        print(f"Input directory not found: {in_dir}", file=sys.stderr)
        return 1

    inputs = [
        (p, p.name)
        for p in sorted(in_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not inputs:
        print(f"No supported assets found in {in_dir}", file=sys.stderr)
        return 1

    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    options = {
        "engine_mode": args.engine,
        "ncnn_model": args.model,
        "metadata_provider": args.provider,
        "include_vecteezy": not args.no_vecteezy,
        "generate_eps": args.eps,
        "upscale_sub_1080p": args.upscale_video,
    }
    res = process_batch_files(
        inputs,
        work_dir,
        options,
        progress_cb=lambda p: print(f"[{p['step']}] {p['message']}"),
    )

    approved_dir = out_dir / "approved"
    rejected_dir = out_dir / "rejected"
    approved_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    for it in res["items"]:
        dest_root = approved_dir if it.get("approved") else rejected_dir
        shutil.copy2(it["output_path"], dest_root / it["filename"])

    if res.get("adobe_csv"):
        shutil.copy2(res["adobe_csv"], approved_dir / "Adobe_Stock_Metadata.csv")
    if res.get("vecteezy_csv"):
        shutil.copy2(res["vecteezy_csv"], approved_dir / "Vecteezy_Metadata.csv")

    summary = {
        "total_processed": len(res["items"]),
        "approved": sum(1 for i in res["items"] if i.get("approved")),
        "skipped": sum(1 for i in res["items"] if not i.get("approved")),
        "clusters": res["similarity"]["clusters"],
        "archive_duplicates": res["similarity"]["archive_duplicate_count"],
        "approved_dir": str(approved_dir),
    }
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="stock-studio", description="Stock Studio CLI & Server")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start Stock Studio web UI")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.set_defaults(func=_cmd_serve)

    p_setup = sub.add_parser("setup-engine", help="Download macOS upscayl-bin & NCNN models")
    p_setup.add_argument("--force", action="store_true")
    p_setup.set_defaults(func=_cmd_setup_engine)

    p_imp = sub.add_parser("import-archive", help="Index uploaded assets folder into SQLite archive")
    p_imp.add_argument("folder", help="Folder containing uploaded JPG/PNG/MP4 assets")
    p_imp.add_argument("--label", default=None, help="Batch label for indexed assets")
    p_imp.set_defaults(func=_cmd_import_archive)

    p_proc = sub.add_parser("process", help="Batch-process a folder for Adobe Stock & Vecteezy")
    p_proc.add_argument("input_dir", help="Input folder containing JPG/PNG/MP4 assets")
    p_proc.add_argument("--out", required=True, help="Output folder")
    p_proc.add_argument("--engine", default="smart_ai", choices=["smart_ai", "force_ai", "classic", "optimize_only"])
    p_proc.add_argument("--model", default="upscayl-standard-4x")
    p_proc.add_argument("--provider", default="auto", choices=["auto", "offline", "ollama", "openai_compat", "gemini"])
    p_proc.add_argument("--no-vecteezy", action="store_true")
    p_proc.add_argument("--eps", action="store_true")
    p_proc.add_argument("--upscale-video", action="store_true")
    p_proc.set_defaults(func=_cmd_process)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
