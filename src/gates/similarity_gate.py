"""Two-tier perceptual & semantic Similarity Gate (intra-batch clustering + SQLite archive checks)."""

from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np

from src.config import get_settings
from src.storage.archive_db import (
    compute_image_hashes,
    compute_sha256,
    compute_video_hashes,
    list_uploaded_assets,
)

try:
    import open_clip
    import torch
    from PIL import Image

    _HAS_CLIP_DEPS = True
except ImportError:
    open_clip = None
    torch = None
    _HAS_CLIP_DEPS = False

_CLIP_MODEL = None
_CLIP_PREPROCESS = None
_CLIP_DEVICE = "cpu"


def is_clip_ready() -> bool:
    return bool(get_settings().enable_clip and _HAS_CLIP_DEPS)


def _get_clip():
    global _CLIP_MODEL, _CLIP_PREPROCESS, _CLIP_DEVICE
    if not _HAS_CLIP_DEPS:
        return None, None, "cpu"
    if _CLIP_MODEL is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        model = model.to(device).eval()
        _CLIP_MODEL = model
        _CLIP_PREPROCESS = preprocess
        _CLIP_DEVICE = device
    return _CLIP_MODEL, _CLIP_PREPROCESS, _CLIP_DEVICE


def compute_clip_embedding(image_path: Path) -> np.ndarray | None:
    """Optionally compute normalized float32 CLIP embedding if ENABLE_CLIP=true and libs installed."""
    if not is_clip_ready():
        return None
    try:
        model, preprocess, device = _get_clip()
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            tensor = preprocess(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.encode_image(tensor)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)
    except Exception:
        return None


def _hash_distance(hex_a: str, hex_b: str) -> int | None:
    if not hex_a or not hex_b:
        return None
    try:
        return int(imagehash.hex_to_hash(hex_a) - imagehash.hex_to_hash(hex_b))
    except Exception:
        return None


def _pair_similarity(a: dict, b: dict) -> tuple[float, int]:
    """Return (combined_similarity 0..1, best_phash_distance)."""
    best_ph_dist = 64

    a_phs = a.get("keyframe_phashes") or ([a["phash"]] if a.get("phash") else [])
    b_phs = b.get("keyframe_phashes") or ([b["phash"]] if b.get("phash") else [])
    for ha in a_phs:
        for hb in b_phs:
            dist = _hash_distance(ha, hb)
            if dist is not None and dist < best_ph_dist:
                best_ph_dist = dist

    ph_sim = max(0.0, 1.0 - (best_ph_dist / 64.0))
    dh_dist = _hash_distance(a.get("dhash", ""), b.get("dhash", ""))
    dh_sim = max(0.0, 1.0 - ((dh_dist if dh_dist is not None else 64) / 64.0))

    combined = 0.65 * ph_sim + 0.35 * dh_sim

    emb_a = a.get("_clip_vec")
    emb_b = b.get("_clip_vec")
    if emb_a is not None and emb_b is not None:
        clip_cos = float(np.dot(emb_a, emb_b))
        combined = max(combined, 0.5 * combined + 0.5 * max(0.0, clip_cos))

    return round(combined, 4), best_ph_dist


def extract_asset_fingerprint(item: dict) -> dict:
    """Compute sha256, pHash, dHash, keyframe pHashes, and optional CLIP vector for one processed item."""
    out_path = Path(item["output_path"])
    media_type = item.get("media_type", "image")
    sha = compute_sha256(out_path)

    if media_type == "video":
        keyframes = [Path(p) for p in item.get("keyframes", []) if Path(p).exists()]
        if keyframes:
            kf_phs: list[str] = []
            primary_dh = ""
            for idx, kf in enumerate(keyframes):
                ph, dh = compute_image_hashes(kf)
                kf_phs.append(ph)
                if idx == 0:
                    primary_dh = dh
            mid_ph = kf_phs[len(kf_phs) // 2]
            rep_img = keyframes[len(keyframes) // 2]
        else:
            mid_ph, primary_dh, kf_phs = compute_video_hashes(out_path)
            rep_img = None
    else:
        mid_ph, primary_dh = compute_image_hashes(out_path)
        kf_phs = []
        rep_img = out_path

    clip_vec = compute_clip_embedding(rep_img) if rep_img else None
    return {
        "sha256": sha,
        "phash": mid_ph,
        "dhash": primary_dh,
        "keyframe_phashes": kf_phs,
        "clip_embedding": clip_vec.tobytes() if clip_vec is not None else None,
        "_clip_vec": clip_vec,
    }


def analyze_batch_similarity(
    items: list[dict],
    db_path: Path | None = None,
    phash_threshold: int | None = None,
    combined_threshold: float | None = None,
) -> dict:
    """Cluster visually similar assets inside the batch AND detect matches against uploaded SQLite archive.

    Mutates/enriches each item with:
      - `fingerprint`: {sha256, phash, dhash, keyframe_phashes}
      - `cluster_id`: str | None (when part of a similarity cluster of size >= 2)
      - `archive_matches`: list[dict]
      - `recommended_action`: 'keep' | 'skip_similar' | 'skip_archive_duplicate' | 'review_quality'
      - `approved`: bool (auto-initialized; user can override in UI)
    """
    settings = get_settings()
    ph_thresh = phash_threshold if phash_threshold is not None else settings.similarity_phash_threshold
    comb_thresh = combined_threshold if combined_threshold is not None else settings.similarity_combined_threshold

    fingerprints = []
    for item in items:
        fp = extract_asset_fingerprint(item)
        item["fingerprint"] = {
            "sha256": fp["sha256"],
            "phash": fp["phash"],
            "dhash": fp["dhash"],
            "keyframe_phashes": fp["keyframe_phashes"],
        }
        # Store runtime numpy vector separately from JSON-serializable item dict
        fingerprints.append(
            {
                "id": item["id"],
                "sha256": fp["sha256"],
                "phash": fp["phash"],
                "dhash": fp["dhash"],
                "keyframe_phashes": fp["keyframe_phashes"],
                "_clip_vec": fp["_clip_vec"],
            }
        )

    # 1. Check against persistent uploaded archive
    archived = list_uploaded_assets(db_path)
    for row in archived:
        blob = row.get("clip_embedding")
        row["_clip_vec"] = np.frombuffer(blob, dtype=np.float32) if blob else None

    for item, fp in zip(items, fingerprints):
        matches = []
        for arch in archived:
            if arch["sha256"] == fp["sha256"]:
                matches.append(
                    {
                        "filename": arch["filename"],
                        "batch_label": arch.get("batch_label") or "",
                        "similarity": 1.0,
                        "reason": "Exact SHA-256 duplicate of uploaded asset",
                    }
                )
                continue
            sim, dist = _pair_similarity(fp, arch)
            if dist <= ph_thresh or sim >= comb_thresh:
                matches.append(
                    {
                        "filename": arch["filename"],
                        "batch_label": arch.get("batch_label") or "",
                        "similarity": sim,
                        "phash_distance": dist,
                        "reason": f"Visual similarity {sim * 100:.0f}% (d={dist})",
                    }
                )
        matches.sort(key=lambda m: m["similarity"], reverse=True)
        item["archive_matches"] = matches[:5]

    # 2. Intra-batch connected-component clustering
    n = len(items)
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    pair_scores: dict[tuple[int, int], float] = {}

    for i in range(n):
        for j in range(i + 1, n):
            if fingerprints[i]["sha256"] == fingerprints[j]["sha256"]:
                sim, dist = 1.0, 0
            else:
                sim, dist = _pair_similarity(fingerprints[i], fingerprints[j])
            if dist <= ph_thresh or sim >= comb_thresh:
                adj[i].add(j)
                adj[j].add(i)
                pair_scores[(i, j)] = sim

    visited = set()
    clusters: list[dict] = []
    cluster_counter = 1

    for i in range(n):
        if i in visited:
            continue
        # BFS component
        comp = []
        queue = [i]
        visited.add(i)
        while queue:
            cur = queue.pop(0)
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        if len(comp) >= 2:
            cid = f"cluster-{cluster_counter}"
            cluster_counter += 1
            # Pick winner with highest quality score (tie-break by earlier upload)
            winner_idx = max(
                comp,
                key=lambda idx: (
                    0 if items[idx].get("quality", {}).get("status") == "FAIL" else 1,
                    float(items[idx].get("quality", {}).get("score", 0.0)),
                    -idx,
                ),
            )
            clusters.append(
                {
                    "cluster_id": cid,
                    "winner_id": items[winner_idx]["id"],
                    "member_ids": [items[idx]["id"] for idx in comp],
                    "member_filenames": [items[idx]["filename"] for idx in comp],
                    "max_similarity": max(
                        (
                            pair_scores.get((min(a, b), max(a, b)), 0.95)
                            for a in comp
                            for b in comp
                            if a != b
                        ),
                        default=1.0,
                    ),
                }
            )
            for idx in comp:
                items[idx]["cluster_id"] = cid
                items[idx]["cluster_winner_id"] = items[winner_idx]["id"]
        else:
            items[comp[0]]["cluster_id"] = None
            items[comp[0]]["cluster_winner_id"] = None

    # 3. Assign recommended_action and default approval state
    for item in items:
        q_status = item.get("quality", {}).get("status", "PASS")
        if item["archive_matches"]:
            item["recommended_action"] = "skip_archive_duplicate"
            item["approved"] = False
        elif item["cluster_id"] and item["cluster_winner_id"] != item["id"]:
            item["recommended_action"] = "skip_similar"
            item["approved"] = False
        elif q_status == "FAIL":
            item["recommended_action"] = "review_quality"
            item["approved"] = False
        else:
            item["recommended_action"] = "keep"
            item["approved"] = True

    return {
        "clip_enabled": is_clip_ready(),
        "clusters": clusters,
        "archive_duplicate_count": sum(1 for it in items if it["archive_matches"]),
        "similar_skipped_count": sum(1 for it in items if it["recommended_action"] == "skip_similar"),
    }
