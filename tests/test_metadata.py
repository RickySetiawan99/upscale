"""Tests for Zero-API-Key Metadata Generator, Sanitizer, CSV Exporters & Filename Normalizer."""

from __future__ import annotations

import csv
from pathlib import Path

from src.filenames import normalize_adobe_filename
from src.metadata.csv_exporter import write_adobe_stock_csv, write_adobe_stock_csv_waves, write_vecteezy_csv
from src.metadata.generator import build_manual_chat_prompt, generate_asset_metadata, parse_manual_json_import
from src.metadata.sanitizer import check_batch_metadata_similarity, sanitize_asset_metadata


def test_normalize_adobe_filename_clamps_30_chars_and_dedups():
    used: set[str] = set()
    f1 = normalize_adobe_filename("01-very_long_winter_solstice_snowflake_scene_upscaled.png", ".jpg", used)
    f2 = normalize_adobe_filename("01-very_long_winter_solstice_snowflake_scene_upscaled.png", ".jpg", used)
    assert len(f1) <= 30
    assert len(f2) <= 30
    assert f1 != f2
    assert f1.endswith(".jpg")


def test_offline_metadata_works_with_zero_api_key(sample_small_rgba_png: Path, tmp_path: Path):
    meta = generate_asset_metadata(
        sample_small_rgba_png,
        target_filename="winter-gift-cutout.png",
        orig_filename="18_winter_gift_box_upscaled.png",
        provider="offline",
        has_alpha=True,
    )
    assert meta["source"] == "offline_local"
    assert "," not in meta["title_adobe"]
    assert 20 <= len(meta["keywords"]) <= 49
    assert "isolated" in meta["keywords"]
    assert "generative ai" not in meta["keywords"]
    assert "vector" not in meta["keywords"]

    items = [
        {"id": "1", "filename": "winter-gift-cutout.png", "approved": True, "metadata": meta},
        {"id": "2", "filename": "skipped-asset.jpg", "approved": False, "metadata": meta},
    ]
    adobe_csv = write_adobe_stock_csv(items, tmp_path / "Adobe_Stock_Metadata.csv", approved_only=True)
    vec_csv = write_vecteezy_csv(items, tmp_path / "Vecteezy_Metadata.csv", approved_only=True)

    with open(adobe_csv, encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["Filename", "Title", "Keywords", "Category", "Releases"]
    assert len(rows) == 2
    assert rows[1][0] == "winter-gift-cutout.png"

    with open(vec_csv, encoding="utf-8") as f:
        vrows = list(csv.reader(f))
    assert vrows[0] == ["Filename", "Title", "Description", "Keywords", "License", "Id"]
    assert len(vrows) == 2


def test_sanitizer_strips_forbidden_words_commas_and_checks_overlap():
    cleaned = sanitize_asset_metadata(
        {
            "title_adobe": "Neon Cyber City, Midjourney Generative AI Nike Style",
            "category_adobe_id": "99",
            "keywords": ["cyber", "midjourney", "generative ai", "nike", "vector", "stock", "neon", "city"],
        },
        filename="neon-city.jpg",
        is_vector_eps=False,
    )
    assert "," not in cleaned["title_adobe"]
    assert "midjourney" not in cleaned["title_adobe"].lower()
    assert cleaned["category_adobe_id"] == "8"
    assert cleaned["keywords"] == ["cyber", "neon", "city"]

    overlap = check_batch_metadata_similarity(
        [
            {"id": "1", "filename": "a.jpg", "metadata": cleaned},
            {"id": "2", "filename": "b.jpg", "metadata": cleaned},
        ]
    )
    assert len(overlap) == 1


def test_parse_manual_json_import():
    parsed = parse_manual_json_import(
        '```json\n[{"filename": "a.jpg", "title_adobe": "Snow Pine", "keywords": ["snow", "pine"]}]\n```'
    )
    assert "a.jpg" in parsed
    assert parsed["a.jpg"]["title_adobe"] == "Snow Pine"


def test_batch_template_pattern_and_keyword_tail_detection():
    common_tail = [f"generic{i}" for i in range(6)]
    items = [
        {
            "id": "1",
            "filename": "road-01.jpg",
            "metadata": {
                "title_adobe": "School Crossing Sign in Paper Cut Style",
                "keywords": ["crossing", "school", "child", "safety", *common_tail],
            },
        },
        {
            "id": "2",
            "filename": "road-02.jpg",
            "metadata": {
                "title_adobe": "Helmet Scooter Rider in Paper Cut Style",
                "keywords": ["helmet", "scooter", "rider", "traffic", *common_tail],
            },
        },
        {
            "id": "3",
            "filename": "road-03.jpg",
            "metadata": {
                "title_adobe": "Crosswalk Pedestrian Walk in Paper Cut Style",
                "keywords": ["crosswalk", "pedestrian", "walk", "street", *common_tail],
            },
        },
    ]
    alerts = check_batch_metadata_similarity(items)
    types = {a.get("type") for a in alerts}
    assert "template_title_suffix" in types
    assert "keyword_tail" in types


def test_offline_metadata_varies_titles_and_manual_prompt_rules(sample_small_rgba_png: Path):
    titles = set()
    for idx in range(1, 7):
        meta = generate_asset_metadata(
            sample_small_rgba_png,
            target_filename=f"road-safety-0{idx}.png",
            orig_filename=f"0{idx}_road_safety_helmet_cutout.png",
            provider="offline",
            has_alpha=True,
        )
        titles.add(meta["title_adobe"])
        assert 20 <= len(meta["keywords"]) <= 35

    assert len(titles) >= 3

    prompt = build_manual_chat_prompt(
        [{"filename": "road-01.jpg", "orig_filename": "01_road.jpg", "metadata": {"title_adobe": "Road Sign"}}]
    )
    assert "22-32" in prompt
    assert "NEVER reuse identical style suffixes" in prompt


def test_write_adobe_stock_csv_waves_splits_and_interleaves(tmp_path: Path):
    items = []
    for i in range(15):
        items.append(
            {
                "id": str(i),
                "filename": f"asset-{i:02d}.jpg",
                "approved": True,
                "metadata": {
                    "title_adobe": f"Category{(i % 3) + 1} Item {i}",
                    "keywords": ["alpha", "beta", "gamma"],
                    "category_adobe_id": str((i % 3) + 1),
                },
            }
        )
    items.append({"id": "99", "filename": "rejected.jpg", "approved": False, "metadata": {"title_adobe": "Skip"}})

    waves = write_adobe_stock_csv_waves(items, tmp_path / "waves", wave_size=6, approved_only=True)
    assert [w.name for w in waves] == [
        "Adobe_Stock_Wave_01.csv",
        "Adobe_Stock_Wave_02.csv",
        "Adobe_Stock_Wave_03.csv",
    ]
    counts = []
    for w in waves:
        with open(w, encoding="utf-8") as f:
            rows = list(csv.reader(f))
            assert rows[0] == ["Filename", "Title", "Keywords", "Category", "Releases"]
            counts.append(len(rows) - 1)
    assert counts == [6, 6, 3]
