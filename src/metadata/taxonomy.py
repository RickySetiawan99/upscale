"""Adobe Stock official 21 categories, theme enrichment, and forbidden/spam wordlists."""

from __future__ import annotations

import re

ADOBE_CATEGORIES: dict[str, str] = {
    "1": "Animals",
    "2": "Buildings and Architecture",
    "3": "Business",
    "4": "Drinks",
    "5": "The Environment",
    "6": "States of Mind",
    "7": "Food",
    "8": "Graphic Resources",
    "9": "Hobbies and Leisure",
    "10": "Industry",
    "11": "Landscape",
    "12": "Lifestyle",
    "13": "People",
    "14": "Plants and Flowers",
    "15": "Culture and Religion",
    "16": "Science",
    "17": "Social Issues",
    "18": "Sports",
    "19": "Technology",
    "20": "Transport",
    "21": "Travel",
}

FORBIDDEN_AI_PATTERNS = [
    re.compile(r"\bgenerative\s+ai\b", re.IGNORECASE),
    re.compile(r"\bai[\s-]+generated\b", re.IGNORECASE),
    re.compile(r"\bmidjourney\b", re.IGNORECASE),
    re.compile(r"\bdall-?e\b", re.IGNORECASE),
    re.compile(r"\bstable\s+diffusion\b", re.IGNORECASE),
    re.compile(r"\bfirefly\b", re.IGNORECASE),
    re.compile(r"\bflux\b", re.IGNORECASE),
]

FORBIDDEN_BRAND_WORDS = {
    "adobe",
    "shutterstock",
    "istock",
    "getty",
    "vecteezy",
    "nike",
    "adidas",
    "apple",
    "iphone",
    "macbook",
    "samsung",
    "disney",
    "coca-cola",
    "pepsi",
    "starbucks",
    "google",
    "microsoft",
}

SPAM_GENERIC_WORDS = {
    "stock",
    "stock photo",
    "stock video",
    "royalty free",
    "high quality",
    "high resolution",
    "uhd",
    "hd",
    "best",
    "download",
    "wallpaper",
    "free",
}

# Topic enrichment table mapping token patterns -> (category_id, theme_keywords)
TOPIC_RULES: list[tuple[set[str], str, list[str]]] = [
    (
        {"winter", "solstice", "snow", "frost", "ice", "december", "cold", "nordic", "arctic"},
        "11",
        ["winter", "snow", "frost", "cold", "season", "december", "nature", "scenic", "ice", "serene"],
    ),
    (
        {"christmas", "holiday", "xmas", "festive", "gift", "santa", "ornament", "tree", "retail", "sale", "shopping"},
        "8",
        ["holiday", "festive", "celebration", "seasonal", "promotion", "commerce", "gift", "ornament", "sale", "winter"],
    ),
    (
        {"business", "office", "finance", "chart", "corporate", "meeting", "work", "startup", "team"},
        "3",
        ["business", "corporate", "office", "finance", "strategy", "growth", "professional", "modern", "workplace"],
    ),
    (
        {"tech", "technology", "ai", "cyber", "circuit", "data", "digital", "network", "neon", "futuristic", "robot"},
        "19",
        ["technology", "digital", "futuristic", "innovation", "cyber", "network", "data", "modern", "concept"],
    ),
    (
        {"food", "dish", "meal", "bakery", "cake", "bread", "fruit", "vegetable", "salad", "cooking", "kitchen"},
        "7",
        ["food", "fresh", "gourmet", "culinary", "delicious", "ingredient", "nutrition", "kitchen", "healthy"],
    ),
    (
        {"coffee", "tea", "drink", "beverage", "juice", "latte", "espresso", "cocktail", "smoothie"},
        "4",
        ["drink", "beverage", "refreshing", "glass", "cafe", "morning", "liquid", "tasty"],
    ),
    (
        {"flower", "floral", "leaf", "leaves", "botanical", "plant", "garden", "rose", "tree", "forest"},
        "14",
        ["botanical", "plant", "nature", "floral", "organic", "fresh", "bloom", "eco", "garden"],
    ),
    (
        {"cat", "dog", "bird", "animal", "pet", "wildlife", "fish", "butterfly", "lion"},
        "1",
        ["animal", "wildlife", "creature", "nature", "fauna", "portrait", "outdoor"],
    ),
    (
        {"building", "city", "urban", "architecture", "house", "home", "interior", "tower", "bridge", "street"},
        "2",
        ["architecture", "building", "urban", "exterior", "structure", "modern", "cityscape", "design"],
    ),
    (
        {"abstract", "motion", "wave", "particle", "gradient", "glow", "pattern", "texture", "minimalist", "background"},
        "8",
        ["abstract", "background", "pattern", "texture", "graphic", "modern", "backdrop", "creative", "minimal"],
    ),
    (
        {"icon", "badge", "sticker", "cutout", "isolated", "element", "graphic", "symbol", "frame"},
        "8",
        ["graphic element", "design element", "isolated", "cutout", "object", "single object", "creative"],
    ),
    (
        {"car", "train", "plane", "ship", "vehicle", "road", "highway", "transport", "truck"},
        "20",
        ["transport", "transportation", "vehicle", "travel", "journey", "speed", "logistic", "route"],
    ),
    (
        {"travel", "beach", "island", "vacation", "tourism", "mountain", "sunset", "sunrise"},
        "21",
        ["travel", "destination", "vacation", "scenic", "adventure", "tourism", "explore", "landscape"],
    ),
]
