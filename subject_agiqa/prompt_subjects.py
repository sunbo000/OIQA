from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional


COUNT_WORDS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "several",
    "many",
    "thousands",
    "2x2",
}

ATTRIBUTE_WORDS = {
    "a",
    "an",
    "the",
    "this",
    "that",
    "these",
    "those",
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "purple",
    "orange",
    "small",
    "large",
    "big",
    "tiny",
    "old",
    "young",
    "new",
    "bare",
    "cozy",
    "calm",
    "sunny",
    "bloody",
    "happy",
    "angry",
    "surprised",
    "sobbing",
    "colorful",
    "french",
    "metal",
    "wood",
    "wooden",
    "deep",
    "wide",
    "angle",
    "comic",
    "book",
    "oil",
    "ink",
    "wash",
    "pop",
    "art",
    "anime",
}

STOPWORDS = ATTRIBUTE_WORDS | COUNT_WORDS | {
    "and",
    "or",
    "with",
    "without",
    "no",
    "any",
    "has",
    "have",
    "having",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "of",
    "in",
    "on",
    "at",
    "to",
    "from",
    "by",
    "for",
    "into",
    "over",
    "under",
    "through",
    "above",
    "below",
    "behind",
    "front",
    "next",
    "left",
    "right",
    "side",
    "edge",
    "middle",
    "view",
    "photo",
    "picture",
    "painting",
    "drawing",
    "illustration",
    "cartoon",
    "portrait",
    "emoji",
    "set",
    "series",
    "word",
    "words",
    "says",
    "written",
    "depicting",
    "wearing",
    "walking",
    "driving",
    "playing",
    "jumping",
    "reading",
    "filled",
    "made",
    "looks",
    "like",
    "going",
    "sitting",
    "standing",
    "stands",
    "surrounding",
    "facing",
    "painted",
    "covered",
    "roiling",
    "exploding",
    "radiating",
    "detailed",
}

SINGULAR_OVERRIDES = {
    "children": "child",
    "people": "person",
    "kids": "kid",
    "macarons": "macaron",
    "motorcycles": "motorcycle",
    "apples": "apple",
    "peppers": "pepper",
    "boxes": "box",
    "pianos": "piano",
    "cones": "cone",
    "dogs": "dog",
    "cats": "cat",
    "boats": "boat",
    "vehicles": "vehicle",
    "students": "student",
    "cabinets": "cabinet",
    "appliances": "appliance",
    "clouds": "cloud",
    "stars": "star",
    "faces": "face",
}


def load_prompt_subject_map(path: str | Path | None) -> dict[str, dict[str, list[str]]]:
    if path is None:
        return {}
    map_path = Path(path)
    if not map_path.exists():
        return {}
    with map_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {
        normalize_prompt(prompt): {
            "subjects": list(value.get("subjects", [])),
            "negative_subjects": list(value.get("negative_subjects", [])),
        }
        for prompt, value in raw.items()
    }


def extract_prompt_subjects(
    prompt: str,
    max_subjects: int = 8,
    prompt_subject_map: Optional[dict[str, dict[str, list[str]]]] = None,
) -> tuple[list[str], list[str]]:
    if prompt_subject_map:
        mapped = prompt_subject_map.get(normalize_prompt(prompt))
        if mapped is not None:
            return (
                dedupe(mapped.get("subjects", []))[:max_subjects],
                dedupe(mapped.get("negative_subjects", []))[:max_subjects],
            )

    positive_text, negative_texts = split_negative_phrases(prompt)
    subjects = rule_extract_subjects(positive_text, max_subjects=max_subjects)
    negative_subjects: list[str] = []
    for text in negative_texts:
        negative_subjects.extend(rule_extract_subjects(text, max_subjects=max_subjects))
    return dedupe(subjects)[:max_subjects], dedupe(negative_subjects)[:max_subjects]


def split_negative_phrases(prompt: str) -> tuple[str, list[str]]:
    parts = re.split(r"\b(?:without|no)\b", prompt, flags=re.IGNORECASE)
    if len(parts) == 1:
        return prompt, []
    positive = parts[0]
    negatives = []
    for part in parts[1:]:
        first_sentence = re.split(r"[.;]", part, maxsplit=1)[0]
        negatives.append(first_sentence)
    return positive, negatives


def rule_extract_subjects(text: str, max_subjects: int = 8) -> list[str]:
    text = normalize_apostrophes(text.lower())
    text = re.sub(r"['\"“”‘’][^'\"“”‘’]+['\"“”‘’]", " ", text)
    text = text.replace("-", " ")
    words = re.findall(r"[a-z0-9]+(?:x[a-z0-9]+)?", text)
    subjects: list[str] = []

    for idx, word in enumerate(words):
        if word in STOPWORDS:
            continue
        if word.isdigit():
            continue
        if idx > 0 and words[idx - 1] in {"of", "for"}:
            # Keep "bowl of soup" as soup, and still allow actual object words later.
            pass
        candidate = singularize(word)
        if candidate and candidate not in STOPWORDS and candidate not in subjects:
            subjects.append(candidate)
        if len(subjects) >= max_subjects:
            break

    if not subjects:
        subjects = ["object"]
    return subjects


def singularize(word: str) -> str:
    if word in SINGULAR_OVERRIDES:
        return SINGULAR_OVERRIDES[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def normalize_prompt(prompt: str) -> str:
    prompt = normalize_apostrophes(prompt).strip().lower()
    prompt = re.sub(r"\s+", " ", prompt)
    return prompt


def normalize_apostrophes(text: str) -> str:
    return (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


def dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for item in items:
        item = str(item).strip().lower()
        if item and item not in out:
            out.append(item)
    return out
