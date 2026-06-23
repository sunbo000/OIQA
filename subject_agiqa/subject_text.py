from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

from .prompt_subjects import rule_extract_subjects

try:
    import clip
except ImportError as exc:  # pragma: no cover - depends on user environment
    clip = None
    _CLIP_IMPORT_ERROR = exc
else:
    _CLIP_IMPORT_ERROR = None


_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "with",
    "without",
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
    "near",
    "beside",
    "behind",
    "front",
    "background",
    "image",
    "photo",
    "picture",
    "painting",
    "drawing",
    "render",
    "scene",
    "style",
    "quality",
    "high",
    "low",
    "good",
    "bad",
    "beautiful",
}

_ADJECTIVES = {
    "red",
    "blue",
    "green",
    "yellow",
    "black",
    "white",
    "small",
    "large",
    "big",
    "tiny",
    "old",
    "young",
    "new",
    "wooden",
    "metal",
    "metallic",
    "glass",
    "cute",
    "beautiful",
    "realistic",
    "cartoon",
    "two",
    "three",
    "four",
    "five",
    "many",
}


@dataclass
class SubjectTokenBatch:
    prompt_tokens: torch.Tensor
    subject_tokens: torch.Tensor
    subject_valid: torch.Tensor
    subjects: list[list[str]]


def simple_extract_subjects(prompt: str, max_subjects: int = 8) -> list[str]:
    """Lightweight subject extractor used when no parser/LLM labels exist.

    For experiments, replace this with a stronger parser or dataset-provided
    subject phrases. This function intentionally prefers recall over precision.
    """

    return rule_extract_subjects(prompt, max_subjects=max_subjects)


def tokenize_prompts_and_subjects(
    prompts: Sequence[str],
    subjects: Sequence[Sequence[str]] | None = None,
    max_subjects: int = 8,
    device: torch.device | str | None = None,
) -> SubjectTokenBatch:
    if clip is None:
        raise ImportError(
            "The `clip` package is required for tokenization."
        ) from _CLIP_IMPORT_ERROR

    subject_lists = (
        [list(s) for s in subjects]
        if subjects is not None
        else [simple_extract_subjects(prompt, max_subjects=max_subjects) for prompt in prompts]
    )

    padded_subjects: list[list[str]] = []
    valid_rows: list[list[bool]] = []
    for row in subject_lists:
        row = list(row)[:max_subjects]
        valid = [True] * len(row)
        while len(row) < max_subjects:
            row.append("")
            valid.append(False)
        padded_subjects.append(row)
        valid_rows.append(valid)

    prompt_tokens = clip.tokenize(list(prompts), truncate=True)
    flat_subjects = [
        subject if subject else "empty"
        for row in padded_subjects
        for subject in row
    ]
    subject_tokens = clip.tokenize(flat_subjects, truncate=True)
    subject_tokens = subject_tokens.reshape(len(prompts), max_subjects, -1)
    subject_valid = torch.tensor(valid_rows, dtype=torch.bool)

    if device is not None:
        prompt_tokens = prompt_tokens.to(device)
        subject_tokens = subject_tokens.to(device)
        subject_valid = subject_valid.to(device)

    return SubjectTokenBatch(
        prompt_tokens=prompt_tokens,
        subject_tokens=subject_tokens,
        subject_valid=subject_valid,
        subjects=[row[: sum(valid)] for row, valid in zip(padded_subjects, valid_rows)],
    )


def normalize_subject_lists(subjects: Iterable[Iterable[str]]) -> list[list[str]]:
    return [[str(item).strip() for item in row if str(item).strip()] for row in subjects]
