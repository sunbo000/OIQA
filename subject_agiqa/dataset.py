from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset

from .subject_text import tokenize_prompts_and_subjects


ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


@dataclass
class SubjectAGIQASample:
    image: torch.Tensor
    prompt_tokens: torch.Tensor
    subject_tokens: torch.Tensor
    subject_valid: torch.Tensor
    negative_subject_tokens: torch.Tensor
    negative_subject_valid: torch.Tensor
    subject_mask: Optional[torch.Tensor]
    mos: torch.Tensor
    quality_target: torch.Tensor
    prompt: str
    subjects: list[str]
    image_path: str


class SubjectAGIQADataset(Dataset):
    """CSV dataset for CLIP subject-level AGIQA training.

    Supported CSV columns follow the CIANet splits in this workspace:

    AGIQA-3K:
        prompt, image_name, quality_score, mos_align

    AIGCIQA2023:
        prompt, image_name, Quality

    If a CSV contains a `subjects` column, split it with `|`, `;`, or `,`.
    Otherwise a lightweight prompt subject extractor is used.
    """

    def __init__(
        self,
        csv_file: str | os.PathLike[str],
        image_root: str | os.PathLike[str],
        preprocess: Callable,
        max_subjects: int = 8,
        dataset_name: Optional[str] = None,
        score_scale: Optional[float] = None,
        mask_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.csv_file = Path(csv_file)
        self.image_root = Path(image_root)
        self.preprocess = preprocess
        self.max_subjects = max_subjects
        self.dataset_name = dataset_name or infer_dataset_name(str(csv_file))
        self.score_scale = score_scale if score_scale is not None else default_score_scale(self.dataset_name)
        self.mask_dir = Path(mask_dir) if mask_dir is not None else None

        self.rows: list[dict[str, object]] = []
        with self.csv_file.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                prompt = get_first(row, ["prompt", "text", "caption"], "")
                image_name = get_first(row, ["image_name", "image", "name", "path", "img_name"])
                if image_name is None:
                    raise KeyError(f"Missing image column in {self.csv_file}")

                quality = get_float(row, ["quality_score", "Quality", "mos_quality", "mosz1"])
                if quality is None:
                    raise KeyError(f"Missing quality score column in {self.csv_file}")

                subjects = parse_subjects(get_first(row, ["subjects", "subject", "objects"], None))
                negative_subjects = parse_subjects(
                    get_first(row, ["negative_subjects", "negative_subject", "negative_objects"], None)
                )
                self.rows.append(
                    {
                        "prompt": str(prompt).strip().strip('"'),
                        "image_path": resolve_image_path(self.image_root, str(image_name)),
                        "quality": float(quality) * self.score_scale,
                        "subjects": subjects,
                        "negative_subjects": negative_subjects,
                    }
                )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SubjectAGIQASample:
        row = self.rows[index]
        image_path = str(row["image_path"])
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.preprocess(image)

        prompt = str(row["prompt"])
        subject_list = row["subjects"]
        negative_subject_list = row["negative_subjects"]
        tokens = tokenize_prompts_and_subjects(
            prompts=[prompt],
            subjects=[subject_list] if subject_list else None,
            max_subjects=self.max_subjects,
        )
        negative_tokens = tokenize_prompts_and_subjects(
            prompts=[prompt],
            subjects=[negative_subject_list] if negative_subject_list else [[]],
            max_subjects=self.max_subjects,
        )

        quality = torch.tensor(float(row["quality"]), dtype=torch.float32)

        return SubjectAGIQASample(
            image=image_tensor,
            prompt_tokens=tokens.prompt_tokens.squeeze(0),
            subject_tokens=tokens.subject_tokens.squeeze(0),
            subject_valid=tokens.subject_valid.squeeze(0),
            negative_subject_tokens=negative_tokens.subject_tokens.squeeze(0),
            negative_subject_valid=negative_tokens.subject_valid.squeeze(0),
            subject_mask=self._load_subject_mask(row),
            mos=quality,
            quality_target=quality,
            prompt=prompt,
            subjects=tokens.subjects[0],
            image_path=image_path,
        )

    def _load_subject_mask(self, row: dict[str, object]) -> Optional[torch.Tensor]:
        if self.mask_dir is None:
            return None
        mask_path = self.mask_dir / mask_cache_name(str(row["image_path"]))
        if not mask_path.exists():
            return None
        mask = torch.load(mask_path, map_location="cpu")
        if isinstance(mask, dict):
            mask = mask["subject_mask"]
        return mask.float()


def collate_subject_agiqa(batch: list[SubjectAGIQASample]) -> dict[str, object]:
    return {
        "image": torch.stack([item.image for item in batch], dim=0),
        "prompt_tokens": torch.stack([item.prompt_tokens for item in batch], dim=0),
        "subject_tokens": torch.stack([item.subject_tokens for item in batch], dim=0),
        "subject_valid": torch.stack([item.subject_valid for item in batch], dim=0),
        "negative_subject_tokens": torch.stack(
            [item.negative_subject_tokens for item in batch],
            dim=0,
        ),
        "negative_subject_valid": torch.stack(
            [item.negative_subject_valid for item in batch],
            dim=0,
        ),
        "subject_mask": collate_optional_masks([item.subject_mask for item in batch]),
        "mos": torch.stack([item.mos for item in batch], dim=0),
        "quality_target": torch.stack([item.quality_target for item in batch], dim=0),
        "prompt": [item.prompt for item in batch],
        "subjects": [item.subjects for item in batch],
        "image_path": [item.image_path for item in batch],
    }


def collate_optional_masks(masks: list[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    if any(mask is None for mask in masks):
        return None
    return torch.stack([mask for mask in masks if mask is not None], dim=0)


def get_first(row: dict[str, str], keys: list[str], default=None):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip() != "":
            return value
    return default


def get_float(row: dict[str, str], keys: list[str], default=None):
    value = get_first(row, keys, default)
    if value is None:
        return None
    return float(value)


def parse_subjects(value) -> Optional[list[str]]:
    if value is None or str(value).strip() == "":
        return None
    subjects = [item.strip() for item in re.split(r"[|;,]", str(value)) if item.strip()]
    return subjects or None


def infer_dataset_name(path: str) -> Optional[str]:
    lower = path.replace("\\", "/").lower()
    if "2023_cqupt" in lower or "aigciqa2023" in lower:
        return "AIGCIQA2023"
    if "3k_cqupt" in lower or "agiqa-3k" in lower or "agiqa3k" in lower:
        return "AGIQA3K"
    if "1k_cqupt" in lower or "agiqa-1k" in lower or "agiqa1k" in lower:
        return "AGIQA1K"
    return None


def default_score_scale(dataset_name: Optional[str]) -> float:
    # CIANet scales AIGCIQA2023 from [0, 1] to roughly [0, 5].
    if dataset_name == "AIGCIQA2023":
        return 5.0
    return 1.0


def resolve_image_path(image_root: Path, image_name: str) -> str:
    image_name = image_name.replace("\\", "/").lstrip("./")
    candidates = [
        image_root / image_name,
        image_root / Path(image_name).name,
        image_root / "all" / Path(image_name).name,
        image_root / "Image" / "allimg" / Path(image_name).name,
        image_root / "images" / "allimg" / Path(image_name).name,
    ]

    parts = image_name.split("/")
    if len(parts) >= 2:
        generator_offsets = {
            "controlnet": 0,
            "dalle": 400,
            "glide": 800,
            "lafite": 1200,
            "stable-diffusion": 1600,
            "unidiffuser": 2000,
        }
        match = re.match(r"(\d+)-(\d+)", Path(parts[-1]).stem)
        generator = parts[0].lower()
        if generator in generator_offsets and match is not None:
            prompt_idx = int(match.group(1))
            sample_idx = int(match.group(2)) - 1
            allimg_idx = generator_offsets[generator] + prompt_idx * 4 + sample_idx
            candidates.extend(
                [
                    image_root / f"{allimg_idx}.png",
                    image_root / "Image" / "allimg" / f"{allimg_idx}.png",
                    image_root / "images" / "allimg" / f"{allimg_idx}.png",
                ]
            )

    for candidate in candidates:
        if candidate.exists() and candidate.suffix.lower() in IMG_EXTENSIONS:
            return str(candidate)
    return str(candidates[0])


def mask_cache_name(image_path: str) -> str:
    safe = image_path.replace("\\", "/").strip("/").replace("/", "__")
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", safe)
    return f"{safe}.pt"
