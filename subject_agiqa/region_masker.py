from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from PIL import Image


@dataclass
class RegionMaskConfig:
    mode: str = "soft"
    patch_grid_size: int = 7
    owlvit_model: str = "google/owlvit-base-patch32"
    threshold: float = 0.08
    box_expand: float = 0.08
    device: str = "cpu"
    query_templates: bool = False
    score_weight_mask: bool = False


def build_region_masker(config: RegionMaskConfig):
    if config.mode == "soft":
        return None
    if config.mode == "owlvit":
        return OwlViTPatchMasker(config)
    raise ValueError(f"Unsupported region mode: {config.mode}")


class OwlViTPatchMasker:
    """Generate CLIP patch masks from OWL-ViT subject boxes.

    For each image and subject phrase, OWL-ViT predicts candidate boxes. The
    best box for each subject is rasterized to the CLIP ViT patch grid, yielding
    a `subject_mask` tensor with shape [B, K, N]. If a subject is not detected,
    its mask remains all zeros and `SubjectRegionPooler` falls back to soft
    patch attention for that subject.
    """

    def __init__(self, config: RegionMaskConfig) -> None:
        self.config = config
        self.grid_h = int(config.patch_grid_size)
        self.grid_w = int(config.patch_grid_size)
        self.cache: dict[tuple[str, tuple[str, ...]], torch.Tensor] = {}
        self.reset_stats()

        try:
            from transformers import OwlViTForObjectDetection, OwlViTProcessor
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "OWL-ViT region masks require `transformers`. Install it or use "
                "`--region-mode soft`."
            ) from exc

        self.device = torch.device(config.device)
        self.processor = OwlViTProcessor.from_pretrained(config.owlvit_model)
        self.model = OwlViTForObjectDetection.from_pretrained(config.owlvit_model)
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def __call__(
        self,
        image_paths: list[str],
        subjects: list[list[str]],
        subject_valid: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        batch_size, max_subjects = subject_valid.shape
        masks = torch.zeros(
            batch_size,
            max_subjects,
            self.grid_h * self.grid_w,
            dtype=torch.float32,
        )

        for batch_idx, image_path in enumerate(image_paths):
            row_subjects = list(subjects[batch_idx])
            valid_count = int(subject_valid[batch_idx].sum().item())
            row_subjects = row_subjects[:valid_count]
            if not row_subjects:
                continue

            row_mask = self._mask_one_image(image_path, row_subjects)
            masks[batch_idx, : row_mask.shape[0]] = row_mask[:max_subjects]
            self.total_subjects += len(row_subjects)
            self.detected_subjects += int((row_mask.sum(dim=1) > 0).sum().item())

        return masks.to(device=device, dtype=dtype)

    def reset_stats(self) -> None:
        self.total_subjects = 0
        self.detected_subjects = 0

    def stats(self) -> dict[str, float]:
        fallback = max(self.total_subjects - self.detected_subjects, 0)
        ratio = self.detected_subjects / max(self.total_subjects, 1)
        return {
            "region_total": float(self.total_subjects),
            "region_detected": float(self.detected_subjects),
            "region_fallback": float(fallback),
            "region_detect_ratio": float(ratio),
        }

    def _mask_one_image(self, image_path: str, subjects: list[str]) -> torch.Tensor:
        key = (image_path, tuple(subjects))
        cached = self.cache.get(key)
        if cached is not None:
            return cached.clone()

        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        queries, query_to_subject = build_subject_queries(
            subjects,
            use_templates=self.config.query_templates,
        )
        mask = torch.zeros(len(subjects), self.grid_h * self.grid_w, dtype=torch.float32)

        inputs = self.processor(text=[queries], images=image, return_tensors="pt")
        inputs = {name: value.to(self.device) for name, value in inputs.items()}
        outputs = self.model(**inputs)

        target_sizes = torch.tensor([[height, width]], device=self.device)
        if hasattr(self.processor, "post_process_object_detection"):
            result = self.processor.post_process_object_detection(
                outputs=outputs,
                target_sizes=target_sizes,
                threshold=self.config.threshold,
            )[0]
        else:
            result = self.processor.post_process(
                outputs=outputs,
                target_sizes=target_sizes,
            )[0]
            keep = result["scores"] >= self.config.threshold
            result = {name: value[keep] for name, value in result.items()}

        boxes = result["boxes"].detach().cpu()
        scores = result["scores"].detach().cpu()
        labels = result["labels"].detach().cpu()

        best_scores = torch.full((len(subjects),), -float("inf"), dtype=torch.float32)
        best_boxes: list[Optional[torch.Tensor]] = [None for _ in subjects]
        for box, score, label in zip(boxes, scores, labels):
            label_idx = int(label.item())
            if label_idx < 0 or label_idx >= len(query_to_subject):
                continue
            subject_idx = query_to_subject[label_idx]
            score_value = float(score.item())
            if score_value > float(best_scores[subject_idx].item()):
                best_scores[subject_idx] = score
                best_boxes[subject_idx] = box

        for subject_idx, box in enumerate(best_boxes):
            if box is None:
                continue
            patch_mask = box_to_patch_mask(
                box,
                image_width=width,
                image_height=height,
                grid_h=self.grid_h,
                grid_w=self.grid_w,
                expand=self.config.box_expand,
            )
            if self.config.score_weight_mask and torch.isfinite(best_scores[subject_idx]):
                patch_mask = patch_mask * best_scores[subject_idx].clamp(0.0, 1.0)
            mask[subject_idx] = patch_mask

        self.cache[key] = mask.clone()
        return mask


def normalize_query(subject: str) -> str:
    subject = str(subject).strip()
    if not subject:
        return "object"
    return subject


def build_subject_queries(
    subjects: list[str],
    use_templates: bool = False,
) -> tuple[list[str], list[int]]:
    queries: list[str] = []
    query_to_subject: list[int] = []
    for subject_idx, raw_subject in enumerate(subjects):
        subject = normalize_query(raw_subject)
        if use_templates:
            variants = [
                subject,
                f"a {subject}",
                f"a photo of a {subject}",
                f"the {subject}",
            ]
        else:
            variants = [subject]
        seen: set[str] = set()
        for variant in variants:
            query = " ".join(variant.split())
            if query in seen:
                continue
            seen.add(query)
            queries.append(query)
            query_to_subject.append(subject_idx)
    return queries, query_to_subject


def box_to_patch_mask(
    box: torch.Tensor,
    image_width: int,
    image_height: int,
    grid_h: int,
    grid_w: int,
    expand: float = 0.0,
) -> torch.Tensor:
    x1, y1, x2, y2 = [float(v) for v in box.tolist()]
    if expand > 0:
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        x1 -= bw * expand
        x2 += bw * expand
        y1 -= bh * expand
        y2 += bh * expand

    x1 = min(max(x1, 0.0), float(image_width))
    x2 = min(max(x2, 0.0), float(image_width))
    y1 = min(max(y1, 0.0), float(image_height))
    y2 = min(max(y2, 0.0), float(image_height))

    gx1 = int(torch.floor(torch.tensor(x1 / max(image_width, 1) * grid_w)).item())
    gx2 = int(torch.ceil(torch.tensor(x2 / max(image_width, 1) * grid_w)).item())
    gy1 = int(torch.floor(torch.tensor(y1 / max(image_height, 1) * grid_h)).item())
    gy2 = int(torch.ceil(torch.tensor(y2 / max(image_height, 1) * grid_h)).item())

    gx1 = min(max(gx1, 0), grid_w - 1)
    gy1 = min(max(gy1, 0), grid_h - 1)
    gx2 = min(max(gx2, gx1 + 1), grid_w)
    gy2 = min(max(gy2, gy1 + 1), grid_h)

    mask = torch.zeros(grid_h, grid_w, dtype=torch.float32)
    mask[gy1:gy2, gx1:gx2] = 1.0
    return mask.flatten()
