from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .model import SubjectAGIQAOutput


@dataclass
class LossWeights:
    mos: float = 1.0
    quality: float = 0.0


class SubjectAGIQALoss(nn.Module):
    """Training objective for MOS plus optional auxiliary supervision."""

    def __init__(self, weights: LossWeights | None = None) -> None:
        super().__init__()
        self.weights = weights or LossWeights()

    def forward(
        self,
        pred: SubjectAGIQAOutput,
        mos: Tensor,
        quality_target: Optional[Tensor] = None,
        subject_labels: Optional[Tensor] = None,
        subject_valid: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        losses: dict[str, Tensor] = {}

        losses["mos"] = F.smooth_l1_loss(pred.final_score, mos)

        if quality_target is not None:
            losses["quality"] = F.smooth_l1_loss(pred.quality_score, quality_target)
        else:
            losses["quality"] = pred.final_score.new_zeros(())

        losses["total"] = (
            self.weights.mos * losses["mos"]
            + self.weights.quality * losses["quality"]
        )
        return losses
