from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from .clip_encoder import CLIPFeatureEncoder
from .model import SubjectAGIQA, SubjectAGIQAOutput


class CLIPSubjectAGIQA(nn.Module):
    """End-to-end subject-level AGIQA model using CLIP encoders.

    Forward input:
        image:          [B, 3, H, W], already CLIP-preprocessed
        prompt_tokens:  [B, 77] CLIP tokens for the whole prompt
        subject_tokens: [B, K, 77] CLIP tokens for subject words/phrases

    Optional:
        subject_mask:   [B, K, N] mask weights mapped to CLIP patch tokens
        subject_valid:  [B, K] valid mask for padded subjects
    """

    def __init__(
        self,
        device: torch.device | str,
        clip_net: str = "ViT-B/32",
        hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_clip: bool = False,
        use_separate_patch_encoder: bool = False,
        temperature: float = 0.07,
        mask_mix: float = 1.0,
        confidence_weighted_mask: bool = False,
        boxcox_lambda: float = 0.5,
    ) -> None:
        super().__init__()
        self.clip_encoder = CLIPFeatureEncoder(
            device=device,
            clip_net=clip_net,
            freeze_clip=freeze_clip,
            use_separate_patch_encoder=use_separate_patch_encoder,
        )
        clip_dim = self.clip_encoder.output_dim
        self.scorer = SubjectAGIQA(
            image_dim=clip_dim,
            text_dim=clip_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            temperature=temperature,
            mask_mix=mask_mix,
            confidence_weighted_mask=confidence_weighted_mask,
            boxcox_lambda=boxcox_lambda,
        )

    def forward(
        self,
        image: Tensor,
        prompt_tokens: Tensor,
        subject_tokens: Tensor,
        subject_mask: Optional[Tensor] = None,
        subject_valid: Optional[Tensor] = None,
    ) -> SubjectAGIQAOutput:
        feats = self.clip_encoder(
            image=image,
            prompt_tokens=prompt_tokens,
            subject_tokens=subject_tokens,
        )
        return self.scorer(
            v_global=feats.v_global,
            v_patch=feats.v_patch,
            t_global=feats.t_global,
            t_subject=feats.t_subject,
            subject_mask=subject_mask,
            subject_valid=subject_valid,
        )

    def encode_features(
        self,
        image: Tensor,
        prompt_tokens: Tensor,
        subject_tokens: Tensor,
    ):
        return self.clip_encoder(image, prompt_tokens, subject_tokens)
