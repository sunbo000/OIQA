from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor, nn

try:
    import clip
except ImportError as exc:  # pragma: no cover - depends on user environment
    clip = None
    _CLIP_IMPORT_ERROR = exc
else:
    _CLIP_IMPORT_ERROR = None


@dataclass
class CLIPFeatureOutput:
    v_global: Tensor
    v_patch: Tensor
    t_global: Tensor
    t_subject: Tensor


class CLIPFeatureEncoder(nn.Module):
    """CLIP image/text encoder with ViT patch-token extraction.

    This follows the CLIP usage style in `../CIANet/model/model_modify.py` and
    the ViT patch extraction path in `../CIANet_improve/improve/model_patch_cross.py`.
    Patch tokens are only available for CLIP ViT backbones such as ViT-B/32 and
    ViT-B/16.
    """

    def __init__(
        self,
        device: torch.device | str,
        clip_net: str = "ViT-B/32",
        freeze_clip: bool = False,
        use_separate_patch_encoder: bool = False,
        force_float32: bool = True,
    ) -> None:
        super().__init__()
        if clip is None:
            raise ImportError(
                "The `clip` package is required. Install OpenAI CLIP before using "
                "CLIPFeatureEncoder."
            ) from _CLIP_IMPORT_ERROR

        self.device = torch.device(device)
        self.clip_net = clip_net
        self.clip_is_frozen = bool(freeze_clip)
        self.base, self.preprocess = clip.load(clip_net, device=self.device)
        self.patch_base = self.base
        if use_separate_patch_encoder:
            self.patch_base, _ = clip.load(clip_net, device=self.device)
        if force_float32:
            self.base.float()
            if self.patch_base is not self.base:
                self.patch_base.float()

        self.output_dim = int(self.base.text_projection.shape[1])
        self.input_resolution = int(getattr(self.base.visual, "input_resolution", 224))
        self.patch_size = infer_visual_patch_size(self.base.visual)
        self.patch_grid_size = (
            self.input_resolution // self.patch_size
            if self.patch_size is not None
            else None
        )
        self.logit_scale = self.base.logit_scale

        if freeze_clip:
            self.freeze()

    def freeze(self) -> None:
        for param in self.base.parameters():
            param.requires_grad = False
        if self.patch_base is not self.base:
            for param in self.patch_base.parameters():
                param.requires_grad = False
        self.clip_is_frozen = True

    def unfreeze(self) -> None:
        for param in self.base.parameters():
            param.requires_grad = True
        if self.patch_base is not self.base:
            for param in self.patch_base.parameters():
                param.requires_grad = True
        self.clip_is_frozen = False

    def unfreeze_text(self) -> None:
        for param in self.base.transformer.parameters():
            param.requires_grad = True
        self.base.positional_embedding.requires_grad = True
        self.base.text_projection.requires_grad = True
        self.base.token_embedding.weight.requires_grad = True
        self.base.ln_final.weight.requires_grad = True
        self.base.ln_final.bias.requires_grad = True
        self.clip_is_frozen = False

    def unfreeze_visual(self) -> None:
        for param in self.base.visual.parameters():
            param.requires_grad = True
        if self.patch_base is not self.base:
            for param in self.patch_base.visual.parameters():
                param.requires_grad = True
        self.clip_is_frozen = False

    def encode_image_global(self, image: Tensor) -> Tensor:
        with self._grad_context():
            feat = self.base.encode_image(image).to(torch.float32)
        return finite_tensor(feat)

    def encode_text_global(self, tokens: Tensor) -> Tensor:
        with self._grad_context():
            feat = self.base.encode_text(self._flatten_tokens(tokens)).to(torch.float32)
        return finite_tensor(feat)

    def encode_subject_text(self, subject_tokens: Tensor) -> Tensor:
        # subject_tokens: [B, K, 77] or [B*K, 77]
        batch_size = subject_tokens.shape[0]
        if subject_tokens.dim() == 3:
            num_subjects = subject_tokens.shape[1]
            tokens = subject_tokens.reshape(batch_size * num_subjects, subject_tokens.shape[-1])
            with self._grad_context():
                feats = self.base.encode_text(tokens).to(torch.float32)
            return finite_tensor(feats.reshape(batch_size, num_subjects, -1))
        if subject_tokens.dim() == 2:
            with self._grad_context():
                feats = self.base.encode_text(subject_tokens).to(torch.float32)
            return finite_tensor(feats)
        raise ValueError("subject_tokens must have shape [B, K, 77] or [B*K, 77].")

    def encode_image_patches(self, image: Tensor) -> Tensor:
        """Return projected CLIP ViT patch tokens with shape [B, N, C]."""

        with self._grad_context():
            patch_feats = self._encode_image_patches_impl(image)
        return finite_tensor(patch_feats)

    def _encode_image_patches_impl(self, image: Tensor) -> Tensor:
        visual = self.patch_base.visual
        required = ("conv1", "class_embedding", "positional_embedding", "ln_pre", "transformer")
        if not all(hasattr(visual, name) for name in required):
            raise NotImplementedError(
                "Patch feature extraction is implemented for CLIP ViT image encoders only. "
                f"Got clip_net={self.clip_net!r}."
            )

        x = image.type(visual.conv1.weight.dtype)
        x = visual.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1)
        x = x.permute(0, 2, 1)

        class_embedding = visual.class_embedding.to(x.dtype)
        class_embedding = class_embedding + torch.zeros(
            x.shape[0],
            1,
            x.shape[-1],
            dtype=x.dtype,
            device=x.device,
        )
        x = torch.cat([class_embedding, x], dim=1)
        x = x + visual.positional_embedding.to(x.dtype)
        x = visual.ln_pre(x)

        x = x.permute(1, 0, 2)
        x = visual.transformer(x)
        x = x.permute(1, 0, 2)

        patch_feats = visual.ln_post(x[:, 1:, :])
        if visual.proj is not None:
            patch_feats = patch_feats @ visual.proj
        return patch_feats.to(torch.float32)

    def forward(
        self,
        image: Tensor,
        prompt_tokens: Tensor,
        subject_tokens: Tensor,
    ) -> CLIPFeatureOutput:
        return CLIPFeatureOutput(
            v_global=self.encode_image_global(image),
            v_patch=self.encode_image_patches(image),
            t_global=self.encode_text_global(prompt_tokens),
            t_subject=self.encode_subject_text(subject_tokens),
        )

    @staticmethod
    def _flatten_tokens(tokens: Tensor) -> Tensor:
        if tokens.dim() == 3 and tokens.shape[1] == 1:
            return tokens[:, 0, :]
        if tokens.dim() == 2:
            return tokens
        raise ValueError("prompt_tokens must have shape [B, 77] or [B, 1, 77].")

    def _grad_context(self):
        return torch.no_grad() if self.clip_is_frozen else nullcontext()


def finite_tensor(x: Tensor, limit: float = 1e4) -> Tensor:
    x = torch.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit)
    return x.clamp(min=-limit, max=limit)


def infer_visual_patch_size(visual) -> int | None:
    conv1 = getattr(visual, "conv1", None)
    if conv1 is None:
        return None
    kernel_size = getattr(conv1, "kernel_size", None)
    if isinstance(kernel_size, tuple):
        return int(kernel_size[0])
    if kernel_size is not None:
        return int(kernel_size)
    return None
