from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass
class SubjectAGIQAOutput:
    """Predictions and interpretable intermediate scores.

    Shapes:
        quality_score: [B]
        final_score: [B]
        semantic_score: [B]
        magnitude_score: [B]
        consistency_score: [B]
        fusion_weights: [B, 3]
        global_magnitude: [B]
        subject_magnitude: [B, K]
        subject_quality: [B, K]
        subject_attention: [B, K, N]
        consistency_attention: [B, N]
    """

    quality_score: Tensor
    final_score: Tensor
    semantic_score: Tensor
    magnitude_score: Tensor
    consistency_score: Tensor
    fusion_weights: Tensor
    global_magnitude: Tensor
    subject_magnitude: Tensor
    subject_quality: Tensor
    subject_attention: Tensor
    consistency_attention: Tensor
    expert_weights: Tensor
    topk_indices: Tensor
    consistency_expert_weights: Tensor
    consistency_topk_indices: Tensor


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        activation: type[nn.Module] = nn.GELU,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            activation(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return finite_tensor(self.net(finite_tensor(x)))


class AttentionPool(nn.Module):
    """Pool valid subject tokens into one image-level descriptor."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: Tensor, valid: Optional[Tensor] = None) -> Tensor:
        # x: [B, K, D], valid: [B, K]
        logits = self.score(x).squeeze(-1)
        if valid is not None:
            logits = logits.masked_fill(~valid.bool(), torch.finfo(logits.dtype).min)

        all_invalid = torch.isneginf(logits).all(dim=1, keepdim=True)
        logits = logits.masked_fill(all_invalid, 0.0)
        weights = torch.softmax(logits, dim=1)
        weights = finite_tensor(weights, limit=1.0)

        if valid is not None:
            weights = weights * valid.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)

        return torch.einsum("bk,bkd->bd", weights, x)


class TopKExpertRegressor(nn.Module):
    """Mixture-of-experts regressor using top-k experts per sample.

    Here it is configured as 4 experts and top-3 routing for the final quality
    score regression.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_experts: int = 4,
        top_k: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if top_k > num_experts:
            raise ValueError("top_k must be less than or equal to num_experts.")
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, num_experts),
        )
        self.experts = nn.ModuleList(
            [MLP(in_dim, hidden_dim, 1, dropout) for _ in range(num_experts)]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x = finite_tensor(x)
        gate_logits = finite_tensor(self.gate(x))
        top_values, top_indices = torch.topk(gate_logits, self.top_k, dim=-1)
        top_weights = torch.softmax(top_values, dim=-1)
        top_weights = finite_tensor(top_weights, limit=1.0)

        expert_outputs = torch.cat([expert(x) for expert in self.experts], dim=-1)
        selected_outputs = expert_outputs.gather(dim=-1, index=top_indices)
        score = (selected_outputs * top_weights).sum(dim=-1)
        return finite_tensor(score), top_weights, top_indices, expert_outputs


class CLIPMagnitudeCue(nn.Module):
    """Magnitude-aware CLIP cue from MA-CLIP.

    It keeps the activation strength discarded by cosine normalization:
    abs(feature) -> std normalization -> Box-Cox transform -> mean.
    """

    def __init__(self, boxcox_lambda: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.boxcox_lambda = float(boxcox_lambda)
        self.eps = float(eps)

    def forward(self, feat: Tensor) -> Tensor:
        # feat: [..., D], returns [...]
        feat_abs = finite_tensor(feat).abs()
        feat_std = feat_abs.std(dim=-1, keepdim=True, unbiased=False).clamp_min(self.eps)
        normalized = (feat_abs / feat_std).clamp_min(self.eps)
        if abs(self.boxcox_lambda) < 1e-8:
            transformed = torch.log(normalized)
        else:
            transformed = (normalized.pow(self.boxcox_lambda) - 1.0) / self.boxcox_lambda
        return finite_tensor(transformed.mean(dim=-1))


class AdaptiveScoreFusion(nn.Module):
    """Adaptive fusion for quality, magnitude, and semantic consistency scores."""

    def __init__(
        self,
        num_scores: int = 3,
        hidden_dim: int = 16,
        dropout: float = 0.1,
        priors: tuple[float, ...] = (1.0, 0.6, 0.8),
    ) -> None:
        super().__init__()
        if len(priors) != num_scores:
            raise ValueError("priors length must match num_scores.")
        self.priors = nn.Parameter(torch.tensor(priors, dtype=torch.float32))
        self.weight_net = nn.Sequential(
            nn.LayerNorm(num_scores),
            nn.Linear(num_scores, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_scores),
        )

    def forward(self, scores: Tensor) -> tuple[Tensor, Tensor]:
        scores = finite_tensor(scores, limit=5.0)
        logits = self.priors.to(scores.device, scores.dtype) + self.weight_net(scores / 5.0)
        fusion_weights = torch.softmax(logits, dim=-1)
        final_score = (fusion_weights * scores).sum(dim=-1)
        return finite_tensor(final_score, limit=5.0), finite_tensor(fusion_weights, limit=1.0)


class SubjectRegionPooler(nn.Module):
    """Convert patch tokens into subject-region features.

    Preferred mode:
        pass `subject_mask` from GroundingDINO/SAM/OWL-ViT, already mapped to the
        patch grid, with shape [B, K, N].

    Fallback mode:
        use subject-conditioned soft attention between patch tokens and subject
        text embeddings, avoiding brittle fixed-patch selection.
    """

    def __init__(
        self,
        dim: int,
        temperature: float = 0.07,
        mask_mix: float = 1.0,
        confidence_weighted_mask: bool = False,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.mask_mix = min(max(float(mask_mix), 0.0), 1.0)
        self.confidence_weighted_mask = bool(confidence_weighted_mask)

    def forward(
        self,
        patch_feat: Tensor,
        subject_text_feat: Tensor,
        subject_mask: Optional[Tensor] = None,
        subject_valid: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        # patch_feat: [B, N, D], subject_text_feat: [B, K, D]
        patch_feat = finite_tensor(patch_feat)
        subject_text_feat = finite_tensor(subject_text_feat)
        patch_norm = F.normalize(patch_feat, dim=-1, eps=1e-6)
        text_norm = F.normalize(subject_text_feat, dim=-1, eps=1e-6)
        logits = torch.einsum("bnd,bkd->bkn", patch_norm, text_norm)
        soft_attn = torch.softmax(logits / self.temperature, dim=-1)
        soft_attn = finite_tensor(soft_attn, limit=1.0)

        if subject_mask is not None:
            attn = subject_mask.float().clamp_min(0.0)
            mask_sum = attn.sum(dim=-1, keepdim=True)
            mask_attn = attn / mask_sum.clamp_min(1e-6)
            mix = self.mask_mix
            if self.confidence_weighted_mask:
                mask_confidence = attn.amax(dim=-1, keepdim=True).clamp(0.0, 1.0)
                mix = mix * mask_confidence
            mixed_attn = mix * mask_attn + (1.0 - mix) * soft_attn
            # If grounding misses a subject, fall back to subject-conditioned
            # soft attention for that subject instead of pooling zeros.
            attn = torch.where(mask_sum > 0, mixed_attn, soft_attn)
        else:
            attn = soft_attn
        attn = finite_tensor(attn, limit=1.0)

        if subject_valid is not None:
            attn = attn * subject_valid.float().unsqueeze(-1)

        subject_feat = torch.einsum("bkn,bnd->bkd", attn, patch_feat)
        return finite_tensor(subject_feat), attn


class PromptImageConsistencyModule(nn.Module):
    """Prompt-query semantic consistency module with global and patch branches."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.1,
        temperature: float = 0.07,
        num_experts: int = 4,
        top_k: int = 3,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.prompt_norm = nn.LayerNorm(hidden_dim)
        self.global_norm = nn.LayerNorm(hidden_dim)
        self.patch_norm = nn.LayerNorm(hidden_dim)
        self.global_q = nn.Linear(hidden_dim, hidden_dim)
        self.global_k = nn.Linear(hidden_dim, hidden_dim)
        self.global_v = nn.Linear(hidden_dim, hidden_dim)
        self.patch_q = nn.Linear(hidden_dim, hidden_dim)
        self.patch_k = nn.Linear(hidden_dim, hidden_dim)
        self.patch_v = nn.Linear(hidden_dim, hidden_dim)
        self.global_branch = MLP(hidden_dim * 4, hidden_dim, hidden_dim, dropout)
        self.patch_branch = MLP(hidden_dim * 4, hidden_dim, hidden_dim, dropout)
        self.branch_fusion = MLP(hidden_dim * 2, hidden_dim, hidden_dim, dropout)
        self.regressor = TopKExpertRegressor(
            hidden_dim,
            hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
        )

    def forward(
        self,
        prompt_feat: Tensor,
        global_feat: Tensor,
        patch_feat: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        prompt_feat = finite_tensor(self.prompt_norm(prompt_feat))
        global_feat = finite_tensor(self.global_norm(global_feat))
        patch_feat = finite_tensor(self.patch_norm(patch_feat))

        global_attended = self._global_cross_attention(prompt_feat, global_feat)
        patch_attended, patch_attention = self._patch_cross_attention(prompt_feat, patch_feat)

        global_branch_feat = self._pair_branch(self.global_branch, prompt_feat, global_attended)
        patch_branch_feat = self._pair_branch(self.patch_branch, prompt_feat, patch_attended)
        consistency_feat = self.branch_fusion(
            torch.cat([global_branch_feat, patch_branch_feat], dim=-1)
        )
        score, expert_weights, topk_indices, _ = self.regressor(consistency_feat)
        return (
            finite_tensor(score),
            finite_tensor(patch_attention, limit=1.0),
            finite_tensor(global_branch_feat),
            finite_tensor(patch_branch_feat),
            expert_weights,
            topk_indices,
        )

    def _global_cross_attention(self, prompt_feat: Tensor, global_feat: Tensor) -> Tensor:
        q = F.normalize(self.global_q(prompt_feat), dim=-1, eps=1e-6)
        k = F.normalize(self.global_k(global_feat), dim=-1, eps=1e-6)
        v = finite_tensor(self.global_v(global_feat))
        logit = (q * k).sum(dim=-1, keepdim=True) / self.temperature
        gate = torch.sigmoid(logit)
        return finite_tensor(v * gate)

    def _patch_cross_attention(self, prompt_feat: Tensor, patch_feat: Tensor) -> tuple[Tensor, Tensor]:
        q = F.normalize(self.patch_q(prompt_feat), dim=-1, eps=1e-6)
        k = F.normalize(self.patch_k(patch_feat), dim=-1, eps=1e-6)
        v = finite_tensor(self.patch_v(patch_feat))
        logits = torch.einsum("bd,bnd->bn", q, k) / self.temperature
        attention = torch.softmax(logits, dim=-1)
        attention = finite_tensor(attention, limit=1.0)
        attended = torch.einsum("bn,bnd->bd", attention, v)
        return finite_tensor(attended), attention

    @staticmethod
    def _pair_branch(branch: nn.Module, prompt_feat: Tensor, image_feat: Tensor) -> Tensor:
        pair_feat = torch.cat(
            [
                prompt_feat,
                image_feat,
                torch.abs(prompt_feat - image_feat),
                prompt_feat * image_feat,
            ],
            dim=-1,
        )
        return branch(pair_feat)


class SubjectAGIQA(nn.Module):
    """Subject-level dual-branch AGIQA head.

    The module expects features from your encoders instead of raw images/text:

        v_global:   [B, D_img]     image CLS/global feature
        v_patch:    [B, N, D_img]  image patch tokens
        t_global:   [B, D_txt]     prompt/global text feature
        t_subject:  [B, K, D_txt]  subject-word text features

    This keeps the scoring model independent from the chosen front end
    (CLIP-ViT, Swin, Vision Mamba, Text Mamba, GroundingDINO+SAM, etc.).
    """

    def __init__(
        self,
        image_dim: int,
        text_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        temperature: float = 0.07,
        mask_mix: float = 1.0,
        confidence_weighted_mask: bool = False,
        boxcox_lambda: float = 0.5,
    ) -> None:
        super().__init__()
        self.image_global_proj = nn.Linear(image_dim, hidden_dim)
        self.image_patch_proj = nn.Linear(image_dim, hidden_dim)
        self.text_global_proj = nn.Linear(text_dim, hidden_dim)
        self.text_subject_proj = nn.Linear(text_dim, hidden_dim)
        self.magnitude_cue = CLIPMagnitudeCue(boxcox_lambda=boxcox_lambda)

        self.region_pooler = SubjectRegionPooler(
            hidden_dim,
            temperature=temperature,
            mask_mix=mask_mix,
            confidence_weighted_mask=confidence_weighted_mask,
        )

        self.global_quality_head = MLP(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.subject_quality_head = MLP(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.subject_quality_score = MLP(hidden_dim, hidden_dim // 2, 1, dropout)
        self.subject_pool = AttentionPool(hidden_dim)
        self.magnitude_quality_head = MLP(3, max(hidden_dim // 2, 128), 1, dropout)
        self.consistency_module = PromptImageConsistencyModule(
            hidden_dim,
            dropout=dropout,
            temperature=temperature,
            num_experts=4,
            top_k=3,
        )
        self.confidence_fusion = AdaptiveScoreFusion(
            num_scores=3,
            hidden_dim=max(hidden_dim // 16, 16),
            dropout=dropout,
            priors=(1.0, 0.6, 0.8),
        )

        # q_global + pooled subject quality. Magnitude is fused at score level
        # with confidence-guided adaptive weighting.
        self.quality_regressor = TopKExpertRegressor(
            hidden_dim * 2,
            hidden_dim,
            num_experts=4,
            top_k=3,
            dropout=dropout,
        )

    def forward(
        self,
        v_global: Tensor,
        v_patch: Tensor,
        t_global: Optional[Tensor],
        t_subject: Tensor,
        subject_mask: Optional[Tensor] = None,
        subject_valid: Optional[Tensor] = None,
    ) -> SubjectAGIQAOutput:
        """Run subject-level quality scoring.

        Args:
            subject_mask: optional [B, K, N] region weights from external
                grounding/segmentation. If omitted, text-conditioned patch
                attention is used.
            subject_valid: optional [B, K] mask for padded subject slots.
        """

        valid = subject_valid.bool() if subject_valid is not None else None

        v_g = finite_tensor(self.image_global_proj(finite_tensor(v_global)))
        v_p = finite_tensor(self.image_patch_proj(finite_tensor(v_patch)))
        if t_global is None:
            t_g = torch.zeros_like(v_g)
        else:
            t_g = finite_tensor(self.text_global_proj(finite_tensor(t_global)))
        t_s = finite_tensor(self.text_subject_proj(finite_tensor(t_subject)))

        v_subject, subject_attention = self.region_pooler(
            v_p,
            t_s,
            subject_mask=subject_mask,
            subject_valid=valid,
        )
        magnitude_score_raw, global_magnitude, subject_magnitude = (
            self._magnitude_branch(
                v_global=finite_tensor(v_global),
                v_patch=finite_tensor(v_patch),
                subject_attention=subject_attention,
                valid=valid,
            )
        )

        semantic_score_raw, subject_quality, expert_weights, topk_indices = self._quality_branch(
            v_g,
            v_subject,
            valid,
        )
        (
            consistency_score_raw,
            consistency_attention,
            _global_consistency_feat,
            _patch_consistency_feat,
            consistency_expert_weights,
            consistency_topk_indices,
        ) = self.consistency_module(
            prompt_feat=t_g,
            global_feat=v_g,
            patch_feat=v_p,
        )
        semantic_score = self._score_range(semantic_score_raw)
        magnitude_score = self._score_range(magnitude_score_raw)
        consistency_score = self._score_range(consistency_score_raw)
        score_stack = torch.stack(
            [
                semantic_score,
                magnitude_score,
                consistency_score,
            ],
            dim=-1,
        )
        final_score, fusion_weights = self.confidence_fusion(score_stack)
        quality_score = final_score

        return SubjectAGIQAOutput(
            quality_score=quality_score,
            final_score=final_score,
            semantic_score=semantic_score,
            magnitude_score=magnitude_score,
            consistency_score=consistency_score,
            fusion_weights=fusion_weights,
            global_magnitude=global_magnitude,
            subject_magnitude=subject_magnitude,
            subject_quality=subject_quality,
            subject_attention=subject_attention,
            consistency_attention=consistency_attention,
            expert_weights=expert_weights,
            topk_indices=topk_indices,
            consistency_expert_weights=consistency_expert_weights,
            consistency_topk_indices=consistency_topk_indices,
        )

    def _quality_branch(
        self,
        v_global: Tensor,
        v_subject: Tensor,
        valid: Optional[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        q_global = self.global_quality_head(v_global)
        q_subject = self.subject_quality_head(v_subject)
        subject_quality = self.subject_quality_score(q_subject).squeeze(-1)

        q_subject_pool = self.subject_pool(q_subject, valid)

        quality_feat = torch.cat(
            [
                q_global,
                q_subject_pool,
            ],
            dim=-1,
        )
        quality_score, expert_weights, topk_indices, _ = self.quality_regressor(quality_feat)
        return quality_score, subject_quality, expert_weights, topk_indices

    def _magnitude_branch(
        self,
        v_global: Tensor,
        v_patch: Tensor,
        subject_attention: Tensor,
        valid: Optional[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        global_magnitude = self.magnitude_cue(v_global)
        patch_magnitude = self.magnitude_cue(v_patch)
        subject_magnitude = torch.einsum("bkn,bn->bk", subject_attention, patch_magnitude)
        subject_magnitude = finite_tensor(subject_magnitude)
        if valid is not None:
            subject_magnitude = subject_magnitude * valid.float()

        mean_subject_magnitude = self._masked_mean(subject_magnitude, valid)
        worst_subject_magnitude = self._masked_min(subject_magnitude, valid)
        magnitude_base_feat = torch.stack(
            [
                global_magnitude,
                mean_subject_magnitude,
                worst_subject_magnitude,
            ],
            dim=-1,
        )
        magnitude_score_raw = self.magnitude_quality_head(magnitude_base_feat).squeeze(-1)
        return (
            finite_tensor(magnitude_score_raw),
            finite_tensor(global_magnitude),
            finite_tensor(subject_magnitude),
        )

    @staticmethod
    def _masked_mean(x: Tensor, valid: Optional[Tensor]) -> Tensor:
        if valid is None:
            return x.mean(dim=1)
        weights = valid.float()
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    @staticmethod
    def _masked_min(x: Tensor, valid: Optional[Tensor]) -> Tensor:
        if valid is None:
            return x.min(dim=1).values
        masked = x.masked_fill(~valid, torch.finfo(x.dtype).max)
        values = masked.min(dim=1).values
        return torch.where(valid.any(dim=1), values, torch.zeros_like(values))

    @staticmethod
    def _select_worst_subject_feature(
        subject_feat: Tensor,
        subject_score: Tensor,
        valid: Optional[Tensor],
    ) -> Tensor:
        if valid is not None:
            score = subject_score.masked_fill(~valid, torch.finfo(subject_score.dtype).max)
            worst_index = score.argmin(dim=1)
            has_subject = valid.any(dim=1, keepdim=True)
        else:
            worst_index = subject_score.argmin(dim=1)
            has_subject = None

        gather_index = worst_index.view(-1, 1, 1).expand(-1, 1, subject_feat.shape[-1])
        worst_feat = subject_feat.gather(dim=1, index=gather_index).squeeze(1)
        if has_subject is not None:
            worst_feat = torch.where(has_subject, worst_feat, torch.zeros_like(worst_feat))
        return worst_feat

    @staticmethod
    def _score_range(x: Tensor) -> Tensor:
        # AIGCIQA2023 is scaled to [0, 5]. Keeping early outputs bounded avoids
        # one bad batch turning correlation metrics into NaN.
        return 5.0 * torch.sigmoid(finite_tensor(x, limit=20.0))


def finite_tensor(x: Tensor, limit: float = 1e4) -> Tensor:
    x = torch.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit)
    return x.clamp(min=-limit, max=limit)
