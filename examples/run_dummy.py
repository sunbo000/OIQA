from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from subject_agiqa import SubjectAGIQA, SubjectAGIQALoss


def main() -> None:
    batch = 2
    num_patches = 196
    num_subjects = 4
    image_dim = 768
    text_dim = 512

    model = SubjectAGIQA(
        image_dim=image_dim,
        text_dim=text_dim,
        hidden_dim=256,
        dropout=0.1,
    )
    criterion = SubjectAGIQALoss()

    # These tensors normally come from CLIP/Swin/Vision-Mamba and CLIP/BERT/Text-Mamba.
    v_global = torch.randn(batch, image_dim)
    v_patch = torch.randn(batch, num_patches, image_dim)
    t_global = torch.randn(batch, text_dim)
    t_subject = torch.randn(batch, num_subjects, text_dim)

    # Subject padding mask. Example: image 1 has 3 subjects, image 2 has 2 subjects.
    subject_valid = torch.tensor(
        [
            [1, 1, 1, 0],
            [1, 1, 0, 0],
        ],
        dtype=torch.bool,
    )

    # Optional external region masks from GroundingDINO/OWL-ViT + SAM.
    # Omit this argument to use subject-conditioned patch attention.
    subject_mask = torch.rand(batch, num_subjects, num_patches)
    subject_mask = subject_mask * subject_valid.float().unsqueeze(-1)

    out = model(
        v_global=v_global,
        v_patch=v_patch,
        t_global=t_global,
        t_subject=t_subject,
        subject_mask=subject_mask,
        subject_valid=subject_valid,
    )

    mos = torch.tensor([0.72, 0.41])
    losses = criterion(out, mos=mos, subject_valid=subject_valid)

    print("quality_score:", out.quality_score.shape)
    print("final_score:", out.final_score.shape)
    print("semantic_score:", out.semantic_score.shape)
    print("magnitude_score:", out.magnitude_score.shape)
    print("consistency_score:", out.consistency_score.shape)
    print("fusion_weights:", out.fusion_weights.shape)
    print("global_magnitude:", out.global_magnitude.shape)
    print("subject_magnitude:", out.subject_magnitude.shape)
    print("subject_quality:", out.subject_quality.shape)
    print("subject_attention:", out.subject_attention.shape)
    print("consistency_attention:", out.consistency_attention.shape)
    print("topk_indices:", out.topk_indices.shape)
    print("consistency_topk_indices:", out.consistency_topk_indices.shape)
    print("loss:", float(losses["total"]))


if __name__ == "__main__":
    main()
