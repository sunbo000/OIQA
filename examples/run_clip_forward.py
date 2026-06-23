from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from subject_agiqa import CLIPSubjectAGIQA
from subject_agiqa.subject_text import tokenize_prompts_and_subjects


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prompts = [
        "a red car and a small dog on the grass",
        "a statue of a man",
    ]
    subjects = [
        ["car", "dog"],
        ["statue", "man"],
    ]

    model = CLIPSubjectAGIQA(device=device, clip_net="ViT-B/32", freeze_clip=True).to(device)
    tokens = tokenize_prompts_and_subjects(
        prompts,
        subjects=subjects,
        max_subjects=4,
        device=device,
    )

    image = torch.randn(len(prompts), 3, 224, 224, device=device)
    out = model(
        image=image,
        prompt_tokens=tokens.prompt_tokens,
        subject_tokens=tokens.subject_tokens,
        subject_valid=tokens.subject_valid,
    )

    print("quality_score:", out.quality_score)
    print("final_score:", out.final_score)
    print("semantic_score:", out.semantic_score)
    print("magnitude_score:", out.magnitude_score)
    print("consistency_score:", out.consistency_score)
    print("fusion_weights:", out.fusion_weights)
    print("topk_indices:", out.topk_indices)


if __name__ == "__main__":
    main()
