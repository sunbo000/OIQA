from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from subject_agiqa import CLIPSubjectAGIQA, SubjectAGIQALoss
from subject_agiqa.dataset import SubjectAGIQADataset, collate_subject_agiqa
from train_clip_subject_agiqa import run_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CLIP subject-level AGIQA.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--clip-net", default=None)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--boxcox-lambda", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    ckpt_args = checkpoint.get("args", {})

    clip_net = args.clip_net or ckpt_args.get("clip_net", "ViT-B/32")
    hidden_dim = args.hidden_dim or int(ckpt_args.get("hidden_dim", 512))
    dropout = args.dropout if args.dropout is not None else float(ckpt_args.get("dropout", 0.1))
    boxcox_lambda = (
        args.boxcox_lambda
        if args.boxcox_lambda is not None
        else float(ckpt_args.get("boxcox_lambda", 0.5))
    )
    max_subjects = args.max_subjects or int(ckpt_args.get("max_subjects", 6))
    device = torch.device(args.device)

    model = CLIPSubjectAGIQA(
        device=device,
        clip_net=clip_net,
        hidden_dim=hidden_dim,
        dropout=dropout,
        boxcox_lambda=boxcox_lambda,
        freeze_clip=True,
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)

    dataset = SubjectAGIQADataset(
        csv_file=args.csv,
        image_root=args.image_root,
        preprocess=model.clip_encoder.preprocess,
        max_subjects=max_subjects,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_subject_agiqa,
    )

    stats = run_epoch(
        model=model,
        loader=loader,
        criterion=SubjectAGIQALoss().to(device),
        device=device,
        optimizer=None,
    )
    print(
        " ".join(
            [
                f"loss={stats['loss']:.4f}",
                f"final_srcc={stats['final_srcc']:.4f}",
                f"final_plcc={stats['final_plcc']:.4f}",
                f"quality_srcc={stats['quality_srcc']:.4f}",
                f"quality_plcc={stats['quality_plcc']:.4f}",
            ]
        )
    )


if __name__ == "__main__":
    main()
