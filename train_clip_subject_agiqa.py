from __future__ import annotations

import argparse
import os
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader

from subject_agiqa import CLIPSubjectAGIQA, SubjectAGIQALoss
from subject_agiqa.dataset import SubjectAGIQADataset, collate_subject_agiqa


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CLIP-based subject-level AGIQA.")
    parser.add_argument("--train-csv", default=None, help="Training CSV split.")
    parser.add_argument("--val-csv", default=None, help="Optional validation CSV split.")
    parser.add_argument(
        "--cv-root",
        default=None,
        help="Root containing fold_0..fold_4 subject-aware CSV splits. If set, runs cross validation.",
    )
    parser.add_argument("--folds", default="0,1,2,3,4", help="Comma-separated folds for --cv-root.")
    parser.add_argument("--split-prefix", default="agiqa_2023_cqupt")
    parser.add_argument("--image-root", required=True, help="Root directory of images.")
    parser.add_argument("--clip-net", default="ViT-B/32", help="OpenAI CLIP backbone.")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=0, help="Legacy single-stage epochs. Use 0 for two-stage training.")
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--finetune-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-subjects", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--boxcox-lambda",
        type=float,
        default=0.5,
        help="Box-Cox lambda for MA-CLIP magnitude cue.",
    )
    parser.add_argument("--lr-head", type=float, default=1e-4, help="Legacy single-stage head LR.")
    parser.add_argument("--lr-clip", type=float, default=5e-6, help="Legacy single-stage CLIP LR.")
    parser.add_argument("--lr-pretrain-head", type=float, default=1e-4)
    parser.add_argument("--lr-finetune-head", type=float, default=5e-6)
    parser.add_argument("--lr-finetune-clip", type=float, default=5e-6)
    parser.add_argument(
        "--finetune-lr-decay-epoch",
        type=int,
        default=60,
        help="CIANet-style finetune LR decay after this many finetune epochs. Use 0 to disable.",
    )
    parser.add_argument("--finetune-lr-decay-factor", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument(
        "--unfreeze-clip",
        action="store_true",
        help="Legacy single-stage only: fine-tune CLIP when --epochs > 0.",
    )
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--debug-batches",
        type=int,
        default=0,
        help="Run only this many batches per epoch for quick stability checks.",
    )
    parser.add_argument(
        "--best-metric",
        choices=["srcc", "plcc", "loss"],
        default="srcc",
        help="Validation criterion used to save the best checkpoint.",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=5,
        help="Legacy single-stage early stop patience. Use 0 to disable.",
    )
    parser.add_argument(
        "--finetune-patience",
        type=int,
        default=10,
        help="Stop finetune stage after this many epochs without validation improvement.",
    )
    parser.add_argument("--output-dir", default="checkpoints/subject_agiqa")
    parser.add_argument("--log-dir", default="logs/subject_agiqa")
    parser.add_argument("--save-name", default="clip_subject_agiqa.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log_dir = Path(args.log_dir) / run_stamp
    run_log_dir.mkdir(parents=True, exist_ok=True)

    if args.cv_root:
        fold_results = []
        summary_path = run_log_dir / "cv_summary.csv"
        for fold in parse_folds(args.folds):
            train_csv = Path(args.cv_root) / f"fold_{fold}" / f"{args.split_prefix}_train.csv"
            val_csv = Path(args.cv_root) / f"fold_{fold}" / f"{args.split_prefix}_test.csv"
            fold_output_dir = Path(args.output_dir) / f"fold_{fold}"
            log_file = run_log_dir / f"fold_{fold}.log"
            result = run_session(
                args=args,
                device=device,
                train_csv=str(train_csv),
                val_csv=str(val_csv),
                output_dir=fold_output_dir,
                save_name=args.save_name,
                session_name=f"fold_{fold}",
                log_file=log_file,
            )
            fold_results.append(result)
            write_cv_summary(summary_path, fold_results)
        write_cv_summary(summary_path, fold_results)
        print_cv_summary(fold_results)
        return

    if not args.train_csv:
        raise ValueError("--train-csv is required when --cv-root is not set.")
    result = run_session(
        args=args,
        device=device,
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        output_dir=Path(args.output_dir),
        save_name=args.save_name,
        session_name="session",
        log_file=run_log_dir / "session.log",
    )
    print(
        f"session_best quality_srcc={result['best_quality_srcc']:.4f} "
        f"quality_plcc={result['best_quality_plcc']:.4f} "
        f"epoch={int(result['best_epoch'])}",
        flush=True,
    )


def run_session(
    args: argparse.Namespace,
    device: torch.device,
    train_csv: str,
    val_csv: Optional[str],
    output_dir: Path,
    save_name: str,
    session_name: str,
    log_file: Path,
) -> dict[str, float | str]:
    logger = SessionLogger(log_file)
    logger.log(
        "session_start",
        session=session_name,
        train_csv=train_csv,
        val_csv=val_csv or "",
        region_mode="soft_attention",
        hidden_dim=args.hidden_dim,
        boxcox_lambda=args.boxcox_lambda,
        pretrain_epochs=args.pretrain_epochs,
        finetune_epochs=args.finetune_epochs,
        lr_pretrain_head=args.lr_pretrain_head,
        lr_finetune_head=args.lr_finetune_head,
        lr_finetune_clip=args.lr_finetune_clip,
        finetune_lr_decay_epoch=args.finetune_lr_decay_epoch,
        finetune_lr_decay_factor=args.finetune_lr_decay_factor,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        finetune_patience=args.finetune_patience,
        best_metric=args.best_metric,
    )

    model = CLIPSubjectAGIQA(
        device=device,
        clip_net=args.clip_net,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        boxcox_lambda=args.boxcox_lambda,
        freeze_clip=True,
    ).to(device)

    train_set = SubjectAGIQADataset(
        csv_file=train_csv,
        image_root=args.image_root,
        preprocess=model.clip_encoder.preprocess,
        max_subjects=args.max_subjects,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_subject_agiqa,
    )

    val_loader = None
    if val_csv:
        val_set = SubjectAGIQADataset(
            csv_file=val_csv,
            image_root=args.image_root,
            preprocess=model.clip_encoder.preprocess,
            max_subjects=args.max_subjects,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_subject_agiqa,
        )

    criterion = SubjectAGIQALoss().to(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_score = -float("inf") if args.best_metric in {"srcc", "plcc"} else float("inf")
    best_epoch = 0
    best_quality_srcc = 0.0
    best_quality_plcc = 0.0
    best_final_srcc = 0.0
    best_final_plcc = 0.0
    state = {
        "best_score": best_score,
        "best_epoch": best_epoch,
        "best_quality_srcc": best_quality_srcc,
        "best_quality_plcc": best_quality_plcc,
        "best_final_srcc": best_final_srcc,
        "best_final_plcc": best_final_plcc,
        "global_epoch": 0,
    }

    if args.epochs > 0:
        if args.unfreeze_clip:
            model.clip_encoder.unfreeze()
        else:
            model.clip_encoder.freeze()
        optimizer = build_optimizer(
            model=model,
            lr_head=args.lr_head,
            lr_clip=args.lr_clip,
            weight_decay=args.weight_decay,
            freeze_clip=not args.unfreeze_clip,
        )
        run_training_stage(
            stage_name="single",
            epochs=args.epochs,
            patience=args.early_stop_patience,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            args=args,
            logger=logger,
            session_name=session_name,
            output_dir=output_dir,
            save_name=save_name,
            state=state,
        )
    else:
        model.clip_encoder.freeze()
        pretrain_optimizer = build_optimizer(
            model=model,
            lr_head=args.lr_pretrain_head,
            lr_clip=args.lr_finetune_clip,
            weight_decay=args.weight_decay,
            freeze_clip=True,
        )
        run_training_stage(
            stage_name="pretrain",
            epochs=args.pretrain_epochs,
            patience=0,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=pretrain_optimizer,
            device=device,
            args=args,
            logger=logger,
            session_name=session_name,
            output_dir=output_dir,
            save_name=save_name,
            state=state,
        )

        if args.pretrain_epochs > 0 and int(state["best_epoch"]) > 0:
            restore_checkpoint_for_stage(
                model=model,
                checkpoint_path=output_dir / save_name,
                device=device,
                logger=logger,
                session_name=session_name,
                stage_name="finetune",
                state=state,
            )
        elif args.pretrain_epochs > 0:
            logger.log(
                "stage_restore_skipped",
                session=session_name,
                stage="finetune",
                reason="no_pretrain_best",
                checkpoint=output_dir / save_name,
            )

        model.clip_encoder.unfreeze()
        finetune_optimizer = build_optimizer(
            model=model,
            lr_head=args.lr_finetune_head,
            lr_clip=args.lr_finetune_clip,
            weight_decay=args.weight_decay,
            freeze_clip=False,
        )
        run_training_stage(
            stage_name="finetune",
            epochs=args.finetune_epochs,
            patience=args.finetune_patience,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=finetune_optimizer,
            device=device,
            args=args,
            logger=logger,
            session_name=session_name,
            output_dir=output_dir,
            save_name=save_name,
            state=state,
        )

    logger.log(
        "session_best",
        session=session_name,
        best_epoch=state["best_epoch"],
        best_quality_srcc=f"{state['best_quality_srcc']:.6f}",
        best_quality_plcc=f"{state['best_quality_plcc']:.6f}",
        best_final_srcc=f"{state['best_final_srcc']:.6f}",
        best_final_plcc=f"{state['best_final_plcc']:.6f}",
    )
    return {
        "session": session_name,
        "best_epoch": float(state["best_epoch"]),
        "best_quality_srcc": float(state["best_quality_srcc"]),
        "best_quality_plcc": float(state["best_quality_plcc"]),
        "best_final_srcc": float(state["best_final_srcc"]),
        "best_final_plcc": float(state["best_final_plcc"]),
    }


def build_optimizer(
    model: CLIPSubjectAGIQA,
    lr_head: float,
    lr_clip: float,
    weight_decay: float,
    freeze_clip: bool,
) -> torch.optim.Optimizer:
    if freeze_clip:
        return torch.optim.AdamW(
            [p for p in model.scorer.parameters() if p.requires_grad],
            lr=lr_head,
            weight_decay=weight_decay,
        )

    return torch.optim.AdamW(
        [
            {"params": [p for p in model.scorer.parameters() if p.requires_grad], "lr": lr_head},
            {"params": [p for p in model.clip_encoder.parameters() if p.requires_grad], "lr": lr_clip},
        ],
        weight_decay=weight_decay,
    )


def restore_checkpoint_for_stage(
    model: CLIPSubjectAGIQA,
    checkpoint_path: Path,
    device: torch.device,
    logger: "SessionLogger",
    session_name: str,
    stage_name: str,
    state: dict[str, float | int],
) -> None:
    if not checkpoint_path.exists():
        logger.log(
            "stage_restore_skipped",
            session=session_name,
            stage=stage_name,
            reason="checkpoint_missing",
            checkpoint=checkpoint_path,
        )
        return

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=True)
    logger.log(
        "stage_restore",
        session=session_name,
        stage=stage_name,
        checkpoint=checkpoint_path,
        best_epoch=int(state["best_epoch"]),
        best_quality_srcc=f"{float(state['best_quality_srcc']):.6f}",
        best_quality_plcc=f"{float(state['best_quality_plcc']):.6f}",
    )


def run_training_stage(
    stage_name: str,
    epochs: int,
    patience: int,
    model: CLIPSubjectAGIQA,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    criterion: SubjectAGIQALoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
    logger: "SessionLogger",
    session_name: str,
    output_dir: Path,
    save_name: str,
    state: dict[str, float | int],
) -> None:
    if epochs <= 0:
        return

    no_improve_epochs = 0
    logger.log(
        "stage_start",
        session=session_name,
        stage=stage_name,
        epochs=epochs,
        patience=patience,
        clip_frozen=model.clip_encoder.clip_is_frozen,
        lr_groups=",".join(f"{group['lr']:.8g}" for group in optimizer.param_groups),
    )

    lr_decayed = False
    for stage_epoch in range(1, epochs + 1):
        if (
            stage_name == "finetune"
            and args.finetune_lr_decay_epoch > 0
            and stage_epoch > args.finetune_lr_decay_epoch
            and not lr_decayed
        ):
            for group in optimizer.param_groups:
                group["lr"] *= args.finetune_lr_decay_factor
            lr_decayed = True
            logger.log(
                "lr_decay",
                session=session_name,
                stage=stage_name,
                stage_epoch=stage_epoch,
                factor=args.finetune_lr_decay_factor,
                lr_groups=",".join(f"{group['lr']:.8g}" for group in optimizer.param_groups),
            )

        state["global_epoch"] = int(state["global_epoch"]) + 1
        global_epoch = int(state["global_epoch"])
        train_stats = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            max_batches=args.debug_batches,
        )
        train_loss = train_stats["loss"]
        log = (
            f"session={session_name}"
            f" stage={stage_name}"
            f" epoch={global_epoch:03d}"
            f" stage_epoch={stage_epoch:03d}"
            f" train_loss={train_loss:.4f}"
            f" train_final_srcc={train_stats['final_srcc']:.4f}"
            f" train_final_plcc={train_stats['final_plcc']:.4f}"
            f" train_pred=[{train_stats['final_min']:.3f},{train_stats['final_max']:.3f}]"
            f" train_sem=[{train_stats['semantic_min']:.3f},{train_stats['semantic_max']:.3f}]"
            f" train_mag=[{train_stats['magnitude_min']:.3f},{train_stats['magnitude_max']:.3f}]"
            f" train_con=[{train_stats['consistency_min']:.3f},{train_stats['consistency_max']:.3f}]"
            f" train_fusion=[{train_stats['fusion_semantic']:.3f},{train_stats['fusion_magnitude']:.3f},{train_stats['fusion_consistency']:.3f}]"
            f" skipped={int(train_stats['skipped_batches'])}"
            f" region_mode=soft_attention"
            f" clip_frozen={model.clip_encoder.clip_is_frozen}"
            f" train_experts=[{int(train_stats['expert_0'])},{int(train_stats['expert_1'])},{int(train_stats['expert_2'])},{int(train_stats['expert_3'])}]"
        )

        if val_loader is not None:
            val_stats = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                optimizer=None,
                max_batches=args.debug_batches,
            )
            val_score = select_best_score(val_stats, args.best_metric)
            improved = is_improved(val_score, float(state["best_score"]), args.best_metric)
            log += (
                f" val_loss={val_stats['loss']:.4f}"
                f" final_srcc={val_stats['final_srcc']:.4f}"
                f" final_plcc={val_stats['final_plcc']:.4f}"
                f" val_pred=[{val_stats['final_min']:.3f},{val_stats['final_max']:.3f}]"
                f" val_sem=[{val_stats['semantic_min']:.3f},{val_stats['semantic_max']:.3f}]"
                f" val_mag=[{val_stats['magnitude_min']:.3f},{val_stats['magnitude_max']:.3f}]"
                f" val_con=[{val_stats['consistency_min']:.3f},{val_stats['consistency_max']:.3f}]"
                f" val_fusion=[{val_stats['fusion_semantic']:.3f},{val_stats['fusion_magnitude']:.3f},{val_stats['fusion_consistency']:.3f}]"
                f" quality_srcc={val_stats['quality_srcc']:.4f}"
                f" quality_plcc={val_stats['quality_plcc']:.4f}"
                f" consistency_srcc={val_stats['consistency_srcc']:.4f}"
                f" consistency_plcc={val_stats['consistency_plcc']:.4f}"
                f" val_experts=[{int(val_stats['expert_0'])},{int(val_stats['expert_1'])},{int(val_stats['expert_2'])},{int(val_stats['expert_3'])}]"
            )
            if improved:
                state["best_score"] = val_score
                state["best_epoch"] = global_epoch
                state["best_quality_srcc"] = val_stats["quality_srcc"]
                state["best_quality_plcc"] = val_stats["quality_plcc"]
                state["best_final_srcc"] = val_stats["final_srcc"]
                state["best_final_plcc"] = val_stats["final_plcc"]
                no_improve_epochs = 0
                save_checkpoint(model, output_dir / save_name, args)
                log += f" saved=best_{args.best_metric}"
            else:
                no_improve_epochs += 1
            log += (
                f" best_epoch={int(state['best_epoch'])}"
                f" best_quality_srcc={float(state['best_quality_srcc']):.4f}"
                f" best_quality_plcc={float(state['best_quality_plcc']):.4f}"
                f" no_improve={no_improve_epochs}"
            )
        else:
            save_checkpoint(model, output_dir / save_name, args)
            log += " saved=latest"

        logger.log_raw(log)

        if val_loader is not None and patience > 0 and no_improve_epochs >= patience:
            logger.log(
                "early_stop",
                session=session_name,
                stage=stage_name,
                epoch=global_epoch,
                stage_epoch=stage_epoch,
                patience=patience,
                best_epoch=int(state["best_epoch"]),
                best_quality_srcc=f"{float(state['best_quality_srcc']):.6f}",
                best_quality_plcc=f"{float(state['best_quality_plcc']):.6f}",
            )
            break


class SessionLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **kwargs) -> None:
        fields = [f"time={datetime.now().isoformat(timespec='seconds')}", f"event={event}"]
        fields.extend(f"{key}={value}" for key, value in kwargs.items())
        self.log_raw(" ".join(fields))

    def log_raw(self, line: str) -> None:
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def parse_folds(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def write_cv_summary(path: Path, fold_results: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "session",
        "best_epoch",
        "best_quality_srcc",
        "best_quality_plcc",
        "best_final_srcc",
        "best_final_plcc",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fold_results)


def print_cv_summary(fold_results: list[dict[str, float | str]]) -> None:
    if not fold_results:
        return
    mean_quality_srcc = sum(float(row["best_quality_srcc"]) for row in fold_results) / len(fold_results)
    mean_quality_plcc = sum(float(row["best_quality_plcc"]) for row in fold_results) / len(fold_results)
    print("cv_summary", flush=True)
    for row in fold_results:
        print(
            f"{row['session']} best_epoch={int(float(row['best_epoch']))} "
            f"quality_srcc={float(row['best_quality_srcc']):.4f} "
            f"quality_plcc={float(row['best_quality_plcc']):.4f}",
            flush=True,
        )
    print(
        f"cv_mean quality_srcc={mean_quality_srcc:.4f} quality_plcc={mean_quality_plcc:.4f}",
        flush=True,
    )


def run_epoch(
    model: CLIPSubjectAGIQA,
    loader: DataLoader,
    criterion: SubjectAGIQALoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    grad_clip: float = 1.0,
    max_batches: int = 0,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total = 0.0
    count = 0
    skipped_batches = 0
    final_preds: list[torch.Tensor] = []
    quality_preds: list[torch.Tensor] = []
    semantic_preds: list[torch.Tensor] = []
    magnitude_preds: list[torch.Tensor] = []
    consistency_preds: list[torch.Tensor] = []
    fusion_weights_all: list[torch.Tensor] = []
    topk_indices_all: list[torch.Tensor] = []
    mos_targets: list[torch.Tensor] = []
    quality_targets: list[torch.Tensor] = []

    for batch_idx, batch in enumerate(loader):
        if max_batches > 0 and batch_idx >= max_batches:
            break
        image = batch["image"].to(device, non_blocking=True)
        prompt_tokens = batch["prompt_tokens"].to(device, non_blocking=True)
        subject_tokens = batch["subject_tokens"].to(device, non_blocking=True)
        subject_valid = batch["subject_valid"].to(device, non_blocking=True)
        mos = batch["mos"].to(device, non_blocking=True)
        quality_target = batch["quality_target"].to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            pred = model(
                image=image,
                prompt_tokens=prompt_tokens,
                subject_tokens=subject_tokens,
                subject_mask=None,
                subject_valid=subject_valid,
            )
            losses = criterion(
                pred,
                mos=mos,
                quality_target=quality_target,
                subject_valid=subject_valid,
            )

            if not torch.isfinite(losses["total"]):
                skipped_batches += 1
                if is_train:
                    optimizer.zero_grad(set_to_none=True)
                continue

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                sanitize_parameters(model)

        batch_size = image.shape[0]
        total += float(losses["total"].detach()) * batch_size
        count += batch_size

        final_preds.append(pred.final_score.detach().cpu())
        quality_preds.append(pred.quality_score.detach().cpu())
        semantic_preds.append(pred.semantic_score.detach().cpu())
        magnitude_preds.append(pred.magnitude_score.detach().cpu())
        consistency_preds.append(pred.consistency_score.detach().cpu())
        fusion_weights_all.append(pred.fusion_weights.detach().cpu())
        topk_indices_all.append(pred.topk_indices.detach().cpu())
        mos_targets.append(mos.detach().cpu())
        quality_targets.append(quality_target.detach().cpu())

    stats = {
        "loss": total / max(count, 1),
        "skipped_batches": float(skipped_batches),
    }
    if count > 0:
        final_pred = finite_tensor(torch.cat(final_preds))
        quality_pred = finite_tensor(torch.cat(quality_preds))
        semantic_pred = finite_tensor(torch.cat(semantic_preds))
        magnitude_pred = finite_tensor(torch.cat(magnitude_preds))
        consistency_pred = finite_tensor(torch.cat(consistency_preds))
        fusion_weights = finite_tensor(torch.cat(fusion_weights_all), limit=1.0)
        topk_indices = torch.cat(topk_indices_all).reshape(-1)
        mos_target = finite_tensor(torch.cat(mos_targets))
        quality_target_all = finite_tensor(torch.cat(quality_targets))
        final_srcc = spearman_corr(final_pred, mos_target) if count > 1 else 0.0
        final_plcc = pearson_corr(final_pred, mos_target) if count > 1 else 0.0
        quality_srcc = spearman_corr(quality_pred, quality_target_all) if count > 1 else 0.0
        quality_plcc = pearson_corr(quality_pred, quality_target_all) if count > 1 else 0.0
        consistency_srcc = spearman_corr(consistency_pred, mos_target) if count > 1 else 0.0
        consistency_plcc = pearson_corr(consistency_pred, mos_target) if count > 1 else 0.0
        stats.update(
            {
                "final_srcc": final_srcc,
                "final_plcc": final_plcc,
                "quality_srcc": quality_srcc,
                "quality_plcc": quality_plcc,
                "consistency_srcc": consistency_srcc,
                "consistency_plcc": consistency_plcc,
                "final_min": float(final_pred.min()),
                "final_max": float(final_pred.max()),
                "quality_min": float(quality_pred.min()),
                "quality_max": float(quality_pred.max()),
                "semantic_min": float(semantic_pred.min()),
                "semantic_max": float(semantic_pred.max()),
                "magnitude_min": float(magnitude_pred.min()),
                "magnitude_max": float(magnitude_pred.max()),
                "consistency_min": float(consistency_pred.min()),
                "consistency_max": float(consistency_pred.max()),
                "fusion_semantic": float(fusion_weights[:, 0].mean()),
                "fusion_magnitude": float(fusion_weights[:, 1].mean()),
                "fusion_consistency": float(fusion_weights[:, 2].mean()),
                "expert_0": float((topk_indices == 0).sum().item()),
                "expert_1": float((topk_indices == 1).sum().item()),
                "expert_2": float((topk_indices == 2).sum().item()),
                "expert_3": float((topk_indices == 3).sum().item()),
            }
        )
    else:
        stats.update(
            {
                "final_srcc": 0.0,
                "final_plcc": 0.0,
                "quality_srcc": 0.0,
                "quality_plcc": 0.0,
                "consistency_srcc": 0.0,
                "consistency_plcc": 0.0,
                "final_min": 0.0,
                "final_max": 0.0,
                "quality_min": 0.0,
                "quality_max": 0.0,
                "semantic_min": 0.0,
                "semantic_max": 0.0,
                "magnitude_min": 0.0,
                "magnitude_max": 0.0,
                "consistency_min": 0.0,
                "consistency_max": 0.0,
                "fusion_semantic": 0.0,
                "fusion_magnitude": 0.0,
                "fusion_consistency": 0.0,
                "expert_0": 0.0,
                "expert_1": 0.0,
                "expert_2": 0.0,
                "expert_3": 0.0,
            }
        )
    return stats


def select_best_score(stats: dict[str, float], metric: str) -> float:
    if metric == "srcc":
        return stats["final_srcc"]
    if metric == "plcc":
        return stats["final_plcc"]
    if metric == "loss":
        return stats["loss"]
    raise KeyError(metric)


def is_improved(score: float, best_score: float, metric: str) -> bool:
    if metric in {"srcc", "plcc"}:
        return score > best_score
    if metric == "loss":
        return score < best_score
    raise KeyError(metric)


def pearson_corr(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred = finite_tensor(pred).flatten().to(torch.float64)
    target = finite_tensor(target).flatten().to(torch.float64)
    pred = pred - pred.mean()
    target = target - target.mean()
    denom = pred.norm() * target.norm()
    if denom <= 1e-12:
        return 0.0
    return float((pred * target).sum() / denom)


def spearman_corr(pred: torch.Tensor, target: torch.Tensor) -> float:
    return pearson_corr(rankdata(pred), rankdata(target))


def rankdata(x: torch.Tensor) -> torch.Tensor:
    """Average ranks for ties, equivalent to scipy.stats.rankdata."""

    x = finite_tensor(x).flatten().to(torch.float64)
    order = torch.argsort(x)
    sorted_x = x[order]
    ranks_sorted = torch.empty_like(sorted_x)

    n = sorted_x.numel()
    start = 0
    while start < n:
        end = start + 1
        while end < n and sorted_x[end] == sorted_x[start]:
            end += 1
        # Use 1-based average rank.
        avg_rank = (start + 1 + end) / 2.0
        ranks_sorted[start:end] = avg_rank
        start = end

    ranks = torch.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    return ranks


def sanitize_parameters(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad and not torch.isfinite(param).all():
                param.data = torch.nan_to_num(param.data, nan=0.0, posinf=1.0, neginf=-1.0)
                param.data.clamp_(min=-10.0, max=10.0)


def finite_tensor(x: torch.Tensor, limit: float = 1e6) -> torch.Tensor:
    x = torch.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit)
    return x.clamp(min=-limit, max=limit)


def save_checkpoint(model: CLIPSubjectAGIQA, path: Path, args: argparse.Namespace) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "args": vars(args),
        },
        path,
    )


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
