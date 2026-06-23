from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from subject_agiqa.dataset import get_first, parse_subjects, resolve_image_path, mask_cache_name
from subject_agiqa.region_masker import RegionMaskConfig, build_region_masker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Precompute OWL-ViT subject patch masks.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-subjects", type=int, default=6)
    parser.add_argument("--patch-grid-size", type=int, default=7)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--owlvit-model", default="google/owlvit-base-patch32")
    parser.add_argument("--owlvit-threshold", type=float, default=0.08)
    parser.add_argument("--box-expand", type=float, default=0.08)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_root = Path(args.image_root)
    device = torch.device(args.device)
    masker = build_region_masker(
        RegionMaskConfig(
            mode="owlvit",
            patch_grid_size=args.patch_grid_size,
            owlvit_model=args.owlvit_model,
            threshold=args.owlvit_threshold,
            box_expand=args.box_expand,
            device=str(device),
        )
    )

    rows = load_rows(Path(args.csv), image_root)
    if args.limit > 0:
        rows = rows[: args.limit]

    written = 0
    skipped = 0
    for idx, row in enumerate(rows, start=1):
        dst = output_dir / mask_cache_name(row["image_path"])
        if dst.exists():
            skipped += 1
            continue
        subjects = row["subjects"][: args.max_subjects]
        valid = torch.zeros(1, args.max_subjects, dtype=torch.bool)
        valid[0, : len(subjects)] = True
        mask = masker(
            image_paths=[row["image_path"]],
            subjects=[subjects],
            subject_valid=valid,
            dtype=torch.float32,
            device=device,
        )[0].detach().cpu()
        torch.save(
            {
                "subject_mask": mask,
                "subjects": subjects,
                "image_path": row["image_path"],
            },
            dst,
        )
        written += 1
        if idx % 50 == 0:
            print(f"processed={idx} written={written} skipped={skipped}", flush=True)

    print(f"done rows={len(rows)} written={written} skipped={skipped}")


def load_rows(csv_path: Path, image_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            image_name = get_first(row, ["image_name", "image", "name", "path", "img_name"])
            image_path = resolve_image_path(image_root, str(image_name))
            if image_path in seen:
                continue
            seen.add(image_path)
            subjects = parse_subjects(get_first(row, ["subjects", "subject", "objects"], None)) or []
            rows.append({"image_path": image_path, "subjects": subjects})
    return rows


if __name__ == "__main__":
    main()
