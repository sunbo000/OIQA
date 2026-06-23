from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROMPT_SUBJECTS_PATH = PROJECT_ROOT / "subject_agiqa" / "prompt_subjects.py"
spec = importlib.util.spec_from_file_location("prompt_subjects", PROMPT_SUBJECTS_PATH)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load {PROMPT_SUBJECTS_PATH}")
prompt_subjects = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prompt_subjects)

extract_prompt_subjects = prompt_subjects.extract_prompt_subjects
load_prompt_subject_map = prompt_subjects.load_prompt_subject_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add subject-word columns to AIGCIQA2023 cv split CSV files."
    )
    parser.add_argument(
        "--input-root",
        default="datasets/cv_folds/2023_cqupt",
        help="Directory containing fold_*/agiqa_2023_cqupt_*.csv.",
    )
    parser.add_argument(
        "--output-root",
        default="datasets/cv_folds/2023_cqupt_subjects",
        help="Output directory for CSV files with subject columns.",
    )
    parser.add_argument(
        "--subject-map",
        default="datasets/aigciqa2023_subject_map.json",
        help="Prompt-level subject correction JSON.",
    )
    parser.add_argument("--max-subjects", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = Path(args.input_root)
    output_root = Path(args.output_root)
    subject_map = load_prompt_subject_map(args.subject_map)

    csv_paths = sorted(input_root.glob("fold_*/*.csv"))
    written = 0
    unique_prompts: dict[str, tuple[list[str], list[str]]] = {}

    for src in csv_paths:
        dst = output_root / src.relative_to(input_root)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if "fold_assignments" in src.name:
            copy_csv(src, dst)
            written += 1
            continue

        with src.open("r", newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
            fieldnames = list(rows[0].keys()) if rows else []

        for extra in ("subjects", "negative_subjects"):
            if extra not in fieldnames:
                fieldnames.append(extra)

        for row in rows:
            prompt = row.get("prompt", "")
            subjects, negative_subjects = extract_prompt_subjects(
                prompt,
                max_subjects=args.max_subjects,
                prompt_subject_map=subject_map,
            )
            row["subjects"] = "|".join(subjects)
            row["negative_subjects"] = "|".join(negative_subjects)
            unique_prompts.setdefault(prompt, (subjects, negative_subjects))

        with dst.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        written += 1

    print(f"wrote_files={written}")
    print(f"unique_prompts={len(unique_prompts)}")
    for prompt, (subjects, negative_subjects) in sorted(unique_prompts.items()):
        neg = f" negative={negative_subjects}" if negative_subjects else ""
        print(f"{prompt} -> {subjects}{neg}")


def copy_csv(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


if __name__ == "__main__":
    main()
