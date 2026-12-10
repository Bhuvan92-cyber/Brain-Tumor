"""One-time deterministic preprocessing for the NeuroVisionAI sample dataset.

Features:
- Deduplicates images by SHA-256 hash before splitting to prevent data leakage.
- Converts to grayscale, resizes to 224x224, and normalizes pixel intensities to [0, 1].
- Performs a stratified, reproducible 70/15/15 train/val/test split (seed=42).
- Saves normalized float32 .npy tensors and manifest.json into datasets/preprocessed_sample/.
- Idempotent: skips reprocessing if summary.json already exists (use --force to override).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

TARGET_SIZE = (224, 224)
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess_image(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        gray = img.convert("L")
        resized = gray.resize(TARGET_SIZE, Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        # Zero-mean / unit-variance standardization per scan (clipped safely)
        std = float(arr.std())
        if std > 1e-6:
            arr = (arr - float(arr.mean())) / std
        return arr.astype(np.float32)


def run_preprocessing(input_dir: Path, output_dir: Path, force: bool = False) -> dict:
    summary_path = output_dir / "summary.json"
    if summary_path.exists() and not force:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        print(f"Preprocessed dataset already exists at {output_dir}. Skipping (use --force to rerun).")
        return existing

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dataset directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    duplicates_removed = 0
    by_label: dict[str, list[Path]] = {"yes": [], "no": []}

    for label in ("yes", "no"):
        class_dir = input_dir / label
        if not class_dir.exists():
            continue
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file():
                continue
            digest = sha256_file(file_path)
            if digest in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(digest)
            by_label[label].append(file_path)

    rng = random.Random(SEED)
    splits: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}

    for label, files in by_label.items():
        rng.shuffle(files)
        n = len(files)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        for p in files[:n_train]:
            splits["train"].append((p, label))
        for p in files[n_train : n_train + n_val]:
            splits["val"].append((p, label))
        for p in files[n_train + n_val :]:
            splits["test"].append((p, label))

    manifest: list[dict] = []
    split_counts: dict[str, dict[str, int]] = {}

    for split_name, items in splits.items():
        split_counts[split_name] = {"yes": 0, "no": 0, "total": len(items)}
        for idx, (src_path, label) in enumerate(items):
            out_folder = output_dir / split_name / label
            out_folder.mkdir(parents=True, exist_ok=True)
            tensor = preprocess_image(src_path)
            out_name = f"{label}_{idx:04d}.npy"
            out_path = out_folder / out_name
            np.save(out_path, tensor)
            split_counts[split_name][label] += 1
            manifest.append(
                {
                    "split": split_name,
                    "label": label,
                    "source": src_path.name,
                    "tensor_path": str(out_path.relative_to(output_dir)),
                    "shape": list(tensor.shape),
                }
            )

    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "target_size": list(TARGET_SIZE),
        "seed": SEED,
        "duplicates_removed": duplicates_removed,
        "total_unique_images": sum(len(v) for v in by_label.values()),
        "splits": split_counts,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-time preprocessing for sample dataset.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "brain_tumor_dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets" / "preprocessed_sample",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if already preprocessed.")
    args = parser.parse_args()
    run_preprocessing(args.input_dir, args.output_dir, force=args.force)
