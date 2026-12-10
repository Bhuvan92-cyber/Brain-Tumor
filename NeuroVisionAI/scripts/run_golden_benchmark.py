"""Local CPU Golden Benchmark Runner for NeuroVision AI (Thesis Evaluation).

Replays a deterministic 3-tier benchmark set locally on CPU with zero external APIs:
  1. Exact 3D NIfTI volume (.nii.gz) -> confidence_tier = "high"
  2. Auto-split 2D contact-sheet montage -> confidence_tier = "medium"
  3. Standalone single 2D MRI slice -> confidence_tier = "low"

Outputs a reproducible JSON report to NeuroVisionAI/storage/golden_benchmark_report.json.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.services.inference import (  # noqa: E402
    analyze_3d_nifti_case,
    analyze_uploaded_2d_case,
    classify_input_confidence_tier,
    load_model_and_card,
    split_montage_if_detected,
    stack_2d_slices_to_nifti,
)


def _create_synthetic_3d_nifti(path: Path) -> None:
    vol = np.zeros((48, 48, 32), dtype=np.float32)
    yy, xx, zz = np.ogrid[:48, :48, :32]
    brain = ((xx - 24) / 18) ** 2 + ((yy - 24) / 20) ** 2 + ((zz - 16) / 12) ** 2 <= 1.0
    vol[brain] = 45.0
    lesion = ((xx - 31) / 4.5) ** 2 + ((yy - 20) / 4.5) ** 2 + ((zz - 17) / 4.0) ** 2 <= 1.0
    vol[lesion] = 225.0
    img = nib.Nifti1Image(vol, affine=np.eye(4))
    nib.save(img, str(path))


def _create_synthetic_2d_slice(path: Path, offset_x: int = 150) -> None:
    img = Image.new("L", (224, 224), 0)
    draw = ImageDraw.Draw(img)
    draw.ellipse((32, 24, 192, 200), fill=55)
    draw.ellipse((offset_x - 16, 72, offset_x + 16, 104), fill=235)
    img.save(path)


def _create_synthetic_montage(path: Path) -> None:
    grid = Image.new("L", (448, 448), 0)
    for row in range(2):
        for col in range(2):
            tile = Image.new("L", (224, 224), 0)
            draw = ImageDraw.Draw(tile)
            draw.ellipse((36, 28, 188, 196), fill=55)
            r = 12 + (row * 2 + col) * 2
            draw.ellipse((145 - r, 85 - r, 145 + r, 85 + r), fill=230)
            grid.paste(tile, (col * 224, row * 224))
    grid.save(path)


def run_benchmark() -> dict:
    _, card = load_model_and_card()
    metrics = card.get("metrics", {}) if card else {}
    results: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="nv_golden_") as tmp:
        tmp_dir = Path(tmp)
        orig_storage = settings.storage_dir
        settings.storage_dir = tmp_dir
        try:
            # Tier 1: Exact 3D NIfTI
            nifti_path = tmp_dir / "golden_3d.nii.gz"
            _create_synthetic_3d_nifti(nifti_path)
            t0 = time.perf_counter()
            res_3d = analyze_3d_nifti_case(nifti_path, "GOLDEN-3D", is_stacked=False)
            wall_3d = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                {
                    "benchmark_id": "GOLDEN-3D",
                    "input_type": "3D NIfTI (.nii.gz)",
                    "wall_ms": wall_3d,
                    "confidence_tier": res_3d["confidence_tier"],
                    "precision_decimals": classify_input_confidence_tier("3D")["precision_decimals"],
                    "midline_shift_mm": res_3d["midline_shift_mm"],
                    "uncertainty_score": res_3d["uncertainty_score"],
                    "stage_timings_ms": res_3d["stage_timings_ms"],
                    "top_structure": res_3d["affected_structures"][0]
                    if res_3d.get("affected_structures")
                    else None,
                }
            )

            # Tier 2: Auto-split 2D Montage -> Pseudo-3D stack
            montage_path = tmp_dir / "golden_montage.png"
            _create_synthetic_montage(montage_path)
            t0 = time.perf_counter()
            tiles = split_montage_if_detected(montage_path, tmp_dir, "GOLDEN-MONTAGE")
            stacked_path = tmp_dir / "golden_montage_stacked.nii.gz"
            stack_2d_slices_to_nifti(tiles if tiles else [montage_path], stacked_path)
            res_montage = analyze_3d_nifti_case(
                stacked_path, "GOLDEN-MONTAGE", is_stacked=bool(tiles)
            )
            wall_montage = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                {
                    "benchmark_id": "GOLDEN-MONTAGE",
                    "input_type": f"2D Montage ({len(tiles)} auto-split tiles)",
                    "wall_ms": wall_montage,
                    "confidence_tier": res_montage["confidence_tier"],
                    "precision_decimals": classify_input_confidence_tier("3D-Stacked")["precision_decimals"],
                    "midline_shift_mm": res_montage["midline_shift_mm"],
                    "uncertainty_score": res_montage["uncertainty_score"],
                    "stage_timings_ms": res_montage["stage_timings_ms"],
                    "top_structure": res_montage["affected_structures"][0]
                    if res_montage.get("affected_structures")
                    else None,
                }
            )

            # Tier 3: Single 2D Slice
            slice_path = tmp_dir / "golden_2d.png"
            _create_synthetic_2d_slice(slice_path)
            t0 = time.perf_counter()
            res_2d = analyze_uploaded_2d_case(slice_path, "GOLDEN-2D")
            wall_2d = round((time.perf_counter() - t0) * 1000.0, 2)
            results.append(
                {
                    "benchmark_id": "GOLDEN-2D",
                    "input_type": "Single 2D Slice (.png)",
                    "wall_ms": wall_2d,
                    "confidence_tier": res_2d["confidence_tier"],
                    "precision_decimals": classify_input_confidence_tier("2D")["precision_decimals"],
                    "midline_shift_mm": res_2d["midline_shift_mm"],
                    "uncertainty_score": res_2d["uncertainty_score"],
                    "stage_timings_ms": res_2d["stage_timings_ms"],
                    "top_structure": res_2d["affected_structures"][0]
                    if res_2d.get("affected_structures")
                    else None,
                }
            )
        finally:
            settings.storage_dir = orig_storage

    report = {
        "research_notice": "Research and educational prototype benchmark only. Not for clinical diagnosis.",
        "model_version": card.get("version", "sample-2d-v1.0") if card else "unloaded",
        "calibration": {
            "uncalibrated_ece": metrics.get("uncalibrated_ece"),
            "calibrated_ece": metrics.get("test_ece"),
            "temperature": metrics.get("temperature"),
            "test_auc": metrics.get("test_auc"),
            "test_accuracy": metrics.get("test_accuracy"),
        },
        "cases": results,
    }

    out_path = ROOT / "storage" / "golden_benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_benchmark()
    print(json.dumps(summary, indent=2))
