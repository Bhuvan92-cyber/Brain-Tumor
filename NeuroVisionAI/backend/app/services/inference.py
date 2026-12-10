"""Inference, NeuroGuard OOD scoring, and lesion localization service."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import nibabel as nib
import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy import ndimage

from app.core.config import settings

TARGET_SIZE = (224, 224)
MODELS_DIR = Path(__file__).resolve().parents[3] / "models"
MODEL_PATH = MODELS_DIR / "tumor_classifier_2d.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"

_cached_model: Any = None
_cached_card: dict[str, Any] | None = None


def load_model_and_card() -> tuple[Any | None, dict[str, Any] | None]:
    global _cached_model, _cached_card
    if _cached_model is None and MODEL_PATH.exists():
        _cached_model = joblib.load(MODEL_PATH)
    if _cached_card is None and MODEL_CARD_PATH.exists():
        _cached_card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    return _cached_model, _cached_card


def _preprocess_2d_image(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw_0_1_float32, standardized_float32) at 224x224."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize(TARGET_SIZE, Image.Resampling.BICUBIC)
        raw01 = np.asarray(gray, dtype=np.float32) / 255.0
        std = float(raw01.std())
        standardized = (raw01 - float(raw01.mean())) / std if std > 1e-6 else raw01.copy()
        return raw01, standardized.astype(np.float32)


def _extract_features(tensor: np.ndarray) -> np.ndarray:
    h, w = tensor.shape
    pcts = np.percentile(tensor, [5, 25, 50, 75, 90, 95, 99])
    global_stats = np.array(
        [
            float(tensor.mean()),
            float(tensor.std()),
            float(tensor.max()),
            float((tensor > 1.5).mean()),
            float((tensor > 2.0).mean()),
        ],
        dtype=np.float32,
    )
    mid = w // 2
    left = tensor[:, :mid]
    right = np.fliplr(tensor[:, w - mid :])
    asym = np.abs(left - right)
    asym_stats = np.array(
        [
            float(asym.mean()),
            float(asym.max()),
            float(np.percentile(asym, 95)),
            float((asym > 1.0).mean()),
        ],
        dtype=np.float32,
    )
    gh, gw = h // 4, w // 4
    grid_feats: list[float] = []
    for r in range(4):
        for c in range(4):
            patch = tensor[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            grid_feats.append(float(patch.mean()))
            grid_feats.append(float(patch.max()))
    gx = float(np.abs(np.diff(tensor, axis=1)).mean())
    gy = float(np.abs(np.diff(tensor, axis=0)).mean())
    return np.concatenate(
        [
            pcts.astype(np.float32),
            global_stats,
            asym_stats,
            np.array(grid_feats, dtype=np.float32),
            np.array([gx, gy], dtype=np.float32),
        ]
    )


def _localize_lesion_2d(raw01: np.ndarray, mask_output_path: Path) -> dict[str, Any]:
    """Segment the dominant hyperintense asymmetric lesion inside the brain interior."""
    h, w = raw01.shape
    # Brain foreground mask (exclude dark background and erode outer skull/scalp ring)
    fg = raw01 > max(0.10, float(np.percentile(raw01, 35)))
    fg = ndimage.binary_fill_holes(fg)
    brain_interior = ndimage.binary_erosion(fg, iterations=10)
    if int(brain_interior.sum()) < 200:
        brain_interior = fg

    interior_vals = raw01[brain_interior]
    if interior_vals.size == 0:
        return {"detected": False, "centroid_x_pct": 50.0, "centroid_y_pct": 50.0, "area_pct": 0.0}

    # Use robust median & MAD so large tumors do not skew baseline statistics upward
    int_med = float(np.median(interior_vals))
    mad = float(np.median(np.abs(interior_vals - int_med)))
    robust_std = max(mad * 1.4826, float(interior_vals.std()) * 0.6, 1e-4)

    pos_asym = np.maximum(0.0, raw01 - np.fliplr(raw01))
    asym_med = float(np.median(pos_asym[brain_interior]))
    asym_scale = max(float(np.std(pos_asym[brain_interior])), 1e-4)

    score_map = (raw01 - int_med) / robust_std
    asym_score = (pos_asym - asym_med) / asym_scale
    combined = score_map + 0.85 * asym_score
    combined[~brain_interior] = -999.0

    # No percentile cap so large tumors/edema are captured completely, while symmetric T2 CSF is excluded
    hyperintense = raw01 > (int_med + 0.65 * robust_std)
    asymmetric = pos_asym > 0.08
    candidates = (combined > 1.35) & hyperintense & asymmetric & brain_interior
    candidates = ndimage.binary_opening(candidates, iterations=1)
    candidates = ndimage.binary_closing(candidates, iterations=2)

    labeled, num_features = ndimage.label(candidates)
    if num_features == 0:
        return {"detected": False, "centroid_x_pct": 50.0, "centroid_y_pct": 50.0, "area_pct": 0.0}

    sizes = ndimage.sum(candidates, labeled, range(1, num_features + 1))
    best_idx = int(np.argmax(sizes)) + 1
    lesion_mask = ndimage.binary_fill_holes(labeled == best_idx)
    area_px = int(lesion_mask.sum())
    if area_px < 20:
        return {"detected": False, "centroid_x_pct": 50.0, "centroid_y_pct": 50.0, "area_pct": 0.0}

    ys, xs = np.where(lesion_mask)
    cx_pct = round(float(xs.mean()) / w * 100.0, 1)
    cy_pct = round(float(ys.mean()) / h * 100.0, 1)
    area_pct = round(area_px / max(int(brain_interior.sum()), 1) * 100.0, 2)

    # Save transparent RGBA overlay PNG
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[lesion_mask] = [244, 63, 94, 155]  # rose-500 semi-transparent fill
    border = lesion_mask ^ ndimage.binary_erosion(lesion_mask, iterations=2)
    rgba[border] = [251, 146, 60, 240]  # orange-400 crisp contour
    Image.fromarray(rgba, mode="RGBA").save(mask_output_path)

    return {
        "detected": True,
        "centroid_x_pct": cx_pct,
        "centroid_y_pct": cy_pct,
        "area_pct": area_pct,
    }


def analyze_uploaded_2d_case(image_path: Path, case_code: str) -> dict[str, Any]:
    """Run trained 2D model + NeuroGuard OOD check + lesion localization on an uploaded 2D image."""
    model, card = load_model_and_card()
    if model is None or card is None:
        return {
            "status": "intake_complete",
            "predicted_label": None,
            "confidence": None,
            "ood_score": None,
            "tumor_x_pct": None,
            "tumor_y_pct": None,
            "tumor_area_pct": None,
            "has_mask": False,
            "notice": "Model weights not found; case stored for preprocessing.",
        }

    try:
        raw01, standardized = _preprocess_2d_image(image_path)
    except UnidentifiedImageError:
        return {
            "status": "intake_complete",
            "predicted_label": None,
            "confidence": None,
            "ood_score": None,
            "tumor_x_pct": None,
            "tumor_y_pct": None,
            "tumor_area_pct": None,
            "has_mask": False,
            "notice": "Image could not be decoded for 2D inference; stored as raw intake.",
        }
    feats = _extract_features(standardized).reshape(1, -1)
    prob = float(model.predict_proba(feats)[0, 1])

    # NeuroGuard OOD z-score distance against training distribution
    baseline = card.get("neuroguard_baseline", {})
    f_mean = np.array(baseline.get("feature_mean", feats[0]), dtype=np.float32)
    f_std = np.array(baseline.get("feature_std", np.ones_like(feats[0])), dtype=np.float32)
    ood_score = round(float(np.mean(np.abs(feats[0] - f_mean) / np.maximum(f_std, 1e-5))), 3)

    mask_path = Path(settings.storage_dir) / f"{case_code}_mask.png"
    loc = _localize_lesion_2d(raw01, mask_path) if prob >= 0.45 else {
        "detected": False,
        "centroid_x_pct": None,
        "centroid_y_pct": None,
        "area_pct": 0.0,
    }

    label = (
        "Tumor-like hyperintense region detected"
        if prob >= 0.5
        else "No dominant tumor-like pattern detected"
    )
    ood_flag = "High OOD shift — review required" if ood_score > 1.8 else "Within training distribution"

    return {
        "status": "inference_complete" if ood_score <= 1.8 else "flagged_for_review",
        "predicted_label": label,
        "confidence": round(prob, 4),
        "ood_score": ood_score,
        "tumor_x_pct": loc["centroid_x_pct"],
        "tumor_y_pct": loc["centroid_y_pct"],
        "tumor_z_pct": None,
        "tumor_area_pct": loc["area_pct"],
        "has_mask": bool(loc["detected"] and mask_path.exists()),
        "notice": (
            f"2D research inference ({card.get('version', 'v1')}) · NeuroGuard: {ood_flag} "
            f"(OOD={ood_score}). Approximate 2D-to-3D projection; upload 3D NIfTI for true 3D coordinates."
        ),
    }


def split_montage_if_detected(image_path: Path, output_dir: Path, case_code: str) -> list[Path]:
    """Detect a multi-slice MRI/CT contact-sheet montage (>=4 brain tiles) and split into slice PNGs."""
    try:
        with Image.open(image_path) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    except UnidentifiedImageError:
        return []

    h, w = gray.shape
    fg = gray > 0.12
    fg = ndimage.binary_closing(fg, iterations=3)
    fg = ndimage.binary_fill_holes(fg)
    labeled, n_comp = ndimage.label(fg)
    if n_comp < 4:
        return []

    min_area = (h * w) * 0.035  # each brain slice is at least 3.5% of the sheet
    slices = ndimage.find_objects(labeled)
    boxes: list[tuple[int, int, int, int]] = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        area = int((labeled[sl] == idx).sum())
        if area >= min_area:
            y0, y1 = sl[0].start, sl[0].stop
            x0, x1 = sl[1].start, sl[1].stop
            boxes.append((y0, x0, y1, x1))

    if len(boxes) < 4:
        return []

    # Sort top-to-bottom (row bands), then left-to-right
    boxes.sort(key=lambda b: (b[0] // max(h // 6, 1), b[1]))
    out_paths: list[Path] = []
    with Image.open(image_path) as img:
        gray_img = img.convert("L")
        for i, (y0, x0, y1, x1) in enumerate(boxes):
            crop = gray_img.crop((x0, y0, x1, y1)).resize(TARGET_SIZE, Image.Resampling.BICUBIC)
            p = output_dir / f"{case_code}_montage_{i:03d}.png"
            crop.save(p)
            out_paths.append(p)
    return out_paths


def stack_2d_slices_to_nifti(image_paths: list[Path], output_nifti_path: Path) -> Path:
    """Stack sorted 2D MRI/CT slices along the Z-axis into a 3D NIfTI (.nii.gz) volume."""
    slices: list[np.ndarray] = []
    for p in sorted(image_paths, key=lambda x: x.name.lower()):
        with Image.open(p) as img:
            gray = img.convert("L").resize(TARGET_SIZE, Image.Resampling.BICUBIC)
            slices.append(np.asarray(gray, dtype=np.float32))
    vol = np.stack(slices, axis=-1)  # (H, W, Z)
    nii = nib.Nifti1Image(vol, affine=np.eye(4, dtype=np.float32))
    nib.save(nii, str(output_nifti_path))
    return output_nifti_path


def analyze_3d_nifti_case(
    nifti_path: Path, case_code: str, is_stacked: bool = False
) -> dict[str, Any]:
    """Load 3D NIfTI (or stacked 2D-to-3D volume), compute 3D lesion centroid, and export slice preview."""
    try:
        nii = nib.as_closest_canonical(nib.load(str(nifti_path)))
        data = np.asarray(nii.get_fdata(), dtype=np.float32)
    except Exception:
        return {
            "status": "intake_complete",
            "predicted_label": None,
            "confidence": None,
            "ood_score": None,
            "tumor_x_pct": None,
            "tumor_y_pct": None,
            "tumor_z_pct": None,
            "tumor_area_pct": None,
            "has_mask": False,
            "notice": "NIfTI volume stored for preprocessing; could not decode 3D array automatically.",
        }

    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3 or data.shape[2] < 2:
        return {
            "status": "intake_complete",
            "predicted_label": None,
            "confidence": None,
            "ood_score": None,
            "tumor_x_pct": None,
            "tumor_y_pct": None,
            "tumor_z_pct": None,
            "tumor_area_pct": None,
            "has_mask": False,
            "notice": "3D NIfTI stored; requires >= 2 slices along Z-axis for volumetric localization.",
        }

    vmin, vmax = float(np.percentile(data, 1)), float(np.percentile(data, 99.5))
    vol01 = np.clip((data - vmin) / max(vmax - vmin, 1e-5), 0.0, 1.0)
    h, w, z_dim = vol01.shape

    fg = vol01 > max(0.10, float(np.percentile(vol01, 35)))
    fg = ndimage.binary_fill_holes(fg)
    interior = ndimage.binary_erosion(fg, iterations=2)
    if int(interior.sum()) < 500:
        interior = fg

    int_vals = vol01[interior]
    int_mean = float(int_vals.mean()) if int_vals.size else 0.0
    int_std = max(float(int_vals.std()), 1e-4) if int_vals.size else 1.0

    pos_asym = np.maximum(0.0, vol01 - np.flip(vol01, axis=1))
    asym_std = max(float(pos_asym[interior].std()), 1e-4) if int_vals.size else 1.0
    combined = ((vol01 - int_mean) / int_std) + 0.85 * (pos_asym / asym_std)
    combined[~interior] = -999.0

    hyper = vol01 > (int_mean + 1.15 * int_std)
    asymmetric = pos_asym > 0.10
    thresh = max(2.1, float(np.percentile(combined[interior], 94))) if int_vals.size else 999.0
    candidates = (combined > thresh) & hyper & asymmetric & interior
    labeled, num_features = ndimage.label(candidates)

    cx_pct = cy_pct = cz_pct = None
    vol_pct = 0.0
    best_z = z_dim // 2
    best_mask_3d = None

    if num_features > 0:
        sizes = ndimage.sum(candidates, labeled, range(1, num_features + 1))
        best_idx = int(np.argmax(sizes)) + 1
        best_mask_3d = labeled == best_idx
        if int(best_mask_3d.sum()) >= 25:
            ys, xs, zs = np.where(best_mask_3d)
            cx_pct = round(float(xs.mean()) / w * 100.0, 1)
            cy_pct = round(float(ys.mean()) / h * 100.0, 1)
            cz_pct = round(float(zs.mean()) / z_dim * 100.0, 1)
            vol_pct = round(float(best_mask_3d.sum()) / max(int(interior.sum()), 1) * 100.0, 2)
            # Pick axial slice with largest tumor cross-section
            z_counts = best_mask_3d.sum(axis=(0, 1))
            best_z = int(np.argmax(z_counts))

    # Save 2D axial preview + mask at best_z
    preview_path = Path(settings.storage_dir) / f"{case_code}_preview.png"
    slice_u8 = (vol01[:, :, best_z] * 255.0).astype(np.uint8)
    Image.fromarray(slice_u8, mode="L").resize(TARGET_SIZE, Image.Resampling.BICUBIC).save(preview_path)

    mask_path = Path(settings.storage_dir) / f"{case_code}_mask.png"
    has_mask = False
    if best_mask_3d is not None and cx_pct is not None:
        mask_slice = best_mask_3d[:, :, best_z]
        if np.any(mask_slice):
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[mask_slice] = [244, 63, 94, 155]
            border = mask_slice ^ ndimage.binary_erosion(mask_slice, iterations=1)
            rgba[border] = [251, 146, 60, 240]
            Image.fromarray(rgba, mode="RGBA").resize(TARGET_SIZE, Image.Resampling.NEAREST).save(mask_path)
            has_mask = True

    src_desc = "Stacked 2D-to-3D NIfTI" if is_stacked else "3D NIfTI"
    return {
        "status": "inference_complete" if cx_pct is not None else "intake_complete",
        "predicted_label": (
            f"3D hyperintense region localized ({h}x{w}x{z_dim})"
            if cx_pct is not None
            else f"{src_desc} ready ({h}x{w}x{z_dim})"
        ),
        "confidence": None,
        "ood_score": None,
        "tumor_x_pct": cx_pct,
        "tumor_y_pct": cy_pct,
        "tumor_z_pct": cz_pct,
        "tumor_area_pct": vol_pct,
        "has_mask": has_mask,
        "notice": (
            f"{src_desc} volumetric analysis ({h}x{w}x{z_dim}). "
            "Supervised 3D BraTS SegResNet model pending Phase 3 cloud training."
        ),
    }
