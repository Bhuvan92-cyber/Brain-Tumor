"""Train and evaluate a calibrated 2D tumor detection baseline on datasets/preprocessed_sample.

Outputs:
- models/tumor_classifier_2d.joblib
- models/model_card.json (real held-out val/test metrics + training distribution stats for NeuroGuard)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def fit_temperature(val_probs: np.ndarray, y_val: np.ndarray) -> float:
    """Fit post-hoc temperature scalar T on validation logits to minimize NLL/ECE."""
    logits = _logit(val_probs)
    best_t = 1.0
    best_loss = float("inf")
    for t in np.linspace(0.4, 4.0, 181):
        scaled = _sigmoid(logits / float(t))
        loss = float(log_loss(y_val, scaled, labels=[0, 1]))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 3)


def extract_features(tensor: np.ndarray) -> np.ndarray:
    """Extract deterministic intensity, asymmetry, and spatial-grid features from a 224x224 scan."""
    h, w = tensor.shape
    # Global percentiles & moments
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

    # Left-right hemispheric asymmetry (tumors frequently break bilateral symmetry)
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

    # 4x4 spatial grid mean & max (16*2 = 32 features)
    gh, gw = h // 4, w // 4
    grid_feats: list[float] = []
    for r in range(4):
        for c in range(4):
            patch = tensor[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
            grid_feats.append(float(patch.mean()))
            grid_feats.append(float(patch.max()))

    # Gradient / edge energy
    gx = np.abs(np.diff(tensor, axis=1)).mean()
    gy = np.abs(np.diff(tensor, axis=0)).mean()
    grad_stats = np.array([float(gx), float(gy)], dtype=np.float32)

    return np.concatenate([pcts.astype(np.float32), global_stats, asym_stats, np.array(grid_feats, dtype=np.float32), grad_stats])


def load_split(split_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for label_name, y_val in (("yes", 1), ("no", 0)):
        folder = split_dir / label_name
        if not folder.exists():
            continue
        for npy_path in sorted(folder.glob("*.npy")):
            arr = np.load(npy_path)
            xs.append(extract_features(arr))
            ys.append(y_val)
    return np.vstack(xs), np.array(ys, dtype=np.int64)


def compute_ece_and_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    bin_points: list[dict] = []
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(probs[mask].mean())
        ece += (float(mask.sum()) / n) * abs(acc - conf)
        bin_points.append(
            {
                "confidence": round(conf, 3),
                "observed_frequency": round(acc, 3),
                "count": int(mask.sum()),
            }
        )
    return round(ece, 4), bin_points


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    prep_dir = root / "datasets" / "preprocessed_sample"
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split(prep_dir / "train")
    x_val, y_val = load_split(prep_dir / "val")
    x_test, y_test = load_split(prep_dir / "test")

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=2,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    clf.fit(x_train, y_train)

    val_probs = clf.predict_proba(x_val)[:, 1]
    raw_test_probs = clf.predict_proba(x_test)[:, 1]
    temperature = fit_temperature(val_probs, y_val)
    test_probs = _sigmoid(_logit(raw_test_probs) / temperature)
    test_preds = (test_probs >= 0.5).astype(int)

    val_auc = round(float(roc_auc_score(y_val, val_probs)), 4)
    test_auc = round(float(roc_auc_score(y_test, test_probs)), 4)
    test_acc = round(float(accuracy_score(y_test, test_preds)), 4)
    test_prec = round(float(precision_score(y_test, test_preds, zero_division=0)), 4)
    test_rec = round(float(recall_score(y_test, test_preds, zero_division=0)), 4)
    uncalibrated_ece, _ = compute_ece_and_bins(y_test, raw_test_probs)
    test_ece, calib_bins = compute_ece_and_bins(y_test, test_probs)

    # Save training feature mean/std for NeuroGuard OOD z-score distance
    train_mean = x_train.mean(axis=0).tolist()
    train_std = np.maximum(x_train.std(axis=0), 1e-5).tolist()

    model_path = models_dir / "tumor_classifier_2d.joblib"
    joblib.dump(clf, model_path)

    model_card = {
        "version": "sample-2d-v1.0",
        "architecture": "ExtraTreesClassifier (intensity + bilateral-asymmetry + 4x4 spatial grid)",
        "dataset": "datasets/preprocessed_sample (deduplicated 228 unique 2D MRI slices)",
        "splits": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
        "metrics": {
            "val_auc": val_auc,
            "test_auc": test_auc,
            "test_accuracy": test_acc,
            "test_precision": test_prec,
            "test_recall": test_rec,
            "uncalibrated_ece": uncalibrated_ece,
            "temperature": temperature,
            "test_ece": test_ece,
        },
        "calibration_bins": calib_bins,
        "neuroguard_baseline": {
            "feature_mean": train_mean,
            "feature_std": train_std,
        },
        "limitations": (
            "Trained on 228 2D MRI slices for binary tumor presence; spatial lesion mask uses "
            "brain-interior hyperintensity segmentation until 3D BraTS pixel-level masks are trained."
        ),
    }
    card_path = models_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    print("Saved model to:", model_path)
    print("Metrics:", json.dumps(model_card["metrics"], indent=2))


if __name__ == "__main__":
    main()
