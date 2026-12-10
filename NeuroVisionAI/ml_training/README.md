# Cloud-GPU ML Training (`ml_training/`)

This directory is intentionally decoupled from the FastAPI application (`backend/`).

## Dataset Policy
- **Target Dataset**: BraTS 2021 Adult Glioma MRI benchmark (official Synapse / Kaggle registration required).
- **Privacy & Git Hygiene**: Never commit raw MRI data to GitHub. Keep datasets in Google Drive / Colab or the Git-ignored `datasets/` folder.
- **Splitting**: Always split by **patient ID**, never by 2D slice, to prevent data leakage.

## Planned Cloud Pipeline (Phase 3+)
1. Preprocessing & orientation/spacing normalization (MONAI).
2. 3D segmentation training (candidate architectures: 3D U-Net, SegResNet, or Swin UNETR).
3. Held-out and distribution-shifted evaluation (Dice, IoU, calibration).
4. NeuroGuard OOD / uncertainty calibration experiments.
5. Export validated model artifact + model card to `../models/`.
