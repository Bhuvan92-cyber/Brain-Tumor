# NeuroVision AI — System Architecture & Scientific Safeguards

## Core Principles
1. **Non-Diagnostic Research Prototype**: All UI surfaces, APIs, and reports must clearly state that NeuroVision AI is a research and educational prototype, not a clinical diagnostic tool.
2. **Separation of Training & Inference**: Heavy dataset preprocessing and model training (PyTorch + MONAI) run exclusively on cloud GPUs (`ml_training/`). The FastAPI backend (`backend/`) only loads validated exported models (`models/`) for inference.
3. **Honest Pipeline State**: Never fabricate or hardcode NeuroGuard, XAI, or anatomical segmentation results. Until a real model is connected, uploaded cases stop at `intake_complete` ("Ready for preprocessing").
4. **Scientific Safeguards**:
   - **NeuroGuard AI** (calibrated reliability, OOD/distribution shift, segmentation uncertainty, blind-spot logging) is strictly separate from **Explainable AI** (attribution/uncertainty maps) and raw softmax confidence.
   - **No unverified self-training**: Only human-validated ground-truth labels may enter controlled retraining experiments.
   - **Anatomical Proximity ≠ Involvement**: Distance measurements between a segmented tumor and nearby structures (e.g., hippocampus, amygdala, lateral ventricle, corpus callosum, brainstem, cerebellum) are geometric measurements only, never proof of tissue invasion.
   - **3D Visualization Design**: Tumor remains visually dominant (red/orange), while nearby anatomical structures use subtle, non-competing colors (cyan, green, purple). Mouse click-and-drag, wheel zoom, and pan are primary desktop controls, with webcam hand-tracking (MediaPipe) planned as a future extension.

## Upload Contract (Phase 1)
- Accepted formats: **NIfTI only** (`.nii`, `.nii.gz`)
- Maximum file size: **500 MB**
- Storage: Local Git-ignored `storage/` directory (with de-identification reminder at intake).
