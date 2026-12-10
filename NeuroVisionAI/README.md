# NeuroVision AI

**AI-Assisted Brain MRI Analysis, NeuroGuard Reliability Monitoring & Interactive 3D Visualization Platform**

> **Research & Educational Prototype Only** — NeuroVision AI is not a clinical diagnostic system and must not be used for patient diagnosis or treatment decisions.

## Architecture Overview

NeuroVision AI separates application inference from heavy cloud-GPU model training:

- `frontend/` — React + TypeScript + Vite workbench (converted from the Astro prototype) with Case Intake, Case Library, Research Pipeline overview, and future Three.js / React Three Fiber 3D brain visualization.
- `backend/` — Python FastAPI service with SQLAlchemy (SQLite for local dev, PostgreSQL for Docker/production), NIfTI (`.nii` / `.nii.gz`, up to 500 MB) upload validation, and case lifecycle tracking.
- `ml_training/` — Independent cloud-GPU (Google Colab / Kaggle) PyTorch + MONAI training pipeline using patient-level splits on officially accessed BraTS 2021 data.
- `models/` — Validated exported model artifacts (`.onnx` / `.pt`) served by the backend for inference only.
- `storage/` — Git-ignored local storage for uploaded de-identified NIfTI files and generated artifacts.
- `datasets/` — Git-ignored placeholder for local references; raw BraTS MRI datasets stay in cloud storage (Google Drive / Colab).
- `docs/`, `scripts/`, `deployment/` — Architecture specs, local dev helpers, and deployment configuration (Vercel + Render / Docker Compose).

## Quick Start (Local)

### 1. Backend (Python 3.10+)
```powershell
cd NeuroVisionAI\backend
.\venv\Scripts\python.exe -m pytest
.\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

### 2. Frontend (React + Vite)
```powershell
cd NeuroVisionAI\frontend
npm install
npm run dev
```
Dashboard: http://localhost:5173
