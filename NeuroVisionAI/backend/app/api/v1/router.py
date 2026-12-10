import json
from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, Response
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import get_db
from app.models.case import ResearchCase
from app.services.excel_store import append_case_to_excel, sync_cases_to_excel
from app.services.inference import (
    analyze_3d_nifti_case,
    analyze_uploaded_2d_case,
    classify_input_confidence_tier,
    compute_affected_structures,
    compute_midline_shift_mm,
    compute_uncertainty_metadata,
    load_model_and_card,
    split_montage_if_detected,
    stack_2d_slices_to_nifti,
)
from app.schemas.case import (
    CaseResponse,
    DashboardSummaryResponse,
    EvaluationSummaryResponse,
    HealthResponse,
    ModuleStatus,
    NeuroGuardAlert,
    ResearchStatusResponse,
    StageLatencyStats,
)

router = APIRouter(prefix="/api/v1", tags=["neurovision"])

RESEARCH_NOTICE = (
    "Research and educational prototype only. Not for clinical diagnosis or treatment decisions."
)
CASE_INTAKE_NOTICE = (
    "Case intake complete. Scan stored for preprocessing; no model inference has run yet."
)
ALLOWED_EXTENSIONS = (".nii", ".nii.gz", ".jpg", ".jpeg", ".png")
IMAGE_2D_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _detect_extension(filename: str) -> str | None:
    lower = filename.lower().strip()
    for ext in (".nii.gz", ".nii", ".jpeg", ".jpg", ".png"):
        if lower.endswith(ext):
            return ext
    return None


def _normalize_affected_list(raw_json: str | None, case: ResearchCase) -> list[dict]:
    parsed: list[dict] = []
    if raw_json:
        try:
            loaded = json.loads(raw_json)
            if isinstance(loaded, list):
                parsed = loaded
        except Exception:
            parsed = []
    if not parsed and case.tumor_x_pct is not None:
        parsed = compute_affected_structures(
            case.tumor_x_pct, case.tumor_y_pct, case.tumor_z_pct, case.tumor_area_pct
        )
    normalized: list[dict] = []
    for item in parsed:
        dist = float(item.get("proximity_mm", item.get("distance_mm", 0.0)))
        overlap = float(item.get("overlap_pct", 0.0))
        status_label = item.get("proximity_status")
        if not status_label:
            if overlap > 0.0 or dist == 0.0:
                status_label = "Direct Overlap"
            elif dist < 15.0:
                status_label = "Adjacent / Compression Risk"
            else:
                status_label = "Distant"
        normalized.append(
            {
                "id": item.get("id", "unknown"),
                "name": item.get("name", "Unknown Structure"),
                "overlap_pct": overlap,
                "proximity_mm": dist,
                "distance_mm": dist,
                "proximity_status": status_label,
                "risk_level": item.get("risk_level", status_label),
                "plain_note": item.get("plain_note", ""),
            }
        )
    return normalized


def _to_case_response(case: ResearchCase) -> CaseResponse:
    midline = (
        case.midline_shift_mm
        if case.midline_shift_mm is not None
        else compute_midline_shift_mm(case.tumor_x_pct, case.tumor_area_pct)
    )
    tier_info = classify_input_confidence_tier(case.input_dimension)
    precision_decimals = int(tier_info["precision_decimals"])
    u_score, halo_scale = (
        (case.uncertainty_score, case.uncertainty_halo_scale)
        if case.uncertainty_score is not None and case.uncertainty_halo_scale is not None
        else compute_uncertainty_metadata(case.input_dimension, case.confidence, case.ood_score)
    )
    timings: dict[str, float] = {}
    if case.stage_timings_json:
        try:
            loaded_t = json.loads(case.stage_timings_json)
            if isinstance(loaded_t, dict):
                timings = loaded_t
        except Exception:
            timings = {}

    normalized_affected = _normalize_affected_list(case.affected_structures_json, case)
    for item in normalized_affected:
        item["overlap_pct"] = round(float(item["overlap_pct"]), precision_decimals)

    return CaseResponse(
        id=case.id,
        case_code=case.case_code,
        title=case.title,
        patient_ref=case.patient_ref,
        institution=case.institution,
        patient_age=case.patient_age,
        patient_sex=case.patient_sex,
        sequence_type=case.sequence_type,
        field_strength=case.field_strength,
        region_of_interest=case.region_of_interest,
        notes=case.notes,
        deidentified_confirmed=case.deidentified_confirmed,
        original_filename=case.original_filename,
        input_dimension=case.input_dimension,
        file_size_bytes=case.file_size_bytes,
        status=case.status,
        predicted_label=case.predicted_label,
        confidence=case.confidence,
        ood_score=case.ood_score,
        tumor_x_pct=case.tumor_x_pct,
        tumor_y_pct=case.tumor_y_pct,
        tumor_z_pct=case.tumor_z_pct,
        tumor_area_pct=case.tumor_area_pct,
        midline_shift_mm=midline,
        confidence_tier=case.confidence_tier or tier_info["tier"],
        confidence_tier_label=tier_info["label"],
        precision_decimals=precision_decimals,
        uncertainty_score=u_score,
        uncertainty_halo_scale=halo_scale,
        stage_timings_ms=timings,
        has_mask=case.has_mask,
        affected_structures=normalized_affected,
        created_at=case.created_at,
        notice=case.analysis_notice or CASE_INTAKE_NOTICE,
    )


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        research_notice=RESEARCH_NOTICE,
    )


@router.get("/evaluation/summary", response_model=EvaluationSummaryResponse)
def evaluation_summary(db: Session = Depends(get_db)) -> EvaluationSummaryResponse:
    _, card = load_model_and_card()
    metrics = card.get("metrics", {}) if card else {}
    cases = db.query(ResearchCase).all()

    tier_counts: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    shifts: list[float] = []
    uncertainties: list[float] = []
    stage_samples: dict[str, list[float]] = {}

    for c in cases:
        tier = c.confidence_tier or classify_input_confidence_tier(c.input_dimension)["tier"]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
        if c.midline_shift_mm is not None:
            shifts.append(float(c.midline_shift_mm))
        if c.uncertainty_score is not None:
            uncertainties.append(float(c.uncertainty_score))
        if c.stage_timings_json:
            try:
                parsed = json.loads(c.stage_timings_json)
                if isinstance(parsed, dict):
                    for k, v in parsed.items():
                        if isinstance(v, (int, float)):
                            stage_samples.setdefault(str(k), []).append(float(v))
            except Exception:
                pass

    stage_latency = [
        StageLatencyStats(
            stage=stage,
            samples=len(vals),
            mean_ms=round(sum(vals) / len(vals), 2),
            max_ms=round(max(vals), 2),
        )
        for stage, vals in sorted(stage_samples.items())
    ]

    return EvaluationSummaryResponse(
        model_version=card.get("version", "sample-2d-v1.0") if card else "unloaded",
        val_auc=metrics.get("val_auc"),
        test_auc=metrics.get("test_auc"),
        test_accuracy=metrics.get("test_accuracy"),
        uncalibrated_ece=metrics.get("uncalibrated_ece"),
        calibrated_ece=metrics.get("test_ece"),
        temperature=metrics.get("temperature"),
        total_cases=len(cases),
        tier_counts=tier_counts,
        mean_midline_shift_mm=round(sum(shifts) / len(shifts), 2) if shifts else None,
        mean_uncertainty_score=round(sum(uncertainties) / len(uncertainties), 3) if uncertainties else None,
        stage_latency=stage_latency,
        research_notice=RESEARCH_NOTICE,
    )


@router.get("/dashboard/summary", response_model=DashboardSummaryResponse)
def dashboard_summary(db: Session = Depends(get_db)) -> DashboardSummaryResponse:
    total_cases = db.query(func.count(ResearchCase.id)).scalar() or 0
    intake_complete = (
        db.query(func.count(ResearchCase.id))
        .filter(ResearchCase.status == "intake_complete")
        .scalar()
        or 0
    )
    flagged_count = (
        db.query(func.count(ResearchCase.id))
        .filter(ResearchCase.status == "flagged_for_review")
        .scalar()
        or 0
    )
    _, card = load_model_and_card()
    has_model = card is not None
    val_auc = card.get("metrics", {}).get("val_auc") if card else None

    all_cases = db.query(ResearchCase).order_by(desc(ResearchCase.created_at)).all()
    alerts: list[NeuroGuardAlert] = []
    for c in all_cases:
        if c.status == "flagged_for_review" or (c.ood_score is not None and c.ood_score > 1.8):
            alerts.append(
                NeuroGuardAlert(
                    case_code=c.case_code,
                    severity="High",
                    message=f"High OOD shift (OOD={c.ood_score}) on {c.field_strength} {c.input_dimension} scan — flagged for human review.",
                )
            )
        elif "7.0" in c.field_strength:
            alerts.append(
                NeuroGuardAlert(
                    case_code=c.case_code,
                    severity="Medium",
                    message=f"7.0 T ultra-high-field acquisition ({c.original_filename}) — underrepresented in 2D training set.",
                )
            )
        elif c.ood_score is not None and c.ood_score > 1.0:
            alerts.append(
                NeuroGuardAlert(
                    case_code=c.case_code,
                    severity="Low",
                    message=f"Moderate distribution shift (OOD={c.ood_score}) on {c.region_of_interest}.",
                )
            )

    return DashboardSummaryResponse(
        total_cases=total_cases,
        intake_complete_cases=intake_complete,
        trained_models_count=1 if has_model else 0,
        mean_validation_auc=val_auc,
        open_blind_spot_alerts=len(alerts),
        max_upload_mb=settings.max_upload_bytes // (1024 * 1024),
        accepted_formats=list(ALLOWED_EXTENSIONS),
        research_notice=RESEARCH_NOTICE,
        neuroguard_alerts=alerts[:6],
        modules=[
            ModuleStatus(
                name="MRI / CT Case Intake",
                status="active",
                description="De-identified 3D NIfTI (.nii/.nii.gz) & 2D MRI/CT (.jpg/.png) upload up to 500 MB.",
            ),
            ModuleStatus(
                name="Preprocessing & Inference",
                status="pending_model",
                description="Cloud-GPU trained MONAI/PyTorch model integration scheduled in Phase 2-3.",
            ),
            ModuleStatus(
                name="NeuroGuard AI",
                status="pending_model",
                description="Calibrated reliability, OOD detection, and blind-spot logging.",
            ),
            ModuleStatus(
                name="Explainable AI & 3D Anatomy",
                status="pending_model",
                description="Mouse-driven 3D viewer, subtle anatomy highlighting, and attribution maps.",
            ),
        ],
    )


@router.get("/research/status", response_model=ResearchStatusResponse)
def research_status(db: Session = Depends(get_db)) -> ResearchStatusResponse:
    _, card = load_model_and_card()
    registry = []
    audit_metrics = []
    calibration_bins = []
    jobs = [
        {
            "id": "TRAIN-2D-001",
            "name": "ExtraTrees 2D Tumor Baseline (sample-2d-v1.0)",
            "status": "Complete" if card else "Queued",
            "progress": 100 if card else 0,
            "detail": "Local CPU · 158 train / 34 val / 36 test deduplicated MRI slices",
        },
        {
            "id": "TRAIN-3D-BRATS",
            "name": "MONAI SegResNet 3D (BraTS 2021)",
            "status": "Queued",
            "progress": 0,
            "detail": "Cloud GPU script ready in ml_training/brats2021_3d_segmentation.py",
        },
    ]

    blind_spots: list[dict] = []
    if card:
        metrics = card.get("metrics", {})
        registry.append(
            {
                "version": card.get("version", "sample-2d-v1.0"),
                "released": "Local Sample Training",
                "val_auc": metrics.get("val_auc", 0.0),
                "calib_ece": metrics.get("test_ece", 0.0),
                "notes": f"Test Acc: {metrics.get('test_accuracy', 0.0):.2%}, Test AUC: {metrics.get('test_auc', 0.0):.3f}",
            }
        )
        audit_metrics = [
            {"label": "Val AUC", "value": metrics.get("val_auc", 0.0)},
            {"label": "Test AUC", "value": metrics.get("test_auc", 0.0)},
            {"label": "Test Acc", "value": metrics.get("test_accuracy", 0.0)},
            {"label": "Precision", "value": metrics.get("test_precision", 0.0)},
            {"label": "Recall", "value": metrics.get("test_recall", 0.0)},
        ]
        calibration_bins = card.get("calibration_bins", [])
        if metrics.get("test_ece", 0.0) > 0.10:
            blind_spots.append(
                {
                    "title": "Probability calibration drift (ECE > 0.10)",
                    "severity": "Medium",
                    "summary": f"Held-out test ECE is {metrics.get('test_ece', 0.0):.4f}; raw probabilities need temperature scaling.",
                    "remediation": "Apply Platt/temperature scaling on validation split in Phase 4.",
                }
            )
        blind_spots.append(
            {
                "title": "Single-slice 2D depth limitation",
                "severity": "High",
                "summary": "2D sample model lacks Z-axis depth and BraTS pixel-level ground-truth masks.",
                "remediation": "Run ml_training/brats2021_3d_segmentation.py on cloud GPU with 3D NIfTI volumes.",
            }
        )

    cases = db.query(ResearchCase).order_by(desc(ResearchCase.created_at)).all()
    by_field: dict[str, list[float]] = {"1.5 T": [], "3.0 T": [], "7.0 T": []}
    flagged_cases = 0
    for c in cases:
        if c.ood_score is not None:
            key = c.field_strength if c.field_strength in by_field else "3.0 T"
            by_field[key].append(c.ood_score)
        if c.status == "flagged_for_review" or (c.ood_score is not None and c.ood_score > 1.8):
            flagged_cases += 1

    if flagged_cases > 0:
        blind_spots.insert(
            0,
            {
                "title": f"Out-of-distribution uploaded scans ({flagged_cases} case(s))",
                "severity": "Critical",
                "summary": f"{flagged_cases} uploaded scan(s) exceeded OOD threshold (1.8) and were routed to flagged_for_review.",
                "remediation": "Human expert verification required before any retraining inclusion.",
            },
        )

    ood_by_field = [
        {
            "field": f,
            "count": len(vals),
            "mean_ood": round(sum(vals) / len(vals), 3) if vals else 0.0,
            "max_ood": round(max(vals), 3) if vals else 0.0,
        }
        for f, vals in by_field.items()
    ]

    return ResearchStatusResponse(
        phase="Phase 2-3 — 2D Sample Baseline Active (3D BraTS Ready)",
        cluster_status="2D baseline trained; 3D cloud-GPU BraTS pipeline ready in ml_training/",
        active_training_jobs=jobs,
        model_registry=registry,
        audit_metrics=audit_metrics,
        calibration_bins=calibration_bins,
        ood_by_field=ood_by_field,
        blind_spot_registry=blind_spots,
        research_notice=RESEARCH_NOTICE,
    )


@router.get("/cases", response_model=list[CaseResponse])
def list_cases(db: Session = Depends(get_db)) -> list[CaseResponse]:
    rows = db.query(ResearchCase).order_by(desc(ResearchCase.created_at)).all()
    return [_to_case_response(row) for row in rows]


@router.get("/cases/export/excel")
def export_cases_excel(db: Session = Depends(get_db)):
    rows = db.query(ResearchCase).order_by(desc(ResearchCase.created_at)).all()
    excel_path = Path(settings.storage_dir) / "research_cases.xlsx"
    sync_cases_to_excel(rows, excel_path)
    return FileResponse(
        excel_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename="research_cases.xlsx",
    )


@router.get("/cases/{case_id}", response_model=CaseResponse)
def get_case(case_id: int, db: Session = Depends(get_db)) -> CaseResponse:
    row = db.query(ResearchCase).filter(ResearchCase.id == case_id).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    return _to_case_response(row)


@router.get("/cases/{case_id}/preview")
def get_case_preview(case_id: int, db: Session = Depends(get_db)):
    row = db.query(ResearchCase).filter(ResearchCase.id == case_id).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    if row.preview_blob:
        media = "image/png" if row.input_dimension != "2D" else "image/jpeg"
        return Response(content=row.preview_blob, media_type=media)
    if row.input_dimension == "2D":
        file_path = Path(settings.storage_dir) / row.stored_filename
    else:
        file_path = Path(settings.storage_dir) / f"{row.case_code}_preview.png"
    if not file_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preview image not found")
    return FileResponse(file_path)


@router.get("/cases/{case_id}/mask")
def get_case_mask(case_id: int, db: Session = Depends(get_db)):
    row = db.query(ResearchCase).filter(ResearchCase.id == case_id).first()
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Case not found")
    if row.mask_blob:
        return Response(content=row.mask_blob, media_type="image/png")
    mask_path = Path(settings.storage_dir) / f"{row.case_code}_mask.png"
    if not mask_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Segmentation mask not found")
    return FileResponse(mask_path)


@router.post("/cases", response_model=CaseResponse, status_code=status.HTTP_201_CREATED)
async def create_case(
    title: str = Form(...),
    patient_ref: str = Form(...),
    institution: str = Form("Research Site"),
    patient_age: str = Form("Unspecified"),
    patient_sex: str = Form("Unspecified"),
    sequence_type: str = Form("T1c + FLAIR"),
    field_strength: str = Form("3.0 T"),
    region_of_interest: str = Form("Undetermined"),
    notes: str = Form(""),
    deidentified_confirmed: bool = Form(...),
    mri_file: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
) -> CaseResponse:
    if not deidentified_confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You must confirm the MRI volume is de-identified before uploading.",
        )
    if not mri_file:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No scan files uploaded.")

    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    case_code = f"NV-{uuid4().hex[:8].upper()}"

    # Validate extensions for all uploaded files
    suffixes: list[str] = []
    for f in mri_file:
        fname = f.filename or ""
        sfx = _detect_extension(fname)
        if sfx is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Supported formats: 3D NIfTI (.nii, .nii.gz) or 2D MRI/CT images (.jpg, .jpeg, .png).",
            )
        suffixes.append(sfx)

    is_multi_2d = len(mri_file) >= 2
    if is_multi_2d and any(s not in IMAGE_2D_EXTENSIONS for s in suffixes):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Multi-file upload is for stacking 2D MRI/CT slices (.jpg, .jpeg, .png) into 3D.",
        )

    total_bytes = 0
    chunk_size = 1024 * 1024
    saved_paths: list[Path] = []

    try:
        for idx, upload in enumerate(mri_file):
            sfx = suffixes[idx]
            part_name = f"{case_code}_slice_{idx:04d}{sfx}" if is_multi_2d else f"{case_code}{sfx}"
            target_path = Path(settings.storage_dir) / part_name
            with target_path.open("wb") as out_file:
                while True:
                    chunk = await upload.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_upload_bytes:
                        out_file.close()
                        for p in saved_paths + [target_path]:
                            p.unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"Upload exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
                        )
                    out_file.write(chunk)
            saved_paths.append(target_path)
            await upload.close()
    except HTTPException:
        raise
    except Exception:
        for p in saved_paths:
            p.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        for p in saved_paths:
            p.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")

    if is_multi_2d:
        input_dimension = "3D-Stacked"
        stored_filename = f"{case_code}.nii.gz"
        stacked_path = Path(settings.storage_dir) / stored_filename
        stack_2d_slices_to_nifti(saved_paths, stacked_path)
        display_filename = f"{len(mri_file)} stacked 2D slices -> {stored_filename}"
        analysis = analyze_3d_nifti_case(stacked_path, case_code, is_stacked=True)
    elif suffixes[0] in IMAGE_2D_EXTENSIONS:
        montage_slices = split_montage_if_detected(saved_paths[0], Path(settings.storage_dir), case_code)
        if len(montage_slices) >= 4:
            input_dimension = "3D-Stacked"
            stored_filename = f"{case_code}.nii.gz"
            stacked_path = Path(settings.storage_dir) / stored_filename
            stack_2d_slices_to_nifti(montage_slices, stacked_path)
            display_filename = f"{Path(mri_file[0].filename or stored_filename).name} ({len(montage_slices)} montage slices -> 3D)"
            analysis = analyze_3d_nifti_case(stacked_path, case_code, is_stacked=True)
        else:
            input_dimension = "2D"
            stored_filename = saved_paths[0].name
            display_filename = Path(mri_file[0].filename or stored_filename).name
            analysis = analyze_uploaded_2d_case(saved_paths[0], case_code)
    else:
        input_dimension = "3D"
        stored_filename = saved_paths[0].name
        display_filename = Path(mri_file[0].filename or stored_filename).name
        analysis = analyze_3d_nifti_case(saved_paths[0], case_code, is_stacked=False)

    # Read scan, preview, and mask bytes into DB BLOBs (up to 50 MB per BLOB for online PostgreSQL)
    max_blob = 50 * 1024 * 1024
    main_scan_path = Path(settings.storage_dir) / stored_filename
    scan_blob = (
        main_scan_path.read_bytes()
        if main_scan_path.exists() and main_scan_path.stat().st_size <= max_blob
        else None
    )
    if input_dimension == "2D":
        preview_blob = scan_blob
    else:
        p_path = Path(settings.storage_dir) / f"{case_code}_preview.png"
        preview_blob = p_path.read_bytes() if p_path.exists() else None
    m_path = Path(settings.storage_dir) / f"{case_code}_mask.png"
    mask_blob = m_path.read_bytes() if m_path.exists() else None

    record = ResearchCase(
        case_code=case_code,
        title=title.strip(),
        patient_ref=patient_ref.strip(),
        institution=institution.strip() or "Research Site",
        patient_age=patient_age.strip() or "Unspecified",
        patient_sex=patient_sex.strip() or "Unspecified",
        sequence_type=sequence_type.strip(),
        field_strength=field_strength.strip(),
        region_of_interest=region_of_interest.strip(),
        notes=notes.strip(),
        deidentified_confirmed=True,
        original_filename=display_filename,
        stored_filename=stored_filename,
        input_dimension=input_dimension,
        file_size_bytes=total_bytes,
        status=analysis["status"],
        predicted_label=analysis["predicted_label"],
        confidence=analysis["confidence"],
        ood_score=analysis["ood_score"],
        tumor_x_pct=analysis["tumor_x_pct"],
        tumor_y_pct=analysis["tumor_y_pct"],
        tumor_z_pct=analysis.get("tumor_z_pct"),
        tumor_area_pct=analysis["tumor_area_pct"],
        midline_shift_mm=analysis.get("midline_shift_mm"),
        confidence_tier=analysis.get("confidence_tier"),
        uncertainty_score=analysis.get("uncertainty_score"),
        uncertainty_halo_scale=analysis.get("uncertainty_halo_scale"),
        stage_timings_json=json.dumps(analysis.get("stage_timings_ms", {})),
        has_mask=analysis["has_mask"],
        affected_structures_json=json.dumps(analysis.get("affected_structures", [])),
        analysis_notice=analysis["notice"],
        scan_blob=scan_blob,
        preview_blob=preview_blob,
        mask_blob=mask_blob,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    append_case_to_excel(record, Path(settings.storage_dir) / "research_cases.xlsx")
    return _to_case_response(record)
