import io
import os
from pathlib import Path

os.environ["DATABASE_URL"] = "sqlite:///./test_neurovision.db"

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.core.config import Settings, settings
from app.db.database import Base, engine
from app.main import app


def _setup_test_env(tmp_path: Path) -> None:
    settings.storage_dir = tmp_path / "storage"
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    settings.max_upload_bytes = 500 * 1024 * 1024
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def test_root_health_and_dashboard_summary(tmp_path: Path) -> None:
    _setup_test_env(tmp_path)
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "not for clinical diagnosis" in root.json()["notice"].lower()

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "not for clinical diagnosis" in body["research_notice"].lower()

        summary = client.get("/api/v1/dashboard/summary")
        assert summary.status_code == 200
        s_body = summary.json()
        assert s_body["max_upload_mb"] == 500
        assert ".nii" in s_body["accepted_formats"]
        assert ".jpg" in s_body["accepted_formats"]
        assert s_body["total_cases"] == 0
        assert s_body["trained_models_count"] == 1

        research = client.get("/api/v1/research/status")
        assert research.status_code == 200
        assert len(research.json()["model_registry"]) == 1
        assert len(research.json()["calibration_bins"]) >= 1


def test_create_case_nifti_and_nii_gz_and_fetch_detail(tmp_path: Path) -> None:
    _setup_test_env(tmp_path)
    with TestClient(app) as client:
        for fname in ("scan_t1.nii", "brain_t1c.nii.gz"):
            resp = client.post(
                "/api/v1/cases",
                data={
                    "title": f"Case {fname}",
                    "patient_ref": "SUBJ-002",
                    "sequence_type": "T1c + FLAIR",
                    "field_strength": "3.0 T",
                    "region_of_interest": "Frontal lobe",
                    "notes": "De-identified research intake",
                    "deidentified_confirmed": "true",
                },
                files={"mri_file": (fname, b"fake-nifti-bytes", "application/octet-stream")},
            )
            assert resp.status_code == 201
            created = resp.json()
            assert created["status"] == "intake_complete"
            assert created["original_filename"] == fname
            assert created["input_dimension"] == "3D"
            assert created["confidence_tier"] == "high"
            assert created["confidence_tier_label"] == "Exact 3D Volume"
            assert created["precision_decimals"] == 1
            assert created["file_size_bytes"] == len(b"fake-nifti-bytes")

        buf = io.BytesIO()
        img = Image.new("L", (128, 128), color=10)
        draw = ImageDraw.Draw(img)
        draw.ellipse((20, 20, 108, 108), fill=90)
        draw.ellipse((35, 38, 55, 58), fill=245)
        img.save(buf, format="JPEG")
        jpeg_bytes = buf.getvalue()

        img_resp = client.post(
            "/api/v1/cases",
            data={
                "title": "2D MRI Slice Case",
                "patient_ref": "SUBJ-2D",
                "deidentified_confirmed": "true",
            },
            files={"mri_file": ("slice.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert img_resp.status_code == 201
        img_case = img_resp.json()
        assert img_case["input_dimension"] == "2D"
        assert img_case["confidence_tier"] == "low"
        assert img_case["precision_decimals"] == 0
        assert img_case["uncertainty_score"] is not None
        assert img_case["uncertainty_halo_scale"] >= 1.12
        assert "total_ms" in img_case["stage_timings_ms"]
        assert img_case["predicted_label"] is not None
        if img_case["tumor_x_pct"] is not None:
            assert img_case["tumor_x_pct"] < 48.0  # strictly left hemisphere, no mirror leakage
            assert len(img_case["affected_structures"]) == 5
        preview = client.get(f"/api/v1/cases/{img_case['id']}/preview")
        assert preview.status_code == 200
        assert preview.content == jpeg_bytes

        # Delete local files to prove preview & mask are served directly from DB BLOBs
        for f in settings.storage_dir.glob(f"{img_case['case_code']}*"):
            f.unlink(missing_ok=True)
        preview_from_db = client.get(f"/api/v1/cases/{img_case['id']}/preview")
        assert preview_from_db.status_code == 200
        assert preview_from_db.content == jpeg_bytes

        # Multi-slice 2D stack -> 3D NIfTI volume
        stack_resp = client.post(
            "/api/v1/cases",
            data={
                "title": "Stacked 3D Case",
                "patient_ref": "SUBJ-STACK",
                "deidentified_confirmed": "true",
            },
            files=[
                ("mri_file", ("slice_01.jpg", jpeg_bytes, "image/jpeg")),
                ("mri_file", ("slice_02.jpg", jpeg_bytes, "image/jpeg")),
                ("mri_file", ("slice_03.jpg", jpeg_bytes, "image/jpeg")),
            ],
        )
        assert stack_resp.status_code == 201
        stacked = stack_resp.json()
        assert stacked["input_dimension"] == "3D-Stacked"
        assert stacked["confidence_tier"] == "medium"
        assert stacked["confidence_tier_label"] == "Stacked Montage (Approx.)"
        assert stacked["precision_decimals"] == 0
        assert "edt_and_shift_ms" in stacked["stage_timings_ms"]
        assert len(stacked["affected_structures"]) == 5
        assert stacked["midline_shift_mm"] is not None
        assert 0.0 <= stacked["midline_shift_mm"] <= 25.0
        for st in stacked["affected_structures"]:
            assert "overlap_pct" in st
            assert "proximity_mm" in st
            assert st["proximity_status"] in {
                "Direct Overlap",
                "Adjacent / Compression Risk",
                "Distant",
            }
        stack_preview = client.get(f"/api/v1/cases/{stacked['id']}/preview")
        assert stack_preview.status_code == 200

        # 2x2 Montage contact-sheet image -> auto-split into 3D-Stacked
        mbuf = io.BytesIO()
        mimg = Image.new("L", (240, 240), color=5)
        mdraw = ImageDraw.Draw(mimg)
        for gy in (10, 130):
            for gx in (10, 130):
                mdraw.ellipse((gx, gy, gx + 90, gy + 90), fill=95)
                mdraw.ellipse((gx + 18, gy + 22, gx + 34, gy + 38), fill=240)
        mimg.save(mbuf, format="JPEG")
        montage_resp = client.post(
            "/api/v1/cases",
            data={
                "title": "Montage 2x2 Case",
                "patient_ref": "SUBJ-MONTAGE",
                "deidentified_confirmed": "true",
            },
            files={"mri_file": ("montage.jpg", mbuf.getvalue(), "image/jpeg")},
        )
        assert montage_resp.status_code == 201
        assert montage_resp.json()["input_dimension"] == "3D-Stacked"

        detail = client.get(f"/api/v1/cases/{created['id']}")
        assert detail.status_code == 200
        assert detail.json()["case_code"] == created["case_code"]

        list_resp = client.get("/api/v1/cases")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) == 5

        excel_path = settings.storage_dir / "research_cases.xlsx"
        assert excel_path.exists()
        excel_resp = client.get("/api/v1/cases/export/excel")
        assert excel_resp.status_code == 200
        assert "spreadsheetml" in excel_resp.headers["content-type"]


def test_reject_invalid_extension_unconfirmed_deid_and_empty_file(tmp_path: Path) -> None:
    _setup_test_env(tmp_path)
    with TestClient(app) as client:
        bad_ext = client.post(
            "/api/v1/cases",
            data={
                "title": "Invalid DICOM test",
                "patient_ref": "SUBJ-001",
                "deidentified_confirmed": "true",
            },
            files={"mri_file": ("scan.dcm", b"not-a-nifti", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400
        assert "supported formats" in bad_ext.json()["detail"].lower()

        no_deid = client.post(
            "/api/v1/cases",
            data={
                "title": "Missing deid",
                "patient_ref": "SUBJ-003",
                "deidentified_confirmed": "false",
            },
            files={"mri_file": ("scan.nii", b"nifti-bytes", "application/octet-stream")},
        )
        assert no_deid.status_code == 400

        empty_file = client.post(
            "/api/v1/cases",
            data={
                "title": "Empty file",
                "patient_ref": "SUBJ-004",
                "deidentified_confirmed": "true",
            },
            files={"mri_file": ("empty.nii", b"", "application/octet-stream")},
        )
        assert empty_file.status_code == 400


def test_reject_oversize_upload_and_missing_case(tmp_path: Path) -> None:
    _setup_test_env(tmp_path)
    settings.max_upload_bytes = 10  # temporarily set 10-byte limit for test
    try:
        with TestClient(app) as client:
            too_big = client.post(
                "/api/v1/cases",
                data={
                    "title": "Oversize test",
                    "patient_ref": "SUBJ-005",
                    "deidentified_confirmed": "true",
                },
                files={"mri_file": ("big.nii.gz", b"0123456789ABCDEF", "application/gzip")},
            )
            assert too_big.status_code == 413

            missing = client.get("/api/v1/cases/99999")
            assert missing.status_code == 404
    finally:
        settings.max_upload_bytes = 500 * 1024 * 1024


def test_database_url_normalization() -> None:
    s1 = Settings(database_url="postgres://user:pass@host:5432/db?sslmode=require")
    assert s1.normalized_database_url == "postgresql+pg8000://user:pass@host:5432/db"
    assert s1.requires_ssl is True

    s2 = Settings(database_url="postgresql://user:pass@host:5432/db")
    assert s2.normalized_database_url == "postgresql+pg8000://user:pass@host:5432/db"

    s3 = Settings(database_url="sqlite:///./neurovision.db")
    assert s3.normalized_database_url == "sqlite:///./neurovision.db"


def test_legacy_null_row_backward_compatibility(tmp_path: Path) -> None:
    from app.db.database import SessionLocal
    from app.models.case import ResearchCase

    _setup_test_env(tmp_path)
    db = SessionLocal()
    try:
        legacy = ResearchCase(
            case_code="NV-LEGACY01",
            title="Legacy Row Without Proximity JSON",
            patient_ref="SUBJ-OLD",
            original_filename="old_scan.jpg",
            stored_filename="NV-LEGACY01.jpg",
            input_dimension="2D",
            file_size_bytes=1024,
            deidentified_confirmed=True,
            status="inference_complete",
            tumor_x_pct=38.0,
            tumor_y_pct=45.0,
            tumor_area_pct=4.5,
            affected_structures_json=None,
            midline_shift_mm=None,
        )
        db.add(legacy)
        db.commit()
        db.refresh(legacy)
        legacy_id = legacy.id
    finally:
        db.close()

    with TestClient(app) as client:
        resp = client.get(f"/api/v1/cases/{legacy_id}")
        assert resp.status_code == 200
        body = resp.json()
        assert body["midline_shift_mm"] is not None
        assert len(body["affected_structures"]) == 5
        assert all("proximity_mm" in s and "proximity_status" in s for s in body["affected_structures"])


def test_evaluation_summary_endpoint(tmp_path: Path) -> None:
    from app.db.database import SessionLocal
    from app.models.case import ResearchCase

    _setup_test_env(tmp_path)
    db = SessionLocal()
    try:
        db.add(
            ResearchCase(
                case_code="NV-EVAL-LEGACY",
                title="Legacy Row for Evaluation Summary",
                patient_ref="SUBJ-EVAL",
                original_filename="eval_scan.jpg",
                stored_filename="NV-EVAL-LEGACY.jpg",
                input_dimension="2D",
                file_size_bytes=512,
                deidentified_confirmed=True,
                status="inference_complete",
                confidence_tier=None,
            )
        )
        db.commit()
    finally:
        db.close()

    with TestClient(app) as client:
        resp = client.get("/api/v1/evaluation/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_cases"] == 1
        assert data["tier_counts"]["low"] == 1
        assert "stage_latency" in data
        assert data["uncalibrated_ece"] is not None
        assert data["calibrated_ece"] is not None
        assert data["calibrated_ece"] <= data["uncalibrated_ece"]
