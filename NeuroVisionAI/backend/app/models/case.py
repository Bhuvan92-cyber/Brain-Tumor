from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, Float, Integer, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.database import Base


class ResearchCase(Base):
    __tablename__ = "research_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    case_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(200))
    patient_ref: Mapped[str] = mapped_column(String(100))
    institution: Mapped[str] = mapped_column(String(150), default="Research Site")
    patient_age: Mapped[str] = mapped_column(String(32), default="Unspecified")
    patient_sex: Mapped[str] = mapped_column(String(32), default="Unspecified")
    sequence_type: Mapped[str] = mapped_column(String(120), default="T1c + FLAIR")
    field_strength: Mapped[str] = mapped_column(String(32), default="3.0 T")
    region_of_interest: Mapped[str] = mapped_column(String(100), default="Undetermined")
    notes: Mapped[str] = mapped_column(Text, default="")
    deidentified_confirmed: Mapped[bool] = mapped_column(Boolean, default=False)
    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    input_dimension: Mapped[str] = mapped_column(String(16), default="3D")
    file_size_bytes: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(48), default="intake_complete")
    predicted_label: Mapped[str | None] = mapped_column(String(120), nullable=True, default=None)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    ood_score: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    tumor_x_pct: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    tumor_y_pct: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    tumor_z_pct: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    tumor_area_pct: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    midline_shift_mm: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    confidence_tier: Mapped[str | None] = mapped_column(String(16), nullable=True, default=None)
    uncertainty_score: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    uncertainty_halo_scale: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    stage_timings_json: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    has_mask: Mapped[bool] = mapped_column(Boolean, default=False)
    affected_structures_json: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    analysis_notice: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    scan_blob: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True, default=None)
    preview_blob: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True, default=None)
    mask_blob: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
