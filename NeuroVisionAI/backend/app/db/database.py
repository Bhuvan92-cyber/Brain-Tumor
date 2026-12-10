import ssl
from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


def _make_engine():
    db_url = settings.normalized_database_url
    connect_args: dict = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    elif db_url.startswith("postgresql+pg8000") and settings.requires_ssl:
        ssl_ctx = ssl.create_default_context()
        if "verify-full" not in settings.database_url.lower():
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
        connect_args["ssl_context"] = ssl_ctx
    return create_engine(db_url, connect_args=connect_args, pool_pre_ping=True)


engine = _make_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_sqlite_columns() -> None:
    """Safely add any missing columns to an existing research_cases table without losing data."""
    url = settings.normalized_database_url
    is_sqlite = url.startswith("sqlite")
    is_pg = url.startswith("postgresql")
    if not (is_sqlite or is_pg):
        return
    expected_columns = {
        "institution": "VARCHAR(150) DEFAULT 'Research Site'",
        "patient_age": "VARCHAR(32) DEFAULT 'Unspecified'",
        "patient_sex": "VARCHAR(32) DEFAULT 'Unspecified'",
        "input_dimension": "VARCHAR(16) DEFAULT '3D'",
        "predicted_label": "VARCHAR(120)",
        "confidence": "FLOAT",
        "ood_score": "FLOAT",
        "tumor_x_pct": "FLOAT",
        "tumor_y_pct": "FLOAT",
        "tumor_z_pct": "FLOAT",
        "tumor_area_pct": "FLOAT",
        "midline_shift_mm": "FLOAT",
        "confidence_tier": "VARCHAR(16)",
        "uncertainty_score": "FLOAT",
        "uncertainty_halo_scale": "FLOAT",
        "stage_timings_json": "TEXT",
        "has_mask": "BOOLEAN DEFAULT FALSE" if is_pg else "BOOLEAN DEFAULT 0",
        "affected_structures_json": "TEXT",
        "analysis_notice": "TEXT",
        "scan_blob": "BYTEA" if is_pg else "BLOB",
        "preview_blob": "BYTEA" if is_pg else "BLOB",
        "mask_blob": "BYTEA" if is_pg else "BLOB",
    }
    with engine.begin() as conn:
        if is_sqlite:
            rows = conn.execute(text("PRAGMA table_info(research_cases)")).fetchall()
            if not rows:
                return
            existing = {row[1] for row in rows}
        else:
            rows = conn.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'research_cases'"
                )
            ).fetchall()
            if not rows:
                return
            existing = {row[0] for row in rows}

        for col_name, col_def in expected_columns.items():
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE research_cases ADD COLUMN {col_name} {col_def}"))
