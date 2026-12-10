"""Excel (.xlsx) case ledger for temporary structured storage and export."""

from __future__ import annotations

from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill

from app.models.case import ResearchCase

HEADERS = [
    "Case ID",
    "Case Code",
    "Subject Reference",
    "Title",
    "Institution",
    "Patient Age",
    "Patient Sex",
    "Sequences",
    "Field Strength",
    "Region of Interest",
    "Input Dimension",
    "Original Filename",
    "File Size (MB)",
    "Status",
    "Predicted Label",
    "Model Probability",
    "NeuroGuard OOD Score",
    "Tumor Centroid X (%)",
    "Tumor Centroid Y (%)",
    "Tumor Centroid Z (%)",
    "Tumor Area/Vol (%)",
    "Midline Shift (mm)",
    "De-identified Confirmed",
    "Created At (UTC)",
]


def _case_to_row(case: ResearchCase) -> list:
    return [
        case.id,
        case.case_code,
        case.patient_ref,
        case.title,
        case.institution,
        case.patient_age,
        case.patient_sex,
        case.sequence_type,
        case.field_strength,
        case.region_of_interest,
        case.input_dimension,
        case.original_filename,
        round(case.file_size_bytes / (1024 * 1024), 4),
        case.status,
        case.predicted_label or "",
        case.confidence if case.confidence is not None else "",
        case.ood_score if case.ood_score is not None else "",
        case.tumor_x_pct if case.tumor_x_pct is not None else "",
        case.tumor_y_pct if case.tumor_y_pct is not None else "",
        case.tumor_z_pct if case.tumor_z_pct is not None else "",
        case.tumor_area_pct if case.tumor_area_pct is not None else "",
        case.midline_shift_mm if case.midline_shift_mm is not None else "",
        "Yes" if case.deidentified_confirmed else "No",
        case.created_at.isoformat() if case.created_at else "",
    ]


def sync_cases_to_excel(cases: list[ResearchCase], excel_path: Path) -> Path:
    """Write all research cases to a formatted Excel sheet with prescribed headings."""
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "ResearchCases"

    ws.append(HEADERS)
    header_fill = PatternFill(start_color="0F766E", end_color="0F766E", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(HEADERS) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font

    for case in cases:
        ws.append(_case_to_row(case))

    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=10)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 42)

    wb.save(excel_path)
    return excel_path


def append_case_to_excel(case: ResearchCase, excel_path: Path) -> Path:
    """Append a single newly uploaded case row (or initialize sheet if missing)."""
    excel_path.parent.mkdir(parents=True, exist_ok=True)
    if not excel_path.exists():
        return sync_cases_to_excel([case], excel_path)

    wb = load_workbook(excel_path)
    ws = wb.active
    ws.append(_case_to_row(case))
    wb.save(excel_path)
    return excel_path
