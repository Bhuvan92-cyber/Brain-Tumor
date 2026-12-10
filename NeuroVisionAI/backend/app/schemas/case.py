from datetime import datetime
from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    research_notice: str


class ModuleStatus(BaseModel):
    name: str
    status: str
    description: str


class NeuroGuardAlert(BaseModel):
    case_code: str
    severity: str
    message: str


class DashboardSummaryResponse(BaseModel):
    total_cases: int
    intake_complete_cases: int
    trained_models_count: int
    mean_validation_auc: float | None
    open_blind_spot_alerts: int
    max_upload_mb: int
    accepted_formats: list[str]
    research_notice: str
    modules: list[ModuleStatus]
    neuroguard_alerts: list[NeuroGuardAlert] = []


class ResearchStatusResponse(BaseModel):
    phase: str
    cluster_status: str
    active_training_jobs: list[dict]
    model_registry: list[dict]
    audit_metrics: list[dict] = []
    calibration_bins: list[dict] = []
    ood_by_field: list[dict] = []
    blind_spot_registry: list[dict]
    research_notice: str


class AffectedStructure(BaseModel):
    id: str
    name: str
    overlap_pct: float
    proximity_mm: float
    distance_mm: float
    proximity_status: str
    risk_level: str
    plain_note: str


class CaseResponse(BaseModel):
    id: int
    case_code: str
    title: str
    patient_ref: str
    institution: str
    patient_age: str
    patient_sex: str
    sequence_type: str
    field_strength: str
    region_of_interest: str
    notes: str
    deidentified_confirmed: bool
    original_filename: str
    input_dimension: str
    file_size_bytes: int
    status: str
    predicted_label: str | None = None
    confidence: float | None = None
    ood_score: float | None = None
    tumor_x_pct: float | None = None
    tumor_y_pct: float | None = None
    tumor_z_pct: float | None = None
    tumor_area_pct: float | None = None
    midline_shift_mm: float | None = None
    confidence_tier: str = "low"
    confidence_tier_label: str = "Single 2D Slice (Low Depth Confidence)"
    precision_decimals: int = 0
    uncertainty_score: float | None = None
    uncertainty_halo_scale: float = 1.35
    stage_timings_ms: dict[str, float] = {}
    has_mask: bool = False
    affected_structures: list[AffectedStructure] = []
    created_at: datetime
    notice: str

    model_config = ConfigDict(from_attributes=True)


class StageLatencyStats(BaseModel):
    stage: str
    samples: int
    mean_ms: float
    max_ms: float


class EvaluationSummaryResponse(BaseModel):
    model_version: str
    val_auc: float | None = None
    test_auc: float | None = None
    test_accuracy: float | None = None
    uncalibrated_ece: float | None = None
    calibrated_ece: float | None = None
    temperature: float | None = None
    total_cases: int
    tier_counts: dict[str, int]
    mean_midline_shift_mm: float | None = None
    mean_uncertainty_score: float | None = None
    stage_latency: list[StageLatencyStats]
    research_notice: str
