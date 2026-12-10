const API_BASE =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '') || 'http://localhost:8000';

export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  research_notice: string;
}

export interface ModuleStatus {
  name: string;
  status: string;
  description: string;
}

export interface NeuroGuardAlert {
  case_code: string;
  severity: string;
  message: string;
}

export interface DashboardSummaryResponse {
  total_cases: number;
  intake_complete_cases: number;
  trained_models_count: number;
  mean_validation_auc: number | null;
  open_blind_spot_alerts: number;
  max_upload_mb: number;
  accepted_formats: string[];
  research_notice: string;
  modules: ModuleStatus[];
  neuroguard_alerts: NeuroGuardAlert[];
}

export interface ResearchStatusResponse {
  phase: string;
  cluster_status: string;
  active_training_jobs: Array<{
    id: string;
    name: string;
    status: string;
    progress: number;
    detail: string;
  }>;
  model_registry: Array<{
    version: string;
    released: string;
    val_auc: number;
    calib_ece: number;
    notes: string;
  }>;
  audit_metrics: Array<{
    label: string;
    value: number;
  }>;
  calibration_bins: Array<{
    confidence: number;
    observed_frequency: number;
    count: number;
  }>;
  ood_by_field: Array<{
    field: string;
    count: number;
    mean_ood: number;
    max_ood: number;
  }>;
  blind_spot_registry: Array<{
    title: string;
    severity: string;
    summary: string;
    remediation: string;
  }>;
  research_notice: string;
}

export interface AffectedStructure {
  id: string;
  name: string;
  overlap_pct: number;
  proximity_mm: number;
  distance_mm: number;
  proximity_status: string;
  risk_level: string;
  plain_note: string;
}

export interface ResearchCase {
  id: number;
  case_code: string;
  title: string;
  patient_ref: string;
  institution: string;
  patient_age: string;
  patient_sex: string;
  sequence_type: string;
  field_strength: string;
  region_of_interest: string;
  notes: string;
  deidentified_confirmed: boolean;
  original_filename: string;
  input_dimension: string;
  file_size_bytes: number;
  status: string;
  predicted_label?: string | null;
  confidence?: number | null;
  ood_score?: number | null;
  tumor_x_pct?: number | null;
  tumor_y_pct?: number | null;
  tumor_z_pct?: number | null;
  tumor_area_pct?: number | null;
  midline_shift_mm?: number | null;
  confidence_tier?: string;
  confidence_tier_label?: string;
  precision_decimals?: number;
  uncertainty_score?: number | null;
  uncertainty_halo_scale?: number;
  stage_timings_ms?: Record<string, number>;
  has_mask?: boolean;
  affected_structures?: AffectedStructure[];
  created_at: string;
  notice: string;
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore JSON parse failure
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/v1/health`);
  return handleResponse<HealthResponse>(res);
}

export async function fetchDashboardSummary(): Promise<DashboardSummaryResponse> {
  const res = await fetch(`${API_BASE}/api/v1/dashboard/summary`);
  return handleResponse<DashboardSummaryResponse>(res);
}

export async function fetchResearchStatus(): Promise<ResearchStatusResponse> {
  const res = await fetch(`${API_BASE}/api/v1/research/status`);
  return handleResponse<ResearchStatusResponse>(res);
}

export async function fetchCases(): Promise<ResearchCase[]> {
  const res = await fetch(`${API_BASE}/api/v1/cases`);
  return handleResponse<ResearchCase[]>(res);
}

export async function createCase(formData: FormData): Promise<ResearchCase> {
  const res = await fetch(`${API_BASE}/api/v1/cases`, {
    method: 'POST',
    body: formData,
  });
  return handleResponse<ResearchCase>(res);
}

export function getCasePreviewUrl(caseId: number): string {
  return `${API_BASE}/api/v1/cases/${caseId}/preview`;
}

export function getCaseMaskUrl(caseId: number): string {
  return `${API_BASE}/api/v1/cases/${caseId}/mask`;
}

export function getExcelExportUrl(): string {
  return `${API_BASE}/api/v1/cases/export/excel`;
}

export interface StageLatencyStats {
  stage: string;
  samples: number;
  mean_ms: number;
  max_ms: number;
}

export interface EvaluationSummaryResponse {
  model_version: string;
  val_auc: number | null;
  test_auc: number | null;
  test_accuracy: number | null;
  uncalibrated_ece: number | null;
  calibrated_ece: number | null;
  temperature: number | null;
  total_cases: number;
  tier_counts: Record<string, number>;
  mean_midline_shift_mm: number | null;
  mean_uncertainty_score: number | null;
  stage_latency: StageLatencyStats[];
  research_notice: string;
}

export async function fetchEvaluationSummary(): Promise<EvaluationSummaryResponse> {
  const res = await fetch(`${API_BASE}/api/v1/evaluation/summary`);
  if (!res.ok) throw new Error(`Evaluation summary fetch failed: ${res.status}`);
  return res.json() as Promise<EvaluationSummaryResponse>;
}
