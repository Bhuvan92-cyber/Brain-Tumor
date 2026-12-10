import { useEffect, useMemo, useState } from 'react';
import { BarChart3, Clock, Cloud, Cpu, Database, Download, FlaskConical, ShieldAlert, Sparkles } from 'lucide-react';
import {
  fetchEvaluationSummary,
  type EvaluationSummaryResponse,
  type ResearchStatusResponse,
} from '../api/client';

interface ResearchOverviewProps {
  researchStatus: ResearchStatusResponse | null;
}

interface StoredStudyTrial {
  participant_id: string;
  mode: 'A_2D' | 'B_3D';
  task_accuracy: number | null;
  response_time_ms: number;
  self_reported_confidence: number;
}

export function ResearchOverview({ researchStatus }: ResearchOverviewProps) {
  const [evalSummary, setEvalSummary] = useState<EvaluationSummaryResponse | null>(null);
  const [studyTrials, setStudyTrials] = useState<StoredStudyTrial[]>([]);

  useEffect(() => {
    fetchEvaluationSummary()
      .then(setEvalSummary)
      .catch(() => {});
    try {
      const raw = localStorage.getItem('neurovision_study_trials_v1');
      if (raw) setStudyTrials(JSON.parse(raw) as StoredStudyTrial[]);
    } catch {
      // Ignore storage errors
    }
  }, []);

  const studyStats = useMemo(() => {
    const calc = (mode: 'A_2D' | 'B_3D') => {
      const sub = studyTrials.filter((t) => t.mode === mode);
      if (sub.length === 0) return { count: 0, acc: null, rt: null, conf: null };
      const accs = sub.map((t) => t.task_accuracy).filter((v): v is number => v != null);
      return {
        count: sub.length,
        acc: accs.length ? Math.round((accs.reduce((a, b) => a + b, 0) / accs.length) * 100) : null,
        rt: Math.round(sub.reduce((a, b) => a + b.response_time_ms, 0) / sub.length),
        conf: Number(
          (sub.reduce((a, b) => a + b.self_reported_confidence, 0) / sub.length).toFixed(2),
        ),
      };
    };
    return { modeA: calc('A_2D'), modeB: calc('B_3D') };
  }, [studyTrials]);

  const exportEvaluationReport = () => {
    const payload = {
      exported_at: new Date().toISOString(),
      evaluation_summary: evalSummary,
      lay_user_study: {
        total_trials: studyTrials.length,
        summary: studyStats,
        trials: studyTrials,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'neurovision_thesis_evaluation.json';
    a.click();
    URL.revokeObjectURL(url);
  };
  const jobs = researchStatus?.active_training_jobs ?? [];
  const models = researchStatus?.model_registry ?? [];
  const auditMetrics = researchStatus?.audit_metrics ?? [];
  const calibBins = researchStatus?.calibration_bins ?? [];
  const oodByField = researchStatus?.ood_by_field ?? [];
  const blindSpots = researchStatus?.blind_spot_registry ?? [];

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-6">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1 text-xs font-medium text-amber-900">
          <FlaskConical className="size-3.5 text-amber-700" />
          Research prototype — outputs are never clinical diagnoses
        </span>
        <h1 className="mt-3 text-3xl font-bold tracking-tight text-slate-900">
          Research &amp; models
        </h1>
        <p className="mt-2 max-w-3xl text-sm text-slate-600">
          Training runs asynchronously on cloud GPU nodes (
          <code className="text-teal-800">ml_training/</code>) and publishes versioned models to
          the inference service. NeuroGuard continuously audits calibration, subgroup performance,
          and distribution drift, converting weaknesses into a tracked blind-spot registry.
        </p>
      </div>

      {/* Cloud-GPU Training Pipeline */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-lg font-semibold text-slate-900">
            <Cloud className="size-5 text-teal-700" />
            Cloud-GPU training pipeline
          </h2>
          <span className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs text-slate-600">
            {researchStatus?.cluster_status ?? 'Awaiting cloud-GPU training job'}
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {jobs.map((job) => (
            <div key={job.id} className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono font-semibold text-slate-500">{job.id}</span>
                <span
                  className={`rounded-full px-2.5 py-0.5 font-medium ${
                    job.status === 'Complete'
                      ? 'bg-emerald-50 text-emerald-800'
                      : 'bg-sky-50 text-teal-800'
                  }`}
                >
                  {job.status}
                </span>
              </div>
              <p className="mt-1.5 text-sm font-semibold text-slate-900">{job.name}</p>
              <div className="mt-3 h-2 overflow-hidden rounded-full bg-slate-100">
                <div className="h-full bg-teal-700" style={{ width: `${job.progress}%` }} />
              </div>
              <p className="mt-1.5 text-xs text-slate-500">{job.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Model Registry */}
      <section className="space-y-3">
        <h2 className="flex items-center gap-2 text-lg font-semibold text-slate-900">
          <Database className="size-5 text-teal-700" />
          Model registry
        </h2>
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-200 bg-slate-50 text-xs font-semibold uppercase tracking-wide text-slate-500">
              <tr>
                <th className="px-4 py-3">Version</th>
                <th className="px-4 py-3">Released</th>
                <th className="px-4 py-3">Val. AUC</th>
                <th className="px-4 py-3">Calib. ECE</th>
                <th className="px-4 py-3">Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {models.length === 0 ? (
                <tr>
                  <td colSpan={5} className="px-4 py-6 text-center text-xs text-slate-500">
                    No trained model versions registered yet.
                  </td>
                </tr>
              ) : (
                models.map((m) => (
                  <tr key={m.version}>
                    <td className="px-4 py-3 font-mono font-semibold text-teal-800">{m.version}</td>
                    <td className="px-4 py-3 text-slate-600">{m.released}</td>
                    <td className="px-4 py-3 tabular-nums">{m.val_auc.toFixed(3)}</td>
                    <td className="px-4 py-3 tabular-nums">{m.calib_ece.toFixed(3)}</td>
                    <td className="px-4 py-3 text-slate-600">{m.notes}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Model Audits (Real Bar Chart + Real Reliability Diagram) */}
      <section className="space-y-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Model audits</h2>
          <p className="text-xs text-slate-500">
            Real held-out evaluation metrics and calibration curve from{' '}
            <code className="text-teal-800">models/model_card.json</code>.
          </p>
        </div>

        <div className="grid gap-4 md:grid-cols-2">
          {/* Bar Chart */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Held-out evaluation metrics (sample-2d-v1.0)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Dashed line marks the 0.85 audit threshold.
            </p>
            <div className="relative mt-4 flex h-44 items-end justify-between gap-3 border-b border-l border-slate-200 px-4 pt-4 pb-1">
              <div
                className="pointer-events-none absolute right-2 left-0 border-t border-dashed border-rose-400"
                style={{ bottom: `${0.85 * 140}px` }}
              >
                <span className="ml-1 text-[10px] font-medium text-rose-600">0.85</span>
              </div>
              {auditMetrics.map((m) => (
                <div key={m.label} className="flex flex-1 flex-col items-center gap-1">
                  <span className="text-[11px] font-semibold tabular-nums text-slate-800">
                    {m.value.toFixed(2)}
                  </span>
                  <div
                    className="w-full max-w-12 rounded-t bg-teal-700 transition-all"
                    style={{ height: `${Math.max(8, Math.round(m.value * 136))}px` }}
                  />
                  <span className="text-[10px] text-slate-600">{m.label}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Reliability Diagram */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Reliability diagram (sample-2d-v1.0)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Observed frequency vs. predicted confidence (dashed = ideal calibration).
            </p>
            {calibBins.length === 0 ? (
              <div className="mt-4 flex h-44 items-center justify-center rounded-lg border border-dashed border-slate-200 bg-slate-50 text-xs text-slate-500">
                No calibration bins exported yet.
              </div>
            ) : (
              <svg viewBox="0 0 260 150" className="mt-3 h-44 w-full">
                {/* Axes */}
                <line x1="28" y1="12" x2="28" y2="128" stroke="#cbd5e1" strokeWidth="1" />
                <line x1="28" y1="128" x2="246" y2="128" stroke="#cbd5e1" strokeWidth="1" />
                {/* Ideal diagonal */}
                <line
                  x1="28"
                  y1="128"
                  x2="246"
                  y2="12"
                  stroke="#94a3b8"
                  strokeWidth="1.2"
                  strokeDasharray="4 3"
                />
                {/* Observed polyline */}
                <polyline
                  fill="none"
                  stroke="#0f766e"
                  strokeWidth="2.2"
                  points={calibBins
                    .map((b) => {
                      const x = 28 + b.confidence * 218;
                      const y = 128 - b.observed_frequency * 116;
                      return `${x.toFixed(1)},${y.toFixed(1)}`;
                    })
                    .join(' ')}
                />
                {calibBins.map((b, idx) => {
                  const x = 28 + b.confidence * 218;
                  const y = 128 - b.observed_frequency * 116;
                  return (
                    <g key={idx}>
                      <circle cx={x} cy={y} r="4" fill="#0f766e" stroke="#ffffff" strokeWidth="1.2" />
                      <title>{`Conf: ${b.confidence} | Obs: ${b.observed_frequency} (n=${b.count})`}</title>
                    </g>
                  );
                })}
                <text x="137" y="145" textAnchor="middle" fontSize="9" fill="#64748b">
                  Predicted confidence (0.0 → 1.0)
                </text>
              </svg>
            )}
          </div>
        </div>
      </section>

      {/* NeuroGuard Monitoring & Blind-Spot Registry */}
      <section className="space-y-4">
        <div>
          <h2 className="flex items-center gap-2 text-lg font-semibold text-slate-900">
            <ShieldAlert className="size-5 text-teal-700" />
            NeuroGuard monitoring
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            Live OOD scores aggregated across your uploaded cases in Supabase by scanner field
            strength (1.8 OOD alert threshold).
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-900">
            Out-of-distribution score by scanner field strength
          </h3>
          <div className="mt-4 grid gap-4 sm:grid-cols-3">
            {oodByField.map((item) => (
              <div key={item.field} className="rounded-lg border border-slate-200 bg-slate-50 p-4">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-800">{item.field}</span>
                  <span className="text-slate-500">{item.count} scan(s)</span>
                </div>
                <p className="mt-2 text-2xl font-bold tabular-nums text-teal-800">
                  {item.count > 0 ? item.mean_ood.toFixed(3) : '—'}
                </p>
                <p className="text-[11px] text-slate-500">
                  {item.count > 0 ? `Max OOD: ${item.max_ood.toFixed(3)}` : 'No scans uploaded yet'}
                </p>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-rose-200 bg-white p-5 shadow-xs">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-rose-900">
            <ShieldAlert className="size-4 text-rose-600" />
            Blind-spot registry
          </h3>
          {blindSpots.length === 0 ? (
            <p className="mt-2 text-xs text-slate-600">No blind-spot entries recorded yet.</p>
          ) : (
            <ul className="mt-3 divide-y divide-slate-100">
              {blindSpots.map((b) => (
                <li key={b.title} className="py-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900">{b.title}</span>
                    <span
                      className={`rounded-full border px-2 py-0.5 font-medium ${
                        b.severity === 'Critical' || b.severity === 'High'
                          ? 'border-rose-200 bg-rose-50 text-rose-800'
                          : 'border-amber-200 bg-amber-50 text-amber-800'
                      }`}
                    >
                      {b.severity}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-600">{b.summary}</p>
                  <p className="mt-0.5 text-slate-500">
                    <strong>Remediation:</strong> {b.remediation}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>

      {/* Thesis Evaluation & Benchmark Readiness */}
      <section className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="flex items-center gap-2 text-lg font-semibold text-slate-900">
              <BarChart3 className="size-5 text-teal-700" />
              Thesis Evaluation &amp; Benchmark Readiness
            </h2>
            <p className="text-xs text-slate-500">
              Local CPU stage latencies, temperature-scaled ECE calibration, and Lay-User A/B study summary.
            </p>
          </div>
          <button
            type="button"
            onClick={exportEvaluationReport}
            className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-800"
          >
            <Download className="size-3.5" />
            Export Thesis Evaluation (JSON)
          </button>
        </div>

        <div className="grid gap-4 md:grid-cols-4">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
            <p className="text-slate-500">ECE Calibration (Temp. Scaling)</p>
            <p className="mt-1 font-mono text-sm font-bold text-teal-800">
              {evalSummary?.uncalibrated_ece != null ? evalSummary.uncalibrated_ece.toFixed(4) : '—'} →{' '}
              {evalSummary?.calibrated_ece != null ? evalSummary.calibrated_ece.toFixed(4) : '—'}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              T = {evalSummary?.temperature ?? '—'} · Test AUC {evalSummary?.test_auc?.toFixed(3) ?? '—'}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
            <p className="text-slate-500">Cases by Confidence Tier</p>
            <p className="mt-1 font-mono text-sm font-bold text-slate-900">
              H: {evalSummary?.tier_counts?.high ?? 0} · M: {evalSummary?.tier_counts?.medium ?? 0} · L:{' '}
              {evalSummary?.tier_counts?.low ?? 0}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Total persisted cases: {evalSummary?.total_cases ?? 0}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
            <p className="text-slate-500">Mean Midline Shift / Uncertainty</p>
            <p className="mt-1 font-mono text-sm font-bold text-slate-900">
              {evalSummary?.mean_midline_shift_mm != null
                ? `${evalSummary.mean_midline_shift_mm.toFixed(2)} mm`
                : '—'}{' '}
              /{' '}
              {evalSummary?.mean_uncertainty_score != null
                ? `${Math.round(evalSummary.mean_uncertainty_score * 100)}%`
                : '—'}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">CPU proxy across processed scans</p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
            <p className="text-slate-500">Lay-User Study (A vs B)</p>
            <p className="mt-1 font-mono text-xs font-bold text-slate-900">
              A (2D): {studyStats.modeA.count} ({studyStats.modeA.acc ?? '—'}%)
            </p>
            <p className="font-mono text-xs font-bold text-teal-800">
              B (3D): {studyStats.modeB.count} ({studyStats.modeB.acc ?? '—'}%)
            </p>
          </div>
        </div>

        {evalSummary && evalSummary.stage_latency.length > 0 && (
          <div className="overflow-hidden rounded-lg border border-slate-200">
            <div className="flex items-center gap-1.5 border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
              <Clock className="size-3.5 text-teal-700" />
              Local CPU Stage Latency Breakdown
            </div>
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-100 bg-white text-[11px] text-slate-500">
                <tr>
                  <th className="px-3 py-2">Stage</th>
                  <th className="px-3 py-2">Samples</th>
                  <th className="px-3 py-2">Mean (ms)</th>
                  <th className="px-3 py-2">Max (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white font-mono">
                {evalSummary.stage_latency.map((s) => (
                  <tr key={s.stage}>
                    <td className="px-3 py-2 font-sans font-medium text-slate-800">{s.stage}</td>
                    <td className="px-3 py-2">{s.samples}</td>
                    <td className="px-3 py-2 text-teal-800">{s.mean_ms.toFixed(2)}</td>
                    <td className="px-3 py-2">{s.max_ms.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* System Architecture & Roadmap */}
      <section className="grid gap-6 md:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <Cpu className="size-4 text-teal-700" />
            System architecture
          </h3>
          <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-600">
            <li>
              <strong>Workbench frontend</strong> — React + TypeScript + Vite for 4-step case
              intake, library filtering, interactive 3D cutaway viewer, and monitoring dashboards.
            </li>
            <li>
              <strong>API service</strong> — FastAPI backend handling 2D/3D MRI/CT intake, Supabase
              PostgreSQL BLOB persistence, and Excel ledger export.
            </li>
            <li>
              <strong>Cloud-GPU tier</strong> — separate{' '}
              <code className="text-teal-800">ml_training/</code> pipeline for BraTS 2021 3D
              SegResNet training.
            </li>
            <li>
              <strong>NeuroGuard layer</strong> — OOD scoring, calibration audits, and blind-spot
              registry separate from XAI attribution maps.
            </li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
          <h3 className="flex items-center gap-2 text-base font-semibold text-slate-900">
            <Sparkles className="size-4 text-teal-700" />
            Roadmap
          </h3>
          <ul className="mt-3 space-y-2 text-xs leading-relaxed text-slate-600">
            <li>
              <strong>Hand-gesture control</strong> — webcam-based pose estimation (MediaPipe) for
              touchless 3D viewer rotation and zoom.
            </li>
            <li>
              <strong>Phase 3–4</strong> — BraTS 2021 3D SegResNet training on cloud GPU and
              temperature-scaled NeuroGuard calibration.
            </li>
            <li>
              <strong>Phase 5–6</strong> — MNI152 atlas registration and patient-specific 3D
              Marching Cubes meshes.
            </li>
            <li>
              <strong>Phase 7–8</strong> — XAI overlays, longitudinal comparison, PDF/CSV/ZIP
              reports, and secure case sharing.
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
}
