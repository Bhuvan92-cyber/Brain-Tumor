import { Building2, FileText, ShieldAlert, Sparkles, X } from 'lucide-react';
import type { ResearchCase } from '../api/client';
import { BrainExplorer } from './BrainExplorer';

interface CaseViewerProps {
  mriCase: ResearchCase;
  onClose: () => void;
}

export function CaseViewer({ mriCase, onClose }: CaseViewerProps) {
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/55 p-4"
      role="dialog"
      aria-modal="true"
    >
      <div className="max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-2xl border border-slate-200 bg-slate-50 p-6 shadow-2xl">
        <div className="flex items-start justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <p className="font-mono text-xs font-semibold text-teal-800">
              {mriCase.case_code} · {mriCase.patient_ref}
            </p>
            <h2 className="mt-1 text-xl font-bold text-slate-900">{mriCase.title}</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200"
            aria-label="Close case viewer"
          >
            <X className="size-5" />
          </button>
        </div>

        <div className="mt-5 grid gap-5 lg:grid-cols-[1.4fr_1fr]">
          {/* Left: 3D Brain Explorer + Explainable AI */}
          <div className="space-y-5">
            <BrainExplorer mriCase={mriCase} />

            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <Sparkles className="size-4 text-teal-700" />
                Explainable AI — feature attributions
              </h3>
              <p className="mt-2 rounded-lg border border-dashed border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
                No attributions yet — this case is at <strong>{mriCase.status}</strong>. Integrated
                gradients and uncertainty maps will populate automatically after Phase 3 cloud-GPU
                model inference.
              </p>
            </section>
          </div>

          {/* Right: Case Details + NeuroGuard + Nearby Structures */}
          <div className="space-y-5">
            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="text-sm font-semibold text-slate-900">Case details</h3>
              <dl className="mt-3 space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <dt className="flex items-center gap-1.5 text-slate-500">
                    <Building2 className="size-3.5" /> Institution
                  </dt>
                  <dd className="font-medium text-slate-900">{mriCase.institution}</dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-slate-500">Age / Sex</dt>
                  <dd className="font-medium text-slate-900">
                    {mriCase.patient_age} · {mriCase.patient_sex}
                  </dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-slate-500">Protocol</dt>
                  <dd className="font-medium text-slate-900">
                    {mriCase.sequence_type} · {mriCase.field_strength}
                  </dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="text-slate-500">Region of interest</dt>
                  <dd className="font-medium text-slate-900">{mriCase.region_of_interest}</dd>
                </div>
                <div className="flex items-center justify-between">
                  <dt className="flex items-center gap-1.5 text-slate-500">
                    <FileText className="size-3.5" /> NIfTI File
                  </dt>
                  <dd className="font-medium text-slate-900">
                    {mriCase.original_filename} (
                    {(mriCase.file_size_bytes / (1024 * 1024)).toFixed(2)} MB)
                  </dd>
                </div>
              </dl>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <ShieldAlert className="size-4 text-teal-700" />
                Model prediction &amp; NeuroGuard reliability
              </h3>
              {mriCase.predicted_label ? (
                <div className="mt-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">Prediction</span>
                    <span className="font-semibold text-slate-900">{mriCase.predicted_label}</span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">Model probability</span>
                    <span className="font-semibold tabular-nums text-teal-800">
                      {((mriCase.confidence ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-slate-500">NeuroGuard OOD score</span>
                    <span className="font-semibold tabular-nums text-slate-900">
                      {mriCase.ood_score?.toFixed(3) ?? '—'}
                    </span>
                  </div>
                  {mriCase.tumor_x_pct != null && mriCase.tumor_y_pct != null && (
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500">
                        {mriCase.tumor_z_pct != null ? 'Lesion centroid (3D)' : 'Lesion centroid (2D)'}
                      </span>
                      <span className="font-mono text-slate-800">
                        ({mriCase.tumor_x_pct}%, {mriCase.tumor_y_pct}%
                        {mriCase.tumor_z_pct != null ? `, ${mriCase.tumor_z_pct}%` : ''})
                      </span>
                    </div>
                  )}
                </div>
              ) : null}
              <p className="mt-3 text-xs leading-relaxed text-slate-600">{mriCase.notice}</p>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
