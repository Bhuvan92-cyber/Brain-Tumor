import { useMemo, useRef, useState } from 'react';
import {
  Activity,
  Building2,
  ClipboardCheck,
  Clock,
  Download,
  FileText,
  ShieldAlert,
  Sparkles,
  X,
} from 'lucide-react';
import type { ResearchCase } from '../api/client';
import { BrainExplorer } from './BrainExplorer';

interface CaseViewerProps {
  mriCase: ResearchCase;
  onClose: () => void;
}

interface StudyTrial {
  participant_id: string;
  case_id: number;
  case_code: string;
  input_tier: string;
  mode: 'A_2D' | 'B_3D';
  hemisphere_answer: string;
  structure_answer: string;
  task_accuracy: number | null;
  response_time_ms: number;
  self_reported_confidence: number;
  recorded_at: string;
}

const STUDY_STORAGE_KEY = 'neurovision_study_trials_v1';

function loadStudyTrials(): StudyTrial[] {
  try {
    const raw = localStorage.getItem(STUDY_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as StudyTrial[]) : [];
  } catch {
    return [];
  }
}

export function CaseViewer({ mriCase, onClose }: CaseViewerProps) {
  const [studyEnabled, setStudyEnabled] = useState(false);
  const [studyMode, setStudyMode] = useState<'A_2D' | 'B_3D'>('B_3D');
  const [participantId, setParticipantId] = useState('P01');
  const [hemisphereAnswer, setHemisphereAnswer] = useState('');
  const [structureAnswer, setStructureAnswer] = useState('');
  const [selfConfidence, setSelfConfidence] = useState(3);
  const [trials, setTrials] = useState<StudyTrial[]>(loadStudyTrials);
  const [lastSavedMsg, setLastSavedMsg] = useState<string | null>(null);
  const trialStartRef = useRef<number>(performance.now());

  const precision = mriCase.precision_decimals ?? (mriCase.input_dimension === '2D' ? 1 : 2);
  const hide3DForStudyA = studyEnabled && studyMode === 'A_2D';

  const groundTruth = useMemo(() => {
    const x = mriCase.tumor_x_pct;
    const expectedSide =
      x == null ? null : x < 45 ? 'Left' : x > 55 ? 'Right' : 'Midline';
    const sorted = [...(mriCase.affected_structures ?? [])].sort((a, b) => {
      if (b.overlap_pct !== a.overlap_pct) return b.overlap_pct - a.overlap_pct;
      return (a.proximity_mm ?? a.distance_mm) - (b.proximity_mm ?? b.distance_mm);
    });
    const expectedStructure = sorted[0]?.name ?? null;
    return { expectedSide, expectedStructure };
  }, [mriCase]);

  const startOrSwitchStudy = (nextEnabled: boolean, nextMode: 'A_2D' | 'B_3D' = studyMode) => {
    setStudyEnabled(nextEnabled);
    setStudyMode(nextMode);
    setHemisphereAnswer('');
    setStructureAnswer('');
    setLastSavedMsg(null);
    trialStartRef.current = performance.now();
  };

  const recordTrial = () => {
    const elapsedMs = Math.round(performance.now() - trialStartRef.current);
    let scoreSum = 0;
    let scoreCount = 0;
    if (groundTruth.expectedSide) {
      scoreCount += 1;
      if (hemisphereAnswer === groundTruth.expectedSide) scoreSum += 1;
    }
    if (groundTruth.expectedStructure) {
      scoreCount += 1;
      if (structureAnswer === groundTruth.expectedStructure) scoreSum += 1;
    }
    const taskAccuracy = scoreCount > 0 ? Number((scoreSum / scoreCount).toFixed(2)) : null;

    const entry: StudyTrial = {
      participant_id: participantId.trim() || 'P01',
      case_id: mriCase.id,
      case_code: mriCase.case_code,
      input_tier: mriCase.confidence_tier ?? 'low',
      mode: studyMode,
      hemisphere_answer: hemisphereAnswer || 'Unanswered',
      structure_answer: structureAnswer || 'Unanswered',
      task_accuracy: taskAccuracy,
      response_time_ms: elapsedMs,
      self_reported_confidence: selfConfidence,
      recorded_at: new Date().toISOString(),
    };
    const next = [...trials, entry];
    setTrials(next);
    try {
      localStorage.setItem(STUDY_STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Ignore storage quota errors
    }
    setLastSavedMsg(
      `Saved ${entry.mode} trial for ${entry.participant_id} (${elapsedMs} ms, accuracy ${
        taskAccuracy != null ? `${Math.round(taskAccuracy * 100)}%` : 'N/A'
      }).`,
    );
    trialStartRef.current = performance.now();
  };

  const downloadTrials = (format: 'json' | 'csv') => {
    if (trials.length === 0) return;
    let content = '';
    let mime = 'application/json';
    if (format === 'json') {
      content = JSON.stringify(trials, null, 2);
    } else {
      mime = 'text/csv;charset=utf-8;';
      const cols: (keyof StudyTrial)[] = [
        'participant_id',
        'case_id',
        'case_code',
        'input_tier',
        'mode',
        'hemisphere_answer',
        'structure_answer',
        'task_accuracy',
        'response_time_ms',
        'self_reported_confidence',
        'recorded_at',
      ];
      const rows = trials.map((t) =>
        cols.map((c) => `"${String(t[c] ?? '').replace(/"/g, '""')}"`).join(','),
      );
      content = [cols.join(','), ...rows].join('\n');
    }
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `neurovision_study_trials.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/55 p-4"
      role="dialog"
      aria-modal="true"
    >
      <div className="max-h-[92vh] w-full max-w-5xl overflow-y-auto rounded-2xl border border-slate-200 bg-slate-50 p-6 shadow-2xl">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
          <div>
            <p className="font-mono text-xs font-semibold text-teal-800">
              {mriCase.case_code} · {mriCase.patient_ref}
            </p>
            <h2 className="mt-1 text-xl font-bold text-slate-900">{mriCase.title}</h2>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => startOrSwitchStudy(!studyEnabled)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                studyEnabled
                  ? 'border-teal-600 bg-teal-700 text-white'
                  : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-100'
              }`}
            >
              <ClipboardCheck className="size-4" />
              {studyEnabled ? 'Study Mode: Active' : 'Lay-User Study (A/B)'}
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-200"
              aria-label="Close case viewer"
            >
              <X className="size-5" />
            </button>
          </div>
        </div>

        {/* Lay-User Comprehension Study Panel */}
        {studyEnabled && (
          <section className="mt-4 rounded-xl border border-teal-200 bg-teal-50/70 p-4 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-semibold text-teal-950">
                  <ClipboardCheck className="size-4 text-teal-700" />
                  Lay-User Comprehension Study (A/B Evaluation)
                </h3>
                <p className="text-[11px] text-teal-900">
                  Compare 2D-only comprehension (Mode A) vs. interactive 3D + two-tier readouts (Mode B). Educational research metric only.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <button
                  type="button"
                  onClick={() => startOrSwitchStudy(true, 'A_2D')}
                  className={`rounded-md px-2.5 py-1 font-semibold ${
                    studyMode === 'A_2D'
                      ? 'bg-slate-900 text-white'
                      : 'bg-white text-slate-700 ring-1 ring-slate-300'
                  }`}
                >
                  Mode A: 2D Scan Only
                </button>
                <button
                  type="button"
                  onClick={() => startOrSwitchStudy(true, 'B_3D')}
                  className={`rounded-md px-2.5 py-1 font-semibold ${
                    studyMode === 'B_3D'
                      ? 'bg-teal-700 text-white'
                      : 'bg-white text-slate-700 ring-1 ring-slate-300'
                  }`}
                >
                  Mode B: 3D + Readouts
                </button>
              </div>
            </div>

            <div className="mt-3 grid gap-3 md:grid-cols-4">
              <label className="text-xs">
                <span className="font-medium text-slate-700">Participant ID</span>
                <input
                  type="text"
                  value={participantId}
                  onChange={(e) => setParticipantId(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                />
              </label>
              <label className="text-xs">
                <span className="font-medium text-slate-700">1. Affected Hemisphere</span>
                <select
                  value={hemisphereAnswer}
                  onChange={(e) => setHemisphereAnswer(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="">Select side...</option>
                  <option value="Left">Left (Image Left)</option>
                  <option value="Midline">Midline / Central</option>
                  <option value="Right">Right (Image Right)</option>
                </select>
              </label>
              <label className="text-xs">
                <span className="font-medium text-slate-700">2. Closest / Most Affected Part</span>
                <select
                  value={structureAnswer}
                  onChange={(e) => setStructureAnswer(e.target.value)}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  <option value="">Select structure...</option>
                  {(mriCase.affected_structures ?? []).map((st) => (
                    <option key={st.id} value={st.name}>
                      {st.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-xs">
                <span className="font-medium text-slate-700">3. Confidence (1–5)</span>
                <select
                  value={selfConfidence}
                  onChange={(e) => setSelfConfidence(Number(e.target.value))}
                  className="mt-1 w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                >
                  {[1, 2, 3, 4, 5].map((n) => (
                    <option key={n} value={n}>
                      {n} / 5
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={recordTrial}
                  className="rounded-md bg-teal-700 px-3 py-1.5 font-semibold text-white hover:bg-teal-800"
                >
                  Record Trial ({trials.length} logged)
                </button>
                {lastSavedMsg && <span className="text-teal-900">{lastSavedMsg}</span>}
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={trials.length === 0}
                  onClick={() => downloadTrials('csv')}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45"
                >
                  <Download className="size-3.5" />
                  Export CSV
                </button>
                <button
                  type="button"
                  disabled={trials.length === 0}
                  onClick={() => downloadTrials('json')}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-45"
                >
                  <Download className="size-3.5" />
                  Export JSON
                </button>
              </div>
            </div>
          </section>
        )}

        <div className="mt-5 grid gap-5 lg:grid-cols-[1.4fr_1fr]">
          {/* Left: 3D Brain Explorer + Explainable AI */}
          <div className="space-y-5">
            <BrainExplorer mriCase={mriCase} studyModeA={hide3DForStudyA} />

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

            {!hide3DForStudyA && (
              <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
                <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                  <ShieldAlert className="size-4 text-teal-700" />
                  Affected brain parts &amp; proximity (2-tier)
                </h3>
                {mriCase.midline_shift_mm != null && (
                  <div className="mt-2.5 flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
                    <span className="flex items-center gap-1.5 font-medium text-slate-700">
                      <Activity className="size-3.5 text-teal-700" />
                      Midline / Hemisphere Shift Proxy
                    </span>
                    <span className="font-mono font-semibold text-slate-900">
                      {mriCase.midline_shift_mm.toFixed(1)} mm
                    </span>
                  </div>
                )}
                {mriCase.affected_structures && mriCase.affected_structures.length > 0 ? (
                  <ul className="mt-3 space-y-2.5">
                    {mriCase.affected_structures.map((st) => {
                      const proxMm = st.proximity_mm ?? st.distance_mm;
                      const proxStatus = st.proximity_status ?? st.risk_level;
                      return (
                        <li
                          key={st.id}
                          className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-semibold text-slate-900">{st.name}</span>
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                proxStatus === 'Direct Overlap' || st.risk_level.startsWith('Directly')
                                  ? 'bg-rose-100 text-rose-800'
                                  : proxStatus === 'Adjacent / Compression Risk' ||
                                      st.risk_level.startsWith('Nearby')
                                    ? 'bg-amber-100 text-amber-900'
                                    : 'bg-slate-200 text-slate-700'
                              }`}
                            >
                              {proxStatus}
                            </span>
                          </div>
                          <div className="mt-1.5 flex items-center gap-3 font-mono text-[11px] text-slate-700">
                            <span>Overlap: {st.overlap_pct.toFixed(precision)}%</span>
                            <span>·</span>
                            <span>Proximity: {proxMm.toFixed(1)} mm</span>
                          </div>
                          <p className="mt-1 text-[11px] text-slate-600">{st.plain_note}</p>
                        </li>
                      );
                    })}
                  </ul>
                ) : (
                  <p className="mt-2 text-xs text-slate-500">
                    No affected-structure breakdown yet — upload a scan with a localized lesion to
                    compute geometric overlap and distances.
                  </p>
                )}
              </section>
            )}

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
                    <span className="text-slate-500">Calibrated probability</span>
                    <span className="font-semibold tabular-nums text-teal-800">
                      {((mriCase.confidence ?? 0) * 100).toFixed(1)}%
                    </span>
                  </div>
                  {mriCase.uncertainty_score != null && (
                    <div className="flex items-center justify-between">
                      <span className="text-slate-500">Spatial uncertainty / halo</span>
                      <span className="font-mono text-slate-900">
                        {(mriCase.uncertainty_score * 100).toFixed(0)}% (×
                        {(mriCase.uncertainty_halo_scale ?? 1.25).toFixed(2)})
                      </span>
                    </div>
                  )}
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
                        ({mriCase.tumor_x_pct.toFixed(precision)}%, {mriCase.tumor_y_pct.toFixed(precision)}%
                        {mriCase.tumor_z_pct != null ? `, ${mriCase.tumor_z_pct.toFixed(precision)}%` : ''})
                      </span>
                    </div>
                  )}
                </div>
              ) : null}
              {mriCase.stage_timings_ms && Object.keys(mriCase.stage_timings_ms).length > 0 && (
                <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-[11px]">
                  <p className="flex items-center gap-1.5 font-semibold text-slate-700">
                    <Clock className="size-3.5 text-teal-700" />
                    Local CPU Stage Timings (ms)
                  </p>
                  <div className="mt-1.5 flex flex-wrap gap-2 font-mono text-[10px] text-slate-600">
                    {Object.entries(mriCase.stage_timings_ms).map(([k, v]) => (
                      <span key={k} className="rounded bg-white px-1.5 py-0.5 ring-1 ring-slate-200">
                        {k}: {v}ms
                      </span>
                    ))}
                  </div>
                </div>
              )}
              <p className="mt-3 text-xs leading-relaxed text-slate-600">{mriCase.notice}</p>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
