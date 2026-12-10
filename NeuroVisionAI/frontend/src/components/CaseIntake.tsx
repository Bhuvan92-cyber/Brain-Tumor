import { useState, type FormEvent } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileCheck2,
  FlaskConical,
  UploadCloud,
} from 'lucide-react';
import { createCase, type ResearchCase } from '../api/client';

interface CaseIntakeProps {
  maxUploadMb: number;
  onCaseCreated: (created: ResearchCase) => void;
}

const REGIONS = [
  'Undetermined',
  'Frontal lobe',
  'Temporal lobe',
  'Parietal lobe',
  'Occipital lobe',
  'Cerebellum',
  'Brainstem',
  'Basal ganglia',
  'Thalamus',
  'Multiple regions',
];

const SEQUENCE_OPTIONS = [
  'T1-weighted',
  'T1 contrast-enhanced',
  'T2-weighted',
  'FLAIR',
  'DWI / ADC',
  'SWI',
  'MR spectroscopy',
];

const STEPS = [
  { num: 1, label: 'Case identification' },
  { num: 2, label: 'Imaging acquisition' },
  { num: 3, label: 'Clinical context' },
  { num: 4, label: 'Researcher & submit' },
];

export function CaseIntake({ maxUploadMb, onCaseCreated }: CaseIntakeProps) {
  const [step, setStep] = useState(1);

  // Step 1
  const [patientRef, setPatientRef] = useState('');
  const [institution, setInstitution] = useState('');
  const [patientAge, setPatientAge] = useState('');
  const [patientSex, setPatientSex] = useState('');

  // Step 2
  const [selectedSequences, setSelectedSequences] = useState<string[]>([
    'T1 contrast-enhanced',
    'FLAIR',
  ]);
  const [fieldStrength, setFieldStrength] = useState('3.0 T');
  const [files, setFiles] = useState<File[]>([]);

  const sequenceType =
    selectedSequences.length > 0 ? selectedSequences.join(', ') : 'T1c + FLAIR';

  const toggleSequence = (seq: string) => {
    setSelectedSequences((prev) =>
      prev.includes(seq) ? prev.filter((item) => item !== seq) : [...prev, seq],
    );
  };

  // Step 3
  const [title, setTitle] = useState('');
  const [region, setRegion] = useState('Undetermined');
  const [notes, setNotes] = useState('');

  // Step 4
  const [deidentified, setDeidentified] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [createdCase, setCreatedCase] = useState<ResearchCase | null>(null);

  const validateStep = (targetStep: number): string | null => {
    if (targetStep === 1) {
      if (!patientRef.trim()) return 'Case reference ID is required.';
      if (!institution.trim()) return 'Referring institution is required.';
      if (!patientAge.trim()) return 'Patient age (de-identified) is required.';
    }
    if (targetStep === 2) {
      if (files.length === 0) {
        return 'Please select a 3D NIfTI (.nii/.nii.gz) or 1+ 2D MRI/CT (.jpg/.png) file(s).';
      }
      let totalBytes = 0;
      for (const f of files) {
        totalBytes += f.size;
        const lower = f.name.toLowerCase();
        const valid =
          lower.endsWith('.nii') ||
          lower.endsWith('.nii.gz') ||
          lower.endsWith('.jpg') ||
          lower.endsWith('.jpeg') ||
          lower.endsWith('.png');
        if (!valid) {
          return 'Supported formats: 3D NIfTI (.nii, .nii.gz) or 2D MRI/CT images (.jpg, .jpeg, .png).';
        }
      }
      if (files.length >= 2 && files.some((f) => f.name.toLowerCase().endsWith('.nii') || f.name.toLowerCase().endsWith('.nii.gz'))) {
        return 'Multi-file upload is for stacking 2D MRI/CT slices (.jpg, .png) into a 3D volume.';
      }
      if (totalBytes > maxUploadMb * 1024 * 1024) {
        return `Total upload exceeds the ${maxUploadMb} MB limit.`;
      }
    }
    if (targetStep === 3) {
      if (!title.trim()) return 'Case title is required.';
    }
    return null;
  };

  const handleNext = () => {
    const err = validateStep(step);
    if (err) {
      setError(err);
      return;
    }
    setError(null);
    setStep((s) => Math.min(4, s + 1));
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setCreatedCase(null);

    for (const s of [1, 2, 3]) {
      const err = validateStep(s);
      if (err) {
        setError(err);
        setStep(s);
        return;
      }
    }

    if (!deidentified) {
      setError('You must confirm the MRI volume is de-identified before uploading.');
      return;
    }

    const formData = new FormData();
    formData.append('title', title.trim());
    formData.append('patient_ref', patientRef.trim());
    formData.append('institution', institution.trim());
    formData.append('patient_age', patientAge.trim());
    formData.append('patient_sex', patientSex || 'Unspecified');
    formData.append('sequence_type', sequenceType);
    formData.append('field_strength', fieldStrength);
    formData.append('region_of_interest', region);
    formData.append('notes', notes.trim());
    formData.append('deidentified_confirmed', 'true');
    for (const f of files) {
      formData.append('mri_file', f);
    }

    setSubmitting(true);
    try {
      const result = await createCase(formData);
      setCreatedCase(result);
      onCaseCreated(result);
      setStep(1);
      setTitle('');
      setPatientRef('');
      setInstitution('');
      setPatientAge('');
      setPatientSex('');
      setNotes('');
      setFiles([]);
      setDeidentified(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="border-b border-slate-200 pb-6">
        <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1 text-xs font-medium text-amber-900">
          <FlaskConical className="size-3.5 text-amber-700" />
          Research intake — de-identified data only
        </span>
        <h1 className="mt-3 text-3xl font-bold tracking-tight text-slate-900">
          Submit an MRI case for research analysis
        </h1>
        <p className="mt-2 max-w-2xl text-sm text-slate-600">
          Submitted cases enter the preprocessing queue and await cloud-GPU inference once a
          validated model is connected. Do not include any personally identifiable patient
          information — all fields must be de-identified.
        </p>
      </div>

      {/* Stepper */}
      <div className="grid gap-3 sm:grid-cols-4">
        {STEPS.map((s) => {
          const active = step === s.num;
          const completed = step > s.num;
          return (
            <button
              key={s.num}
              type="button"
              onClick={() => {
                if (s.num < step) {
                  setError(null);
                  setStep(s.num);
                }
              }}
              className={`rounded-xl border p-3.5 text-left transition-colors ${
                active
                  ? 'border-teal-700 bg-white ring-1 ring-teal-700'
                  : completed
                    ? 'border-emerald-200 bg-emerald-50/50 text-emerald-900'
                    : 'border-slate-200 bg-white text-slate-500'
              }`}
            >
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
                STEP {s.num}
              </p>
              <p className="mt-0.5 text-sm font-semibold text-slate-900">{s.label}</p>
            </button>
          );
        })}
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-8"
      >
        {step === 1 && (
          <div className="space-y-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">Case identification</h2>
              <p className="text-sm text-slate-500">
                Reference the de-identified case and its origin.
              </p>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Case reference ID *
                </label>
                <input
                  type="text"
                  value={patientRef}
                  onChange={(e) => setPatientRef(e.target.value)}
                  placeholder="e.g. NVA-2026-0043"
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-700 focus:outline-none"
                />
                <p className="mt-1 text-[11px] text-slate-400">
                  Internal study ID — never a patient name or MRN.
                </p>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Referring institution *
                </label>
                <input
                  type="text"
                  value={institution}
                  onChange={(e) => setInstitution(e.target.value)}
                  placeholder="e.g. University Medical Center"
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-700 focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">Patient age *</label>
                <input
                  type="text"
                  value={patientAge}
                  onChange={(e) => setPatientAge(e.target.value)}
                  placeholder="e.g. 54 y"
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-700 focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">Sex at birth</label>
                <select
                  value={patientSex}
                  onChange={(e) => setPatientSex(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-700 focus:outline-none"
                >
                  <option value="">Select...</option>
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                  <option value="Unspecified">Unspecified</option>
                </select>
              </div>
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="space-y-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">Imaging acquisition</h2>
              <p className="text-sm text-slate-500">
                Specify MRI protocol metadata and attach the NIfTI volume (.nii or .nii.gz, max{' '}
                {maxUploadMb} MB).
              </p>
            </div>
            <div className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Available MRI Sequences
                </label>
                <div className="mt-2 flex flex-wrap gap-2">
                  {SEQUENCE_OPTIONS.map((seq) => {
                    const active = selectedSequences.includes(seq);
                    return (
                      <button
                        key={seq}
                        type="button"
                        onClick={() => toggleSequence(seq)}
                        className={`rounded-full border px-3 py-1 text-xs font-medium transition-colors ${
                          active
                            ? 'border-teal-700 bg-sky-50 text-teal-900'
                            : 'border-slate-300 bg-white text-slate-600 hover:bg-slate-50'
                        }`}
                      >
                        {seq}
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="max-w-xs">
                <label className="block text-xs font-medium text-slate-700">Field strength</label>
                <select
                  value={fieldStrength}
                  onChange={(e) => setFieldStrength(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-700 focus:outline-none"
                >
                  <option>3.0 T</option>
                  <option>1.5 T</option>
                  <option>7.0 T</option>
                </select>
              </div>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">
                MRI / CT Scan (.nii, .nii.gz, or 1+ .jpg/.png slices — max {maxUploadMb} MB) *
              </label>
              <label className="mt-1 flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 p-6 text-center transition-colors hover:border-teal-600">
                <UploadCloud className="size-7 text-teal-700" />
                <span className="mt-2 text-sm font-medium text-slate-800">
                  {files.length === 0
                    ? 'Click to select 3D NIfTI, 1 2D image, or multiple 2D slices (auto-stacked to 3D)'
                    : files.length === 1
                      ? files[0].name
                      : `${files.length} 2D slices selected (will stack into 3D volume)`}
                </span>
                <span className="mt-1 text-xs text-slate-500">
                  {files.length > 0
                    ? `${(files.reduce((s, f) => s + f.size, 0) / (1024 * 1024)).toFixed(2)} MB total`
                    : 'Accepted: 3D NIfTI (.nii, .nii.gz) or 2D MRI/CT (.jpg, .jpeg, .png)'}
                </span>
                <input
                  type="file"
                  multiple
                  accept=".nii,.nii.gz,.gz,.jpg,.jpeg,.png"
                  className="hidden"
                  onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
                />
              </label>
            </div>
          </div>
        )}

        {step === 3 && (
          <div className="space-y-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">Clinical context</h2>
              <p className="text-sm text-slate-500">
                Provide a descriptive study title and anatomical region of interest.
              </p>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-slate-700">Case title *</label>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="e.g. Frontal Glioma Baseline Study"
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-700 focus:outline-none"
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-700">
                  Region of interest
                </label>
                <select
                  value={region}
                  onChange={(e) => setRegion(e.target.value)}
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-teal-700 focus:outline-none"
                >
                  {REGIONS.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
              </div>
            </div>
            <div>
              <label className="block text-xs font-medium text-slate-700">Research notes</label>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Optional acquisition or protocol notes (do not include patient identifiers)."
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-700 focus:outline-none"
              />
            </div>
          </div>
        )}

        {step === 4 && (
          <div className="space-y-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">Researcher &amp; submit</h2>
              <p className="text-sm text-slate-500">
                Review the intake summary and confirm de-identification before uploading.
              </p>
            </div>
            <dl className="grid gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm sm:grid-cols-2">
              <div>
                <dt className="text-xs text-slate-500">Case reference</dt>
                <dd className="font-medium text-slate-900">{patientRef}</dd>
              </div>
              <div>
                <dt className="text-xs text-slate-500">Institution</dt>
                <dd className="font-medium text-slate-900">{institution}</dd>
              </div>
              <div>
                <dt className="text-xs text-slate-500">Title &amp; ROI</dt>
                <dd className="font-medium text-slate-900">
                  {title} · {region}
                </dd>
              </div>
              <div>
                <dt className="text-xs text-slate-500">Acquisition &amp; File</dt>
                <dd className="font-medium text-slate-900">
                  {sequenceType} ({fieldStrength}) ·{' '}
                  {files.length === 1 ? files[0]?.name : `${files.length} 2D slices -> 3D`}
                </dd>
              </div>
            </dl>
            <label className="flex items-start gap-2.5 rounded-lg border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-950">
              <input
                type="checkbox"
                checked={deidentified}
                onChange={(e) => setDeidentified(e.target.checked)}
                className="mt-0.5 size-4 rounded border-slate-300 text-teal-700"
              />
              <span>
                I confirm this MRI volume is <strong>de-identified</strong> (no patient names,
                dates of birth, or medical record numbers) and is submitted strictly for
                research/educational exploration.
              </span>
            </label>
          </div>
        )}

        {error && (
          <div className="mt-5 flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800">
            <AlertTriangle className="size-4 shrink-0 text-rose-600" />
            <span>{error}</span>
          </div>
        )}

        {createdCase && (
          <div className="mt-5 flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50 p-4 text-sm text-emerald-900">
            <CheckCircle2 className="mt-0.5 size-5 shrink-0 text-emerald-600" />
            <div>
              <p className="font-semibold">
                Case {createdCase.case_code} registered ({createdCase.status})
              </p>
              <p className="mt-0.5 text-xs text-emerald-800">{createdCase.notice}</p>
            </div>
          </div>
        )}

        <div className="mt-6 flex items-center justify-between border-t border-slate-100 pt-4">
          <button
            type="button"
            disabled={step === 1}
            onClick={() => {
              setError(null);
              setStep((s) => Math.max(1, s - 1));
            }}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Back
          </button>
          <span className="text-xs text-slate-500">Step {step} of 4</span>
          {step < 4 ? (
            <button
              type="button"
              onClick={handleNext}
              className="rounded-lg bg-teal-700 px-5 py-2 text-sm font-semibold text-white hover:bg-teal-800"
            >
              Next
            </button>
          ) : (
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-5 py-2 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-60"
            >
              <FileCheck2 className="size-4" />
              {submitting ? 'Uploading NIfTI...' : 'Submit Case'}
            </button>
          )}
        </div>
      </form>
    </div>
  );
}
