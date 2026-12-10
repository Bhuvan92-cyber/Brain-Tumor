import { useMemo, useState } from 'react';
import { ArrowRight, Clock, FileSpreadsheet, FolderOpen, Search } from 'lucide-react';
import { getExcelExportUrl, type ResearchCase } from '../api/client';
import { CaseViewer } from './CaseViewer';

interface CaseLibraryProps {
  cases: ResearchCase[];
  loading: boolean;
  onGoToIntake: () => void;
}

export function CaseLibrary({ cases, loading, onGoToIntake }: CaseLibraryProps) {
  const [query, setQuery] = useState('');
  const [regionFilter, setRegionFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');
  const [selectedCase, setSelectedCase] = useState<ResearchCase | null>(null);

  const regions = useMemo(
    () => Array.from(new Set(cases.map((c) => c.region_of_interest))).sort(),
    [cases],
  );
  const statuses = useMemo(
    () => Array.from(new Set(cases.map((c) => c.status))).sort(),
    [cases],
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return cases.filter((c) => {
      if (regionFilter !== 'all' && c.region_of_interest !== regionFilter) return false;
      if (statusFilter !== 'all' && c.status !== statusFilter) return false;
      if (!q) return true;
      return (
        c.case_code.toLowerCase().includes(q) ||
        c.patient_ref.toLowerCase().includes(q) ||
        c.title.toLowerCase().includes(q) ||
        c.institution.toLowerCase().includes(q) ||
        c.region_of_interest.toLowerCase().includes(q)
      );
    });
  }, [cases, query, regionFilter, statusFilter]);

  if (loading) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
        Loading research cases from FastAPI backend...
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-3xl font-bold tracking-tight text-slate-900">Case library</h1>
          <p className="mt-1.5 text-sm text-slate-600">
            All de-identified research cases stored in the backend &amp; Excel ledger. Click any
            case card to open it in the interactive 3D viewer.
          </p>
        </div>
        <a
          href={getExcelExportUrl()}
          download="research_cases.xlsx"
          className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 shadow-xs transition-colors hover:bg-slate-50"
        >
          <FileSpreadsheet className="size-4 text-emerald-700" />
          Export Excel (.xlsx)
        </a>
      </div>

      {/* Search & Filters */}
      <div className="flex flex-col gap-3 sm:flex-row">
        <div className="relative flex-1">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by reference, region, institution, or title..."
            className="w-full rounded-lg border border-slate-300 bg-white py-2 pr-3 pl-9 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-700 focus:outline-none"
          />
        </div>
        <select
          value={regionFilter}
          onChange={(e) => setRegionFilter(e.target.value)}
          aria-label="Filter by region"
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 focus:border-teal-700 focus:outline-none"
        >
          <option value="all">All regions</option>
          {regions.map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          aria-label="Filter by status"
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700 focus:border-teal-700 focus:outline-none"
        >
          <option value="all">All statuses</option>
          {statuses.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>

      <p className="text-xs text-slate-500">
        Showing {filtered.length} of {cases.length} de-identified research cases
      </p>

      {cases.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <FolderOpen className="mx-auto size-10 text-slate-400" />
          <h3 className="mt-3 text-lg font-semibold text-slate-900">No research cases yet</h3>
          <p className="mt-1 text-sm text-slate-500">
            Submit a de-identified NIfTI (.nii / .nii.gz) volume in Case Intake to register your
            first case.
          </p>
          <button
            type="button"
            onClick={onGoToIntake}
            className="mt-4 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white hover:bg-teal-800"
          >
            Open Case Intake
          </button>
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2">
          {filtered.map((c) => (
            <div
              key={c.id}
              role="button"
              tabIndex={0}
              onClick={() => setSelectedCase(c)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  setSelectedCase(c);
                }
              }}
              className="flex cursor-pointer flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs transition-all hover:border-teal-400 hover:shadow-md"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold text-teal-800">
                    {c.case_code} · {c.patient_ref}
                  </span>
                  <span className="inline-flex items-center gap-1 rounded-full border border-amber-300 bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-900">
                    <Clock className="size-3" />
                    {c.status}
                  </span>
                </div>
                <h3 className="mt-2 text-base font-semibold text-slate-900">{c.title}</h3>
                <p className="mt-1 text-xs text-slate-500">
                  {c.region_of_interest} · {c.institution} · {c.patient_age} · {c.patient_sex} ·{' '}
                  {c.field_strength}
                </p>
                {c.predicted_label && (
                  <p className="mt-2 text-xs font-medium text-teal-800">
                    {c.predicted_label}
                    {c.confidence != null ? ` (${(c.confidence * 100).toFixed(1)}%)` : ''}
                  </p>
                )}
                <div className="mt-2.5 flex flex-wrap gap-1.5">
                  <span className="rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700">
                    {c.sequence_type}
                  </span>
                  <span className="rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] text-slate-700">
                    {c.original_filename}
                  </span>
                </div>
              </div>

              <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3 text-xs">
                <span className="text-slate-500">
                  {(c.file_size_bytes / (1024 * 1024)).toFixed(2)} MB · {c.input_dimension}
                </span>
                <span className="inline-flex items-center gap-1 font-medium text-teal-700">
                  Open in viewer <ArrowRight className="size-3.5" />
                </span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Interactive Case Viewer Modal */}
      {selectedCase && (
        <CaseViewer mriCase={selectedCase} onClose={() => setSelectedCase(null)} />
      )}
    </div>
  );
}
