import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Brain,
  Cloud,
  Cpu,
  Database,
  FilePlus2,
  FlaskConical,
  FolderOpen,
  Inbox,
  ScanEye,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  fetchCases,
  fetchDashboardSummary,
  fetchHealth,
  fetchResearchStatus,
  type DashboardSummaryResponse,
  type ResearchCase,
  type ResearchStatusResponse,
} from './api/client';
import { Navbar, type TabKey } from './components/Navbar';
import { CaseIntake } from './components/CaseIntake';
import { CaseLibrary } from './components/CaseLibrary';
import { CaseViewer } from './components/CaseViewer';
import { ResearchOverview } from './components/ResearchOverview';

export function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [summary, setSummary] = useState<DashboardSummaryResponse | null>(null);
  const [researchStatus, setResearchStatus] = useState<ResearchStatusResponse | null>(null);
  const [cases, setCases] = useState<ResearchCase[]>([]);
  const [loadingCases, setLoadingCases] = useState(true);
  const [viewerCase, setViewerCase] = useState<ResearchCase | null>(null);

  const loadData = useCallback(async () => {
    try {
      await fetchHealth();
      setBackendOnline(true);
      const [summaryData, casesData, researchData] = await Promise.all([
        fetchDashboardSummary(),
        fetchCases(),
        fetchResearchStatus(),
      ]);
      setSummary(summaryData);
      setCases(casesData);
      setResearchStatus(researchData);
    } catch {
      setBackendOnline(false);
    } finally {
      setLoadingCases(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData, activeTab]);

  const handleCaseCreated = (created: ResearchCase) => {
    setCases((prev) => [created, ...prev]);
    void loadData();
  };

  const pipelineSteps: {
    icon: typeof Inbox;
    title: string;
    desc: string;
    cta: string;
    tab: TabKey;
  }[] = [
    {
      icon: Inbox,
      title: 'MRI case intake',
      desc: 'De-identified NIfTI (.nii/.nii.gz, 500 MB) submission with sequence and protocol metadata.',
      cta: 'Submit a case',
      tab: 'intake',
    },
    {
      icon: ScanEye,
      title: 'Preprocessing',
      desc: 'Orientation handling, resampling, and intensity normalization (Phase 2).',
      cta: 'View queue',
      tab: 'cases',
    },
    {
      icon: Cloud,
      title: 'Cloud-GPU training',
      desc: 'Segmentation and classification models trained on cloud GPU nodes (ml_training/).',
      cta: 'Training status',
      tab: 'research',
    },
    {
      icon: Sparkles,
      title: 'Inference & XAI',
      desc: 'Model inference with attribution and uncertainty maps per case (Phase 3–7).',
      cta: 'Case library',
      tab: 'cases',
    },
    {
      icon: ShieldAlert,
      title: 'NeuroGuard',
      desc: 'Reliability, calibration, OOD shift, and blind-spot monitoring (Phase 4).',
      cta: 'Monitoring',
      tab: 'research',
    },
  ];

  const stats = [
    {
      icon: Database,
      value: summary ? String(summary.total_cases) : '0',
      label: 'Active research cases',
      sub: `${summary?.intake_complete_cases ?? 0} intake complete`,
    },
    {
      icon: Cpu,
      value: summary ? String(summary.trained_models_count) : '0',
      label: 'Trained model versions',
      sub: 'Awaiting Phase 3 cloud export',
    },
    {
      icon: Activity,
      value:
        summary?.mean_validation_auc != null ? summary.mean_validation_auc.toFixed(2) : '—',
      label: 'Mean validation AUC',
      sub: 'Reported only from held-out eval',
    },
    {
      icon: ShieldAlert,
      value: summary ? String(summary.open_blind_spot_alerts) : '0',
      label: 'Open blind-spot alerts',
      sub: 'From NeuroGuard monitoring',
    },
  ];

  const recentCases = cases.slice(0, 5);

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      <Navbar activeTab={activeTab} onSelectTab={setActiveTab} backendOnline={backendOnline} />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6">
        {activeTab === 'overview' && (
          <div className="space-y-10">
            {/* Hero */}
            <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs sm:p-10">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-900">
                <FlaskConical className="size-3.5 text-amber-700" />
                Research prototype — not for clinical diagnosis
              </span>
              <h1 className="mt-4 max-w-3xl text-3xl font-bold tracking-tight text-slate-900 sm:text-5xl">
                Brain tumor research workbench for{' '}
                <span className="text-teal-700">MRI case intelligence</span>
              </h1>
              <p className="mt-4 max-w-3xl text-base leading-relaxed text-slate-600">
                NeuroVisionAI connects MRI case intake, cloud-GPU model training, explainable
                inference, and NeuroGuard reliability monitoring in one research workflow. Explore
                anatomical context, nearby-structure risk, and model blind spots — with a
                mouse-driven 3D viewer.
              </p>
              <div className="mt-6 flex flex-wrap gap-3">
                <button
                  type="button"
                  onClick={() => setActiveTab('intake')}
                  className="inline-flex items-center gap-2 rounded-lg bg-teal-700 px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-teal-800"
                >
                  <FilePlus2 className="size-4" />
                  Submit MRI case
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab('cases')}
                  className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-5 py-2.5 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50"
                >
                  <FolderOpen className="size-4" />
                  Open case library
                </button>
              </div>
            </section>

            {/* 4 KPI Cards */}
            <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {stats.map((s) => (
                <div
                  key={s.label}
                  className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
                >
                  <span className="grid size-9 place-items-center rounded-lg bg-slate-100 text-slate-700">
                    <s.icon className="size-4.5" />
                  </span>
                  <p className="mt-3 text-3xl font-bold tabular-nums text-slate-900">{s.value}</p>
                  <p className="mt-1 text-sm font-medium text-slate-800">{s.label}</p>
                  <p className="mt-0.5 text-xs text-slate-500">{s.sub}</p>
                </div>
              ))}
            </section>

            {/* End-to-end 5-step pipeline */}
            <section>
              <h2 className="text-2xl font-bold tracking-tight text-slate-900">
                End-to-end research pipeline
              </h2>
              <p className="mt-1.5 max-w-2xl text-sm text-slate-600">
                Every case flows through five stages. Training runs asynchronously on cloud-GPU
                nodes; inference results return to the workbench with explainability and
                reliability reports attached.
              </p>
              <div className="mt-5 grid gap-4 md:grid-cols-2 lg:grid-cols-5">
                {pipelineSteps.map((p, i) => (
                  <div
                    key={p.title}
                    className="flex flex-col rounded-xl border border-slate-200 bg-white p-5 shadow-xs"
                  >
                    <div className="flex items-center justify-between">
                      <span className="grid size-9 place-items-center rounded-lg bg-sky-50 text-teal-700">
                        <p.icon className="size-4.5" />
                      </span>
                      <span className="text-[11px] font-bold text-slate-400">STEP {i + 1}</span>
                    </div>
                    <h3 className="mt-3 text-sm font-semibold text-slate-900">{p.title}</h3>
                    <p className="mt-1 flex-1 text-xs leading-relaxed text-slate-500">{p.desc}</p>
                    <button
                      type="button"
                      onClick={() => setActiveTab(p.tab)}
                      className="mt-3 inline-flex items-center gap-1 text-xs font-medium text-teal-700 hover:underline"
                    >
                      {p.cta} <ArrowRight className="size-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            </section>

            {/* Recent cases + NeuroGuard alerts */}
            <section className="grid gap-6 lg:grid-cols-[1.6fr_1fr]">
              <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-xs">
                <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
                  <h2 className="text-base font-semibold text-slate-900">Recent cases</h2>
                  <button
                    type="button"
                    onClick={() => setActiveTab('cases')}
                    className="inline-flex items-center gap-1 text-xs font-medium text-teal-700 hover:underline"
                  >
                    All cases <ArrowRight className="size-3.5" />
                  </button>
                </div>
                {recentCases.length === 0 ? (
                  <div className="p-8 text-center text-xs text-slate-500">
                    No cases submitted yet. Use <strong>Case Intake</strong> to upload a
                    de-identified NIfTI (.nii / .nii.gz) scan.
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="border-b border-slate-100 bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                        <tr>
                          <th className="px-4 py-2.5">Reference</th>
                          <th className="px-4 py-2.5">Region</th>
                          <th className="px-4 py-2.5">File</th>
                          <th className="px-4 py-2.5">Status</th>
                          <th className="px-4 py-2.5 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {recentCases.map((c) => (
                          <tr key={c.id} className="hover:bg-slate-50">
                            <td className="px-4 py-3 font-mono font-medium text-teal-800">
                              {c.case_code}
                            </td>
                            <td className="px-4 py-3 text-slate-700">{c.region_of_interest}</td>
                            <td className="px-4 py-3 text-slate-600">{c.original_filename}</td>
                            <td className="px-4 py-3">
                              <span className="rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-900">
                                {c.status}
                              </span>
                            </td>
                            <td className="px-4 py-3 text-right">
                              <button
                                type="button"
                                onClick={() => setViewerCase(c)}
                                className="inline-flex items-center gap-1 font-medium text-teal-700 hover:underline"
                              >
                                View <ArrowRight className="size-3" />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>

              <div className="rounded-xl border border-rose-200 bg-white p-5 shadow-xs">
                <h2 className="flex items-center gap-2 text-base font-semibold text-slate-900">
                  <ShieldAlert className="size-4 text-rose-600" />
                  NeuroGuard alerts
                </h2>
                {summary?.neuroguard_alerts && summary.neuroguard_alerts.length > 0 ? (
                  <ul className="mt-3 divide-y divide-slate-100">
                    {summary.neuroguard_alerts.map((alert, idx) => (
                      <li key={`${alert.case_code}-${idx}`} className="py-2.5 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold text-teal-800">
                            {alert.case_code}
                          </span>
                          <span className="rounded-full border border-rose-200 bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-800">
                            {alert.severity}
                          </span>
                        </div>
                        <p className="mt-1 text-slate-600">{alert.message}</p>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="mt-3 rounded-lg border border-dashed border-slate-200 bg-slate-50 p-4 text-xs leading-relaxed text-slate-600">
                    All current uploaded scans are within NeuroGuard&apos;s training distribution
                    (OOD &le; 1.0). Any high-OOD or 7.0 T scan will appear here automatically.
                  </p>
                )}
                <button
                  type="button"
                  onClick={() => setActiveTab('research')}
                  className="mt-4 inline-flex items-center gap-1 text-xs font-medium text-teal-700 hover:underline"
                >
                  Open monitoring dashboard <ArrowRight className="size-3.5" />
                </button>
              </div>
            </section>

            {/* Research use only disclaimer */}
            <section className="rounded-xl border border-amber-300 bg-amber-50/70 p-5 text-xs leading-relaxed text-amber-950">
              <p className="flex items-center gap-1.5 font-semibold">
                <FlaskConical className="size-4 text-amber-700" />
                Research use only
              </p>
              <p className="mt-1">
                NeuroVisionAI is a research prototype for brain tumor studies. Model outputs are
                probabilistic research signals — they are <strong>not clinical diagnoses</strong>,
                must not inform patient care decisions, and always require review by qualified
                neuroradiologists.
              </p>
            </section>
          </div>
        )}

        {activeTab === 'intake' && (
          <CaseIntake
            maxUploadMb={summary?.max_upload_mb ?? 500}
            onCaseCreated={handleCaseCreated}
          />
        )}

        {activeTab === 'cases' && (
          <CaseLibrary
            cases={cases}
            loading={loadingCases}
            onGoToIntake={() => setActiveTab('intake')}
          />
        )}

        {activeTab === 'research' && <ResearchOverview researchStatus={researchStatus} />}
      </main>

      {viewerCase && <CaseViewer mriCase={viewerCase} onClose={() => setViewerCase(null)} />}

      {/* Footer */}
      <footer className="mt-12 border-t border-slate-200 bg-white">
        <div className="mx-auto grid max-w-7xl gap-8 px-4 py-8 text-xs text-slate-500 sm:grid-cols-3 sm:px-6">
          <div>
            <p className="flex items-center gap-2 font-bold text-slate-900">
              <Brain className="size-4 text-teal-700" />
              NeuroVisionAI
            </p>
            <p className="mt-2 leading-relaxed">
              An open research workbench for MRI case intake, brain tumor segmentation research,
              explainable AI, and reliability monitoring.
            </p>
          </div>
          <div>
            <p className="font-semibold text-slate-800">Workspace</p>
            <ul className="mt-2 space-y-1">
              <li>
                <button type="button" onClick={() => setActiveTab('overview')} className="hover:text-teal-700">
                  Dashboard
                </button>
              </li>
              <li>
                <button type="button" onClick={() => setActiveTab('intake')} className="hover:text-teal-700">
                  MRI Case Intake
                </button>
              </li>
              <li>
                <button type="button" onClick={() => setActiveTab('cases')} className="hover:text-teal-700">
                  Case Library
                </button>
              </li>
              <li>
                <button type="button" onClick={() => setActiveTab('research')} className="hover:text-teal-700">
                  Research &amp; Models
                </button>
              </li>
            </ul>
          </div>
          <div>
            <p className="font-semibold text-slate-800">Research disclaimer</p>
            <p className="mt-2 leading-relaxed">
              NeuroVisionAI is a research prototype. It does not provide clinical diagnosis, does
              not replace radiologist review, and must not be used for patient care decisions.
            </p>
          </div>
        </div>
      </footer>
    </div>
  );
}

export default App;
