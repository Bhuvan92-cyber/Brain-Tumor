import { Brain, FlaskConical } from 'lucide-react';

export type TabKey = 'overview' | 'intake' | 'cases' | 'research';

interface NavbarProps {
  activeTab: TabKey;
  onSelectTab: (tab: TabKey) => void;
  backendOnline: boolean | null;
}

const navItems: { key: TabKey; label: string }[] = [
  { key: 'overview', label: 'Dashboard' },
  { key: 'intake', label: 'Case Intake' },
  { key: 'cases', label: 'Case Library' },
  { key: 'research', label: 'Research & Models' },
];

export function Navbar({ activeTab, onSelectTab, backendOnline }: NavbarProps) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <button
          type="button"
          onClick={() => onSelectTab('overview')}
          className="flex items-center gap-3 text-left"
        >
          <span className="grid size-9 place-items-center rounded-lg bg-teal-700 text-white shadow-xs">
            <Brain className="size-5" />
          </span>
          <div>
            <p className="text-sm font-bold tracking-tight text-slate-900">NeuroVisionAI</p>
            <p className="text-[11px] text-slate-500">Brain Tumor Research Workbench</p>
          </div>
        </button>

        <nav className="flex flex-wrap items-center gap-1" aria-label="Main navigation">
          {navItems.map(({ key, label }) => {
            const active = activeTab === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => onSelectTab(key)}
                className={`rounded-md px-3 py-1.5 text-sm font-medium transition-colors ${
                  active
                    ? 'bg-sky-50 text-teal-800 ring-1 ring-teal-200'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                {label}
              </button>
            );
          })}
        </nav>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1 font-medium text-amber-900">
            <FlaskConical className="size-3.5 text-amber-700" />
            Research prototype — not for clinical diagnosis
          </span>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
              backendOnline === true
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : backendOnline === false
                  ? 'border-rose-200 bg-rose-50 text-rose-800'
                  : 'border-slate-200 bg-slate-100 text-slate-600'
            }`}
          >
            <span
              className={`size-2 rounded-full ${
                backendOnline === true
                  ? 'bg-emerald-500'
                  : backendOnline === false
                    ? 'bg-rose-500'
                    : 'bg-slate-400'
              }`}
            />
            {backendOnline === true
              ? 'FastAPI Connected'
              : backendOnline === false
                ? 'FastAPI Offline'
                : 'Checking API...'}
          </span>
        </div>
      </div>
    </header>
  );
}
