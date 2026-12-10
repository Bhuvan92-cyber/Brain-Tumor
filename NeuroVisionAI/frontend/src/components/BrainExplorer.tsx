import { useState } from 'react';
import { Crosshair, Filter, Flame, Layers, Maximize2, Minimize2, Move3d, Scissors, Tag, ZoomIn, ZoomOut } from 'lucide-react';
import { getCaseMaskUrl, getCasePreviewUrl, type ResearchCase } from '../api/client';
import { HolographicBrainCanvas } from './HolographicBrainCanvas';

interface BrainExplorerProps {
  mriCase: ResearchCase;
  studyModeA?: boolean;
}

type FilterMode = 'tumor_only' | 'affected_parts' | 'custom_parts';

const ANATOMY_PARTS = [
  { id: 'hippocampus', name: 'Thalamus / Hippocampus', colorClass: 'bg-amber-400', badgeClass: 'border-amber-300 bg-amber-50 text-amber-900' },
  { id: 'ventricle', name: 'Hypothalamus', colorClass: 'bg-amber-500', badgeClass: 'border-amber-300 bg-amber-50 text-amber-900' },
  { id: 'corpus_callosum', name: 'Corpus Callosum', colorClass: 'bg-slate-400', badgeClass: 'border-slate-300 bg-slate-100 text-slate-900' },
  { id: 'temporal_gyrus', name: 'Pituitary Gland', colorClass: 'bg-amber-400', badgeClass: 'border-amber-300 bg-amber-50 text-amber-900' },
  { id: 'brainstem', name: 'Brainstem', colorClass: 'bg-slate-500', badgeClass: 'border-slate-300 bg-slate-100 text-slate-900' },
];

export function BrainExplorer({ mriCase, studyModeA = false }: BrainExplorerProps) {
  const [zoom, setZoom] = useState(1);
  const [filterMode, setFilterMode] = useState<FilterMode>('affected_parts');
  const [selectedPartIds, setSelectedPartIds] = useState<string[]>(
    ANATOMY_PARTS.map((p) => p.id),
  );
  const [showTumor, setShowTumor] = useState(true);
  const [showBrainShell, setShowBrainShell] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showMaskOverlay, setShowMaskOverlay] = useState(true);
  const [fullscreenTarget, setFullscreenTarget] = useState<'none' | '3d' | '2d'>('none');
  const [peelLevel, setPeelLevel] = useState(0);
  const [clipEnabled, setClipEnabled] = useState(false);
  const [clipAxis, setClipAxis] = useState<'x' | 'y' | 'z'>('z');
  const [clipOffset, setClipOffset] = useState(0);

  const snapClipToTumor = () => {
    const tx = (((mriCase.tumor_x_pct ?? 50) - 50) / 50) * 0.85;
    const ty = -(((mriCase.tumor_y_pct ?? 50) - 50) / 50) * 0.72;
    const tz = (((mriCase.tumor_z_pct ?? 50) - 50) / 50) * 0.9;
    const raw = clipAxis === 'x' ? tx : clipAxis === 'y' ? ty : tz;
    setClipEnabled(true);
    setClipOffset(Number(Math.max(-1.1, Math.min(1.1, raw)).toFixed(2)));
  };

  const applyFilterPreset = (mode: FilterMode) => {
    setFilterMode(mode);
    if (mode === 'tumor_only') {
      setShowTumor(true);
      setShowBrainShell(false);
      setSelectedPartIds([]);
    } else if (mode === 'affected_parts') {
      setShowTumor(true);
      setShowBrainShell(true);
      setSelectedPartIds(ANATOMY_PARTS.map((p) => p.id));
    } else {
      setShowBrainShell(true);
      if (selectedPartIds.length === 0) {
        setSelectedPartIds([ANATOMY_PARTS[0].id]);
      }
    }
  };

  const togglePartSelection = (partId: string) => {
    setFilterMode('custom_parts');
    setSelectedPartIds((prev) =>
      prev.includes(partId) ? prev.filter((id) => id !== partId) : [...prev, partId],
    );
  };

  const visiblePartIds =
    filterMode === 'tumor_only'
      ? []
      : filterMode === 'affected_parts'
        ? ANATOMY_PARTS.map((p) => p.id)
        : selectedPartIds;

  const is2DInput = mriCase.input_dimension === '2D';
  const precision = mriCase.precision_decimals ?? (is2DInput ? 1 : 2);
  const tierLabel =
    mriCase.confidence_tier_label ??
    (is2DInput ? 'Single 2D Slice (Low Depth Confidence)' : 'Exact 3D Volume');
  const tierBadgeClass =
    mriCase.confidence_tier === 'high'
      ? 'border-emerald-200 bg-emerald-50 text-emerald-900'
      : mriCase.confidence_tier === 'medium'
        ? 'border-amber-200 bg-amber-50 text-amber-900'
        : 'border-rose-200 bg-rose-50 text-rose-900';
  const previewUrl = getCasePreviewUrl(mriCase.id);
  const maskUrl = mriCase.has_mask ? getCaseMaskUrl(mriCase.id) : null;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
              <Move3d className="size-4 text-teal-700" />
              {studyModeA
                ? '2D Scan & Segmentation View (Study Mode A)'
                : 'Live 3D Anatomical Cutaway & Tumor Explorer'}
            </h3>
            <span className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold ${tierBadgeClass}`}>
              {tierLabel}
            </span>
          </div>
          <p className="text-[11px] text-slate-500">
            {studyModeA
              ? 'Study Mode A restricts view to 2D scan + overlay for A/B comprehension evaluation'
              : 'Mouse drag to rotate · Layer peel & tumor-locked clipping · Fullscreen per output'}
          </p>
        </div>

        {!studyModeA && (
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => applyFilterPreset('tumor_only')}
            className={`rounded-md px-2.5 py-1 font-medium ${
              filterMode === 'tumor_only'
                ? 'bg-rose-600 text-white'
                : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
            }`}
          >
            1. Tumor Only
          </button>
          <button
            type="button"
            onClick={() => applyFilterPreset('affected_parts')}
            className={`rounded-md px-2.5 py-1 font-medium ${
              filterMode === 'affected_parts'
                ? 'bg-teal-700 text-white'
                : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
            }`}
          >
            2. Affected / Nearby Parts
          </button>
          <button
            type="button"
            onClick={() => applyFilterPreset('custom_parts')}
            className={`rounded-md px-2.5 py-1 font-medium ${
              filterMode === 'custom_parts'
                ? 'bg-teal-700 text-white'
                : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
            }`}
          >
            3. Select Parts ({selectedPartIds.length}/{ANATOMY_PARTS.length})
          </button>
        </div>
        )}
      </div>

      {/* Multi-Select Anatomical Part Filter Bar */}
      {!studyModeA && (
      <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className="flex items-center gap-1.5 font-semibold text-slate-700">
            <Filter className="size-3.5 text-teal-700" />
            Multi-select anatomical parts (pick 1 or multiple):
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setFilterMode('custom_parts');
                setSelectedPartIds(ANATOMY_PARTS.map((p) => p.id));
              }}
              className="font-medium text-teal-700 hover:underline"
            >
              Select all
            </button>
            <span className="text-slate-300">|</span>
            <button
              type="button"
              onClick={() => {
                setFilterMode('custom_parts');
                setSelectedPartIds([]);
              }}
              className="font-medium text-slate-600 hover:underline"
            >
              Clear parts
            </button>
          </div>
        </div>

        <div className="mt-2 flex flex-wrap gap-1.5">
          {ANATOMY_PARTS.map((part) => {
            const active =
              filterMode === 'affected_parts' ||
              (filterMode === 'custom_parts' && selectedPartIds.includes(part.id));
            return (
              <button
                key={part.id}
                type="button"
                onClick={() => togglePartSelection(part.id)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                  active
                    ? part.badgeClass
                    : 'border-slate-200 bg-white text-slate-500 hover:bg-slate-100'
                }`}
              >
                <span className={`size-2 rounded-full ${part.colorClass}`} />
                {part.name}
              </button>
            );
          })}
        </div>
      </div>
      )}

      {/* Side-by-side: Live 3D Anatomical Brain + Real 2D Slice & Segmentation Mask */}
      <div className={`mt-3 grid gap-3 ${!studyModeA && previewUrl ? 'md:grid-cols-[1.35fr_1fr]' : ''}`}>
        {/* 3D Output Container (supports Fullscreen / Minimize) */}
        {!studyModeA && (
        <div
          className={
            fullscreenTarget === '3d'
              ? 'fixed inset-4 z-[60] flex flex-col justify-center rounded-2xl border border-slate-300 bg-white p-4 shadow-2xl'
              : 'relative'
          }
        >
          <HolographicBrainCanvas
            showBrainShell={showBrainShell}
            showTumor={showTumor}
            showLabels={showLabels}
            visiblePartIds={visiblePartIds}
            tumorXPct={mriCase.tumor_x_pct ?? null}
            tumorYPct={mriCase.tumor_y_pct ?? null}
            tumorAreaPct={mriCase.tumor_area_pct ?? null}
            uncertaintyHaloScale={mriCase.uncertainty_halo_scale ?? 1.25}
            uncertaintyScore={mriCase.uncertainty_score ?? null}
            peelLevel={peelLevel}
            clipEnabled={clipEnabled}
            clipAxis={clipAxis}
            clipOffset={clipOffset}
            previewUrl={previewUrl}
            zoom={zoom}
            isFullscreen={fullscreenTarget === '3d'}
          />
          <div className="absolute top-6 right-6 flex items-center gap-1" style={fullscreenTarget === '3d' ? {} : { top: '0.625rem', right: '0.625rem' }}>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(1.8, Number((z + 0.1).toFixed(2))))}
              className="rounded-md bg-white/90 p-1.5 text-slate-700 shadow-xs ring-1 ring-slate-200 hover:bg-white"
              aria-label="Zoom in"
              title="Zoom in"
            >
              <ZoomIn className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.7, Number((z - 0.1).toFixed(2))))}
              className="rounded-md bg-white/90 p-1.5 text-slate-700 shadow-xs ring-1 ring-slate-200 hover:bg-white"
              aria-label="Zoom out"
              title="Zoom out"
            >
              <ZoomOut className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setFullscreenTarget((t) => (t === '3d' ? 'none' : '3d'))}
              className="rounded-md bg-white/90 p-1.5 text-slate-700 shadow-xs ring-1 ring-slate-200 hover:bg-white"
              aria-label={fullscreenTarget === '3d' ? 'Minimize 3D view' : 'Fullscreen 3D view'}
              title={fullscreenTarget === '3d' ? 'Minimize' : 'Full screen'}
            >
              {fullscreenTarget === '3d' ? (
                <Minimize2 className="size-3.5" />
              ) : (
                <Maximize2 className="size-3.5" />
              )}
            </button>
          </div>
          <span
            className="pointer-events-none absolute rounded-full bg-white/90 px-2.5 py-0.5 text-[10px] font-medium text-slate-700 shadow-xs ring-1 ring-slate-200"
            style={fullscreenTarget === '3d' ? { top: '1.5rem', left: '1.5rem' } : { top: '0.625rem', left: '0.625rem' }}
            title="Spatial confidence tier & zoom"
          >
            {is2DInput
              ? `2D-to-3D Approx. · ${zoom.toFixed(2)}x`
              : `3D Volumetric (${mriCase.input_dimension}) · ${zoom.toFixed(2)}x`}
          </span>
        </div>
        )}

        {/* 2D Output Container (supports Fullscreen / Minimize) */}
        {previewUrl && (
          <div
            className={
              fullscreenTarget === '2d'
                ? 'fixed inset-4 z-[60] flex items-center justify-center rounded-2xl border border-slate-700 bg-slate-950 p-4 shadow-2xl'
                : 'relative flex h-80 items-center justify-center overflow-hidden rounded-xl bg-slate-950'
            }
          >
            <img
              src={previewUrl}
              alt="Uploaded MRI/CT slice"
              className="size-full object-contain"
            />
            {maskUrl && showMaskOverlay && showTumor && (
              <img
                src={maskUrl}
                alt="Detected tumor segmentation mask"
                className="pointer-events-none absolute inset-0 size-full object-contain"
              />
            )}
            <button
              type="button"
              onClick={() => setFullscreenTarget((t) => (t === '2d' ? 'none' : '2d'))}
              className="absolute top-2.5 right-2.5 rounded-md bg-slate-900/85 p-1.5 text-slate-200 ring-1 ring-slate-700 hover:text-white"
              aria-label={fullscreenTarget === '2d' ? 'Minimize 2D view' : 'Fullscreen 2D view'}
              title={fullscreenTarget === '2d' ? 'Minimize' : 'Full screen'}
            >
              {fullscreenTarget === '2d' ? (
                <Minimize2 className="size-3.5" />
              ) : (
                <Maximize2 className="size-3.5" />
              )}
            </button>
            <span className="pointer-events-none absolute bottom-2.5 left-2.5 rounded-full bg-slate-900/85 px-2.5 py-0.5 text-[10px] text-slate-200 ring-1 ring-slate-700">
              {maskUrl
                ? `Detected lesion (${(mriCase.tumor_area_pct ?? 0).toFixed(precision)}% of interior)`
                : 'Uploaded 2D Scan'}
            </span>
          </div>
        )}
      </div>

      {/* Layer Toggles */}
      <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
        {!studyModeA && (
          <>
            <button
              type="button"
              onClick={() => setShowTumor((v) => !v)}
              className={`rounded-md border px-2.5 py-1 font-medium ${
                showTumor
                  ? 'border-rose-300 bg-rose-50 text-rose-900'
                  : 'border-slate-200 bg-white text-slate-600'
              }`}
            >
              {showTumor ? 'Tumor: Shown' : 'Tumor: Hidden'}
            </button>
            <button
              type="button"
              onClick={() => setShowBrainShell((v) => !v)}
              className={`rounded-md border px-2.5 py-1 font-medium ${
                showBrainShell
                  ? 'border-teal-300 bg-sky-50 text-teal-900'
                  : 'border-slate-200 bg-white text-slate-600'
              }`}
            >
              {showBrainShell ? 'Brain Mesh: Shown' : 'Brain Mesh: Hidden'}
            </button>
            <button
              type="button"
              onClick={() => setShowLabels((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 font-medium ${
                showLabels
                  ? 'border-slate-300 bg-slate-100 text-slate-900'
                  : 'border-slate-200 bg-white text-slate-600'
              }`}
            >
              <Tag className="size-3.5" />
              {showLabels ? 'Labels: Shown' : 'Labels: Hidden'}
            </button>
          </>
        )}
        {maskUrl && (
          <button
            type="button"
            onClick={() => setShowMaskOverlay((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 font-medium ${
              showMaskOverlay
                ? 'border-amber-300 bg-amber-50 text-amber-900'
                : 'border-slate-200 bg-white text-slate-600'
            }`}
          >
            <Flame className="size-3.5" />
            {showMaskOverlay ? '2D Mask: Shown' : '2D Mask: Hidden'}
          </button>
        )}
      </div>

      {/* Layer Peeling & Tumor-Locked Cross-Section Clipping */}
      {!studyModeA && (
        <div className="mt-3 grid gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3 md:grid-cols-2">
          <div>
            <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700">
              <span className="flex items-center gap-1.5">
                <Layers className="size-3.5 text-teal-700" />
                Layer Peeling
              </span>
              <span className="font-mono text-teal-800">{peelLevel}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={peelLevel}
              onChange={(e) => setPeelLevel(Number(e.target.value))}
              className="mt-1.5 w-full accent-teal-700"
              aria-label="Layer peeling percentage"
            />
            <div className="mt-0.5 flex justify-between text-[10px] text-slate-500">
              <span>Outer Cortex</span>
              <span>Subcortical</span>
              <span>Lesion + Halo</span>
            </div>
          </div>

          <div>
            <div className="flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
              <button
                type="button"
                onClick={() => setClipEnabled((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-semibold ${
                  clipEnabled
                    ? 'border-teal-400 bg-teal-700 text-white'
                    : 'border-slate-300 bg-white text-slate-700'
                }`}
              >
                <Scissors className="size-3" />
                {clipEnabled ? 'Clip Plane: On' : 'Clip Plane: Off'}
              </button>
              <div className="flex items-center gap-1">
                {(['x', 'y', 'z'] as const).map((ax) => (
                  <button
                    key={ax}
                    type="button"
                    onClick={() => setClipAxis(ax)}
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                      clipAxis === ax
                        ? 'bg-slate-800 text-white'
                        : 'bg-white text-slate-600 ring-1 ring-slate-200'
                    }`}
                  >
                    {ax}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={snapClipToTumor}
                  className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-800 ring-1 ring-rose-200 hover:bg-rose-100"
                  title="Snap clipping plane to lesion center"
                >
                  <Crosshair className="size-3" />
                  Snap to Tumor
                </button>
              </div>
            </div>
            <div className="mt-1.5 flex items-center gap-2">
              <input
                type="range"
                min={-1.1}
                max={1.1}
                step={0.05}
                value={clipOffset}
                disabled={!clipEnabled}
                onChange={(e) => setClipOffset(Number(e.target.value))}
                className="w-full accent-teal-700 disabled:opacity-45"
                aria-label="Clipping plane offset"
              />
              <span className="w-10 text-right font-mono text-[10px] text-slate-600">
                {clipOffset.toFixed(2)}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
