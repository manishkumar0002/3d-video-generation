"use client";

import { AlertTriangle, Grid3X3, RotateCw } from "lucide-react";
import { BackgroundPanel } from "@/components/BackgroundPanel";
import { QueuedLocalFile, RotateConfig, RotateSource, VideoQualityPreset } from "@/types/studio";

interface Rotate360PanelProps {
  config: RotateConfig;
  firstFile: QueuedLocalFile | null;
  onChange: (next: RotateConfig) => void;
}

const WALL_PRESETS = [
  { label: "1x1", rows: 1, cols: 1 },
  { label: "2x1", rows: 2, cols: 1 },
  { label: "1x2", rows: 1, cols: 2 },
  { label: "2x2", rows: 2, cols: 2 },
];

export function Rotate360Panel({ config, firstFile, onChange }: Rotate360PanelProps) {
  function patch(partial: Partial<RotateConfig>) {
    onChange({ ...config, ...partial });
  }

  return (
    <div className="space-y-4 border-t border-slate-800 pt-4">
      {/* Source Input Mode */}
      <div>
        <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
          <RotateCw className="h-3.5 w-3.5 text-amber-400" />
          360° Input Source
        </label>
        <div className="grid grid-cols-2 gap-2">
          {(
            [
              { id: "turntable", title: "Turntable", sub: "Video / 24-72 photos (Pixel-Exact)" },
              { id: "single_3d", title: "Quick 3D (Beta)", sub: "Single photo -> GLB" },
            ] as { id: RotateSource; title: string; sub: string }[]
          ).map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => patch({ source: opt.id })}
              className={`rounded-lg border p-2 text-left transition ${
                config.source === opt.id
                  ? "border-amber-400 bg-amber-400/10 text-amber-100"
                  : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
              }`}
            >
              <span className="block text-[11px] font-semibold">{opt.title}</span>
              <span className="mt-0.5 block text-[9px] opacity-80">{opt.sub}</span>
            </button>
          ))}
        </div>

        {config.source === "single_3d" && (
          <div className="mt-2 flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>Back side is AI-estimated. Check logo and text before publishing.</span>
          </div>
        )}
      </div>

      {/* Rotation Speed, Direction, Easing */}
      <div className="space-y-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
        <div>
          <div className="flex justify-between text-xs">
            <span className="text-slate-300">Rotation Duration</span>
            <span className="font-mono text-amber-300">{config.duration_s}s loop</span>
          </div>
          <input
            type="range"
            min={4}
            max={16}
            step={1}
            value={config.duration_s}
            onChange={(e) => patch({ duration_s: Number(e.target.value) })}
            className="mt-1 w-full"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-[10px] text-slate-400">Direction</label>
            <div className="grid grid-cols-2 gap-1">
              {(["cw", "ccw"] as const).map((dir) => (
                <button
                  key={dir}
                  type="button"
                  onClick={() => patch({ direction: dir })}
                  className={`rounded border py-1 text-[11px] font-medium uppercase ${
                    config.direction === dir
                      ? "border-amber-400 bg-amber-400/15 text-amber-200"
                      : "border-slate-800 bg-slate-900 text-slate-400"
                  }`}
                >
                  {dir}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="mb-1 block text-[10px] text-slate-400">Easing</label>
            <select
              value={config.ease}
              onChange={(e) => patch({ ease: e.target.value as "linear" | "smooth" })}
              className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            >
              <option value="linear">Linear (Constant)</option>
              <option value="smooth">Smooth Ease</option>
            </select>
          </div>
        </div>

        <div className="flex gap-4 pt-1 text-xs text-slate-300">
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={config.shadow}
              onChange={(e) => patch({ shadow: e.target.checked })}
              className="accent-amber-400"
            />
            Floor Shadow
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={config.reflection}
              onChange={(e) => patch({ reflection: e.target.checked })}
              className="accent-amber-400"
            />
            Reflection
          </label>
        </div>
      </div>

      {/* Product-Aware Background */}
      <BackgroundPanel
        config={config.palette}
        firstImageFile={firstFile}
        showBatchConsistency={false}
        onChange={(nextPal) => patch({ palette: nextPal })}
      />

      {/* Export Targets & Video Wall */}
      <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
        <span className="block text-xs font-semibold text-slate-200">Export Targets</span>
        <div className="grid grid-cols-2 gap-2 text-[11px] text-slate-300">
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={config.export_webm}
              onChange={(e) => patch({ export_webm: e.target.checked })}
              className="accent-amber-400"
            />
            WebM Loop
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={config.export_spritesheet}
              onChange={(e) => patch({ export_spritesheet: e.target.checked })}
              className="accent-amber-400"
            />
            Spritesheet PNG
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={config.export_html_viewer}
              onChange={(e) => patch({ export_html_viewer: e.target.checked })}
              className="accent-amber-400"
            />
            HTML Drag Viewer
          </label>
          <label className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={config.manual_drag_toggle}
              onChange={(e) => patch({ manual_drag_toggle: e.target.checked })}
              className="accent-amber-400"
            />
            Touch Drag Toggle
          </label>
        </div>

        <div className="border-t border-slate-800 pt-2">
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] font-medium text-slate-300">MP4 Quality Preset</span>
            <span className="font-mono text-[10px] text-amber-300">
              {(() => {
                const q = config.video_quality || "standard";
                const basePx = config.output_size === "4K" && q !== "preview" ? 3840 * 2160 : q === "preview" ? 1280 * 720 : 1920 * 1080;
                const bpp = q === "high" ? 0.085 : q === "preview" ? 0.025 : 0.055;
                const mb = (((basePx * bpp * config.fps * config.duration_s) / 8) / (1024 * 1024)).toFixed(1);
                return `~${mb} MB · ${q === "high" ? "CRF 16" : q === "preview" ? "CRF 24" : "CRF 18"}`;
              })()}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-1">
            {(["preview", "standard", "high"] as VideoQualityPreset[]).map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => patch({ video_quality: q })}
                className={`rounded border py-1 text-[10px] font-medium capitalize ${
                  (config.video_quality || "standard") === q
                    ? "border-amber-400 bg-amber-400/15 text-amber-200"
                    : "border-slate-800 bg-slate-900 text-slate-400"
                }`}
              >
                {q}
              </button>
            ))}
          </div>
          <label className="mt-1.5 flex items-center justify-between text-[10px] text-slate-300">
            <span>Signage Compatibility (Main L4.0)</span>
            <input
              type="checkbox"
              checked={Boolean(config.video_compatibility_mode)}
              onChange={(e) => patch({ video_compatibility_mode: e.target.checked })}
              className="accent-amber-400"
            />
          </label>
        </div>

        <div className="border-t border-slate-800 pt-2">
          <span className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
            <Grid3X3 className="h-3.5 w-3.5 text-amber-400" />
            Signage Video Wall Tiles
          </span>
          <div className="grid grid-cols-4 gap-1">
            {WALL_PRESETS.map((wp) => {
              const active =
                config.video_wall.rows === wp.rows && config.video_wall.cols === wp.cols;
              return (
                <button
                  key={wp.label}
                  type="button"
                  onClick={() =>
                    patch({
                      video_wall: { ...config.video_wall, rows: wp.rows, cols: wp.cols },
                    })
                  }
                  className={`rounded border py-1 text-[11px] ${
                    active
                      ? "border-amber-400 bg-amber-400/15 text-amber-200"
                      : "border-slate-800 bg-slate-900 text-slate-400"
                  }`}
                >
                  {wp.label}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
