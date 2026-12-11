"use client";

import { ImagePlus, Lock, Palette, Sparkles, Unlock, X } from "lucide-react";
import { useState } from "react";
import { analyzeProductColor } from "@/lib/api";
import {
  BackgroundConfig,
  BackgroundMode,
  ColorAnalyzeResponse,
  DisplayMount,
  PaletteStrategy,
  QueuedLocalFile,
  VideoTreatment,
} from "@/types/studio";

interface BackgroundPanelProps {
  config: BackgroundConfig;
  firstImageFile: QueuedLocalFile | null;
  videoOptionsPerUpload?: boolean;
  customBgPreviewUrl?: string | null;
  onSelectCustomBgFile?: (file: File | null) => void;
  showBatchConsistency?: boolean;
  onChange: (next: BackgroundConfig) => void;
}

const CUSTOM_SWATCHES: { name: string; c1: string; c2: string; acc: string }[] = [
  { name: "Soft Matte White", c1: "#DCE0E6", c2: "#C8CDD5", acc: "#D4A853" },
  { name: "Warm Studio Amber", c1: "#C46D10", c2: "#8F4705", acc: "#F59E0B" },
  { name: "Warm Cream", c1: "#FAF6EE", c2: "#E7DFD0", acc: "#B45309" },
  { name: "Cool Studio Grey", c1: "#D1D5DB", c2: "#9CA3AF", acc: "#64748B" },
  { name: "Obsidian Dark", c1: "#2A303C", c2: "#0B0E14", acc: "#F59E0B" },
  { name: "Royal Cobalt", c1: "#163B6B", c2: "#071529", acc: "#38BDF8" },
  { name: "Emerald Green", c1: "#144535", c2: "#061913", acc: "#34D399" },
  { name: "Ruby Wine", c1: "#581B2C", c2: "#1D070E", acc: "#FB7185" },
];

const STRATEGY_LABELS: { id: PaletteStrategy; label: string }[] = [
  { id: "auto", label: "Auto Best Contrast" },
  { id: "monochrome_deep", label: "Monochrome Deep" },
  { id: "analogous", label: "Analogous (±30°)" },
  { id: "complementary", label: "Complementary Soft" },
  { id: "triadic_soft", label: "Triadic Soft" },
];

const CATEGORIES = [
  "general",
  "perfume",
  "watch",
  "tech",
  "food",
  "beverage",
  "fashion",
  "jewellery",
  "nature",
  "cosmetics",
  "automotive",
];

export function BackgroundPanel({
  config,
  firstImageFile,
  videoOptionsPerUpload = false,
  customBgPreviewUrl,
  onSelectCustomBgFile,
  showBatchConsistency = true,
  onChange,
}: BackgroundPanelProps) {
  const videoMode = config.video_display_mode ?? (config.keep_video_background ? "ambient_cover" : "screen_playback");
  const [analyzing, setAnalyzing] = useState(false);
  const [bgExtracting, setBgExtracting] = useState(false);
  const [analysisData, setAnalysisData] = useState<ColorAnalyzeResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  function patch(partial: Partial<BackgroundConfig>) {
    onChange({ ...config, ...partial });
  }

  async function handleCustomBgUpload(file: File | null) {
    if (onSelectCustomBgFile) onSelectCustomBgFile(file);
    if (!file) {
      patch({
        custom_bg_image_key: null,
        manual_bg_color_1: config.manual_bg_color_1 || "#FFFFFF",
        manual_bg_color_2: config.manual_bg_color_2 || "#ECEFF3",
      });
      return;
    }
    setBgExtracting(true);
    setError(null);
    try {
      const res = await analyzeProductColor(file, { isBackground: true });
      patch({
        mode: "manual",
        manual_bg_color_1: res.analysis.dominant_color,
        manual_bg_color_2: res.analysis.secondary_color || res.selected_palette.bg_color_2,
        custom_accent: res.selected_palette.accent_color,
        custom_bg_mode: config.custom_bg_mode || "image",
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not read background image colors");
    } finally {
      setBgExtracting(false);
    }
  }

  async function handleAnalyze() {
    if (!firstImageFile || firstImageFile.isVideo) return;
    setAnalyzing(true);
    setError(null);
    try {
      const res = await analyzeProductColor(firstImageFile.file, {
        category: config.category,
        customAccent: config.custom_accent,
        strategy: config.strategy,
      });
      setAnalysisData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Color analysis failed");
    } finally {
      setAnalyzing(false);
    }
  }

  return (
    <div className="space-y-3 rounded-lg border border-slate-800 bg-slate-950/60 p-3">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <Palette className="h-3.5 w-3.5 text-amber-400" />
          Product-Aware Background
        </span>
        <button
          type="button"
          disabled={!firstImageFile || firstImageFile.isVideo || analyzing}
          onClick={handleAnalyze}
          className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] font-medium text-amber-300 hover:bg-amber-500/20 disabled:opacity-40"
        >
          <Sparkles className="h-3 w-3" />
          {analyzing ? "Analyzing..." : "Preview 4 Palettes"}
        </button>
      </div>

      {/* Mode: Custom / Auto / Strategy */}
      <div className="grid grid-cols-3 gap-1">
        {(
          [
            { id: "manual", label: "White / Custom" },
            { id: "auto", label: "Auto Match" },
            { id: "strategy", label: "Strategy" },
          ] as { id: BackgroundMode; label: string }[]
        ).map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => patch({ mode: m.id })}
            className={`rounded-md border py-1 text-[11px] font-medium transition ${
              config.mode === m.id
                ? "border-amber-400 bg-amber-400/15 text-amber-200"
                : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700"
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      {/* Physical Display Integration & Treatment Controls (works across Auto / Strategy / Custom) */}
      <div className="space-y-2.5 rounded-md border border-slate-800/90 bg-slate-900/50 p-2.5">
        <div hidden={videoOptionsPerUpload}>
          <span className="mb-1 block text-[10px] font-medium text-slate-300">
            Video Source Handling
          </span>
          <div className="grid grid-cols-2 gap-1">
            {(
              [
                { id: "screen_playback", label: "Screen Playback" },
                { id: "replace_black", label: "Replace Black" },
                { id: "transparent_effects", label: "Transparent 3D Box" },
                { id: "auto_ad", label: "Auto · Preserve Ad" },
                { id: "key_black_bg", label: "Subject Only" },
                { id: "original_in_box", label: "Original Video" },
                { id: "ambient_cover", label: "Fill Walls" },
              ] as const
            ).map((opt) => {
              const isActive = videoMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() =>
                    patch({
                      video_display_mode: opt.id,
                      keep_video_background: opt.id === "ambient_cover",
                      ...(opt.id === "replace_black" ? { uniform_box: false } : {}),
                    })
                  }
                  className={`rounded border px-1.5 py-1 text-[10px] font-medium transition ${
                    isActive
                      ? "border-emerald-400 bg-emerald-500/15 text-emerald-200"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          {videoMode === "screen_playback" && (
            <p className="mt-1 text-[9px] text-emerald-300/90">
              Plays the full video with its soundtrack. Recessed playback adds depth to the box around the footage.
            </p>
          )}
          {videoMode === "replace_black" && (
            <div className="mt-2 space-y-2">
              <p className="text-[10px] text-slate-300">
                Use a video with a plain black backdrop. Your color lights the box behind the moving subject.
              </p>
              <label className="flex items-center justify-between gap-2 text-[10px] text-slate-300">
                Box background color
                <input
                  type="color"
                  value={config.black_background_color || "#203849"}
                  onChange={(e) => patch({ black_background_color: e.target.value.toUpperCase() })}
                  className="h-6 w-8 cursor-pointer rounded bg-transparent"
                />
              </label>
            </div>
          )}
          {videoMode === "key_black_bg" && (
            <p className="mt-1 text-[9px] text-emerald-300/90">
              Removes the background and isolates the main subject.
            </p>
          )}
          {videoMode === "transparent_effects" && (
            <>
              <p className="mt-1 text-[9px] text-emerald-300/90">
                Removes the video backdrop so the box walls show through behind the moving product and its effects. Includes a transparent WebM.
              </p>
              <label className="mt-2 flex items-center gap-2 text-[10px] text-slate-300">
                <input
                  type="checkbox"
                  checked={config.video_lossless_export ?? false}
                  onChange={(event) => patch({ video_lossless_export: event.target.checked })}
                />
                Include lossless RGB MOV with transparency (larger file)
              </label>
            </>
          )}
          {videoMode === "auto_ad" && (
            <p className="mt-1 text-[9px] text-emerald-300/90">
              Keeps edited ads intact and removes solid black backdrops automatically.
            </p>
          )}
        </div>

        <div>
          <span className="mb-1 block text-[10px] font-medium text-slate-300">
            Display Integration Mode
          </span>
          <div className="grid grid-cols-3 gap-1">
            {(
              [
                { id: "recessed", label: "Recessed" },
                { id: "floating", label: "Floating" },
                { id: "full_interior", label: "Full Interior" },
              ] as { id: DisplayMount; label: string }[]
            ).map((m) => {
              const activeMount = config.display_mount ?? "recessed";
              const active = activeMount === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => patch({ display_mount: m.id })}
                  className={`rounded border px-1.5 py-1 text-[10px] font-medium transition ${
                    active
                      ? "border-amber-400 bg-amber-400/15 text-amber-200"
                      : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>
        </div>

        {(config.display_mount ?? "recessed") === "recessed" &&
          (videoOptionsPerUpload || videoMode === "screen_playback") && (
            <label className="flex items-center justify-between gap-2 text-[10px] text-slate-300">
              Recessed video style
              <select
                value={config.video_box_style ?? "immersive"}
                onChange={(event) => patch({
                  video_box_style: event.target.value === "suspended" ? "suspended" : "immersive",
                })}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1"
              >
                <option value="immersive">Full Box</option>
                <option value="suspended">Suspended Picture</option>
              </select>
            </label>
          )}

        <div className="grid grid-cols-12 items-center gap-2">
          <div className="col-span-8">
            <div className="flex justify-between text-[10px]">
              <span className="text-slate-400">
                {(config.display_mount ?? "recessed") === "recessed" ? "Recess Depth" : "Float Separation"}
              </span>
              <span className="font-mono text-amber-300">
                {Math.round((config.video_depth ?? 0.45) * 100)}%
              </span>
            </div>
            <input
              type="range"
              min={10}
              max={100}
              value={Math.round((config.video_depth ?? 0.45) * 100)}
              onChange={(e) => patch({ video_depth: Number(e.target.value) / 100 })}
              className="mt-0.5 w-full"
            />
          </div>
          <label className="col-span-4 flex cursor-pointer items-center justify-end gap-1.5 text-[10px] text-slate-300">
            <input
              type="checkbox"
              checked={Boolean(config.video_frameless)}
              onChange={(e) => patch({ video_frameless: e.target.checked })}
              className="h-3.5 w-3.5 accent-amber-400"
            />
            Frameless
          </label>
        </div>

        <div hidden={!videoOptionsPerUpload && videoMode === "replace_black"}>
          <span className="mb-1 block text-[10px] font-medium text-slate-300">
            Chamber Environment (Surround)
          </span>
          <div className="grid grid-cols-5 gap-1">
            {(
              [
                { id: "original", label: "Original" },
                { id: "dark_display", label: "Dark" },
                { id: "charcoal_env", label: "Charcoal" },
                { id: "neutral_env", label: "White" },
                { id: "solid_env", label: "Custom" },
              ] as { id: VideoTreatment; label: string }[]
            ).map((t) => {
              const active = (config.video_treatment ?? "original") === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() =>
                    patch({
                      video_treatment: t.id,
                      ...(t.id === "solid_env"
                        ? {
                            mode: "manual",
                            manual_bg_color_1: config.manual_bg_color_1 || "#141720",
                            manual_bg_color_2: config.manual_bg_color_2 || "#141720",
                          }
                        : {}),
                    })
                  }
                  className={`rounded border px-1 py-1 text-[9.5px] font-medium transition ${
                    active
                      ? "border-emerald-400 bg-emerald-500/15 text-emerald-200"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  {t.label}
                </button>
              );
            })}
          </div>
          {(config.video_treatment ?? "original") === "solid_env" && (
            <div className="mt-1.5 flex items-center gap-1.5">
              {(
                [
                  { label: "Black", c1: "#0B0D12", c2: "#0B0D12" },
                  { label: "Charcoal", c1: "#232732", c2: "#181B24" },
                  { label: "White", c1: "#F4F5F7", c2: "#E5E7EB" },
                ] as const
              ).map((sw) => (
                <button
                  key={sw.label}
                  type="button"
                  onClick={() =>
                    patch({
                      mode: "manual",
                      manual_bg_color_1: sw.c1,
                      manual_bg_color_2: sw.c2,
                    })
                  }
                  className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[9px] text-slate-300 hover:border-amber-400"
                >
                  {sw.label}
                </button>
              ))}
              <input
                type="color"
                value={config.manual_bg_color_1 || "#141720"}
                onChange={(e) =>
                  patch({
                    mode: "manual",
                    manual_bg_color_1: e.target.value.toUpperCase(),
                    manual_bg_color_2: e.target.value.toUpperCase(),
                  })
                }
                aria-label="Custom enclosure environment color"
                className="ml-auto h-5 w-7 cursor-pointer rounded bg-transparent"
              />
            </div>
          )}
        </div>
      </div>

      {config.mode === "strategy" && (
        <div>
          <label className="mb-1 block text-[10px] text-slate-400">Palette Strategy</label>
          <select
            value={config.strategy}
            onChange={(e) => patch({ strategy: e.target.value as PaletteStrategy })}
            className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-200"
          >
            {STRATEGY_LABELS.map((s) => (
              <option key={s.id} value={s.id}>
                {s.label}
              </option>
            ))}
          </select>
        </div>
      )}

      {config.mode === "manual" ? (
        <div className="space-y-2.5">
          {/* Nested Box Inside Another Box Toggle */}
          <label className="flex cursor-pointer items-center justify-between rounded border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] font-medium text-amber-200">
            <span>Box Inside Another Box (3D Showcase)</span>
            <input
              type="checkbox"
              checked={Boolean(config.inner_box)}
              onChange={(e) => patch({ inner_box: e.target.checked })}
              className="h-3.5 w-3.5 accent-amber-400"
            />
          </label>

          {/* Uniform Flat Box Toggle */}
          <label className="flex cursor-pointer items-center justify-between rounded border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-[11px] text-slate-200">
            <span>Uniform Box Color (No Lights & Shades)</span>
            <input
              type="checkbox"
              checked={config.uniform_box !== false}
              onChange={(e) => {
                const nextUniform = e.target.checked;
                const boxColor = config.manual_bg_color_1 || "#FFFFFF";
                patch(
                  nextUniform
                    ? {
                        uniform_box: true,
                        manual_bg_color_2: boxColor,
                        glow_intensity: 0.0,
                        rim_light_strength: 0.0,
                      }
                    : {
                        uniform_box: false,
                        manual_bg_color_2:
                          config.manual_bg_color_2 && config.manual_bg_color_2 !== boxColor
                            ? config.manual_bg_color_2
                            : "#ECEFF3",
                      }
                );
              }}
              className="h-3.5 w-3.5 accent-amber-400"
            />
          </label>

          {/* Quick Color Presets (White Default + Studio Colors) */}
          <div>
            <span className="mb-1 block text-[10px] text-slate-400">Background Color Presets</span>
            <div className="grid grid-cols-8 gap-1">
              {CUSTOM_SWATCHES.map((sw) => (
                <button
                  key={sw.name}
                  type="button"
                  title={sw.name}
                  onClick={() =>
                    patch({
                      manual_bg_color_1: sw.c1,
                      manual_bg_color_2: config.uniform_box !== false ? sw.c1 : sw.c2,
                      custom_accent: sw.acc,
                    })
                  }
                  className="h-5 rounded border border-slate-600 transition hover:scale-105"
                  style={{
                    background:
                      config.uniform_box !== false
                        ? sw.c1
                        : `radial-gradient(circle, ${sw.c1}, ${sw.c2})`,
                  }}
                />
              ))}
            </div>
          </div>

          {/* Box / Vignette / Accent Color Pickers + Hex */}
          <div className="grid grid-cols-3 gap-1.5 text-[10px] text-slate-400">
            <label className="flex flex-col gap-1">
              {config.uniform_box !== false ? "Box Color" : "Center Color"}
              <div className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 p-0.5">
                <input
                  type="color"
                  value={config.manual_bg_color_1 || "#FFFFFF"}
                  onChange={(e) => {
                    const hex = e.target.value.toUpperCase();
                    patch(
                      config.uniform_box !== false
                        ? { manual_bg_color_1: hex, manual_bg_color_2: hex }
                        : { manual_bg_color_1: hex }
                    );
                  }}
                  className="h-5 w-6 cursor-pointer rounded bg-transparent"
                />
                <input
                  type="text"
                  maxLength={7}
                  value={config.manual_bg_color_1 || "#FFFFFF"}
                  onChange={(e) => {
                    const v = e.target.value.toUpperCase();
                    if (/^#[0-9A-F]{6}$/.test(v)) {
                      patch(
                        config.uniform_box !== false
                          ? { manual_bg_color_1: v, manual_bg_color_2: v }
                          : { manual_bg_color_1: v }
                      );
                    }
                  }}
                  className="w-full bg-transparent font-mono text-[9px] text-slate-200 focus:outline-none"
                />
              </div>
            </label>
            <label className={`flex flex-col gap-1 ${config.uniform_box !== false ? "opacity-45" : ""}`}>
              Outer Edge
              <div className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 p-0.5">
                <input
                  type="color"
                  disabled={config.uniform_box !== false}
                  value={
                    config.uniform_box !== false
                      ? config.manual_bg_color_1 || "#FFFFFF"
                      : config.manual_bg_color_2 || "#ECEFF3"
                  }
                  onChange={(e) => patch({ manual_bg_color_2: e.target.value.toUpperCase() })}
                  className="h-5 w-6 cursor-pointer rounded bg-transparent disabled:cursor-not-allowed"
                />
                <input
                  type="text"
                  maxLength={7}
                  disabled={config.uniform_box !== false}
                  value={
                    config.uniform_box !== false
                      ? config.manual_bg_color_1 || "#FFFFFF"
                      : config.manual_bg_color_2 || "#ECEFF3"
                  }
                  onChange={(e) => {
                    const v = e.target.value.toUpperCase();
                    if (/^#[0-9A-F]{6}$/.test(v)) patch({ manual_bg_color_2: v });
                  }}
                  className="w-full bg-transparent font-mono text-[9px] text-slate-200 focus:outline-none disabled:cursor-not-allowed"
                />
              </div>
            </label>
            <label className="flex flex-col gap-1">
              Rim Accent
              <div className="flex items-center gap-1 rounded border border-slate-700 bg-slate-900 p-0.5">
                <input
                  type="color"
                  value={config.custom_accent || "#D4A853"}
                  onChange={(e) => patch({ custom_accent: e.target.value.toUpperCase() })}
                  className="h-5 w-6 cursor-pointer rounded bg-transparent"
                />
                <input
                  type="text"
                  maxLength={7}
                  value={config.custom_accent || "#D4A853"}
                  onChange={(e) => {
                    const v = e.target.value.toUpperCase();
                    if (/^#[0-9A-F]{6}$/.test(v)) patch({ custom_accent: v });
                  }}
                  className="w-full bg-transparent font-mono text-[9px] text-slate-200 focus:outline-none"
                />
              </div>
            </label>
          </div>

          {/* Upload Background Image (Set Image in Background OR Extract Its Colors) */}
          {onSelectCustomBgFile && (
            <div className="space-y-2 rounded-md border border-slate-800 bg-slate-900/70 p-2">
              <div className="flex items-center justify-between gap-2">
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-[10px] font-medium text-slate-200 hover:border-amber-400">
                  <ImagePlus className="h-3 w-3 text-amber-400" />
                  {bgExtracting
                    ? "Extracting Color..."
                    : customBgPreviewUrl
                    ? "Change BG Image"
                    : "Upload Background Image"}
                  <input
                    type="file"
                    accept="image/png,image/jpeg,image/webp"
                    className="hidden"
                    onChange={(e) => handleCustomBgUpload(e.target.files?.[0] || null)}
                  />
                </label>
                {customBgPreviewUrl && (
                  <button
                    type="button"
                    onClick={() => handleCustomBgUpload(null)}
                    className="inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-red-300"
                  >
                    <X className="h-3 w-3" /> Clear
                  </button>
                )}
              </div>

              {customBgPreviewUrl && (
                <div className="space-y-1.5">
                  <div className="flex items-center gap-2">
                    <img
                      src={customBgPreviewUrl}
                      alt="Custom background preview"
                      className="h-10 w-10 rounded border border-slate-700 object-cover"
                    />
                    <div className="grid flex-1 grid-cols-2 gap-1">
                      <button
                        type="button"
                        onClick={() => patch({ custom_bg_mode: "image" })}
                        className={`rounded border py-1 text-[10px] font-medium ${
                          (config.custom_bg_mode ?? "image") === "image"
                            ? "border-amber-400 bg-amber-400/15 text-amber-200"
                            : "border-slate-700 bg-slate-950 text-slate-400"
                        }`}
                      >
                        Set as Background
                      </button>
                      <button
                        type="button"
                        onClick={() => patch({ custom_bg_mode: "palette_only" })}
                        className={`rounded border py-1 text-[10px] font-medium ${
                          config.custom_bg_mode === "palette_only"
                            ? "border-amber-400 bg-amber-400/15 text-amber-200"
                            : "border-slate-700 bg-slate-950 text-slate-400"
                        }`}
                      >
                        Colors Only
                      </button>
                    </div>
                  </div>
                  {(config.custom_bg_mode ?? "image") === "image" && (
                    <div>
                      <div className="flex justify-between text-[10px]">
                        <span className="text-slate-400">Color Tint Overlay</span>
                        <span className="font-mono text-amber-300">
                          {Math.round((config.custom_bg_tint_strength ?? 0.0) * 100)}%
                        </span>
                      </div>
                      <input
                        type="range"
                        min={0}
                        max={85}
                        value={Math.round((config.custom_bg_tint_strength ?? 0.0) * 100)}
                        onChange={(e) =>
                          patch({ custom_bg_tint_strength: Number(e.target.value) / 100 })
                        }
                        className="mt-0.5 w-full"
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div>
            <label className="block text-[10px] text-slate-400">Effect Overlay</label>
            <select
              value={config.effect_type}
              onChange={(e) =>
                patch({
                  effect_type: e.target.value as BackgroundConfig["effect_type"],
                })
              }
              className="mt-0.5 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            >
              <option value="none">None (Clean)</option>
              <option value="silk_smoke">Silk Smoke</option>
              <option value="particles">Particles</option>
              <option value="light_rays">Light Rays</option>
              <option value="bokeh">Bokeh</option>
            </select>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-[10px] text-slate-400">Neutral Category Fallback</label>
            <select
              value={config.category}
              onChange={(e) => patch({ category: e.target.value })}
              className="mt-0.5 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] capitalize text-slate-200"
            >
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">Effect Overlay</label>
            <select
              value={config.effect_type}
              onChange={(e) =>
                patch({
                  effect_type: e.target.value as BackgroundConfig["effect_type"],
                })
              }
              className="mt-0.5 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            >
              <option value="none">None (Clean)</option>
              <option value="silk_smoke">Silk Smoke</option>
              <option value="particles">Particles</option>
              <option value="light_rays">Light Rays</option>
              <option value="bokeh">Bokeh</option>
            </select>
          </div>
        </div>
      )}

      {/* Rim Light Strength */}
      <div>
        <div className="flex justify-between text-[10px]">
          <span className="text-slate-400">Accent Rim Light</span>
          <span className="font-mono text-amber-300">{Math.round(config.rim_light_strength * 100)}%</span>
        </div>
        <input
          type="range"
          min={0}
          max={100}
          value={Math.round(config.rim_light_strength * 100)}
          onChange={(e) => patch({ rim_light_strength: Number(e.target.value) / 100 })}
          className="mt-0.5 w-full"
        />
      </div>

      {/* Batch Consistency Rule: Lock Brand vs Per-Product Auto */}
      {showBatchConsistency && (
        <div className="grid grid-cols-2 gap-1.5 pt-0.5">
          <button
            type="button"
            onClick={() => patch({ batch_palette_mode: "brand" })}
            className={`flex items-center justify-center gap-1 rounded border py-1 text-[10px] font-medium ${
              config.batch_palette_mode === "brand"
                ? "border-amber-400 bg-amber-400/15 text-amber-200"
                : "border-slate-800 bg-slate-900 text-slate-400"
            }`}
          >
            <Lock className="h-3 w-3" />
            Lock Batch Palette
          </button>
          <button
            type="button"
            onClick={() => patch({ batch_palette_mode: "product" })}
            className={`flex items-center justify-center gap-1 rounded border py-1 text-[10px] font-medium ${
              config.batch_palette_mode === "product"
                ? "border-amber-400 bg-amber-400/15 text-amber-200"
                : "border-slate-800 bg-slate-900 text-slate-400"
            }`}
          >
            <Unlock className="h-3 w-3" />
            Per-Product Auto
          </button>
        </div>
      )}

      {error && <p className="text-[10px] text-red-400">{error}</p>}

      {/* 4 Live Palette Suggestions Preview */}
      {analysisData && (
        <div className="space-y-2 border-t border-slate-800 pt-2">
          <div className="flex items-center justify-between text-[10px] text-slate-400">
            <span className="flex items-center gap-1.5">
              <span
                className="inline-block h-3 w-3 rounded-full border border-white/30"
                style={{ backgroundColor: analysisData.analysis.dominant_color }}
              />
              {analysisData.analysis.product_color_name}
              {analysisData.analysis.is_neutral && " (neutral)"}
            </span>
            <span className="font-mono">Sat {(analysisData.analysis.saturation * 100).toFixed(0)}%</span>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {analysisData.suggestions.map((pal) => {
              const selected =
                config.mode === "strategy" && config.strategy === pal.strategy;
              return (
                <button
                  key={pal.strategy}
                  type="button"
                  onClick={() => patch({ mode: "strategy", strategy: pal.strategy })}
                  className={`overflow-hidden rounded-md border text-left transition ${
                    selected
                      ? "border-amber-400 ring-1 ring-amber-400/50"
                      : "border-slate-800 hover:border-slate-600"
                  }`}
                >
                  <div
                    className="flex h-8 items-center justify-between px-2"
                    style={{
                      background: `radial-gradient(circle at center, ${pal.bg_color_1}, ${pal.bg_color_2})`,
                      color: pal.text_color,
                    }}
                  >
                    <span className="text-[10px] font-semibold">{pal.label}</span>
                    <span
                      className="h-2.5 w-2.5 rounded-full border border-white/30"
                      style={{ backgroundColor: pal.accent_color }}
                    />
                  </div>
                  <div className="flex justify-between bg-slate-900 px-1.5 py-0.5 text-[9px] text-slate-400">
                    <span>ΔE {pal.contrast_delta_e.toFixed(0)}</span>
                    <span>WCAG {pal.text_contrast_ratio.toFixed(1)}:1</span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
