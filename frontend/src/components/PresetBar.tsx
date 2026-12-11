"use client";

import { BookmarkPlus, Check, Layers, Trash2 } from "lucide-react";
import { useState } from "react";
import { BackgroundConfig, Preset, RenderSettings } from "@/types/studio";

export interface DisplayShowcasePreset {
  id: string;
  label: string;
  subtitle: string;
  frameColor: RenderSettings["frame_color"];
  productScale: number;
  shadowStrength: number;
  renderPatch?: Partial<Pick<RenderSettings, "mode" | "aspect_ratio" | "output_size" | "color_grade_strength">>;
  bgPatch: Partial<BackgroundConfig>;
}

export const SHOWCASE_DISPLAY_PRESETS: DisplayShowcasePreset[] = [
  {
    id: "spatial_portrait",
    label: "32-inch Spatial Display",
    subtitle: "Portrait · Photos and videos",
    frameColor: "natural_wood",
    productScale: 0.76,
    shadowStrength: 0.52,
    renderPatch: { mode: "hybrid", aspect_ratio: "9:16", output_size: "1080p", color_grade_strength: 0 },
    bgPatch: {
      image_display_profile: "spatial_portrait",
      mode: "manual",
      display_mount: "recessed",
      video_treatment: "original",
      video_depth: 0.55,
      video_frameless: false,
      uniform_box: false,
      inner_box: false,
      manual_bg_color_1: "#F6F8FA",
      manual_bg_color_2: "#E3E8EA",
      custom_accent: "#A8B7BC",
      effect_type: "none",
      glow_intensity: 0.1,
      rim_light_strength: 0.08,
    },
  },
  {
    id: "luxury_showcase",
    label: "Luxury Showcase",
    subtitle: "Champagne gold · Soft recessed",
    frameColor: "gold",
    productScale: 0.72,
    shadowStrength: 0.45,
    bgPatch: {
      mode: "manual",
      display_mount: "recessed",
      video_treatment: "original",
      video_depth: 0.58,
      video_frameless: false,
      uniform_box: true,
      manual_bg_color_1: "#E9DFCF",
      manual_bg_color_2: "#D8CCBA",
      custom_accent: "#D4A853",
      glow_intensity: 0.15,
      rim_light_strength: 0.2,
    },
  },
  {
    id: "dark_cinema",
    label: "Dark Cinema",
    subtitle: "Charcoal chamber · Controlled light",
    frameColor: "black",
    productScale: 0.74,
    shadowStrength: 0.5,
    bgPatch: {
      mode: "manual",
      display_mount: "recessed",
      video_treatment: "dark_display",
      video_depth: 0.7,
      video_frameless: false,
      uniform_box: true,
      manual_bg_color_1: "#141720",
      manual_bg_color_2: "#222735",
      custom_accent: "#64748B",
      glow_intensity: 0.0,
      rim_light_strength: 0.0,
    },
  },
  {
    id: "minimal_gallery",
    label: "Minimal Gallery",
    subtitle: "Clean white · Frameless",
    frameColor: "silver",
    productScale: 0.72,
    shadowStrength: 0.35,
    bgPatch: {
      mode: "manual",
      display_mount: "recessed",
      video_treatment: "solid_env",
      video_depth: 0.5,
      video_frameless: true,
      uniform_box: true,
      manual_bg_color_1: "#F4F5F7",
      manual_bg_color_2: "#E4E7EC",
      custom_accent: "#94A3B8",
      glow_intensity: 0.0,
      rim_light_strength: 0.0,
    },
  },
  {
    id: "floating_hologram",
    label: "Floating Hologram",
    subtitle: "Suspended surface · Depth separation",
    frameColor: "black",
    productScale: 0.68,
    shadowStrength: 0.55,
    bgPatch: {
      mode: "manual",
      display_mount: "floating",
      video_treatment: "dark_display",
      video_depth: 0.68,
      video_frameless: true,
      uniform_box: true,
      manual_bg_color_1: "#141720",
      manual_bg_color_2: "#222735",
      custom_accent: "#38BDF8",
      glow_intensity: 0.0,
      rim_light_strength: 0.0,
    },
  },
];

interface PresetBarProps {
  presets: Preset[];
  activePresetId: string | null;
  currentSettings: RenderSettings;
  onSelectPreset: (preset: Preset) => void;
  onApplyShowcasePreset?: (preset: DisplayShowcasePreset) => void;
  onSavePreset: (name: string, description: string) => Promise<void>;
  onDeletePreset: (id: string) => Promise<void>;
}

export function PresetBar({
  presets,
  activePresetId,
  currentSettings,
  onSelectPreset,
  onApplyShowcasePreset,
  onSavePreset,
  onDeletePreset,
}: PresetBarProps) {
  const [savingOpen, setSavingOpen] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleSave(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await onSavePreset(name.trim(), description.trim());
      setName("");
      setDescription("");
      setSavingOpen(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save preset");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Studio Presets</h2>
          <p className="text-xs text-slate-400">
            Lock camera, frame, and lighting identically across batches and sessions.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setSavingOpen((v) => !v)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs font-medium text-amber-300 transition hover:bg-amber-500/20"
        >
          <BookmarkPlus className="h-3.5 w-3.5" />
          Save Current Look
        </button>
      </div>

      <div className="mt-3 flex flex-wrap gap-2">
        {presets.map((preset) => {
          const active = activePresetId === preset.id;
          return (
            <div
              key={preset.id}
              className={`group flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs transition ${
                active
                  ? "border-amber-400 bg-amber-400/15 text-amber-200"
                  : "border-slate-700/80 bg-slate-800/60 text-slate-300 hover:border-slate-600 hover:bg-slate-800"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectPreset(preset)}
                className="flex items-center gap-1.5 text-left"
                title={preset.description || preset.name}
              >
                {active && <Check className="h-3.5 w-3.5 text-amber-400" />}
                <span className="font-medium">{preset.name}</span>
              </button>
              {!preset.is_system && (
                <button
                  type="button"
                  onClick={() => onDeletePreset(preset.id)}
                  className="ml-1 rounded p-0.5 text-slate-500 transition hover:bg-red-500/20 hover:text-red-300"
                  title="Delete custom preset"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              )}
            </div>
          );
        })}
      </div>

      {onApplyShowcasePreset && (
        <div className="mt-3 border-t border-slate-800/80 pt-3">
          <div className="mb-2 flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
            <Layers className="h-3.5 w-3.5 text-amber-400" />
            Display Showcase Presets
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            {SHOWCASE_DISPLAY_PRESETS.map((dp) => {
              const bg = currentSettings.background_config;
              const profile = bg?.image_display_profile ?? "standard";
              const matchesFinish =
                currentSettings.frame_color === dp.frameColor &&
                (bg?.display_mount ?? "recessed") === dp.bgPatch.display_mount &&
                (bg?.video_treatment ?? "original") === dp.bgPatch.video_treatment &&
                Boolean(bg?.video_frameless) === Boolean(dp.bgPatch.video_frameless);
              const isActive = dp.bgPatch.image_display_profile === "spatial_portrait"
                ? profile === "spatial_portrait" && currentSettings.mode === "hybrid"
                : profile === "standard" && matchesFinish;
              return (
                <button
                  key={dp.id}
                  type="button"
                  onClick={() => onApplyShowcasePreset(dp)}
                  className={`flex flex-col items-start rounded-lg border px-2.5 py-2 text-left transition ${
                    isActive
                      ? "border-amber-400 bg-amber-400/15 text-amber-200"
                      : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <span className="text-[11px] font-semibold">{dp.label}</span>
                  <span className="mt-0.5 text-[9px] text-slate-400">{dp.subtitle}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {savingOpen && (
        <form
          onSubmit={handleSave}
          className="mt-3 flex flex-col gap-2 rounded-lg border border-slate-700 bg-slate-950/70 p-3 sm:flex-row sm:items-end"
        >
          <div className="flex-1">
            <label className="block text-[11px] font-medium text-slate-400">Preset Name</label>
            <input
              type="text"
              required
              minLength={2}
              maxLength={80}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Beverage Gold 9:16 Storefront"
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-amber-400"
            />
          </div>
          <div className="flex-1">
            <label className="block text-[11px] font-medium text-slate-400">Notes (optional)</label>
            <input
              type="text"
              maxLength={255}
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="Storefront 55-inch portrait display"
              className="mt-1 w-full rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-amber-400"
            />
          </div>
          <div className="flex gap-2">
            <button
              type="submit"
              disabled={busy}
              className="rounded-md bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-400 disabled:opacity-50"
            >
              {busy ? "Saving..." : "Save"}
            </button>
            <button
              type="button"
              onClick={() => setSavingOpen(false)}
              className="rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800"
            >
              Cancel
            </button>
          </div>
          {error && <p className="text-xs text-red-400">{error}</p>}
        </form>
      )}
    </div>
  );
}

