"use client";

import { Building2, Copy, Grid3X3, Palette, Sparkles, Wand2 } from "lucide-react";
import { useState } from "react";
import { saveTheme, suggestCopy, suggestThemes } from "@/lib/api";
import {
  CampaignConfig,
  CampaignLayout,
  CopyOption,
  EffectType,
  FontFamily,
  MockupScene,
  QueuedLocalFile,
  ThemeDefinition,
} from "@/types/studio";

interface CampaignPanelProps {
  campaign: CampaignConfig;
  themes: ThemeDefinition[];
  firstFile: QueuedLocalFile | null;
  onChange: (next: CampaignConfig) => void;
  onThemeCreated: (theme: ThemeDefinition) => void;
}

const LAYOUT_OPTIONS: { id: CampaignLayout; label: string }[] = [
  { id: "text_left_product_right", label: "Text Left / Hero Right" },
  { id: "product_left_text_right", label: "Hero Left / Text Right" },
  { id: "center_hero", label: "Center Hero" },
  { id: "bottom_text", label: "Bottom Text" },
];

const WALL_PRESETS: { label: string; rows: number; cols: number }[] = [
  { label: "1x1", rows: 1, cols: 1 },
  { label: "2x1", rows: 2, cols: 1 },
  { label: "1x2", rows: 1, cols: 2 },
  { label: "2x2", rows: 2, cols: 2 },
  { label: "3x3", rows: 3, cols: 3 },
];

const EFFECT_TYPES: EffectType[] = [
  "silk_smoke",
  "water_splash",
  "particles",
  "light_rays",
  "bokeh",
  "grid_glow",
  "none",
];

export function CampaignPanel({
  campaign,
  themes,
  firstFile,
  onChange,
  onThemeCreated,
}: CampaignPanelProps) {
  const activeTheme =
    campaign.theme_override || themes.find((t) => t.id === campaign.theme_id) || themes[0];

  const [suggestingTheme, setSuggestingTheme] = useState(false);
  const [dominantColor, setDominantColor] = useState<string | null>(null);
  const [themeEditorOpen, setThemeEditorOpen] = useState(false);
  const [editTheme, setEditTheme] = useState<ThemeDefinition | null>(null);
  const [themeSaveErr, setThemeSaveErr] = useState<string | null>(null);

  const [copyOpen, setCopyOpen] = useState(false);
  const [prodName, setProdName] = useState("");
  const [prodCat, setProdCat] = useState("Luxury Perfume");
  const [prodTone, setProdTone] = useState("luxury");
  const [prodLang, setProdLang] = useState("English");
  const [copyBusy, setCopyBusy] = useState(false);
  const [copyNotice, setCopyNotice] = useState<string | null>(null);
  const [copyOptions, setCopyOptions] = useState<CopyOption[]>([]);

  function patch(partial: Partial<CampaignConfig>) {
    onChange({ ...campaign, ...partial });
  }

  async function handleSuggestTheme() {
    if (!firstFile) return;
    setSuggestingTheme(true);
    try {
      const res = await suggestThemes(firstFile.file);
      setDominantColor(res.dominant_color);
      if (res.suggestions.length > 0) {
        const top = res.suggestions[0].theme;
        patch({
          theme_id: top.id,
          theme_override: null,
          layout: top.default_layout,
        });
      }
    } catch (err) {
      console.warn("Theme suggest failed:", err);
    } finally {
      setSuggestingTheme(false);
    }
  }

  function openThemeDuplicate() {
    if (!activeTheme) return;
    setEditTheme({
      ...activeTheme,
      id: `${activeTheme.id}-custom`,
      name: `${activeTheme.name} (Custom)`,
      is_system: false,
    });
    setThemeSaveErr(null);
    setThemeEditorOpen(true);
  }

  async function handleSaveCustomTheme(e: React.FormEvent) {
    e.preventDefault();
    if (!editTheme) return;
    setThemeSaveErr(null);
    try {
      const saved = await saveTheme({
        id: editTheme.id,
        name: editTheme.name,
        category: editTheme.category,
        gradient_colors: editTheme.gradient_colors,
        accent_color: editTheme.accent_color,
        text_color: editTheme.text_color,
        subtext_color: editTheme.subtext_color,
        cta_bg_color: editTheme.cta_bg_color,
        cta_text_color: editTheme.cta_text_color,
        font_family: editTheme.font_family,
        font_weight: editTheme.font_weight,
        effect_type: editTheme.effect_type,
        glow_intensity: editTheme.glow_intensity,
        default_layout: editTheme.default_layout,
      });
      onThemeCreated(saved);
      patch({ theme_id: saved.id, theme_override: null, layout: saved.default_layout });
      setThemeEditorOpen(false);
    } catch (err) {
      setThemeSaveErr(err instanceof Error ? err.message : "Failed to save theme");
    }
  }

  async function handleSuggestCopy() {
    if (!prodName.trim()) return;
    setCopyBusy(true);
    setCopyNotice(null);
    try {
      const res = await suggestCopy({
        product_name: prodName.trim(),
        category: prodCat.trim() || "Retail",
        tone: prodTone,
        language: prodLang,
      });
      setCopyOptions(res.options);
      setCopyNotice(res.notice);
    } catch (err) {
      setCopyNotice(err instanceof Error ? err.message : "Copy suggestion failed");
    } finally {
      setCopyBusy(false);
    }
  }

  return (
    <div className="space-y-4 border-t border-slate-800 pt-4">
      {/* Live First-Product Campaign Thumbnail Preview */}
      {activeTheme && (
        <div
          className="relative overflow-hidden rounded-xl border border-slate-700/80 p-3 shadow-inner"
          style={{
            background: `linear-gradient(135deg, ${activeTheme.gradient_colors.join(", ")})`,
            aspectRatio: `${campaign.video_wall.cols * campaign.video_wall.screen_width} / ${
              campaign.video_wall.rows * campaign.video_wall.screen_height
            }`,
          }}
        >
          <div className="flex h-full items-center justify-between gap-2">
            <div className="z-10 max-w-[56%] space-y-1">
              {campaign.cta_tag && (
                <span
                  className="inline-block rounded-full px-2 py-0.5 text-[8px] font-bold"
                  style={{
                    backgroundColor: activeTheme.cta_bg_color || activeTheme.accent_color,
                    color: activeTheme.cta_text_color,
                  }}
                >
                  {campaign.cta_tag.toUpperCase()}
                </span>
              )}
              <p
                className="line-clamp-2 text-xs font-bold leading-tight"
                style={{ color: activeTheme.text_color }}
              >
                {(campaign.headline || activeTheme.name).toUpperCase()}
              </p>
              <div
                className="h-0.5 w-8 rounded"
                style={{ backgroundColor: activeTheme.accent_color }}
              />
              {campaign.subtext && (
                <p className="line-clamp-2 text-[9px]" style={{ color: activeTheme.subtext_color }}>
                  {campaign.subtext}
                </p>
              )}
            </div>
            {firstFile ? (
              <img
                src={firstFile.previewUrl}
                alt="Hero preview"
                className="z-10 h-[82%] w-[40%] object-contain drop-shadow-[0_8px_16px_rgba(0,0,0,0.5)]"
              />
            ) : (
              <div className="z-10 flex h-[75%] w-[36%] items-center justify-center rounded-lg border border-white/15 bg-black/20 text-[9px] text-white/60">
                Hero Product
              </div>
            )}
          </div>
          {(campaign.video_wall.rows > 1 || campaign.video_wall.cols > 1) && (
            <div
              className="pointer-events-none absolute inset-0 grid"
              style={{
                gridTemplateColumns: `repeat(${campaign.video_wall.cols}, 1fr)`,
                gridTemplateRows: `repeat(${campaign.video_wall.rows}, 1fr)`,
              }}
            >
              {Array.from({ length: campaign.video_wall.rows * campaign.video_wall.cols }).map(
                (_, i) => (
                  <div key={i} className="border border-white/25" />
                )
              )}
            </div>
          )}
        </div>
      )}

      {/* Theme Gallery + Auto-Suggest + Duplicate/Edit */}
      <div>
        <div className="mb-1.5 flex items-center justify-between gap-2">
          <label className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
            <Palette className="h-3.5 w-3.5 text-amber-400" />
            Campaign Theme ({themes.length})
          </label>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!firstFile || suggestingTheme}
              onClick={handleSuggestTheme}
              title="Extract product dominant color and match theme"
              className="inline-flex items-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[10px] font-medium text-amber-300 transition hover:bg-amber-500/20 disabled:opacity-40"
            >
              <Wand2 className="h-3 w-3" />
              {suggestingTheme ? "Matching..." : "Suggest Theme"}
            </button>
            <button
              type="button"
              onClick={openThemeDuplicate}
              title="Duplicate and customize theme"
              className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 py-1 text-[10px] text-slate-200 hover:border-slate-500"
            >
              <Copy className="h-3 w-3" />
              Edit
            </button>
          </div>
        </div>

        {dominantColor && (
          <div className="mb-2 flex items-center gap-2 text-[10px] text-slate-400">
            <span>Detected product color:</span>
            <span
              className="inline-block h-3 w-3 rounded-full border border-white/30"
              style={{ backgroundColor: dominantColor }}
            />
            <span className="font-mono text-slate-300">{dominantColor}</span>
          </div>
        )}

        <div className="grid max-h-44 grid-cols-2 gap-1.5 overflow-y-auto pr-1">
          {themes.map((theme) => {
            const active = campaign.theme_id === theme.id && !campaign.theme_override;
            return (
              <button
                key={theme.id}
                type="button"
                onClick={() =>
                  patch({
                    theme_id: theme.id,
                    theme_override: null,
                    layout: theme.default_layout,
                  })
                }
                className={`flex items-center gap-2 rounded-lg border p-1.5 text-left transition ${
                  active
                    ? "border-amber-400 bg-amber-400/10 text-amber-100"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                }`}
              >
                <span
                  className="h-6 w-6 shrink-0 rounded-md border border-white/15"
                  style={{
                    background: `linear-gradient(135deg, ${theme.gradient_colors.join(", ")})`,
                  }}
                />
                <span className="min-w-0">
                  <span className="block truncate text-[11px] font-medium">{theme.name}</span>
                  <span className="block truncate text-[9px] text-slate-400">
                    {theme.effect_type.replace("_", " ")}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Inline Custom Theme Editor */}
      {themeEditorOpen && editTheme && (
        <form
          onSubmit={handleSaveCustomTheme}
          className="space-y-2 rounded-lg border border-amber-500/30 bg-slate-950/90 p-3"
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-amber-300">Customize Theme</span>
            <button
              type="button"
              onClick={() => setThemeEditorOpen(false)}
              className="text-[10px] text-slate-400 hover:text-slate-200"
            >
              Close
            </button>
          </div>
          <input
            type="text"
            required
            value={editTheme.name}
            onChange={(e) => setEditTheme({ ...editTheme, name: e.target.value })}
            className="w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-100"
          />
          <div className="grid grid-cols-3 gap-2 text-[10px] text-slate-400">
            <label className="flex flex-col gap-1">
              Grad Start
              <input
                type="color"
                value={editTheme.gradient_colors[0]}
                onChange={(e) =>
                  setEditTheme({
                    ...editTheme,
                    gradient_colors: [
                      e.target.value.toUpperCase(),
                      editTheme.gradient_colors[1],
                      ...(editTheme.gradient_colors[2] ? [editTheme.gradient_colors[2]] : []),
                    ],
                  })
                }
                className="h-7 w-full cursor-pointer rounded border border-slate-700 bg-transparent"
              />
            </label>
            <label className="flex flex-col gap-1">
              Grad End
              <input
                type="color"
                value={editTheme.gradient_colors[editTheme.gradient_colors.length - 1]}
                onChange={(e) => {
                  const arr = [...editTheme.gradient_colors];
                  arr[arr.length - 1] = e.target.value.toUpperCase();
                  setEditTheme({ ...editTheme, gradient_colors: arr });
                }}
                className="h-7 w-full cursor-pointer rounded border border-slate-700 bg-transparent"
              />
            </label>
            <label className="flex flex-col gap-1">
              Accent
              <input
                type="color"
                value={editTheme.accent_color}
                onChange={(e) =>
                  setEditTheme({
                    ...editTheme,
                    accent_color: e.target.value.toUpperCase(),
                    cta_bg_color: e.target.value.toUpperCase(),
                  })
                }
                className="h-7 w-full cursor-pointer rounded border border-slate-700 bg-transparent"
              />
            </label>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <select
              value={editTheme.font_family}
              onChange={(e) =>
                setEditTheme({ ...editTheme, font_family: e.target.value as FontFamily })
              }
              className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            >
              <option value="noto_sans">Noto Sans</option>
              <option value="noto_serif">Noto Serif</option>
              <option value="noto_mono">Noto Mono</option>
            </select>
            <select
              value={editTheme.effect_type}
              onChange={(e) =>
                setEditTheme({ ...editTheme, effect_type: e.target.value as EffectType })
              }
              className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            >
              {EFFECT_TYPES.map((ef) => (
                <option key={ef} value={ef}>
                  {ef.replace("_", " ")}
                </option>
              ))}
            </select>
          </div>
          {themeSaveErr && <p className="text-[10px] text-red-400">{themeSaveErr}</p>}
          <button
            type="submit"
            className="w-full rounded-md bg-amber-500 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400"
          >
            Save Custom Theme
          </button>
        </form>
      )}

      {/* Layout Picker */}
      <div>
        <label className="mb-1.5 block text-xs font-medium text-slate-300">Layout</label>
        <div className="grid grid-cols-2 gap-1.5">
          {LAYOUT_OPTIONS.map((opt) => {
            const cur = campaign.layout || activeTheme?.default_layout || "text_left_product_right";
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => patch({ layout: opt.id })}
                className={`rounded-lg border px-2 py-1.5 text-[11px] transition ${
                  cur === opt.id
                    ? "border-amber-400 bg-amber-400/15 text-amber-200"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Campaign Copy Inputs + AI Copy Suggest */}
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <label className="text-xs font-medium text-slate-300">Campaign Text (Unicode / हिंदी)</label>
          <button
            type="button"
            onClick={() => setCopyOpen((v) => !v)}
            className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2 py-1 text-[10px] text-amber-300 hover:border-amber-400"
          >
            <Sparkles className="h-3 w-3" />
            Suggest Copy
          </button>
        </div>

        {copyOpen && (
          <div className="space-y-2 rounded-lg border border-slate-700 bg-slate-950/90 p-2.5">
            <div className="grid grid-cols-2 gap-1.5">
              <input
                type="text"
                placeholder="Product name..."
                value={prodName}
                onChange={(e) => setProdName(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-100"
              />
              <input
                type="text"
                placeholder="Category..."
                value={prodCat}
                onChange={(e) => setProdCat(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-100"
              />
              <select
                value={prodTone}
                onChange={(e) => setProdTone(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
              >
                <option value="luxury">Luxury</option>
                <option value="energetic">Energetic</option>
                <option value="minimal">Minimal</option>
                <option value="festive">Festive</option>
              </select>
              <select
                value={prodLang}
                onChange={(e) => setProdLang(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
              >
                <option value="English">English</option>
                <option value="Hindi">Hindi (हिन्दी)</option>
              </select>
            </div>
            <button
              type="button"
              disabled={!prodName.trim() || copyBusy}
              onClick={handleSuggestCopy}
              className="w-full rounded bg-amber-500 py-1 text-[11px] font-semibold text-slate-950 disabled:opacity-50"
            >
              {copyBusy ? "Generating..." : "Generate 3 Copy Options"}
            </button>
            {copyNotice && <p className="text-[10px] text-amber-300/90">{copyNotice}</p>}
            {copyOptions.map((opt, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => {
                  patch({
                    headline: opt.headline,
                    subtext: opt.subtext,
                    cta_tag: opt.cta_tag,
                  });
                  setCopyOpen(false);
                }}
                className="block w-full rounded border border-slate-800 bg-slate-900 p-2 text-left hover:border-amber-400"
              >
                <span className="block text-[11px] font-semibold text-white">{opt.headline}</span>
                <span className="block text-[10px] text-slate-400">{opt.subtext}</span>
                <span className="mt-1 inline-block rounded bg-amber-500/20 px-1.5 py-0.5 text-[9px] text-amber-300">
                  {opt.cta_tag}
                </span>
              </button>
            ))}
          </div>
        )}

        <input
          type="text"
          maxLength={60}
          placeholder="Headline (e.g. TIMELESS ELEGANCE)"
          value={campaign.headline || ""}
          onChange={(e) => patch({ headline: e.target.value || null })}
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
        />
        <input
          type="text"
          maxLength={120}
          placeholder="Subtext (e.g. Crafted in Geneva. Built for eternity.)"
          value={campaign.subtext || ""}
          onChange={(e) => patch({ subtext: e.target.value || null })}
          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
        />
        <div className="flex gap-2">
          <input
            type="text"
            maxLength={32}
            placeholder="CTA Tag (e.g. NEW COLLECTION)"
            value={campaign.cta_tag || ""}
            onChange={(e) => patch({ cta_tag: e.target.value || null })}
            className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
          />
          <label className="flex items-center gap-1.5 text-[11px] text-slate-300">
            <input
              type="checkbox"
              checked={campaign.uppercase_headline}
              onChange={(e) => patch({ uppercase_headline: e.target.checked })}
              className="accent-amber-400"
            />
            CAPS
          </label>
        </div>
      </div>

      {/* Video Wall Config */}
      <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/60 p-2.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
            <Grid3X3 className="h-3.5 w-3.5 text-amber-400" />
            Video Wall Split
          </span>
          <span className="font-mono text-[10px] text-slate-400">
            {campaign.video_wall.rows}x{campaign.video_wall.cols} ({campaign.video_wall.screen_width}x
            {campaign.video_wall.screen_height})
          </span>
        </div>

        <div className="grid grid-cols-5 gap-1">
          {WALL_PRESETS.map((wp) => {
            const active =
              campaign.video_wall.rows === wp.rows && campaign.video_wall.cols === wp.cols;
            return (
              <button
                key={wp.label}
                type="button"
                onClick={() =>
                  patch({
                    video_wall: { ...campaign.video_wall, rows: wp.rows, cols: wp.cols },
                  })
                }
                className={`rounded border py-1 text-[11px] font-medium ${
                  active
                    ? "border-amber-400 bg-amber-400/15 text-amber-200"
                    : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700"
                }`}
              >
                {wp.label}
              </button>
            );
          })}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="block text-[10px] text-slate-400">Per-Screen Size</label>
            <select
              value={`${campaign.video_wall.screen_width}x${campaign.video_wall.screen_height}`}
              onChange={(e) => {
                const [sw, sh] = e.target.value.split("x").map(Number);
                patch({
                  video_wall: { ...campaign.video_wall, screen_width: sw, screen_height: sh },
                });
              }}
              className="mt-0.5 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            >
              <option value="1920x1080">1920x1080 (FHD)</option>
              <option value="1080x1920">1080x1920 (Portrait)</option>
              <option value="1280x720">1280x720 (HD)</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] text-slate-400">Bezel Gap (px)</label>
            <input
              type="number"
              min={0}
              max={120}
              value={campaign.video_wall.bezel_gap_px}
              onChange={(e) =>
                patch({
                  video_wall: {
                    ...campaign.video_wall,
                    bezel_gap_px: Math.max(0, Math.min(120, Number(e.target.value) || 0)),
                  },
                })
              }
              className="mt-0.5 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
            />
          </div>
        </div>
      </div>

      {/* Lobby Mockup Preview & Optional AI Plate */}
      <div className="space-y-2">
        <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
          <span className="flex items-center gap-2 text-xs text-slate-200">
            <Building2 className="h-4 w-4 text-amber-400" />
            <span>
              Lobby Mockup Preview
              <span className="block text-[10px] text-slate-400">
                Perspective preview (not deliverable)
              </span>
            </span>
          </span>
          <input
            type="checkbox"
            checked={campaign.export_mockup}
            onChange={(e) => patch({ export_mockup: e.target.checked })}
            className="h-4 w-4 accent-amber-400"
          />
        </label>

        {campaign.export_mockup && (
          <select
            value={campaign.mockup_scene}
            onChange={(e) => patch({ mockup_scene: e.target.value as MockupScene })}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
          >
            <option value="luxury_mall_atrium">Luxury Mall Atrium</option>
            <option value="modern_corporate_lobby">Modern Corporate Lobby</option>
            <option value="flagship_retail_store">Flagship Retail Store</option>
          </select>
        )}

        <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
          <span className="text-xs text-slate-300">
            Use AI Background Plate (cached)
            <span className="block text-[10px] text-slate-500">
              Plate only — product &amp; text stay code-rendered
            </span>
          </span>
          <input
            type="checkbox"
            checked={campaign.use_ai_plate}
            onChange={(e) => patch({ use_ai_plate: e.target.checked })}
            className="h-4 w-4 accent-amber-400"
          />
        </label>
      </div>
    </div>
  );
}

