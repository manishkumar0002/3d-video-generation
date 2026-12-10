"use client";

import { Film, Palette, RotateCw, ShieldCheck, Sparkles } from "lucide-react";
import { BackgroundPanel } from "@/components/BackgroundPanel";
import { CampaignPanel } from "@/components/CampaignPanel";
import { Rotate360Panel } from "@/components/Rotate360Panel";
import {
  AspectRatio,
  BackgroundConfig,
  CampaignConfig,
  FrameColor,
  OutputSize,
  QueuedLocalFile,
  RenderSettings,
  RotateConfig,
  ThemeDefinition,
  VideoQualityPreset,
} from "@/types/studio";

interface SettingsPanelProps {
  settings: RenderSettings;
  themes: ThemeDefinition[];
  firstFile: QueuedLocalFile | null;
  videoOptionsPerUpload?: boolean;
  customBgPreviewUrl?: string | null;
  onSelectCustomBgFile?: (file: File | null) => void;
  onChange: (next: RenderSettings) => void;
  onThemeCreated: (theme: ThemeDefinition) => void;
}

const DEFAULT_BACKGROUND: BackgroundConfig = {
  mode: "auto",
  strategy: "auto",
  batch_palette_mode: "brand",
  category: "general",
  custom_accent: "#D4A853",
  manual_bg_color_1: "#DCE0E6",
  manual_bg_color_2: "#DCE0E6",
  effect_type: "none",
  glow_intensity: 0.0,
  rim_light_strength: 0.0,
  uniform_box: false,
  inner_box: false,
  keep_video_background: false,
  video_display_mode: "screen_playback",
  display_mount: "recessed",
  video_treatment: "original",
  video_depth: 0.55,
  video_frameless: false,
  custom_bg_mode: "image",
  custom_bg_tint_strength: 0.0,
};

const DEFAULT_CAMPAIGN: CampaignConfig = {
  theme_id: "red-perfume",
  layout: null,
  headline: "EXQUISITE ESSENCE",
  subtext: "Crafted for bold presence across every display.",
  cta_tag: "NEW COLLECTION",
  uppercase_headline: true,
  use_ai_plate: false,
  ai_plate_provider: "openai",
  plate_seed: 42,
  video_wall: {
    rows: 1,
    cols: 1,
    screen_width: 1920,
    screen_height: 1080,
    bezel_gap_px: 0,
    include_bezel_preview: true,
  },
  export_mockup: true,
  mockup_scene: "luxury_mall_atrium",
};

const DEFAULT_ROTATE: RotateConfig = {
  source: "turntable",
  palette: DEFAULT_BACKGROUND,
  duration_s: 8,
  fps: 30,
  direction: "cw",
  ease: "linear",
  shadow: true,
  reflection: true,
  aspect_ratio: "1:1",
  output_size: "1080p",
  video_quality: "standard",
  video_compatibility_mode: false,
  export_webm: true,
  export_spritesheet: true,
  export_html_viewer: true,
  manual_drag_toggle: true,
  video_wall: {
    rows: 1,
    cols: 1,
    screen_width: 1920,
    screen_height: 1080,
    bezel_gap_px: 0,
    include_bezel_preview: true,
  },
};

const FRAME_OPTIONS: { id: FrameColor; label: string; swatch: string }[] = [
  { id: "gold", label: "Brushed Gold", swatch: "from-amber-200 via-amber-500 to-amber-800" },
  { id: "black", label: "Matte Black", swatch: "from-zinc-600 via-zinc-800 to-zinc-950" },
  { id: "silver", label: "Brushed Silver", swatch: "from-slate-100 via-slate-400 to-slate-600" },
  { id: "wood", label: "Warm Wood", swatch: "from-amber-700 via-amber-800 to-amber-950" },
];

const ASPECT_OPTIONS: { value: AspectRatio; label: string }[] = [
  { value: "9:16", label: "9:16 Portrait" },
  { value: "16:9", label: "16:9 Landscape" },
  { value: "1:1", label: "1:1 Square" },
  { value: "4:5", label: "4:5 Gallery" },
];

export function SettingsPanel({
  settings,
  themes,
  firstFile,
  videoOptionsPerUpload,
  customBgPreviewUrl,
  onSelectCustomBgFile,
  onChange,
  onThemeCreated,
}: SettingsPanelProps) {
  function patch(partial: Partial<RenderSettings>) {
    onChange({ ...settings, ...partial, preset_id: null });
  }

  const frameBorderMap: Record<FrameColor, string> = {
    gold: "#D4A853",
    black: "#1C1C1E",
    silver: "#B4BCC8",
    wood: "#8A5632",
  };

  const activeBg = settings.background_config || DEFAULT_BACKGROUND;
  const activeCampaign = settings.campaign_config || DEFAULT_CAMPAIGN;
  const activeRotate = settings.rotate_config || DEFAULT_ROTATE;

  return (
    <aside className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Studio Settings</h2>
          <p className="text-xs text-slate-400">Applied consistently across batch</p>
        </div>
      </div>

      {/* Processing Mode (4 Mode Cards) */}
      <div>
        <label className="mb-1.5 block text-xs font-medium text-slate-300">Processing Mode</label>
        <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-2">
          <button
            type="button"
            onClick={() => patch({ mode: "hybrid" })}
            className={`flex flex-col items-start rounded-lg border p-2 text-left transition ${
              settings.mode === "hybrid"
                ? "border-emerald-400/70 bg-emerald-500/10 text-emerald-200"
                : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
            }`}
          >
            <span className="flex items-center gap-1 text-[11px] font-semibold">
              <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
              Hybrid
            </span>
            <span className="mt-0.5 text-[9px] opacity-80">3D Niche</span>
          </button>

          <button
            type="button"
            onClick={() => patch({ mode: "ai_premium" })}
            className={`flex flex-col items-start rounded-lg border p-2 text-left transition ${
              settings.mode === "ai_premium"
                ? "border-amber-400/70 bg-amber-500/10 text-amber-200"
                : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
            }`}
          >
            <span className="flex items-center gap-1 text-[11px] font-semibold">
              <Sparkles className="h-3.5 w-3.5 shrink-0" />
              AI Niche
            </span>
            <span className="mt-0.5 text-[9px] opacity-80">+ SSIM</span>
          </button>

          <button
            type="button"
            onClick={() =>
              patch({
                mode: "campaign",
                aspect_ratio: "16:9",
                campaign_config: settings.campaign_config || DEFAULT_CAMPAIGN,
              })
            }
            className={`flex flex-col items-start rounded-lg border p-2 text-left transition ${
              settings.mode === "campaign"
                ? "border-fuchsia-400/70 bg-fuchsia-500/10 text-fuchsia-200"
                : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
            }`}
          >
            <span className="flex items-center gap-1 text-[11px] font-semibold">
              <Palette className="h-3.5 w-3.5 shrink-0" />
              Campaign
            </span>
            <span className="mt-0.5 text-[9px] opacity-80">Ad + Wall</span>
          </button>

          <button
            type="button"
            onClick={() =>
              patch({
                mode: "rotate360",
                aspect_ratio: "1:1",
                rotate_config: settings.rotate_config || DEFAULT_ROTATE,
              })
            }
            className={`flex flex-col items-start rounded-lg border p-2 text-left transition ${
              settings.mode === "rotate360"
                ? "border-cyan-400/70 bg-cyan-500/10 text-cyan-200"
                : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
            }`}
          >
            <span className="flex items-center gap-1 text-[11px] font-semibold">
              <RotateCw className="h-3.5 w-3.5 shrink-0" />
              360 Rotate
            </span>
            <span className="mt-0.5 text-[9px] opacity-80">Turntable / 3D</span>
          </button>
        </div>

        {settings.mode === "ai_premium" && (
          <div className="mt-2">
            <label className="block text-[11px] text-slate-400">AI Image Edit Provider</label>
            <select
              value={settings.ai_provider}
              onChange={(e) => patch({ ai_provider: e.target.value as "openai" | "gemini" })}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
            >
              <option value="openai">OpenAI (gpt-image-1)</option>
              <option value="gemini">Google Gemini Image</option>
            </select>
          </div>
        )}
      </div>

      {/* SpaceFrame Niche Controls (Hybrid & AI Premium) */}
      {(settings.mode === "hybrid" || settings.mode === "ai_premium") && (
        <>
          <div className="flex flex-col items-center rounded-lg border border-slate-800 bg-slate-950/80 p-4">
            <div
              className="relative flex items-center justify-center rounded-sm shadow-2xl transition-all duration-200"
              style={{
                width:
                  settings.aspect_ratio === "16:9"
                    ? 152
                    : settings.aspect_ratio === "1:1"
                    ? 114
                    : settings.aspect_ratio === "4:5"
                    ? 100
                    : 86,
                height:
                  settings.aspect_ratio === "16:9"
                    ? 86
                    : settings.aspect_ratio === "1:1"
                    ? 114
                    : settings.aspect_ratio === "4:5"
                    ? 125
                    : 152,
                border: `7px solid ${frameBorderMap[settings.frame_color]}`,
                backgroundImage:
                  activeBg.mode === "manual" &&
                  customBgPreviewUrl &&
                  (activeBg.custom_bg_mode ?? "image") === "image"
                    ? `url(${customBgPreviewUrl})`
                    : activeBg.uniform_box
                    ? undefined
                    : activeBg.mode === "manual" && activeBg.manual_bg_color_1
                    ? `radial-gradient(circle, ${activeBg.manual_bg_color_1}, ${
                        activeBg.manual_bg_color_2 || "#FFFFFF"
                      })`
                    : "radial-gradient(circle, #FFFFFF, #ECEFF3)",
                backgroundColor: activeBg.uniform_box
                  ? activeBg.manual_bg_color_1 || "#FFFFFF"
                  : undefined,
                backgroundSize: "cover",
                backgroundPosition: "center",
                boxShadow: "inset 0 0 18px rgba(0,0,0,0.24), 0 12px 24px rgba(0,0,0,0.45)",
              }}
            >
              {settings.caption && (
                <span className="absolute top-4 max-w-[85%] truncate text-[7px] font-bold tracking-wider text-slate-100">
                  {settings.caption.toUpperCase()}
                </span>
              )}
              {activeBg.inner_box ? (
                <div
                  className="relative flex h-[74%] w-[76%] flex-col items-center justify-center overflow-hidden rounded-sm shadow-[0_6px_14px_rgba(0,0,0,0.42)]"
                  style={{
                    border: `4px solid ${frameBorderMap[settings.frame_color]}`,
                    boxShadow: "inset 0 0 10px rgba(0,0,0,0.22), 0 6px 14px rgba(0,0,0,0.42)",
                  }}
                >
                  <div
                    className="rounded-md bg-gradient-to-b from-blue-400 to-blue-700 shadow-md transition-all"
                    style={{
                      width: `${Math.round(settings.product_scale * 56)}%`,
                      height: `${Math.round(settings.product_scale * 72)}%`,
                    }}
                  />
                  {settings.shadow_strength > 0 && (
                    <div
                      className="absolute bottom-1.5 h-1.5 w-8 rounded-full bg-black blur-[2px] transition-opacity"
                      style={{ opacity: settings.shadow_strength * 0.42 }}
                    />
                  )}
                </div>
              ) : (
                <>
                  <div
                    className="rounded-md bg-gradient-to-b from-blue-400 to-blue-700 shadow-md transition-all"
                    style={{
                      width: `${Math.round(settings.product_scale * 52)}%`,
                      height: `${Math.round(settings.product_scale * 72)}%`,
                    }}
                  />
                  {settings.shadow_strength > 0 && (
                    <div
                      className="absolute bottom-2 h-2 w-12 rounded-full bg-black blur-[3px] transition-opacity"
                      style={{ opacity: settings.shadow_strength * 0.42 }}
                    />
                  )}
                </>
              )}
            </div>
            <span className="mt-2 text-[11px] text-slate-400">
              {settings.aspect_ratio} &bull; {settings.output_size}
            </span>
          </div>

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">Frame Material</label>
            <div className="grid grid-cols-2 gap-2">
              {FRAME_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => patch({ frame_color: opt.id })}
                  className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-xs transition ${
                    settings.frame_color === opt.id
                      ? "border-amber-400 bg-amber-400/10 text-amber-200"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <span className={`h-4 w-4 rounded-sm bg-gradient-to-br ${opt.swatch}`} />
                  <span>{opt.label}</span>
                </button>
              ))}
            </div>
          </div>

          <BackgroundPanel
            config={activeBg}
            firstImageFile={firstFile}
            videoOptionsPerUpload={videoOptionsPerUpload}
            customBgPreviewUrl={customBgPreviewUrl}
            onSelectCustomBgFile={onSelectCustomBgFile}
            onChange={(nextBg) => patch({ background_config: nextBg })}
          />

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">
              Batch Caption (Optional)
            </label>
            <input
              type="text"
              maxLength={80}
              value={settings.caption || ""}
              onChange={(e) => patch({ caption: e.target.value || null })}
              placeholder="e.g. NEW ARRIVAL"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
            />
          </div>
        </>
      )}

      {settings.mode === "campaign" && (
        <CampaignPanel
          campaign={activeCampaign}
          themes={themes}
          firstFile={firstFile}
          onChange={(nextCampaign) => patch({ campaign_config: nextCampaign })}
          onThemeCreated={onThemeCreated}
        />
      )}

      {settings.mode === "rotate360" && (
        <Rotate360Panel
          config={activeRotate}
          firstFile={firstFile}
          onChange={(nextRotate) => patch({ rotate_config: nextRotate })}
        />
      )}

      {/* Shared Aspect Ratio & Output Size */}
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-300">Aspect Ratio</label>
          <select
            value={settings.mode === "rotate360" ? activeRotate.aspect_ratio : settings.aspect_ratio}
            onChange={(e) => {
              const ar = e.target.value as AspectRatio;
              if (settings.mode === "rotate360") {
                patch({ aspect_ratio: ar, rotate_config: { ...activeRotate, aspect_ratio: ar } });
              } else {
                patch({ aspect_ratio: ar });
              }
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-amber-400 focus:outline-none"
          >
            {ASPECT_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-300">Output Resolution</label>
          <div className="grid grid-cols-2 gap-1.5">
            {(["1080p", "4K"] as OutputSize[]).map((sz) => {
              const activeSz =
                settings.mode === "rotate360" ? activeRotate.output_size : settings.output_size;
              return (
                <button
                  key={sz}
                  type="button"
                  onClick={() => {
                    if (settings.mode === "rotate360") {
                      patch({ output_size: sz, rotate_config: { ...activeRotate, output_size: sz } });
                    } else {
                      patch({ output_size: sz });
                    }
                  }}
                  className={`rounded-lg border py-1.5 text-xs font-medium transition ${
                    activeSz === sz
                      ? "border-amber-400 bg-amber-400/15 text-amber-200"
                      : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
                  }`}
                >
                  {sz}
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {settings.mode !== "rotate360" && (
        <>
          <div className="space-y-3 pt-1">
            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Product Scale</span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => patch({ product_scale: 1.0 })}
                    className={`rounded border px-1.5 py-0.5 text-[10px] font-medium transition ${
                      Math.round(settings.product_scale * 100) >= 98
                        ? "border-amber-400 bg-amber-400/20 text-amber-200"
                        : "border-slate-700 bg-slate-900 text-slate-300 hover:border-amber-400"
                    }`}
                  >
                    Full Box
                  </button>
                  <span className="font-mono text-amber-300">{Math.round(settings.product_scale * 100)}%</span>
                </div>
              </div>
              <input
                type="range"
                min={35}
                max={100}
                value={Math.round(settings.product_scale * 100)}
                onChange={(e) => patch({ product_scale: Number(e.target.value) / 100 })}
                className="mt-1 w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs">
                <span className="text-slate-300">Shadow Strength</span>
                <span className="font-mono text-amber-300">{Math.round(settings.shadow_strength * 100)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={Math.round(settings.shadow_strength * 100)}
                onChange={(e) => patch({ shadow_strength: Number(e.target.value) / 100 })}
                className="mt-1 w-full"
              />
            </div>
          </div>

          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-cyan-500/35 bg-cyan-500/10 p-2.5">
            <span className="flex items-center gap-2 text-xs text-cyan-100">
              <RotateCw className="h-4 w-4 text-cyan-400" />
              <span>
                Auto-Rotate 360° After Render
                <span className="block text-[10px] text-cyan-200/75">
                  Renders product-colored SpaceFrame + 360° spin loop
                </span>
              </span>
            </span>
            <input
              type="checkbox"
              checked={Boolean(settings.auto_rotate_360)}
              onChange={(e) =>
                patch({
                  auto_rotate_360: e.target.checked,
                  export_mp4: e.target.checked ? true : settings.export_mp4,
                })
              }
              className="h-4 w-4 rounded border-slate-600 accent-cyan-400"
            />
          </label>

          <label className="flex cursor-pointer items-center justify-between rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
            <span className="flex items-center gap-2 text-xs text-slate-200">
              <Film className="h-4 w-4 text-amber-400" />
              <span>
                Export 10s Seamless MP4 Loop
                <span className="block text-[10px] text-slate-400">
                  {settings.mode === "campaign"
                    ? "Master + per-tile H.264 signage videos"
                    : "For Android digital signage displays"}
                </span>
              </span>
            </span>
            <input
              type="checkbox"
              checked={settings.export_mp4}
              onChange={(e) => patch({ export_mp4: e.target.checked })}
              className="h-4 w-4 rounded border-slate-600 accent-amber-400"
            />
          </label>

          {settings.export_mp4 && (
            <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-slate-300">Video Quality Preset</span>
                <span className="font-mono text-[10px] text-amber-300">
                  {(() => {
                    const q = settings.video_quality || "standard";
                    const basePx = settings.output_size === "4K" && q !== "preview" ? 3840 * 2160 : q === "preview" ? 1280 * 720 : 1920 * 1080;
                    const bpp = q === "high" ? 0.085 : q === "preview" ? 0.025 : 0.055;
                    const mb = (((basePx * bpp * 30 * 10) / 8) / (1024 * 1024)).toFixed(1);
                    const sec = Math.max(2, Math.round((basePx / (1920 * 1080)) * (q === "high" ? 19 : q === "preview" ? 4 : 9)));
                    return `~${mb} MB · ~${sec}s`;
                  })()}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: "preview", label: "Preview", sub: "720p · CRF 24" },
                    { id: "standard", label: "Standard", sub: "Native · CRF 18" },
                    { id: "high", label: "High", sub: "Slow · CRF 16" },
                  ] as { id: VideoQualityPreset; label: string; sub: string }[]
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => patch({ video_quality: opt.id })}
                    className={`rounded border px-1.5 py-1 text-left transition ${
                      (settings.video_quality || "standard") === opt.id
                        ? "border-amber-400 bg-amber-400/15 text-amber-200"
                        : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700"
                    }`}
                  >
                    <span className="block text-[10px] font-semibold">{opt.label}</span>
                    <span className="block text-[9px] opacity-80">{opt.sub}</span>
                  </button>
                ))}
              </div>
              <label className="flex items-center justify-between pt-0.5 text-[10px] text-slate-300">
                <span>Signage Compatibility Mode (Main L4.0, 30 fps)</span>
                <input
                  type="checkbox"
                  checked={Boolean(settings.video_compatibility_mode)}
                  onChange={(e) => patch({ video_compatibility_mode: e.target.checked })}
                  className="h-3.5 w-3.5 rounded border-slate-600 accent-amber-400"
                />
              </label>
            </div>
          )}
        </>
      )}
    </aside>
  );
}
