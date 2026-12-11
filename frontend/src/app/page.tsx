"use client";

import { Box, Play, Sparkles } from "lucide-react";
import { useEffect, useState } from "react";
import { JobProgressBar } from "@/components/JobProgressBar";
import { PresetBar } from "@/components/PresetBar";
import { PreviewGrid } from "@/components/PreviewGrid";
import { SettingsPanel } from "@/components/SettingsPanel";
import { UploadDropzone } from "@/components/UploadDropzone";
import {
  createJob,
  createPreset,
  deletePreset,
  fetchJob,
  fetchPresets,
  fetchThemes,
  retryJob,
} from "@/lib/api";
import {
  Job,
  Preset,
  QueuedLocalFile,
  RenderSettings,
  ThemeDefinition,
  VideoItemOptions,
} from "@/types/studio";

const DEFAULT_SETTINGS: RenderSettings = {
  mode: "hybrid",
  ai_provider: "openai",
  frame_color: "gold",
  niche_wall_color: "#DCE0E6",
  aspect_ratio: "9:16",
  output_size: "1080p",
  shadow_strength: 0.45,
  product_scale: 0.72,
  color_grade_strength: 0.0,
  caption: null,
  export_mp4: true,
  video_quality: "standard",
  video_compatibility_mode: false,
  auto_rotate_360: false,
  preset_id: null,
  background_config: {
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
  },
  campaign_config: null,
  rotate_config: null,
};

export default function SpaceFrameStudioPage() {
  const [settings, setSettings] = useState<RenderSettings>(DEFAULT_SETTINGS);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [themes, setThemes] = useState<ThemeDefinition[]>([]);
  const [files, setFiles] = useState<QueuedLocalFile[]>([]);
  const [customBgFile, setCustomBgFile] = useState<File | null>(null);
  const [customBgPreviewUrl, setCustomBgPreviewUrl] = useState<string | null>(null);
  const [activeJob, setActiveJob] = useState<Job | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const configureVideoSources = settings.mode === "hybrid" || settings.mode === "ai_premium";
  const hasVideoOptions = configureVideoSources && files.some((file) => file.isVideo);

  useEffect(() => {
    fetchPresets()
      .then((list) => {
        setPresets(list);
        if (list.length > 0) {
          setSettings({
            ...DEFAULT_SETTINGS,
            ...list[0].settings,
            niche_wall_color: "#DCE0E6",
            shadow_strength: 0.45,
            background_config: DEFAULT_SETTINGS.background_config,
            auto_rotate_360: false,
            export_mp4: true,
            preset_id: list[0].id,
          });
        }
      })
      .catch((err) => console.warn("Could not load presets:", err));

    fetchThemes()
      .then((list) => setThemes(list))
      .catch((err) => console.warn("Could not load themes:", err));
  }, []);

  const activeJobId = activeJob?.id;
  const activeJobStatus = activeJob?.status;

  useEffect(() => {
    if (!activeJobId || (activeJobStatus !== "queued" && activeJobStatus !== "processing")) return;

    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const refresh = async () => {
      try {
        const updated = await fetchJob(activeJobId, controller.signal);
        if (!controller.signal.aborted) {
          setActiveJob((current) => current?.id === updated.id ? updated : current);
        }
      } catch (error) {
        if (!controller.signal.aborted) console.warn("Could not refresh job status:", error);
      }
      if (!controller.signal.aborted) timer = setTimeout(refresh, 1000);
    };
    timer = setTimeout(refresh, 1000);

    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [activeJobId, activeJobStatus]);

  function handleAddFiles(newFiles: QueuedLocalFile[]) {
    setFiles((prev) => [...prev, ...newFiles]);
  }

  function handleRemoveFile(id: string) {
    setFiles((prev) => {
      const target = prev.find((f) => f.id === id);
      if (target) URL.revokeObjectURL(target.previewUrl);
      return prev.filter((f) => f.id !== id);
    });
  }

  function handleUpdateCaption(id: string, caption: string) {
    setFiles((prev) => prev.map((f) => (f.id === id ? { ...f, caption } : f)));
  }

  function handleUpdateVideoOptions(id: string, videoOptions: VideoItemOptions) {
    setFiles((prev) => prev.map((file) => (file.id === id ? { ...file, videoOptions } : file)));
  }

  function handleUpdateCampaignCopy(
    id: string,
    field: "headline" | "subtext" | "ctaTag",
    value: string
  ) {
    setFiles((prev) => prev.map((f) => (f.id === id ? { ...f, [field]: value } : f)));
  }

  function handleClearAll() {
    files.forEach((f) => URL.revokeObjectURL(f.previewUrl));
    setFiles([]);
  }

  function handleSelectCustomBgFile(file: File | null) {
    if (customBgPreviewUrl) URL.revokeObjectURL(customBgPreviewUrl);
    if (!file) {
      setCustomBgFile(null);
      setCustomBgPreviewUrl(null);
      return;
    }
    setCustomBgFile(file);
    setCustomBgPreviewUrl(URL.createObjectURL(file));
  }

  async function handleGenerateBatch() {
    if (files.length === 0) return;
    setSubmitting(true);
    setErrorBanner(null);
    try {
      const bgToSend =
        settings.background_config?.mode === "manual" ? customBgFile : null;
      const job = await createJob(files, settings, bgToSend);
      setActiveJob(job);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to start batch render.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleRetryFailed(itemId?: string) {
    if (!activeJob) return;
    setRetrying(true);
    setErrorBanner(null);
    try {
      const updated = await retryJob(activeJob.id, itemId);
      setActiveJob(updated);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Retry failed.");
    } finally {
      setRetrying(false);
    }
  }

  async function handleSavePreset(name: string, description: string) {
    const created = await createPreset({ name, description, settings });
    setPresets((prev) => [...prev, created]);
    setSettings({ ...created.settings, preset_id: created.id });
  }

  async function handleDeletePreset(id: string) {
    await deletePreset(id);
    setPresets((prev) => prev.filter((p) => p.id !== id));
    if (settings.preset_id === id) {
      setSettings((prev) => ({ ...prev, preset_id: null }));
    }
  }

  function handleThemeCreated(theme: ThemeDefinition) {
    setThemes((prev) => {
      const idx = prev.findIndex((t) => t.id === theme.id);
      if (idx >= 0) {
        const copy = [...prev];
        copy[idx] = theme;
        return copy;
      }
      return [...prev, theme];
    });
  }

  return (
    <div className="min-h-screen bg-[#090D16] text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-950/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-amber-400/50 bg-gradient-to-br from-amber-300/20 to-amber-600/10 text-amber-300">
              <Box className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-white">
                SpaceFrame <span className="text-amber-400">Studio</span>
              </h1>
              <p className="text-xs text-slate-400">
                3D Space-Frame &amp; Multi-Screen Campaign Creative Suite for Digital Signage
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={files.length === 0 || submitting}
            onClick={handleGenerateBatch}
            className="inline-flex items-center gap-2 rounded-xl bg-amber-500 px-5 py-2.5 text-sm font-semibold text-slate-950 shadow-lg shadow-amber-500/20 transition hover:bg-amber-400 disabled:cursor-not-allowed disabled:opacity-45"
          >
            {submitting ? (
              <>
                <Sparkles className="h-4 w-4 animate-pulse" />
                Submitting Batch...
              </>
            ) : (
              <>
                <Play className="h-4 w-4 fill-current" />
                Render {files.length > 0 ? `${files.length} Item${files.length > 1 ? "s" : ""}` : "Batch"}
              </>
            )}
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {errorBanner && (
          <div className="mb-4 rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-300">
            {errorBanner}
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-8">
            <PresetBar
              presets={presets}
              activePresetId={settings.preset_id}
              currentSettings={settings}
              onApplyShowcasePreset={(dp) => {
                const prevBg =
                  settings.background_config ?? DEFAULT_SETTINGS.background_config!;
                setSettings({
                  ...settings,
                  ...dp.renderPatch,
                  frame_color: dp.frameColor,
                  product_scale: dp.productScale,
                  shadow_strength: dp.shadowStrength,
                  preset_id: null,
                  background_config: {
                    ...prevBg,
                    image_display_profile: "standard",
                    ...dp.bgPatch,
                    video_display_mode: prevBg.video_display_mode ?? (prevBg.keep_video_background ? "ambient_cover" : "screen_playback"),
                    keep_video_background: prevBg.keep_video_background,
                  },
                });
              }}
              onSelectPreset={(preset) => {
                const bg =
                  preset.settings.background_config ?? DEFAULT_SETTINGS.background_config!;
                const currentBg = settings.background_config ?? DEFAULT_SETTINGS.background_config!;
                const keepShades = bg.uniform_box === false;
                setSettings({
                  ...preset.settings,
                  export_mp4: preset.settings.export_mp4 || Boolean(preset.settings.auto_rotate_360),
                  auto_rotate_360: false,
                  shadow_strength: keepShades ? preset.settings.shadow_strength : 0.45,
                  background_config: {
                    ...bg,
                    uniform_box: bg.uniform_box ?? true,
                    inner_box: bg.inner_box ?? false,
                    video_display_mode: preset.is_system ? currentBg.video_display_mode : bg.video_display_mode,
                    black_background_color: preset.is_system ? currentBg.black_background_color : bg.black_background_color,
                    keep_video_background: (preset.is_system ? currentBg.keep_video_background : bg.keep_video_background) ?? false,
                    glow_intensity: keepShades ? bg.glow_intensity : 0.0,
                    rim_light_strength: keepShades ? bg.rim_light_strength : 0.0,
                  },
                  preset_id: preset.id,
                });
              }}
              onSavePreset={handleSavePreset}
              onDeletePreset={handleDeletePreset}
            />

            <UploadDropzone
              files={files}
              configureVideoSources={configureVideoSources}
              defaultBlackColor={settings.background_config?.black_background_color || "#203849"}
              isCampaignMode={settings.mode === "campaign"}
              isRotateTurntable={
                settings.mode === "rotate360" &&
                (settings.rotate_config?.source ?? "turntable") === "turntable"
              }
              onAddFiles={handleAddFiles}
              onRemoveFile={handleRemoveFile}
              onUpdateCaption={handleUpdateCaption}
              onUpdateVideoOptions={handleUpdateVideoOptions}
              onUpdateCampaignCopy={handleUpdateCampaignCopy}
              onClearAll={handleClearAll}
            />

            {activeJob && (
              <section className="space-y-4">
                <JobProgressBar
                  job={activeJob}
                  retrying={retrying}
                  onRetryFailed={() => handleRetryFailed()}
                />
                <PreviewGrid
                  job={activeJob}
                  onRetryItem={(itemId) => handleRetryFailed(itemId)}
                />
              </section>
            )}
          </div>

          <div className="lg:col-span-4">
            <SettingsPanel
              settings={settings}
              themes={themes}
              firstFile={files[0] || null}
              videoOptionsPerUpload={hasVideoOptions}
              customBgPreviewUrl={customBgPreviewUrl}
              onSelectCustomBgFile={handleSelectCustomBgFile}
              onChange={setSettings}
              onThemeCreated={handleThemeCreated}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
