import {
  ColorAnalyzeResponse,
  CopySuggestResponse,
  Job,
  PaletteStrategy,
  Preset,
  QueuedLocalFile,
  VideoItemOptions,
  RenderSettings,
  ThemeDefinition,
  ThemeSuggestResponse,
} from "@/types/studio";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export function apiAssetUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE_URL}${path}`;
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    return JSON.stringify(data);
  } catch {
    return `${res.status} ${res.statusText}`;
  }
}

export async function fetchPresets(): Promise<Preset[]> {
  const res = await fetch(`${API_BASE_URL}/presets`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createPreset(payload: {
  name: string;
  description?: string;
  settings: RenderSettings;
}): Promise<Preset> {
  const res = await fetch(`${API_BASE_URL}/presets`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deletePreset(presetId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/presets/${presetId}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
}

export async function fetchThemes(): Promise<ThemeDefinition[]> {
  const res = await fetch(`${API_BASE_URL}/themes`, { cache: "no-store" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function saveTheme(
  payload: Omit<ThemeDefinition, "is_system"> & { id?: string }
): Promise<ThemeDefinition> {
  const res = await fetch(`${API_BASE_URL}/themes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function suggestThemes(file: File): Promise<ThemeSuggestResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE_URL}/themes/suggest`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function analyzeProductColor(
  file: File,
  opts: {
    category?: string;
    customAccent?: string | null;
    strategy?: PaletteStrategy;
    isBackground?: boolean;
  } = {}
): Promise<ColorAnalyzeResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("category", opts.category || "general");
  if (opts.customAccent) formData.append("custom_accent", opts.customAccent);
  if (opts.strategy) formData.append("strategy", opts.strategy);
  if (opts.isBackground) formData.append("is_background", "true");
  const res = await fetch(`${API_BASE_URL}/analyze/color`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function suggestCopy(payload: {
  product_name: string;
  category: string;
  tone: string;
  language: string;
}): Promise<CopySuggestResponse> {
  const res = await fetch(`${API_BASE_URL}/copy/suggest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createJob(
  files: QueuedLocalFile[],
  settings: RenderSettings,
  customBackgroundFile?: File | null
): Promise<Job> {
  const formData = new FormData();
  const captionsMap: Record<string, string> = {};
  const videoOptions: Record<string, VideoItemOptions> = {};
  const campaignOverrides: Record<
    string,
    { headline?: string; subtext?: string; cta_tag?: string }
  > = {};

  files.forEach((entry, index) => {
    formData.append("files", entry.file);
    if ((settings.mode === "hybrid" || settings.mode === "ai_premium") && entry.isVideo) {
      videoOptions[String(index)] = entry.videoOptions?.source_type === "black_background"
        ? entry.videoOptions
        : { source_type: entry.videoOptions?.source_type ?? "auto" };
    }
    if (entry.caption.trim()) {
      captionsMap[String(index)] = entry.caption.trim();
    }
    if (
      settings.mode === "campaign" &&
      (entry.headline?.trim() || entry.subtext?.trim() || entry.ctaTag?.trim())
    ) {
      campaignOverrides[String(index)] = {
        headline: entry.headline?.trim() || undefined,
        subtext: entry.subtext?.trim() || undefined,
        cta_tag: entry.ctaTag?.trim() || undefined,
      };
    }
  });

  if (customBackgroundFile) {
    formData.append("custom_background", customBackgroundFile);
  }
  formData.append("settings", JSON.stringify(settings));
  if (Object.keys(captionsMap).length > 0) {
    formData.append("captions", JSON.stringify(captionsMap));
  }
  if (Object.keys(videoOptions).length > 0) {
    formData.append("video_options", JSON.stringify(videoOptions));
  }
  if (Object.keys(campaignOverrides).length > 0) {
    formData.append("campaign_overrides", JSON.stringify(campaignOverrides));
  }

  const res = await fetch(`${API_BASE_URL}/jobs`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchJob(jobId: string, signal?: AbortSignal): Promise<Job> {
  const res = await fetch(`${API_BASE_URL}/jobs/${jobId}`, { cache: "no-store", signal });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function retryJob(jobId: string, itemId?: string): Promise<Job> {
  const query = itemId ? `?item_id=${encodeURIComponent(itemId)}` : "";
  const res = await fetch(`${API_BASE_URL}/jobs/${jobId}/retry${query}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
