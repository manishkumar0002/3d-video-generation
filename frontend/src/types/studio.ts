export type ProcessingMode = "hybrid" | "ai_premium" | "campaign" | "rotate360";
export type AiProvider = "openai" | "gemini";
export type FrameColor = "gold" | "black" | "silver" | "wood" | "natural_wood" | "black_walnut";
export type AspectRatio = "9:16" | "16:9" | "1:1" | "4:5";
export type OutputSize = "1080p" | "4K";

export type PaletteStrategy =
  | "auto"
  | "monochrome_deep"
  | "analogous"
  | "complementary"
  | "triadic_soft";

export type BackgroundMode = "auto" | "strategy" | "manual";
export type BatchPaletteMode = "brand" | "product";
export type VideoDisplayMode = "screen_playback" | "replace_black" | "auto_ad" | "original_in_box" | "key_black_bg" | "transparent_effects" | "ambient_cover";
export type VideoSourceType = "auto" | "normal" | "black_background";
export interface VideoItemOptions {
  source_type: VideoSourceType;
  background_color?: string | null;
}
export type DisplayMount = "recessed" | "floating" | "full_interior";
export type VideoTreatment =
  | "original"
  | "dark_display"
  | "charcoal_env"
  | "neutral_env"
  | "solid_env";

export interface VideoPlacement {
  x: number;
  y: number;
  width: number;
  height: number;
  canvas_width: number;
  canvas_height: number;
  back_box?: number[] | null;
  outer_box?: number[] | null;
  display_mount?: DisplayMount;
  video_treatment?: VideoTreatment;
  video_depth?: number;
  video_frameless?: boolean;
}

export interface ColorAnalysisResult {
  dominant_color: string;
  secondary_color: string;
  palette_colors: string[];
  average_luminance: number;
  saturation: number;
  is_neutral: boolean;
  product_color_name: string;
}

export interface PaletteSuggestion {
  strategy: "monochrome_deep" | "analogous" | "complementary" | "triadic_soft";
  label: string;
  bg_color_1: string;
  bg_color_2: string;
  accent_color: string;
  text_color: string;
  contrast_delta_e: number;
  text_contrast_ratio: number;
}

export interface BackgroundConfig {
  mode: BackgroundMode;
  strategy: PaletteStrategy;
  batch_palette_mode: BatchPaletteMode;
  category: string;
  custom_accent?: string | null;
  manual_bg_color_1?: string | null;
  manual_bg_color_2?: string | null;
  effect_type: "none" | "silk_smoke" | "particles" | "light_rays" | "bokeh";
  glow_intensity: number;
  rim_light_strength: number;
  uniform_box?: boolean;
  inner_box?: boolean;
  image_display_profile?: "standard" | "spatial_portrait";
  keep_video_background?: boolean;
  video_display_mode?: VideoDisplayMode;
  black_background_color?: string | null;
  video_lossless_export?: boolean;
  display_mount?: DisplayMount;
  video_treatment?: VideoTreatment;
  video_depth?: number;
  video_box_style?: "immersive" | "suspended";
  video_frameless?: boolean;
  custom_bg_image_key?: string | null;
  custom_bg_mode?: "image" | "palette_only";
  custom_bg_tint_strength?: number;
}

export interface ColorAnalyzeResponse {
  analysis: ColorAnalysisResult;
  recommended_strategy: "monochrome_deep" | "analogous" | "complementary" | "triadic_soft";
  selected_palette: PaletteSuggestion;
  suggestions: PaletteSuggestion[];
}

export type EffectType =
  | "water_splash"
  | "silk_smoke"
  | "particles"
  | "light_rays"
  | "bokeh"
  | "grid_glow"
  | "none";

export type CampaignLayout =
  | "text_left_product_right"
  | "product_left_text_right"
  | "center_hero"
  | "bottom_text";

export type FontFamily = "noto_sans" | "noto_serif" | "noto_mono";
export type FontWeight = "regular" | "bold" | "black";
export type MockupScene =
  | "luxury_mall_atrium"
  | "modern_corporate_lobby"
  | "flagship_retail_store";

export interface ThemeDefinition {
  id: string;
  name: string;
  category: string;
  gradient_colors: string[];
  accent_color: string;
  text_color: string;
  subtext_color: string;
  cta_bg_color: string | null;
  cta_text_color: string;
  font_family: FontFamily;
  font_weight: FontWeight;
  effect_type: EffectType;
  glow_intensity: number;
  default_layout: CampaignLayout;
  is_system: boolean;
}

export interface ThemeSuggestResponse {
  dominant_color: string;
  palette_colors: string[];
  suggestions: {
    theme: ThemeDefinition;
    match_score: number;
    hue_distance_deg: number;
  }[];
}

export interface VideoWallConfig {
  rows: number;
  cols: number;
  screen_width: number;
  screen_height: number;
  bezel_gap_px: number;
  bezel_gap_mm?: number | null;
  include_bezel_preview: boolean;
}

export interface CampaignConfig {
  theme_id: string;
  theme_override?: ThemeDefinition | null;
  layout?: CampaignLayout | null;
  headline: string | null;
  subtext: string | null;
  cta_tag: string | null;
  uppercase_headline: boolean;
  use_ai_plate: boolean;
  ai_plate_provider: AiProvider;
  plate_seed: number;
  video_wall: VideoWallConfig;
  export_mockup: boolean;
  mockup_scene: MockupScene;
}

export type RotateSource = "turntable" | "single_3d";
export type RotateDirection = "cw" | "ccw";
export type RotateEase = "linear" | "smooth";
export type VideoQualityPreset = "preview" | "standard" | "high";

export interface VideoQualityMeta {
  width: number;
  height: number;
  codec: string;
  profile: string | null;
  level: number | null;
  pix_fmt: string;
  fps: number;
  duration_s: number;
  bit_rate: number | null;
  file_bytes: number;
  quality: VideoQualityPreset | null;
  ssim_vs_master: number | null;
  loop_diff_mae: number | null;
}

export interface RotateConfig {
  source: RotateSource;
  palette: BackgroundConfig;
  duration_s: number;
  fps: number;
  direction: RotateDirection;
  ease: RotateEase;
  shadow: boolean;
  reflection: boolean;
  aspect_ratio: AspectRatio;
  output_size: OutputSize;
  video_quality?: VideoQualityPreset;
  video_compatibility_mode?: boolean;
  export_webm: boolean;
  export_spritesheet: boolean;
  export_html_viewer: boolean;
  manual_drag_toggle: boolean;
  video_wall: VideoWallConfig;
}

export interface CopyOption {
  headline: string;
  subtext: string;
  cta_tag: string;
}

export interface CopySuggestResponse {
  source: "anthropic" | "fallback";
  notice: string | null;
  options: CopyOption[];
}

export interface RenderSettings {
  mode: ProcessingMode;
  ai_provider: AiProvider;
  frame_color: FrameColor;
  niche_wall_color: string;
  aspect_ratio: AspectRatio;
  output_size: OutputSize;
  shadow_strength: number;
  product_scale: number;
  color_grade_strength: number;
  caption: string | null;
  export_mp4: boolean;
  video_quality?: VideoQualityPreset;
  video_compatibility_mode?: boolean;
  auto_rotate_360?: boolean;
  preset_id: string | null;
  background_config?: BackgroundConfig;
  campaign_config?: CampaignConfig | null;
  rotate_config?: RotateConfig | null;
}

export interface TileOutputInfo {
  label: string;
  row: number;
  col: number;
  png_url: string | null;
  mp4_url: string | null;
}

export interface JobItem {
  id: string;
  position: number;
  original_filename: string;
  sanitized_filename: string;
  caption: string | null;
  status: "pending" | "processing" | "completed" | "failed";
  progress: number;
  attempts: number;
  error_message: string | null;
  input_url: string;
  resolved_video_options?: VideoItemOptions | null;
  cutout_url: string | null;
  output_png_url: string | null;
  output_jpg_url: string | null;
  output_mp4_url: string | null;
  ssim_score: number | null;
  logo_integrity_warning: boolean;
  processing_ms: number | null;
  headline?: string | null;
  subtext?: string | null;
  cta_tag?: string | null;
  seam_warnings?: string[];
  bezel_preview_url?: string | null;
  mockup_url?: string | null;
  tiles?: TileOutputInfo[];
  resolved_palette?: PaletteSuggestion | null;
  webm_url?: string | null;
  alpha_mov_url?: string | null;
  spritesheet_url?: string | null;
  viewer_url?: string | null;
  glb_url?: string | null;
  rotate_warning?: string | null;
  loop_closed_at?: number | null;
  video_quality_meta?: VideoQualityMeta | null;
  enclosure_url?: string | null;
  video_placement?: VideoPlacement | null;
}

export interface Job {
  id: string;
  status: "queued" | "processing" | "completed" | "partial_failed" | "failed";
  settings: RenderSettings;
  preset_id: string | null;
  total_items: number;
  completed_items: number;
  failed_items: number;
  progress_percent: number;
  created_at: string;
  updated_at: string;
  download_zip_url: string | null;
  items: JobItem[];
}

export interface Preset {
  id: string;
  name: string;
  description: string | null;
  is_system: boolean;
  settings: RenderSettings;
  created_at: string;
}

export interface QueuedLocalFile {
  id: string;
  file: File;
  previewUrl: string;
  isVideo?: boolean;
  videoOptions?: VideoItemOptions;
  caption: string;
  headline?: string;
  subtext?: string;
  ctaTag?: string;
}
