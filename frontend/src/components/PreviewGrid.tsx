"use client";

import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  Film,
  Grid3X3,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  XCircle,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { SpaceFrame3DBoxViewer } from "@/components/SpaceFrame3DBoxViewer";
import { SpaceFrameLiveVideoStage } from "@/components/SpaceFrameLiveVideoStage";
import { apiAssetUrl } from "@/lib/api";
import { AspectRatio, FrameColor, Job, JobItem, OutputSize } from "@/types/studio";

interface PreviewGridProps {
  job: Job;
  onRetryItem: (itemId: string) => Promise<void>;
}

type ViewTab = "rendered" | "video" | "original" | "bezel" | "mockup" | "viewer";

function ItemCard({
  jobId,
  item,
  frameColor,
  aspectRatio,
  outputSize,
  onRetryItem,
}: {
  jobId: string;
  item: JobItem;
  frameColor: FrameColor;
  aspectRatio: AspectRatio;
  outputSize: OutputSize;
  onRetryItem: (itemId: string) => Promise<void>;
}) {
  const isSourceVideo = /\.(mp4|mov|webm)$/i.test(item.original_filename);
  const hasVideoDefault =
    Boolean(item.output_mp4_url) &&
    Boolean(item.viewer_url || item.webm_url || isSourceVideo);
  const [viewTab, setViewTab] = useState<ViewTab>(hasVideoDefault ? "video" : "rendered");
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [videoPaused, setVideoPaused] = useState<boolean>(false);
  const [videoLooping, setVideoLooping] = useState<boolean>(true);
  const [preferExportMp4, setPreferExportMp4] = useState<boolean>(false);
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (item.status !== "completed") return;
    setViewTab((prev) => {
      if (prev === "rendered" && hasVideoDefault) return "video";
      return prev;
    });
  }, [item.status, hasVideoDefault]);

  const renderedUrl = apiAssetUrl(`/jobs/${jobId}/items/${item.id}/preview?kind=png`);
  const videoPreviewUrl = apiAssetUrl(`/jobs/${jobId}/items/${item.id}/preview?kind=mp4`);
  const enclosureUrl = item.enclosure_url ? apiAssetUrl(item.enclosure_url) : null;
  const viewerPreviewUrl = item.viewer_url
    ? apiAssetUrl(`/jobs/${jobId}/items/${item.id}/preview?kind=viewer`)
    : null;
  const originalUrl = apiAssetUrl(item.input_url);
  const bezelUrl = apiAssetUrl(item.bezel_preview_url);
  const mockupUrl = apiAssetUrl(item.mockup_url);

  const pngUrl = apiAssetUrl(item.output_png_url);
  const jpgUrl = apiAssetUrl(item.output_jpg_url);
  const mp4Url = apiAssetUrl(item.output_mp4_url);
  const webmUrl = apiAssetUrl(item.webm_url);
  const alphaMovUrl = apiAssetUrl(item.alpha_mov_url);
  const spritesheetUrl = apiAssetUrl(item.spritesheet_url);
  const viewerDlUrl = apiAssetUrl(item.viewer_url);
  const glbUrl = apiAssetUrl(item.glb_url);
  const dlMockupUrl = item.mockup_url
    ? apiAssetUrl(`/jobs/${jobId}/download?item_id=${item.id}&format=mockup`)
    : null;

  let activeSrc = renderedUrl;
  if (viewTab === "original") activeSrc = originalUrl;
  else if (viewTab === "bezel" && bezelUrl) activeSrc = bezelUrl;
  else if (viewTab === "mockup" && mockupUrl) activeSrc = mockupUrl;

  return (
    <div className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70">
      <div className="relative aspect-[4/3] w-full bg-slate-950">
        {item.status === "completed" && viewTab === "video" && !preferExportMp4 && enclosureUrl && item.video_placement && isSourceVideo && originalUrl ? (
          <div className="flex h-full w-full items-center justify-center p-1">
            <SpaceFrameLiveVideoStage
              enclosureUrl={enclosureUrl}
              originalUrl={originalUrl}
              placement={item.video_placement}
              playbackRate={playbackRate}
              loop={videoLooping}
              onVideoElement={(el) => {
                liveVideoRef.current = el;
              }}
              onTogglePlay={(paused) => setVideoPaused(paused)}
            />
          </div>
        ) : item.status === "completed" && viewTab === "video" && videoPreviewUrl ? (
          <video
            src={videoPreviewUrl}
            crossOrigin="anonymous"
            ref={(el) => {
              liveVideoRef.current = el;
              if (el) el.playbackRate = playbackRate;
            }}
            onClick={() => {
              const el = liveVideoRef.current;
              if (!el) return;
              if (el.paused) {
                void el.play();
                setVideoPaused(false);
              } else {
                el.pause();
                setVideoPaused(true);
              }
            }}
            autoPlay
            loop={videoLooping}
            muted
            playsInline
            className="h-full w-full cursor-pointer object-contain p-1"
          />
        ) : item.status === "completed" && viewTab === "viewer" ? (
          <SpaceFrame3DBoxViewer
            frontImageUrl={renderedUrl}
            frontVideoUrl={mp4Url ? videoPreviewUrl : null}
            enclosureImageUrl={enclosureUrl}
            originalVideoUrl={isSourceVideo ? originalUrl : null}
            videoPlacement={item.video_placement}
            viewerIframeUrl={viewerPreviewUrl}
            frameColor={frameColor}
            aspectRatio={aspectRatio}
            outputSize={outputSize}
            filename={item.original_filename}
            dimensionsLabel={
              item.video_quality_meta
                ? `${item.video_quality_meta.width}x${item.video_quality_meta.height}`
                : null
            }
          />
        ) : item.status === "completed" && viewTab === "original" && isSourceVideo && originalUrl ? (
          <video
            src={originalUrl}
            crossOrigin="anonymous"
            controls
            autoPlay
            loop={videoLooping}
            muted
            playsInline
            className="h-full w-full object-contain p-1"
          />
        ) : item.status === "completed" && activeSrc ? (
          <img
            src={activeSrc}
            alt={item.original_filename}
            className="h-full w-full object-contain p-2"
          />
        ) : originalUrl && !isSourceVideo ? (
          <img
            src={originalUrl}
            alt={item.original_filename}
            className="h-full w-full object-contain p-3 opacity-45"
          />
        ) : originalUrl && isSourceVideo ? (
          <video
            src={originalUrl}
            crossOrigin="anonymous"
            muted
            loop
            autoPlay
            playsInline
            className="h-full w-full object-contain p-3 opacity-45"
          />
        ) : null}

        {item.status === "processing" && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-950/65 backdrop-blur-[1px]">
            <Loader2 className="h-6 w-6 animate-spin text-amber-400" />
            <span className="mt-2 text-xs font-medium text-slate-200">{item.progress}%</span>
          </div>
        )}

        {item.status === "pending" && (
          <div className="absolute inset-0 flex items-center justify-center bg-slate-950/60">
            <span className="rounded-full bg-slate-800 px-2.5 py-1 text-[11px] text-slate-300">
              Queued
            </span>
          </div>
        )}

        {item.status === "completed" && (
          <div className="absolute right-2 top-2 z-30 flex flex-wrap gap-1">
            <button
              type="button"
              onClick={() => setViewTab("rendered")}
              className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                viewTab === "rendered"
                  ? "bg-amber-500 text-slate-950"
                  : "border border-slate-700 bg-slate-950/85 text-slate-200"
              }`}
            >
              Master
            </button>
            {mp4Url && (
              <button
                type="button"
                onClick={() => setViewTab("video")}
                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                  viewTab === "video"
                    ? "bg-amber-500 text-slate-950"
                    : "border border-slate-700 bg-slate-950/85 text-slate-200"
                }`}
              >
                Video
              </button>
            )}
            <button
              type="button"
              onClick={() => setViewTab("viewer")}
              className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                viewTab === "viewer"
                  ? "bg-amber-500 text-slate-950"
                  : "border border-slate-700 bg-slate-950/85 text-slate-200"
              }`}
            >
              360° Drag
            </button>
            <button
              type="button"
              onClick={() => setViewTab("original")}
              className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                viewTab === "original"
                  ? "bg-amber-500 text-slate-950"
                  : "border border-slate-700 bg-slate-950/85 text-slate-200"
              }`}
            >
              Original
            </button>
            {bezelUrl && (
              <button
                type="button"
                onClick={() => setViewTab("bezel")}
                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                  viewTab === "bezel"
                    ? "bg-amber-500 text-slate-950"
                    : "border border-slate-700 bg-slate-950/85 text-slate-200"
                }`}
              >
                Bezels
              </button>
            )}
            {mockupUrl && (
              <button
                type="button"
                onClick={() => setViewTab("mockup")}
                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                  viewTab === "mockup"
                    ? "bg-amber-500 text-slate-950"
                    : "border border-slate-700 bg-slate-950/85 text-slate-200"
                }`}
              >
                Mockup
              </button>
            )}
          </div>
        )}
      </div>

      <div className="flex flex-1 flex-col justify-between gap-2 p-3">
        <div>
          <div className="flex items-center justify-between gap-2">
            <p className="truncate text-xs font-medium text-slate-200" title={item.original_filename}>
              {item.original_filename}
            </p>
            {item.status === "completed" && (
              <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            )}
            {item.status === "failed" && <XCircle className="h-4 w-4 shrink-0 text-red-400" />}
          </div>

          <div className="mt-1 flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
            {item.processing_ms !== null && <span>{(item.processing_ms / 1000).toFixed(2)}s</span>}
            {item.ssim_score !== null && (
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                  item.logo_integrity_warning
                    ? "bg-amber-500/20 text-amber-300"
                    : "bg-emerald-500/15 text-emerald-300"
                }`}
              >
                SSIM {(item.ssim_score * 100).toFixed(1)}%
              </span>
            )}
            {item.resolved_video_options && (
              <span className="inline-flex items-center gap-1 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                {item.resolved_video_options.background_color ? (
                  <>
                    <span
                      className="h-2.5 w-2.5 rounded-full border border-white/25"
                      style={{ backgroundColor: item.resolved_video_options.background_color }}
                    />
                    Auto box {item.resolved_video_options.background_color}
                  </>
                ) : "Auto · Original background"}
              </span>
            )}
            {item.resolved_palette && !item.resolved_video_options && (
              <span
                className="inline-flex items-center gap-1 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300"
                title={`ΔE ${item.resolved_palette.contrast_delta_e}`}
              >
                <span
                  className="h-2.5 w-2.5 rounded-full border border-white/25"
                  style={{ backgroundColor: item.resolved_palette.bg_color_1 }}
                />
                {item.resolved_palette.label}
              </span>
            )}
            {item.tiles && item.tiles.length > 0 && (
              <span className="inline-flex items-center gap-1 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                <Grid3X3 className="h-3 w-3" /> {item.tiles.length} tiles
              </span>
            )}
            {item.video_quality_meta && (
              <span className="inline-flex items-center gap-1 rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-cyan-200">
                {item.video_quality_meta.width}x{item.video_quality_meta.height} ·{" "}
                {item.video_quality_meta.fps}fps ·{" "}
                {(item.video_quality_meta.file_bytes / (1024 * 1024)).toFixed(1)}MB
              </span>
            )}
          </div>

          {item.status === "completed" && viewTab === "video" && videoPreviewUrl && (
            <div className="mt-1.5 flex items-center gap-1 text-[10px] text-slate-400">
              <button
                type="button"
                onClick={() => {
                  const el = liveVideoRef.current;
                  if (!el) return;
                  if (el.paused) {
                    void el.play();
                    setVideoPaused(false);
                  } else {
                    el.pause();
                    setVideoPaused(true);
                  }
                }}
                className="mr-1 inline-flex items-center gap-0.5 rounded bg-slate-800 px-1.5 py-0.5 text-slate-200 hover:bg-slate-700"
              >
                {videoPaused ? <Play className="h-2.5 w-2.5" /> : <Pause className="h-2.5 w-2.5" />}
                {videoPaused ? "Play" : "Pause"}
              </button>
              <span>Speed:</span>
              {[0.5, 1, 1.5, 2].map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => setPlaybackRate(spd)}
                  className={`rounded px-1.5 py-0.5 ${
                    playbackRate === spd
                      ? "bg-amber-500 text-slate-950 font-semibold"
                      : "bg-slate-800 text-slate-300"
                  }`}
                >
                  {spd}x
                </button>
              ))}
              <button
                type="button"
                onClick={() => setVideoLooping((v) => !v)}
                className={`ml-auto rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                  videoLooping
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                    : "border-slate-700 bg-slate-800 text-slate-400"
                }`}
              >
                Loop {videoLooping ? "On" : "Off"}
              </button>
              {enclosureUrl && item.video_placement && isSourceVideo && (
                <button
                  type="button"
                  onClick={() => setPreferExportMp4((v) => !v)}
                  className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${
                    preferExportMp4
                      ? "border-amber-400/50 bg-amber-400/15 text-amber-200"
                      : "border-slate-700 bg-slate-800 text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {preferExportMp4 ? "Export MP4" : "Live Stage"}
                </button>
              )}
            </div>
          )}

          {item.rotate_warning && (
            <div className="mt-2 flex items-start gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
              <span>{item.rotate_warning}</span>
            </div>
          )}

          {item.logo_integrity_warning && !item.rotate_warning && (
            <div className="mt-2 flex items-start gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
              <span>AI edit may have altered logo/text. Verify before signage deployment.</span>
            </div>
          )}

          {item.seam_warnings && item.seam_warnings.length > 0 && (
            <div className="mt-2 flex items-start gap-1.5 rounded-md border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-200">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
              <span>{item.seam_warnings[0]}</span>
            </div>
          )}

          {item.status === "failed" && (
            <div className="mt-2 rounded-md border border-red-500/40 bg-red-500/10 p-2 text-[11px] text-red-300">
              <p>{item.error_message || "Rendering failed."}</p>
              <button
                type="button"
                onClick={() => onRetryItem(item.id)}
                className="mt-1.5 inline-flex items-center gap-1 font-medium text-amber-300 hover:underline"
              >
                <RefreshCw className="h-3 w-3" /> Retry item
              </button>
            </div>
          )}
        </div>

        {item.status === "completed" && (
          <div className="space-y-1.5 pt-1">
            <div className="flex flex-wrap gap-1.5">
              {pngUrl && (
                <a
                  href={pngUrl}
                  download
                  className="inline-flex flex-1 items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-amber-400 hover:text-amber-200"
                >
                  <Download className="h-3 w-3" />
                  PNG
                </a>
              )}
              {jpgUrl && (
                <a
                  href={jpgUrl}
                  download
                  className="inline-flex flex-1 items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-amber-400 hover:text-amber-200"
                >
                  <Download className="h-3 w-3" />
                  JPG
                </a>
              )}
              {mp4Url && (
                <a
                  href={mp4Url}
                  download
                  className="inline-flex flex-1 items-center justify-center gap-1 rounded-md border border-amber-500/40 bg-amber-500/15 px-2 py-1.5 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/25"
                >
                  <Film className="h-3 w-3" />
                  MP4
                </a>
              )}
              {webmUrl && (
                <a
                  href={webmUrl}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] text-slate-200 hover:border-amber-400"
                >
                  {isSourceVideo && !item.viewer_url ? "Transparent WebM" : "WebM"}
                </a>
              )}
              {alphaMovUrl && (
                <a
                  href={alphaMovUrl}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] text-slate-200 hover:border-amber-400"
                >
                  Lossless RGB MOV
                </a>
              )}
              {spritesheetUrl && (
                <a
                  href={spritesheetUrl}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] text-slate-200 hover:border-amber-400"
                >
                  Sprite
                </a>
              )}
              {viewerDlUrl && (
                <a
                  href={viewerDlUrl}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-1.5 text-[11px] text-cyan-200 hover:bg-cyan-500/25"
                >
                  <ExternalLink className="h-3 w-3" />
                  HTML
                </a>
              )}
              {glbUrl && (
                <a
                  href={glbUrl}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] text-slate-200 hover:border-amber-400"
                >
                  GLB
                </a>
              )}
              {dlMockupUrl && (
                <a
                  href={dlMockupUrl}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1.5 text-[11px] text-slate-300 hover:border-amber-400"
                >
                  Mockup
                </a>
              )}
            </div>

            {item.tiles && item.tiles.length > 0 && (
              <div className="flex flex-wrap gap-1">
                {item.tiles.map((t) => (
                  <div
                    key={t.label}
                    className="inline-flex items-center gap-1 rounded bg-slate-950 px-1.5 py-0.5 text-[10px]"
                  >
                    <span className="font-mono text-slate-400">{t.label}</span>
                    {t.png_url && (
                      <a
                        href={apiAssetUrl(t.png_url) || "#"}
                        download
                        className="text-amber-300 hover:underline"
                      >
                        PNG
                      </a>
                    )}
                    {t.mp4_url && (
                      <a
                        href={apiAssetUrl(t.mp4_url) || "#"}
                        download
                        className="text-emerald-300 hover:underline"
                      >
                        MP4
                      </a>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export function PreviewGrid({ job, onRetryItem }: PreviewGridProps) {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {job.items.map((item) => (
        <ItemCard
          key={item.id}
          jobId={job.id}
          item={item}
          frameColor={job.settings.frame_color}
          aspectRatio={job.settings.aspect_ratio}
          outputSize={job.settings.output_size}
          onRetryItem={onRetryItem}
        />
      ))}
    </div>
  );
}
