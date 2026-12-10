"use client";

import { AlertCircle, Film, ImagePlus, Trash2, UploadCloud } from "lucide-react";
import { useRef, useState } from "react";
import { QueuedLocalFile, VideoItemOptions } from "@/types/studio";

const MAX_IMAGE_SIZE_BYTES = 15 * 1024 * 1024;
const MAX_VIDEO_SIZE_BYTES = 150 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const ALLOWED_IMAGE_EXT_RE = /\.(jpe?g|png|webp)$/i;
const ALLOWED_VIDEO_TYPES = new Set(["video/mp4", "video/quicktime", "video/webm"]);
const ALLOWED_VIDEO_EXT_RE = /\.(mp4|mov|webm)$/i;

interface UploadDropzoneProps {
  files: QueuedLocalFile[];
  isCampaignMode?: boolean;
  isRotateTurntable?: boolean;
  configureVideoSources: boolean;
  defaultBlackColor: string;
  onAddFiles: (newFiles: QueuedLocalFile[]) => void;
  onRemoveFile: (id: string) => void;
  onUpdateCaption: (id: string, caption: string) => void;
  onUpdateVideoOptions: (id: string, options: VideoItemOptions) => void;
  onUpdateCampaignCopy?: (
    id: string,
    field: "headline" | "subtext" | "ctaTag",
    value: string
  ) => void;
  onClearAll: () => void;
}

export function UploadDropzone({
  files,
  isCampaignMode = false,
  isRotateTurntable = false,
  configureVideoSources,
  defaultBlackColor,
  onAddFiles,
  onRemoveFile,
  onUpdateCaption,
  onUpdateVideoOptions,
  onUpdateCampaignCopy,
  onClearAll,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const maxFiles = isRotateTurntable ? 72 : 50;

  function processIncoming(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setValidationError(null);

    const remaining = maxFiles - files.length;
    if (remaining <= 0) {
      setValidationError(`Batch limit reached (${maxFiles} files max).`);
      return;
    }

    const accepted: QueuedLocalFile[] = [];
    const errors: string[] = [];

    Array.from(fileList)
      .slice(0, remaining)
      .forEach((file) => {
        const isImg = ALLOWED_IMAGE_TYPES.has(file.type) || ALLOWED_IMAGE_EXT_RE.test(file.name);
        const isVid = ALLOWED_VIDEO_TYPES.has(file.type) || ALLOWED_VIDEO_EXT_RE.test(file.name);

        if (isVid && (isRotateTurntable || !isCampaignMode)) {
          if (file.size > MAX_VIDEO_SIZE_BYTES) {
            errors.push(`${file.name}: exceeds 150 MB video limit.`);
            return;
          }
          accepted.push({
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`,
            file,
            previewUrl: URL.createObjectURL(file),
            isVideo: true,
            caption: "",
          });
          return;
        }

        if (!isImg) {
          errors.push(
            isCampaignMode
              ? `${file.name}: only JPG, PNG, or WEBP allowed in Campaign mode.`
              : `${file.name}: upload JPG/PNG/WEBP photos or MP4/MOV/WEBM videos.`
          );
          return;
        }
        if (file.size > MAX_IMAGE_SIZE_BYTES) {
          errors.push(`${file.name}: exceeds 15 MB limit.`);
          return;
        }
        accepted.push({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`,
          file,
          previewUrl: URL.createObjectURL(file),
          isVideo: false,
          caption: "",
        });
      });

    if (fileList.length > remaining) {
      errors.push(`Only the first ${remaining} files were added (max ${maxFiles}).`);
    }

    if (errors.length > 0) {
      setValidationError(errors.join(" "));
    }
    if (accepted.length > 0) {
      onAddFiles(accepted);
    }
  }

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            {isRotateTurntable
              ? "Turntable Video or Photos"
              : isCampaignMode
              ? "Product Photos"
              : "Product Photos or Videos"}{" "}
            ({files.length}/{maxFiles})
          </h2>
          <p className="text-xs text-slate-400">
            {isRotateTurntable
              ? "Drop 1 turntable video (10-30s MP4/MOV/WEBM) OR 24-72 multi-angle photos."
              : isCampaignMode
              ? "Drag and drop 1 to 50 product photos (JPG, PNG, WEBP, max 15 MB each)."
              : "Drop product photos (JPG/PNG/WEBP) or videos (MP4/MOV/WEBM)."}
          </p>
        </div>
        {files.length > 0 && (
          <button
            type="button"
            onClick={onClearAll}
            className="text-xs text-slate-400 transition hover:text-red-300"
          >
            Clear queue
          </button>
        )}
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          processIncoming(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition ${
          dragging
            ? "border-amber-400 bg-amber-400/10"
            : "border-slate-700 bg-slate-950/50 hover:border-amber-500/50 hover:bg-slate-950"
        }`}
      >
        <UploadCloud className="mb-2 h-8 w-8 text-amber-400" />
        <p className="text-sm font-medium text-slate-200">
          {isRotateTurntable
            ? "Drop turntable video or photos"
            : isCampaignMode
            ? "Drop product photos here"
            : "Drop product photos or videos here"}
          , or{" "}
          <span className="text-amber-300 underline">browse</span>
        </p>
        <p className="mt-1 text-xs text-slate-500">
          {isRotateTurntable
            ? "Turntable preserves exact product pixels; Quick 3D accepts 1 photo"
            : isCampaignMode
            ? "Logos and printed text stay pixel-identical in Campaign mode"
            : "Studio adapts the box to each video. You can also set each video type yourself."}
        </p>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={
            isCampaignMode
              ? ".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
              : ".jpg,.jpeg,.png,.webp,.mp4,.mov,.webm,image/*,video/*"
          }
          className="hidden"
          onChange={(e) => {
            processIncoming(e.target.files);
            e.target.value = "";
          }}
        />
      </div>

      {validationError && (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-500/10 p-2.5 text-xs text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{validationError}</span>
        </div>
      )}

      {files.length > 0 && (
        <div className="mt-4 grid max-h-72 grid-cols-2 gap-3 overflow-y-auto pr-1 sm:grid-cols-3 md:grid-cols-4">
          {files.map((item) => (
            <div
              key={item.id}
              className="group relative flex flex-col overflow-hidden rounded-lg border border-slate-800 bg-slate-950/80"
            >
              <div className="relative aspect-square w-full overflow-hidden bg-slate-900">
                {item.isVideo ? (
                  <div className="relative h-full w-full">
                    <video
                      src={item.previewUrl}
                      muted
                      loop
                      autoPlay
                      playsInline
                      className="h-full w-full object-contain p-1.5"
                    />
                    <span className="absolute bottom-1 left-1 inline-flex items-center gap-1 rounded bg-slate-950/85 px-1.5 py-0.5 text-[9px] text-amber-300">
                      <Film className="h-2.5 w-2.5" /> Video
                    </span>
                  </div>
                ) : (
                  <img
                    src={item.previewUrl}
                    alt={item.file.name}
                    className="h-full w-full object-contain p-1.5"
                  />
                )}
                <button
                  type="button"
                  onClick={() => onRemoveFile(item.id)}
                  title="Remove file"
                  className="absolute right-1.5 top-1.5 rounded-md bg-slate-950/80 p-1 text-slate-400 opacity-90 transition hover:bg-red-500/80 hover:text-white"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="p-2">
                <p className="truncate text-[11px] font-medium text-slate-300" title={item.file.name}>
                  {item.file.name}
                </p>
                {configureVideoSources && item.isVideo && (
                  <fieldset className="mt-2 space-y-1">
                    <legend className="mb-1 text-[11px] text-slate-300">
                      Video type
                    </legend>
                    {([
                      { type: "auto", label: "Auto" },
                      { type: "normal", label: "Normal Video" },
                      { type: "black_background", label: "Black Background Video" },
                    ] as const).map(({ type, label }) => (
                      <label key={type} className="flex min-h-7 cursor-pointer items-center gap-1.5 rounded border border-slate-800 bg-slate-900 px-1.5 py-1 text-[10px] text-slate-200">
                        <input
                          type="radio"
                          name={`source-${item.id}`}
                          checked={(item.videoOptions?.source_type ?? "auto") === type}
                          onChange={() => onUpdateVideoOptions(item.id, {
                            source_type: type,
                            background_color: item.videoOptions?.background_color ??
                              (type === "black_background" ? defaultBlackColor : undefined),
                          })}
                          className="shrink-0 accent-amber-400"
                        />
                        {label}
                      </label>
                    ))}
                    {item.videoOptions?.source_type === "black_background" && (
                      <label className="flex cursor-pointer flex-wrap items-center justify-between gap-1 rounded border border-slate-700 px-1.5 py-1 text-[10px] text-slate-200">
                        Box color
                        <input
                          type="color"
                          value={item.videoOptions.background_color ?? defaultBlackColor}
                          onChange={(e) => onUpdateVideoOptions(item.id, {
                            source_type: "black_background",
                            background_color: e.target.value.toUpperCase(),
                          })}
                          className="h-6 w-8 cursor-pointer rounded bg-transparent"
                        />
                      </label>
                    )}
                  </fieldset>
                )}
                {!isCampaignMode && !isRotateTurntable ? (
                  <input
                    type="text"
                    maxLength={80}
                    value={item.caption}
                    onChange={(e) => onUpdateCaption(item.id, e.target.value)}
                    placeholder="Optional caption..."
                    className="mt-1 w-full rounded border border-slate-800 bg-slate-900 px-1.5 py-1 text-[11px] text-slate-200 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
                  />
                ) : isCampaignMode ? (
                  <div className="mt-1 space-y-1">
                    <input
                      type="text"
                      maxLength={60}
                      value={item.headline || ""}
                      onChange={(e) => onUpdateCampaignCopy?.(item.id, "headline", e.target.value)}
                      placeholder="Headline override..."
                      className="w-full rounded border border-slate-800 bg-slate-900 px-1.5 py-0.5 text-[10px] text-slate-200 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
                    />
                    <input
                      type="text"
                      maxLength={32}
                      value={item.ctaTag || ""}
                      onChange={(e) => onUpdateCampaignCopy?.(item.id, "ctaTag", e.target.value)}
                      placeholder="CTA override..."
                      className="w-full rounded border border-slate-800 bg-slate-900 px-1.5 py-0.5 text-[10px] text-slate-200 placeholder:text-slate-600 focus:border-amber-400 focus:outline-none"
                    />
                  </div>
                ) : null}
              </div>
            </div>
          ))}
          {files.length < maxFiles && (
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="flex aspect-square flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-slate-950/40 text-xs text-slate-400 transition hover:border-amber-400/50 hover:text-amber-300"
            >
              <ImagePlus className="mb-1 h-5 w-5" />
              Add more
            </button>
          )}
        </div>
      )}
    </div>
  );
}
