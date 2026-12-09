"use client";

import { Archive, Loader2, RefreshCw } from "lucide-react";
import { apiAssetUrl } from "@/lib/api";
import { Job } from "@/types/studio";

interface JobProgressBarProps {
  job: Job;
  retrying: boolean;
  onRetryFailed: () => Promise<void>;
}

export function JobProgressBar({ job, retrying, onRetryFailed }: JobProgressBarProps) {
  const isRunning = job.status === "queued" || job.status === "processing";
  const zipHref = apiAssetUrl(job.download_zip_url);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          {isRunning && <Loader2 className="h-4 w-4 animate-spin text-amber-400" />}
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Batch Job <span className="font-mono text-xs text-slate-400">#{job.id.slice(0, 8)}</span>
            </h3>
            <p className="text-xs text-slate-400">
              {job.completed_items} of {job.total_items} completed
              {job.failed_items > 0 ? ` • ${job.failed_items} failed` : ""}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {job.failed_items > 0 && (
            <button
              type="button"
              disabled={retrying}
              onClick={onRetryFailed}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-1.5 text-xs font-medium text-amber-200 transition hover:bg-amber-500/25 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${retrying ? "animate-spin" : ""}`} />
              Retry Failed ({job.failed_items})
            </button>
          )}
          {zipHref && (
            <a
              href={zipHref}
              download
              className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-400"
            >
              <Archive className="h-3.5 w-3.5" />
              Download All as ZIP
            </a>
          )}
        </div>
      </div>

      <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full transition-all duration-300 ${
            job.failed_items > 0 && !isRunning ? "bg-amber-500" : "bg-emerald-400"
          }`}
          style={{ width: `${job.progress_percent}%` }}
        />
      </div>
    </div>
  );
}

