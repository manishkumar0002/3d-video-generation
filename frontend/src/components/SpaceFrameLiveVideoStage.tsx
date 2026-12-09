"use client";

import { useEffect, useRef } from "react";
import { VideoPlacement } from "@/types/studio";

interface SpaceFrameLiveVideoStageProps {
  enclosureUrl: string;
  originalUrl: string;
  placement: VideoPlacement;
  playbackRate?: number;
  loop?: boolean;
  onVideoElement?: (el: HTMLVideoElement | null) => void;
  onTogglePlay?: (paused: boolean) => void;
  interactive?: boolean;
  className?: string;
}

export function SpaceFrameLiveVideoStage({
  enclosureUrl,
  originalUrl,
  placement,
  playbackRate = 1,
  loop = true,
  onVideoElement,
  onTogglePlay,
  interactive = true,
  className = "",
}: SpaceFrameLiveVideoStageProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const sampleCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const reflCanvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (videoRef.current) {
      videoRef.current.playbackRate = playbackRate;
    }
  }, [playbackRate]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) return;

    if (!sampleCanvasRef.current) {
      const sc = document.createElement("canvas");
      sc.width = 12;
      sc.height = 12;
      sampleCanvasRef.current = sc;
    }
    const sampleCtx = sampleCanvasRef.current.getContext("2d", { willReadFrequently: true });

    if (!reflCanvasRef.current) {
      reflCanvasRef.current = document.createElement("canvas");
    }
    const reflCanvas = reflCanvasRef.current;
    const reflCtx = reflCanvas.getContext("2d", { alpha: true });

    let cancelled = false;
    let rafId = 0;

    const cw = Math.max(240, Math.min(720, Math.round(placement.canvas_width * 0.55)));
    const ch = Math.max(
      240,
      Math.round((cw * placement.canvas_height) / Math.max(1, placement.canvas_width))
    );
    canvas.width = cw;
    canvas.height = ch;

    const sx = cw / Math.max(1, placement.canvas_width);
    const sy = ch / Math.max(1, placement.canvas_height);

    const vx = placement.x * sx;
    const vy = placement.y * sy;
    const vw = placement.width * sx;
    const vh = placement.height * sy;

    const outer = placement.outer_box
      ? [
          placement.outer_box[0] * sx,
          placement.outer_box[1] * sy,
          placement.outer_box[2] * sx,
          placement.outer_box[3] * sy,
        ]
      : [cw * 0.04, ch * 0.04, cw * 0.96, ch * 0.96];

    const back = placement.back_box
      ? [
          placement.back_box[0] * sx,
          placement.back_box[1] * sy,
          placement.back_box[2] * sx,
          placement.back_box[3] * sy,
        ]
      : [cw * 0.16, ch * 0.14, cw * 0.84, ch * 0.86];

    const isFloating = placement.display_mount === "floating";

    // Sample average normalized luminance of each chamber wall from enclosureUrl
    // so live wall light spill matches video_keyer.py's contrast-aware gain exactly:
    // gain = base_spill * (1 - 0.68 * enc_luma)
    let wallLuma = { left: 0.45, right: 0.45, top: 0.45, bottom: 0.45 };

    const encImg = new Image();
    encImg.crossOrigin = "anonymous";
    let encLoaded = false;
    encImg.onload = () => {
      encLoaded = true;
      try {
        const probeC = document.createElement("canvas");
        probeC.width = 64;
        probeC.height = 64;
        const pctx = probeC.getContext("2d", { willReadFrequently: true });
        if (pctx) {
          pctx.drawImage(encImg, 0, 0, 64, 64);
          const d = pctx.getImageData(0, 0, 64, 64).data;
          const regionLuma = (x0: number, y0: number, x1: number, y1: number) => {
            let sum = 0;
            let n = 0;
            const px0 = Math.max(0, Math.floor((x0 / cw) * 64));
            const py0 = Math.max(0, Math.floor((y0 / ch) * 64));
            const px1 = Math.min(64, Math.ceil((x1 / cw) * 64));
            const py1 = Math.min(64, Math.ceil((y1 / ch) * 64));
            for (let y = py0; y < py1; y++) {
              for (let x = px0; x < px1; x++) {
                const i = (y * 64 + x) * 4;
                sum += (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
                n++;
              }
            }
            return n > 0 ? sum / n : 0.45;
          };
          const [ox0, oy0, ox1, oy1] = outer;
          const [bx0, by0, bx1, by1] = back;
          wallLuma = {
            left: regionLuma(ox0, by0, bx0, by1),
            right: regionLuma(bx1, by0, ox1, by1),
            top: regionLuma(bx0, oy0, bx1, by0),
            bottom: regionLuma(bx0, by1, bx1, oy1),
          };
        }
      } catch {
        // Retain balanced default wall luma if image pixel readback is restricted
      }
    };
    encImg.src = enclosureUrl;

    const reflW = Math.max(8, Math.round(vw));
    const reflH = Math.max(8, Math.round(outer[3] - back[3]));
    reflCanvas.width = reflW;
    reflCanvas.height = reflH;

    const drawTrapezoidSpill = (
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      x2: number,
      y2: number,
      x3: number,
      y3: number,
      gx0: number,
      gy0: number,
      gx1: number,
      gy1: number,
      rgb: [number, number, number],
      alpha: number
    ) => {
      if (alpha <= 0.002) return;
      const grad = ctx.createLinearGradient(gx0, gy0, gx1, gy1);
      grad.addColorStop(0, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha.toFixed(4)})`);
      grad.addColorStop(0.55, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${(alpha * 0.35).toFixed(4)})`);
      grad.addColorStop(1, `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, 0)`);
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.lineTo(x3, y3);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.restore();
    };

    const avgRegion = (
      data: Uint8ClampedArray,
      xStart: number,
      xEnd: number,
      yStart: number,
      yEnd: number
    ): [number, number, number] => {
      let r = 0;
      let g = 0;
      let b = 0;
      let count = 0;
      for (let y = yStart; y < yEnd; y++) {
        for (let x = xStart; x < xEnd; x++) {
          const idx = (y * 12 + x) * 4;
          r += data[idx];
          g += data[idx + 1];
          b += data[idx + 2];
          count++;
        }
      }
      if (count === 0) return [180, 180, 180];
      return [Math.round(r / count), Math.round(g / count), Math.round(b / count)];
    };

    const tick = () => {
      if (cancelled) return;
      if (encLoaded) {
        ctx.drawImage(encImg, 0, 0, cw, ch);
      } else {
        ctx.fillStyle = "#11151E";
        ctx.fillRect(0, 0, cw, ch);
      }

      if (video.readyState >= 2) {
        const [ox0, oy0, ox1, oy1] = outer;
        const [bx0, by0, bx1, by1] = back;

        if (sampleCtx) {
          try {
            sampleCtx.drawImage(video, 0, 0, 12, 12);
            const pixels = sampleCtx.getImageData(0, 0, 12, 12).data;
            const topEdge = avgRegion(pixels, 0, 12, 0, 2);
            const botEdge = avgRegion(pixels, 0, 12, 10, 12);
            const leftEdge = avgRegion(pixels, 0, 2, 0, 12);
            const rightEdge = avgRegion(pixels, 10, 12, 0, 12);

            // Exact linear contrast-aware blend matching video_keyer.py:
            // base_spill_gain = 0.165 (floating) / 0.135 (recessed/full), damped by (1 - 0.68 * enc_luma)
            const baseGain = isFloating ? 0.165 : 0.135;
            const gainL = baseGain * Math.max(0.05, 1.0 - 0.68 * wallLuma.left);
            const gainR = baseGain * Math.max(0.05, 1.0 - 0.68 * wallLuma.right);
            const gainT = baseGain * Math.max(0.05, 1.0 - 0.68 * wallLuma.top);
            const gainB = baseGain * Math.max(0.05, 1.0 - 0.68 * wallLuma.bottom);

            ctx.save();
            ctx.globalCompositeOperation = "source-over";
            drawTrapezoidSpill(
              ox0, oy0, bx0, by0, bx0, by1, ox0, oy1,
              bx0, (by0 + by1) * 0.5, ox0, (oy0 + oy1) * 0.5,
              leftEdge, gainL
            );
            drawTrapezoidSpill(
              ox1, oy0, bx1, by0, bx1, by1, ox1, oy1,
              bx1, (by0 + by1) * 0.5, ox1, (oy0 + oy1) * 0.5,
              rightEdge, gainR
            );
            drawTrapezoidSpill(
              ox0, oy0, ox1, oy0, bx1, by0, bx0, by0,
              (bx0 + bx1) * 0.5, by0, (ox0 + ox1) * 0.5, oy0,
              topEdge, gainT
            );
            drawTrapezoidSpill(
              bx0, by1, bx1, by1, ox1, oy1, ox0, oy1,
              (bx0 + bx1) * 0.5, by1, (ox0 + ox1) * 0.5, oy1,
              botEdge, gainB
            );
            ctx.restore();
          } catch {
            // Live <video> pixel readback skipped only if upstream origin denies CORS
          }
        }

        // Inward-feathered perspective floor reflection bounce matching backend video_keyer.py
        if (reflCtx && oy1 > by1 && vw > 4 && vh > 8 && video.videoWidth > 0) {
          const srcH = Math.max(4, video.videoHeight * 0.25);
          const reflAlpha = isFloating ? 0.09 : 0.12;

          reflCtx.clearRect(0, 0, reflW, reflH);
          reflCtx.save();
          reflCtx.translate(0, reflH);
          reflCtx.scale(1, -1);
          reflCtx.filter = `blur(${Math.max(4, Math.round(reflH * 0.16))}px)`;
          reflCtx.drawImage(
            video,
            0,
            Math.max(0, video.videoHeight - srcH),
            video.videoWidth,
            srcH,
            0,
            0,
            reflW,
            reflH
          );
          reflCtx.restore();

          // Vertical quadratic-like falloff (by1 -> oy1)
          reflCtx.save();
          reflCtx.globalCompositeOperation = "destination-in";
          const vGrad = reflCtx.createLinearGradient(0, 0, 0, reflH);
          vGrad.addColorStop(0, `rgba(255,255,255,${reflAlpha})`);
          vGrad.addColorStop(0.55, `rgba(255,255,255,${(reflAlpha * 0.25).toFixed(4)})`);
          vGrad.addColorStop(1, "rgba(255,255,255,0)");
          reflCtx.fillStyle = vGrad;
          reflCtx.fillRect(0, 0, reflW, reflH);

          // Inward 14% horizontal cosine feather so reflection has zero vertical stripes at vx/vx+vw
          const hGrad = reflCtx.createLinearGradient(0, 0, reflW, 0);
          hGrad.addColorStop(0, "rgba(255,255,255,0)");
          hGrad.addColorStop(0.14, "rgba(255,255,255,1)");
          hGrad.addColorStop(0.86, "rgba(255,255,255,1)");
          hGrad.addColorStop(1, "rgba(255,255,255,0)");
          reflCtx.fillStyle = hGrad;
          reflCtx.fillRect(0, 0, reflW, reflH);
          reflCtx.restore();

          ctx.save();
          ctx.beginPath();
          ctx.moveTo(bx0, by1);
          ctx.lineTo(bx1, by1);
          ctx.lineTo(ox1, oy1);
          ctx.lineTo(ox0, oy1);
          ctx.closePath();
          ctx.clip();
          ctx.drawImage(reflCanvas, vx, by1, vw, reflH);
          ctx.restore();
        }

        // Untouched original HTMLVideoElement texture seated inside exact enclosure pocket
        ctx.drawImage(video, vx, vy, vw, vh);
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
    };
  }, [enclosureUrl, originalUrl, placement]);

  function handleClick() {
    if (!interactive || !videoRef.current) return;
    const v = videoRef.current;
    if (v.paused) {
      void v.play();
      onTogglePlay?.(false);
    } else {
      v.pause();
      onTogglePlay?.(true);
    }
  }

  return (
    <div
      onClick={handleClick}
      className={`relative flex h-full w-full items-center justify-center ${
        interactive ? "cursor-pointer" : "pointer-events-none"
      } ${className}`}
    >
      <video
        ref={(el) => {
          videoRef.current = el;
          if (el) el.playbackRate = playbackRate;
          onVideoElement?.(el);
        }}
        src={originalUrl}
        crossOrigin="anonymous"
        autoPlay
        loop={loop}
        muted
        playsInline
        className="pointer-events-none absolute h-px w-px opacity-0"
      />
      <canvas
        ref={canvasRef}
        className="max-h-full max-w-full object-contain"
        style={{
          aspectRatio: `${placement.canvas_width} / ${placement.canvas_height}`,
        }}
      />
    </div>
  );
}
