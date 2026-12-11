"use client";

import { Maximize2, Minimize2, Pause, Play, RotateCcw, RotateCw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { SpaceFrameLiveVideoStage } from "@/components/SpaceFrameLiveVideoStage";
import { AspectRatio, FrameColor, OutputSize, VideoPlacement } from "@/types/studio";

interface SpaceFrame3DBoxViewerProps {
  frontImageUrl: string | null;
  frontVideoUrl: string | null;
  enclosureImageUrl?: string | null;
  originalVideoUrl?: string | null;
  videoPlacement?: VideoPlacement | null;
  viewerIframeUrl?: string | null;
  frameColor: FrameColor;
  aspectRatio: AspectRatio;
  outputSize: OutputSize;
  filename: string;
  dimensionsLabel?: string | null;
}

interface FrameFinishStyle {
  label: string;
  bezelGradient: string;
  sideGradient: string;
  topGradient: string;
  bottomGradient: string;
  backBorder: string;
  backBody: string;
  accentHex: string;
  miterHex: string;
  textHex: string;
}

const FINISH_STYLES: Record<FrameColor, FrameFinishStyle> = {
  gold: {
    label: "Brushed Gold",
    bezelGradient: "linear-gradient(135deg, #e5c97b 0%, #b58d3d 48%, #f0da94 100%)",
    sideGradient:
      "linear-gradient(180deg, #9d772e 0%, #dfc070 18%, #b38a3b 50%, #dfbe6c 84%, #876321 100%)",
    topGradient: "linear-gradient(90deg, #a67f35 0%, #e7ca7e 50%, #9b742c 100%)",
    bottomGradient: "linear-gradient(90deg, #74551b 0%, #a98137 50%, #684b16 100%)",
    backBorder: "#b89040",
    backBody: "linear-gradient(155deg, #1b1e25 0%, #101318 55%, #191c23 100%)",
    accentHex: "#e2bf6b",
    miterHex: "rgba(58, 40, 10, 0.55)",
    textHex: "#f5df9c",
  },
  silver: {
    label: "Brushed Silver",
    bezelGradient: "linear-gradient(135deg, #eef2f6 0%, #9aa4b2 50%, #f5f7fa 100%)",
    sideGradient:
      "linear-gradient(180deg, #8792a1 0%, #e1e6ed 18%, #9fa9b8 50%, #dde2ea 84%, #717b8a 100%)",
    topGradient: "linear-gradient(90deg, #96a0ae 0%, #eef2f7 50%, #8b95a4 100%)",
    bottomGradient: "linear-gradient(90deg, #656e7b 0%, #8f99a8 50%, #5b6470 100%)",
    backBorder: "#a8b2bf",
    backBody: "linear-gradient(155deg, #212630 0%, #141820 55%, #1d222b 100%)",
    accentHex: "#dbe3ec",
    miterHex: "rgba(38, 46, 58, 0.55)",
    textHex: "#e6ecf3",
  },
  black: {
    label: "Matte Obsidian",
    bezelGradient: "linear-gradient(135deg, #323640 0%, #16181e 50%, #3a3f4a 100%)",
    sideGradient:
      "linear-gradient(180deg, #191c22 0%, #383d48 16%, #1c1f26 52%, #333843 84%, #111317 100%)",
    topGradient: "linear-gradient(90deg, #1e2128 0%, #3a3f4b 50%, #181a20 100%)",
    bottomGradient: "linear-gradient(90deg, #101216 0%, #242830 50%, #0d0f13 100%)",
    backBorder: "#2d323c",
    backBody: "linear-gradient(155deg, #16181e 0%, #0c0e12 58%, #14161c 100%)",
    accentHex: "#8c96a8",
    miterHex: "rgba(0, 0, 0, 0.72)",
    textHex: "#cbd5e1",
  },
  wood: {
    label: "Teak Wood",
    bezelGradient: "linear-gradient(135deg, #8e5f3c 0%, #52321b 50%, #9b6a44 100%)",
    sideGradient:
      "linear-gradient(180deg, #4b2d18 0%, #855736 18%, #5b371e 50%, #7d5030 84%, #3d2311 100%)",
    topGradient: "linear-gradient(90deg, #56341d 0%, #8e5f3d 50%, #4d2e19 100%)",
    bottomGradient: "linear-gradient(90deg, #3a2111 0%, #633d23 50%, #321b0d 100%)",
    backBorder: "#6c4327",
    backBody: "linear-gradient(155deg, #211915 0%, #14100d 55%, #1d1511 100%)",
    accentHex: "#d39e72",
    miterHex: "rgba(28, 14, 5, 0.62)",
    textHex: "#ebd0b8",
  },
  natural_wood: {
    label: "Natural Wood",
    bezelGradient: "linear-gradient(135deg, #e7c797, #cb9e6a 50%, #f6dcb3)",
    sideGradient: "linear-gradient(180deg, #94653c, #cb9e6a 48%, #94653c)",
    topGradient: "linear-gradient(90deg, #cb9e6a, #e7c797, #cb9e6a)",
    bottomGradient: "linear-gradient(90deg, #795332, #a47448, #795332)",
    backBorder: "#a47448",
    backBody: "linear-gradient(155deg, #302419, #18110c)",
    accentHex: "#e7c797",
    miterHex: "rgba(62, 39, 20, 0.55)",
    textHex: "#f6dcb3",
  },
  black_walnut: {
    label: "Black Walnut",
    bezelGradient: "linear-gradient(135deg, #6d4d3c, #483126 50%, #84604d)",
    sideGradient: "linear-gradient(180deg, #261a17, #6d4d3c 48%, #261a17)",
    topGradient: "linear-gradient(90deg, #483126, #6d4d3c, #483126)",
    bottomGradient: "linear-gradient(90deg, #261a17, #483126, #261a17)",
    backBorder: "#483126",
    backBody: "linear-gradient(155deg, #241914, #120d0b)",
    accentHex: "#84604d",
    miterHex: "rgba(22, 12, 8, 0.68)",
    textHex: "#e2bd9f",
  },
};

const ASPECT_RATIO_NUMERIC: Record<AspectRatio, [number, number]> = {
  "9:16": [9, 16],
  "16:9": [16, 9],
  "1:1": [1, 1],
  "4:5": [4, 5],
};

function normalizeYaw(deg: number): number {
  const m = ((deg % 360) + 360) % 360;
  return m > 180 ? m - 360 : m;
}

function getActiveSideLabel(yawDeg: number, pitchDeg: number): string {
  if (pitchDeg <= -52) return "Top Edge";
  if (pitchDeg >= 52) return "Bottom Base";
  const absYaw = Math.abs(normalizeYaw(yawDeg));
  if (absYaw <= 32) return "Front";
  if (absYaw >= 145) return "Back Side";
  if (normalizeYaw(yawDeg) < 0) return "Right Side (6cm)";
  return "Left Side (6cm)";
}

interface PresetView {
  id: string;
  label: string;
  yaw: number;
  pitch: number;
}

const PRESET_VIEWS: PresetView[] = [
  { id: "front", label: "Front", yaw: 0, pitch: 0 },
  { id: "quarter", label: "3/4", yaw: -32, pitch: 7 },
  { id: "left", label: "Left", yaw: 88, pitch: 3 },
  { id: "right", label: "Right", yaw: -88, pitch: 3 },
  { id: "back", label: "Back", yaw: 180, pitch: 0 },
  { id: "top", label: "Top", yaw: 0, pitch: -74 },
  { id: "bottom", label: "Bottom", yaw: 0, pitch: 74 },
];

export function SpaceFrame3DBoxViewer({
  frontImageUrl,
  frontVideoUrl,
  enclosureImageUrl,
  originalVideoUrl,
  videoPlacement,
  viewerIframeUrl,
  frameColor,
  aspectRatio,
  outputSize,
  filename,
  dimensionsLabel,
}: SpaceFrame3DBoxViewerProps) {
  const finish = FINISH_STYLES[frameColor] ?? FINISH_STYLES.gold;
  const [ratioW, ratioH] = ASPECT_RATIO_NUMERIC[aspectRatio] ?? [9, 16];

  const [subMode, setSubMode] = useState<"box3d" | "turntable">("box3d");
  const [expanded, setExpanded] = useState(false);
  const [yaw, setYaw] = useState<number>(-28);
  const [pitch, setPitch] = useState<number>(6);
  const [zoom, setZoom] = useState<number>(1);
  const [autoSpin, setAutoSpin] = useState<boolean>(true);
  const [dragging, setDragging] = useState<boolean>(false);

  const cardStageRef = useRef<HTMLDivElement | null>(null);
  const modalStageRef = useRef<HTMLDivElement | null>(null);
  const [cardSize, setCardSize] = useState<{ w: number; h: number }>({ w: 300, h: 220 });
  const [modalSize, setModalSize] = useState<{ w: number; h: number }>({ w: 680, h: 540 });
  const dragStartRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);
  const targetRef = useRef<{ yaw: number; pitch: number } | null>(null);
  const angleRef = useRef<{ yaw: number; pitch: number }>({ yaw: -28, pitch: 6 });
  angleRef.current = { yaw, pitch };

  useEffect(() => {
    const observe = (
      el: HTMLDivElement | null,
      setter: (s: { w: number; h: number }) => void,
    ) => {
      if (!el) return () => {};
      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const cr = entry.contentRect;
          if (cr.width > 40 && cr.height > 40) {
            setter({ w: cr.width, h: cr.height });
          }
        }
      });
      ro.observe(el);
      return () => ro.disconnect();
    };
    const cleanupCard = observe(cardStageRef.current, setCardSize);
    const cleanupModal = observe(modalStageRef.current, setModalSize);
    return () => {
      cleanupCard();
      cleanupModal();
    };
  }, [expanded, subMode]);

  useEffect(() => {
    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - lastTs) / 1000);
      lastTs = now;

      if (targetRef.current) {
        const tgt = targetRef.current;
        const cur = angleRef.current;
        const dy = tgt.yaw - cur.yaw;
        const dp = tgt.pitch - cur.pitch;
        const doneY = Math.abs(dy) < 0.35;
        const doneP = Math.abs(dp) < 0.35;
        const nextY = doneY ? tgt.yaw : cur.yaw + dy * Math.min(1, dt * 11);
        const nextP = doneP ? tgt.pitch : cur.pitch + dp * Math.min(1, dt * 11);
        setYaw(nextY);
        setPitch(nextP);
        if (doneY && doneP) {
          targetRef.current = null;
        }
      } else if (autoSpin && !dragging) {
        setYaw((prev) => prev + dt * 32);
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [autoSpin, dragging]);

  const jumpTo = (preset: PresetView) => {
    setAutoSpin(false);
    // Pick nearest equivalent target yaw so spin takes shortest path
    const curNorm = normalizeYaw(yaw);
    const delta = normalizeYaw(preset.yaw - curNorm);
    targetRef.current = { yaw: yaw + delta, pitch: preset.pitch };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (subMode !== "box3d") return;
    e.currentTarget.setPointerCapture(e.pointerId);
    targetRef.current = null;
    setAutoSpin(false);
    setDragging(true);
    dragStartRef.current = { x: e.clientX, y: e.clientY, yaw, pitch };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging || !dragStartRef.current) return;
    const dx = e.clientX - dragStartRef.current.x;
    const dy = e.clientY - dragStartRef.current.y;
    setYaw(dragStartRef.current.yaw + dx * 0.62);
    setPitch(Math.max(-85, Math.min(85, dragStartRef.current.pitch - dy * 0.48)));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    setDragging(false);
    dragStartRef.current = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // ignore if already released
    }
  };

  const renderViewerBody = (isModal: boolean) => {
    const activeSize = isModal ? modalSize : cardSize;
    const availW = activeSize.w * 0.68;
    const availH = activeSize.h * 0.72;
    const scaleFit = Math.min(availW / ratioW, availH / ratioH);
    const boxW = Math.max(72, Math.round(ratioW * scaleFit * zoom));
    const boxH = Math.max(72, Math.round(ratioH * scaleFit * zoom));
    // Physical 6cm chassis profile thickness scaled to frame geometry
    const boxD = Math.max(24, Math.min(82, Math.round(Math.min(boxW, boxH) * 0.27)));
    const halfW = boxW / 2;
    const halfH = boxH / 2;
    const halfD = boxD / 2;
    const sideLabel = getActiveSideLabel(yaw, pitch);
    const normYaw = Math.round(((yaw % 360) + 360) % 360);
    const roundedPitch = Math.round(pitch);

    const screwPositions = [
      { top: 7, left: 7 },
      { top: 7, right: 7 },
      { bottom: 7, left: 7 },
      { bottom: 7, right: 7 },
    ];

    return (
      <div className="relative flex h-full w-full flex-col overflow-hidden bg-radial bg-slate-950 select-none">
        {/* Subtle studio radial ambient glow */}
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "radial-gradient(circle at 50% 45%, rgba(212,168,83,0.10) 0%, rgba(15,23,42,0.55) 55%, rgba(2,6,23,0.96) 100%)",
          }}
        />

        {/* Top-left HUD badge */}
        <div
          className={`pointer-events-none absolute left-2 z-20 flex flex-wrap items-center gap-1.5 ${
            isModal ? "top-2" : "top-8"
          }`}
        >
          <span className="rounded border border-slate-700/80 bg-slate-950/85 px-1.5 py-0.5 text-[10px] font-medium text-amber-300 backdrop-blur-sm">
            {sideLabel}
          </span>
          <span className="rounded border border-slate-800 bg-slate-950/75 px-1.5 py-0.5 font-mono text-[9px] text-slate-300">
            {normYaw}° · {roundedPitch >= 0 ? `+${roundedPitch}°` : `${roundedPitch}°`}
          </span>
          {viewerIframeUrl && (
            <div className="pointer-events-auto ml-1 flex overflow-hidden rounded border border-slate-700 bg-slate-950/90 text-[9px]">
              <button
                type="button"
                onClick={() => setSubMode("box3d")}
                className={`px-1.5 py-0.5 font-medium ${
                  subMode === "box3d" ? "bg-amber-500 text-slate-950" : "text-slate-300"
                }`}
              >
                3D Box
              </button>
              <button
                type="button"
                onClick={() => setSubMode("turntable")}
                className={`px-1.5 py-0.5 font-medium ${
                  subMode === "turntable" ? "bg-amber-500 text-slate-950" : "text-slate-300"
                }`}
              >
                Product Spin
              </button>
            </div>
          )}
        </div>

        {/* Interactive Stage */}
        {subMode === "turntable" && viewerIframeUrl ? (
          <iframe
            src={viewerIframeUrl}
            title={`360 Interactive Viewer - ${filename}`}
            className="relative z-10 h-full w-full border-0"
          />
        ) : (
          <div
            ref={isModal ? modalStageRef : cardStageRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onWheel={(e) => {
              e.preventDefault();
              setZoom((z) => Math.max(0.7, Math.min(1.45, z - e.deltaY * 0.0012)));
            }}
            className={`relative z-10 flex flex-1 items-center justify-center touch-none ${
              isModal ? "" : "pt-5"
            } ${dragging ? "cursor-grabbing" : "cursor-grab"}`}
            style={{ perspective: isModal ? "1400px" : "950px" }}
          >
            {/* Floor shadow beneath spinning 3D box */}
            <div
              className="pointer-events-none absolute rounded-full blur-md"
              style={{
                width: `${Math.round(boxW * 0.92)}px`,
                height: "14px",
                bottom: isModal ? "11%" : "13%",
                background: "rgba(0,0,0,0.65)",
                transform: `scaleX(${(0.72 + 0.28 * Math.abs(Math.cos((yaw * Math.PI) / 180))).toFixed(2)})`,
              }}
            />

            {/* True 6-sided 3D Rectangular Box Prism */}
            <div
              style={{
                width: `${boxW}px`,
                height: `${boxH}px`,
                position: "relative",
                transformStyle: "preserve-3d",
                transform: `rotateX(${pitch}deg) rotateY(${yaw}deg)`,
                willChange: "transform",
              }}
            >
              {/* 1. FRONT FACE (+Z) */}
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  top: 0,
                  width: `${boxW}px`,
                  height: `${boxH}px`,
                  transform: `rotateY(0deg) translateZ(${halfD}px)`,
                  backfaceVisibility: "hidden",
                  background: finish.bezelGradient,
                  boxShadow: "inset 0 0 0 1px rgba(255,255,255,0.22)",
                  overflow: "hidden",
                }}
              >
                {enclosureImageUrl && originalVideoUrl && videoPlacement ? (
                  <SpaceFrameLiveVideoStage
                    enclosureUrl={enclosureImageUrl}
                    originalUrl={originalVideoUrl}
                    placement={videoPlacement}
                    interactive={false}
                  />
                ) : frontVideoUrl ? (
                  <video
                    src={frontVideoUrl}
                    autoPlay
                    loop
                    muted
                    playsInline
                    className="pointer-events-none h-full w-full object-fill"
                  />
                ) : frontImageUrl ? (
                  <img
                    src={frontImageUrl}
                    alt={`${filename} front`}
                    draggable={false}
                    className="pointer-events-none h-full w-full object-fill"
                  />
                ) : null}
                {/* Subtle front specular sheen that tracks viewing angle */}
                <div
                  className="pointer-events-none absolute inset-0"
                  style={{
                    background: `linear-gradient(${Math.round(115 + yaw * 0.35)}deg, rgba(255,255,255,0.12) 0%, rgba(255,255,255,0.0) 42%, rgba(0,0,0,0.08) 100%)`,
                  }}
                />
              </div>

              {/* 2. BACK SIDE (-Z, rotated 180°) */}
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  top: 0,
                  width: `${boxW}px`,
                  height: `${boxH}px`,
                  transform: `rotateY(180deg) translateZ(${halfD}px)`,
                  backfaceVisibility: "hidden",
                  background: finish.backBody,
                  border: `${Math.max(4, Math.round(Math.min(boxW, boxH) * 0.036))}px solid ${finish.backBorder}`,
                  boxShadow: "inset 0 0 18px rgba(0,0,0,0.85)",
                }}
                className={`flex flex-col justify-between ${isModal ? "p-3" : "p-1.5"}`}
              >
                {/* 4 corner brushed torx fasteners */}
                {screwPositions.map((pos, idx) => (
                  <span
                    key={idx}
                    style={pos}
                    className="pointer-events-none absolute flex h-2 w-2 items-center justify-center rounded-full border border-slate-500/70 bg-slate-700/80 shadow-inner"
                  >
                    <span className="h-[1px] w-1 bg-slate-950/90" />
                  </span>
                ))}

                {/* Top Wall-Mount Keyhole Brackets + Top Vents */}
                <div className="mt-1 flex flex-col items-center gap-1.5 px-1.5">
                  <div className="flex w-full items-center justify-between px-1">
                    {[0, 1].map((side) => (
                      <div
                        key={side}
                        className="flex flex-col items-center rounded border border-slate-600/60 bg-slate-900/90 px-1 py-0.5"
                      >
                        <div className="h-1.5 w-1.5 rounded-full bg-slate-950 ring-1 ring-slate-500/70" />
                        <div className="h-1.5 w-[3px] rounded-b bg-slate-950" />
                      </div>
                    ))}
                  </div>
                  {/* Cooling Louver Slots */}
                  <div className="flex w-4/5 flex-col gap-[2px] opacity-65">
                    {[0, 1, 2].map((r) => (
                      <div key={r} className="h-[2px] w-full rounded-full bg-slate-950 ring-1 ring-slate-700/40" />
                    ))}
                  </div>
                </div>

                {/* Center VESA Mounting Boss + Rear Spec Plate */}
                <div
                  className={`relative mx-auto flex w-[86%] flex-col items-center justify-center rounded border border-slate-700/80 bg-slate-900/85 text-center shadow-inner ${
                    isModal ? "px-3 py-3" : "px-1 py-1"
                  }`}
                >
                  {/* VESA 4-bolt threaded corner nuts */}
                  <div
                    className={`grid grid-cols-2 opacity-80 ${
                      isModal ? "mb-2.5 gap-x-14 gap-y-2.5" : "mb-1 gap-x-6 gap-y-1"
                    }`}
                  >
                    {[0, 1, 2, 3].map((v) => (
                      <span
                        key={v}
                        className="h-1.5 w-1.5 rounded-full border border-amber-400/50 bg-slate-950"
                      />
                    ))}
                  </div>
                  <p
                    className={`font-bold uppercase ${
                      isModal ? "text-[11px] tracking-[0.2em]" : "text-[6.5px] tracking-[0.12em]"
                    }`}
                    style={{ color: finish.textHex }}
                  >
                    SPACEFRAME
                  </p>
                  <p
                    className={`mt-0.5 font-medium tracking-wider text-slate-300 uppercase ${
                      isModal ? "text-[9px]" : "text-[5px]"
                    }`}
                  >
                    3D Space Screen · 6cm
                  </p>
                  {isModal && (
                    <div className="mt-1.5 flex flex-wrap items-center justify-center gap-1 text-[8px] text-slate-400">
                      <span className="rounded bg-slate-800 px-1.5 py-0.5">{finish.label}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5">{aspectRatio}</span>
                      <span className="rounded bg-slate-800 px-1.5 py-0.5">
                        {dimensionsLabel || outputSize}
                      </span>
                    </div>
                  )}
                </div>

                {/* Bottom Recessed Power & Signal I/O Bay */}
                <div className="mb-0.5 flex flex-col items-center gap-1 px-1">
                  <div className="flex w-4/5 flex-col gap-[2px] opacity-60">
                    {[0, 1].map((r) => (
                      <div key={r} className="h-[2px] w-full rounded-full bg-slate-950 ring-1 ring-slate-700/40" />
                    ))}
                  </div>
                  <div
                    className={`flex w-[86%] items-center justify-around rounded border border-slate-700/80 bg-slate-950/90 ${
                      isModal ? "px-2.5 py-1.5" : "px-1 py-0.5"
                    }`}
                  >
                    <div className="flex flex-col items-center gap-[2px]">
                      <span className="h-2 w-2 rounded-full border border-slate-500 bg-black" />
                      {isModal && <span className="whitespace-nowrap text-[6.5px] text-slate-400">DC 12V</span>}
                    </div>
                    <div className="flex flex-col items-center gap-[2px]">
                      <span className="h-1.5 w-3 rounded-[2px] border border-slate-500 bg-black" />
                      {isModal && <span className="whitespace-nowrap text-[6.5px] text-slate-400">HDMI</span>}
                    </div>
                    <div className="flex flex-col items-center gap-[2px]">
                      <span className="h-1.5 w-2.5 rounded-[1px] border border-slate-500 bg-black" />
                      {isModal && <span className="whitespace-nowrap text-[6.5px] text-slate-400">USB</span>}
                    </div>
                    <div className="flex flex-col items-center gap-[2px]">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_4px_#34d399]" />
                      {isModal && <span className="whitespace-nowrap text-[6.5px] text-slate-400">PWR</span>}
                    </div>
                  </div>
                </div>
              </div>

              {/* 3. RIGHT EXTERIOR SIDE (+X at x = +W/2, thickness = boxD) */}
              <div
                style={{
                  position: "absolute",
                  left: `${(boxW - boxD) / 2}px`,
                  top: 0,
                  width: `${boxD}px`,
                  height: `${boxH}px`,
                  transform: `rotateY(90deg) translateZ(${halfW}px)`,
                  backfaceVisibility: "hidden",
                  background: finish.sideGradient,
                  boxShadow: "inset 0 0 0 1px rgba(0,0,0,0.35), inset 2px 0 8px rgba(0,0,0,0.28)",
                }}
                className="flex flex-col items-center justify-between py-3"
              >
                {/* Top/Bottom miter joint seams */}
                <div
                  className="h-[1px] w-full"
                  style={{ backgroundColor: finish.miterHex }}
                />
                {/* Rear edge step line showing brushed bezel → rear enclosure seam */}
                <div className="pointer-events-none absolute inset-y-0 right-[22%] w-[1px] bg-black/35" />
                {/* Side vents + flush bracket indicator + 6cm thickness */}
                <div className="flex flex-col items-center gap-2">
                  <div className="flex flex-col gap-1 opacity-55">
                    {[0, 1, 2, 3].map((v) => (
                      <span key={v} className="h-2.5 w-[3px] rounded-full bg-black/65" />
                    ))}
                  </div>
                  <span
                    className="text-[7px] font-bold tracking-widest uppercase opacity-80"
                    style={{
                      writingMode: "vertical-rl",
                      color: finish.miterHex === "rgba(0, 0, 0, 0.72)" ? "#e2e8f0" : "#1e1b18",
                    }}
                  >
                    6CM
                  </span>
                  <span className="h-2 w-2 rounded-full border border-black/50 bg-emerald-400/90 shadow-[0_0_4px_rgba(52,211,153,0.7)]" />
                </div>
                <div
                  className="h-[1px] w-full"
                  style={{ backgroundColor: finish.miterHex }}
                />
              </div>

              {/* 4. LEFT EXTERIOR SIDE (-X at x = -W/2, thickness = boxD) */}
              <div
                style={{
                  position: "absolute",
                  left: `${(boxW - boxD) / 2}px`,
                  top: 0,
                  width: `${boxD}px`,
                  height: `${boxH}px`,
                  transform: `rotateY(-90deg) translateZ(${halfW}px)`,
                  backfaceVisibility: "hidden",
                  background: finish.sideGradient,
                  boxShadow: "inset 0 0 0 1px rgba(0,0,0,0.35), inset -2px 0 8px rgba(0,0,0,0.28)",
                }}
                className="flex flex-col items-center justify-between py-3"
              >
                <div className="h-[1px] w-full" style={{ backgroundColor: finish.miterHex }} />
                <div className="pointer-events-none absolute inset-y-0 left-[22%] w-[1px] bg-black/35" />
                <div className="flex flex-col items-center gap-2">
                  <div className="flex flex-col gap-1 opacity-55">
                    {[0, 1, 2, 3].map((v) => (
                      <span key={v} className="h-2.5 w-[3px] rounded-full bg-black/65" />
                    ))}
                  </div>
                  <span
                    className="text-[7px] font-bold tracking-widest uppercase opacity-80"
                    style={{
                      writingMode: "vertical-rl",
                      color: finish.miterHex === "rgba(0, 0, 0, 0.72)" ? "#e2e8f0" : "#1e1b18",
                    }}
                  >
                    SPACEFRAME
                  </span>
                </div>
                <div className="h-[1px] w-full" style={{ backgroundColor: finish.miterHex }} />
              </div>

              {/* 5. TOP EXTERIOR WALL (-Y at y = -H/2, thickness = boxD) */}
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  top: `${(boxH - boxD) / 2}px`,
                  width: `${boxW}px`,
                  height: `${boxD}px`,
                  transform: `rotateX(90deg) translateZ(${halfH}px)`,
                  backfaceVisibility: "hidden",
                  background: finish.topGradient,
                  boxShadow: "inset 0 0 0 1px rgba(0,0,0,0.35)",
                }}
                className="flex items-center justify-between px-3"
              >
                <span className="h-1.5 w-3 rounded-sm bg-black/45" />
                <div className="flex gap-1 opacity-55">
                  {[0, 1, 2, 3, 4].map((v) => (
                    <span key={v} className="h-[3px] w-2.5 rounded-full bg-black/65" />
                  ))}
                </div>
                <span className="h-1.5 w-3 rounded-sm bg-black/45" />
              </div>

              {/* 6. BOTTOM EXTERIOR BASE (+Y at y = +H/2, thickness = boxD) */}
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  top: `${(boxH - boxD) / 2}px`,
                  width: `${boxW}px`,
                  height: `${boxD}px`,
                  transform: `rotateX(-90deg) translateZ(${halfH}px)`,
                  backfaceVisibility: "hidden",
                  background: finish.bottomGradient,
                  boxShadow: "inset 0 0 0 1px rgba(0,0,0,0.45)",
                }}
                className="flex items-center justify-between px-4"
              >
                {/* Left & Right anti-slip base pads + center cable port */}
                <span className="h-2.5 w-4 rounded-sm border border-white/10 bg-slate-950/90" />
                <span className="h-2 w-5 rounded-full border border-white/15 bg-black/80" />
                <span className="h-2.5 w-4 rounded-sm border border-white/10 bg-slate-950/90" />
              </div>
            </div>
          </div>
        )}

        {/* Bottom 360° Quick Side Controls & Auto-Spin */}
        {subMode === "box3d" && (
          <div className="relative z-20 flex flex-wrap items-center justify-between gap-1 border-t border-slate-800/80 bg-slate-950/90 px-2 py-1 backdrop-blur-sm">
            <div className="flex flex-wrap items-center gap-1">
              {PRESET_VIEWS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => jumpTo(p)}
                  className="rounded border border-slate-700/90 bg-slate-900 px-1.5 py-[2px] text-[9px] font-medium text-slate-200 transition hover:border-amber-400 hover:text-amber-300"
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setAutoSpin((s) => !s)}
                title={autoSpin ? "Pause 360° spin" : "Start 360° spin"}
                className={`inline-flex items-center gap-1 rounded px-1.5 py-[2px] text-[9px] font-semibold ${
                  autoSpin
                    ? "bg-amber-500 text-slate-950"
                    : "border border-slate-700 bg-slate-900 text-slate-200"
                }`}
              >
                {autoSpin ? <Pause className="h-2.5 w-2.5" /> : <Play className="h-2.5 w-2.5" />}
                360°
              </button>
              <button
                type="button"
                onClick={() => {
                  targetRef.current = null;
                  setZoom(1);
                  setAutoSpin(false);
                  setYaw(-28);
                  setPitch(6);
                }}
                title="Reset angle"
                className="rounded border border-slate-700 bg-slate-900 p-[3px] text-slate-300 hover:border-amber-400 hover:text-amber-300"
              >
                <RotateCcw className="h-2.5 w-2.5" />
              </button>
              <button
                type="button"
                onClick={() => setExpanded((ex) => !ex)}
                title={expanded ? "Close fullscreen 3D box view" : "Expand 3D box view"}
                className="rounded border border-slate-700 bg-slate-900 p-[3px] text-slate-300 hover:border-amber-400 hover:text-amber-300"
              >
                {expanded ? (
                  <Minimize2 className="h-2.5 w-2.5" />
                ) : (
                  <Maximize2 className="h-2.5 w-2.5" />
                )}
              </button>
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      <div className="h-full w-full">{renderViewerBody(false)}</div>

      {expanded && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/90 p-4 backdrop-blur-md"
          onClick={(e) => {
            if (e.target === e.currentTarget) setExpanded(false);
          }}
        >
          <div className="flex h-[82vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-950 shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5">
              <div className="flex items-center gap-2">
                <RotateCw className="h-4 w-4 text-amber-400" />
                <span className="text-xs font-semibold text-slate-100">
                  360° 3D Box Showcase — All Sides ({filename})
                </span>
              </div>
              <button
                type="button"
                onClick={() => setExpanded(false)}
                className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-200 hover:border-amber-400"
              >
                Close
              </button>
            </div>
            <div className="min-h-0 flex-1">
              {renderViewerBody(true)}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
