
# SpaceFrame Studio

Production-ready SaaS application that transforms standard product photos (1 to 50 per batch) into:
1. **Hybrid SpaceFrame** — deterministic 3D shadow-box depth-illusion renders with pixel-exact logos/text.
2. **AI Premium SpaceFrame** — generative OpenAI `gpt-image-1` / Google Gemini edits guarded by SSIM logo/text integrity checks.
3. **Campaign Creative** — themed multi-layer advertising creatives with code-rendered Unicode/Devanagari/RTL typography, procedural/AI effects, **video wall splitting (1x1 to 3x3 with bezel gap compensation)**, **10s animated MP4 loops (master + per-tile)**, and **3D-perspective lobby mockup previews**.

---

## Key Capabilities

- **Batch Upload & Validation**: Drag-and-drop up to 50 JPG/PNG/WEBP files (or up to 72 turntable photos / 150 MB turntable video in 360 mode) with magic-byte verification, Pillow integrity checks, filename sanitization, and IP rate limiting.
- **Screen Playback**: The default video mode fits the full clip inside the display, keeps the original artwork and soundtrack, and adds depth around the screen edges. Use **Transparent 3D Box** for isolated subjects, smoke, particles, and highlights. That mode also exports a source-aligned transparent WebM with audio when present.
- **Replace Black**: Choose a box background color for footage shot or rendered against a plain black or near-black backdrop. The TV MP4 retains the motion and source audio inside the colored 3D chamber.
- **Automatic video setup**: New Studio uploads default to Auto. Each clip is inspected across its timeline. Studio keeps the original background of finished footage and chooses a contrasting box color and motion-aware framing for isolated subjects on a plain black backdrop.
- **Lossless RGB MOV**: In Transparent 3D Box mode, enable the optional MOV export to keep the cutout’s native-resolution RGB and alpha values during encoding. Fully opaque pixels use the source RGB. The MOV is larger than the playback WebM.
- **Auto · Preserve Ad**: Places finished ads in a SpaceFrame in one encode pass, keeping every shot, the source framing, on-screen text, and audio. Solid black backdrops route to transparent processing automatically.
- **Cutout Cleanup**: `rembg` segmentation with alpha thresholding, largest connected-component isolation (removes floor reflections and bottom streaks), 1–2 px edge feathering, and halo defringing while leaving interior opaque pixels untouched.
- **Product-Aware Backgrounds (`POST /analyze/color`)**:
  - LAB-space `k=5` k-means analysis (ignoring edge pixels and specular highlights) detecting `dominant_color`, `secondary_color`, luminance, saturation, and `is_neutral`.
  - Strategies: `monochrome_deep`, `analogous`, `complementary`, `triadic_soft`, `auto`, plus neutral-product category accents (perfume -> deep burgundy, watch -> navy, tech -> cyber blue, food -> warm orange) — never plain white by default.
  - Enforces **CIEDE2000 ΔE >= 25** product-vs-background contrast and **WCAG >= 4.5:1** text contrast, with radial glow + dark vignette + accent rim light on product edges.
  - Batch consistency toggle: lock one brand palette across the batch or auto-adapt per product.
- **Hybrid Mode (Default — 62% scale, 70% shadow)**: Procedural one-point perspective 3D niche (`gold`, `black` Matte Black, `silver`, `wood`) rendered with the product-aware gradient palette, ceiling LED spotlight, elliptical floor shadow, floor reflection, and optional caption.
- **360° Auto-Rotating Product (`mode=rotate360`)**:
  - **Turntable Mode (Pixel-Exact)**: Video (`10–30s`) or `24–72` photos -> temporal-consistent `rembg` cutout per frame, centering & scale/exposure normalization, 360° loop-closure trimming, seamless `6–10s` `30fps` H.264 MP4 (product pixels never redrawn).
  - **Quick 3D Beta (Single Photo)**: Swappable `ImageTo3DProvider` (`local_revolve`, `meshy`, `triposr`, `sf3d`, `hunyuan3d`) outputting SHA-256 cached `.glb` + headless turntable render + front-view SSIM check + beta warning.
  - **Export Targets**: Loop MP4, WebM, Spritesheet PNG + JSON, self-contained HTML5 interactive drag-to-rotate viewer, GLB, and bezel-compensated video-wall per-tile MP4s.
- **Campaign Creative Mode**:
  - **10 Shipped JSON Themes** in [themes/](file:///Users/manishkumar/Desktop/rea/themes) (`Blue-Luxury Watch`, `Red-Perfume`, `Orange-Audio`, `Purple-Jewellery`, `Black-Automotive`, `Green-Nature`, `White-Fashion`, `Cyber Blue-Tech`, `Gold-Real Estate`, `Pink-Cosmetics`), plus **k-means dominant-color theme suggestion** and UI theme duplication/editing.
  - **4-Layer Deterministic Pipeline**: procedural gradient + vignette + noise; procedural looping effects (`silk_smoke`, `water_splash`, `particles`, `light_rays`, `bokeh`, `grid_glow`, `none`) or cached AI background plates; untouched product cutout with accent rim light & shadow; code-rendered typography using bundled **Noto Sans / Noto Serif / Noto Sans Mono / Noto Sans Devanagari / Noto Sans Arabic** fonts (with auto-fit, safe margins, RTL mirroring, and seam safe-zone checks).
  - **Optional AI Copywriting (`POST /copy/suggest`)**: 3 headline/subtext/CTA options via Anthropic Claude API (or editable starter templates without an API key).
  - **Video Wall Splitting**: `1x1`, `2x1`, `1x2`, `2x2`, `3x3` tiles with pixel/mm bezel gap compensation, bezel overlay preview, seam-crossing warnings, and synchronized per-tile 10s H.264 MP4 loops.
  - **Lobby Mockup Preview (`POST /mockup`)**: Perspective-warped display preview across 3 scenes (`luxury_mall_atrium`, `modern_corporate_lobby`, `flagship_retail_store`) clearly watermarked as preview-only.
- **Broadcast-Grade H.264 Video Pipeline (`libx264` + `ffprobe` Validator)**:
  - **Native Resolution Rendering**: Renders directly at final output dimensions (`1080p`, `4K`, or exact bezel-compensated `2x2` / `3x3` multi-screen master dimensions) without premature downscaling or double resizing.
  - **Quality Presets & Signage Compatibility**: `preview` (`720p`, CRF `24`, `fast`), `standard` (Native, CRF `18`, `medium`, High L4.2/5.1), `high` (Native/4K, CRF `16`, `slow`, High L4.2/5.1), plus `video_compatibility_mode` (`Main` L4.0, `<=30 fps`) and automatic fallback for older Android ExoPlayer / signage players. Live bitrate/time estimator at `GET /jobs/estimate-video`.
  - **Sub-Pixel Motion & Anti-Banding**: 2x supersampled premultiplied-alpha product & text layers transformed in a single floating-point `cv2.warpAffine` pass (zero integer-rounding jitter or dark fringes), plus float32 TPDF gradient dithering (`yuv420p`-safe).
  - **Streaming Pipe Reliability & Quality Gates**: Streams lossless `rgb24` frames frame-by-frame to `ffmpeg` stdin (O(1) memory footprint), captures stderr without deadlock, enforces timeouts/retries & temp cleanup, validates every MP4 & tile with `ffprobe`, and checks master-vs-decoded SSIM (`>= 0.97` at 1080p) and loop closure.

---

## Quick Start (Docker Compose — Recommended)

1. Copy environment variables (optional unless using AI Premium, AI Plates, or Claude Copywriting):
   ```bash
   cp .env.example .env
   ```
2. Build and launch all services (`frontend`, `backend`, `worker`, `postgres`, `redis`):
   ```bash
   docker compose up --build
   ```
3. Open **SpaceFrame Studio** at [http://localhost:3000](http://localhost:3000) and API docs at [http://localhost:8000/docs](http://localhost:8000/docs).

---

## Local Development (Without Docker)

### 1. Backend (FastAPI + Python)
Requires Python 3.11+ and `ffmpeg` installed on `PATH`.

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit & API tests
pytest

# Start API server (uses SQLite + in-process BackgroundTasks when CELERY_ENABLED=false)
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (Next.js + Tailwind)
```bash
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

---

## Known Limitations & Next Steps

- **Complex Text Shaping on macOS**: Full HarfBuzz/FriBidi shaping (`ImageFont.Layout.RAQM`) requires `libraqm` installed natively on the host; [backend/Dockerfile](file:///Users/manishkumar/Desktop/rea/backend/Dockerfile) installs `libraqm0`, `libharfbuzz0b`, and `libfribidi0` out of the box for Linux/Docker deployments.
- **First-Run `rembg` Weights**: The first job on a fresh container downloads `isnet-general-use.onnx` (~179 MB) into the `rembg_models` volume.
- **Next Steps for Multi-Screen Digital Signage Rollout**:
  1. **Android Kiosk Player App (Per-Tile Playback)**: Lightweight Kotlin + Media3/ExoPlayer app running on each Android signage box behind a 2x2 or 3x3 wall, pulling its assigned `tile_r{row}_c{col}.mp4` from the ZIP/API and caching locally for offline loop playback.
  2. **Multi-Screen Frame Sync**: NTP / PTP clock-locked playback start timestamps (`play_at_epoch_ms`) or local LAN leader-follower sync packets so floating product animations and drifting smoke stay frame-accurate across bezels.
  3. **Fleet CMS & Daypart Scheduling**: Device pairing codes, online/offline telemetry, remote orientation/bezel calibration profiles, and scheduled playlists (e.g., morning/evening campaigns pushed directly from SpaceFrame Studio jobs).
