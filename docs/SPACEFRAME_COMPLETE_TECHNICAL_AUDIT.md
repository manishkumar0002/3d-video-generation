# SpaceFrame Studio — Complete Technical Audit & Reverse Engineering Report

> **Audit Scope & Method:** Read-only source-code reverse engineering of `/Users/manishkumar/Desktop/rea` conducted on 2026-12-08. Every file path, symbol name, configuration limit, and discrepancy below was directly observed in the current repository on disk. No source files were modified and no benchmark workloads were executed during this audit.

---

## 1. Executive Summary

SpaceFrame Studio is a full-stack SaaS application built with **Next.js 15 / React 19 / TypeScript** on the frontend and **FastAPI / SQLAlchemy / Celery / OpenCV / Pillow / rembg / FFmpeg** on the backend. It transforms uploaded product photos (`JPG`, `PNG`, `WEBP`) and product/turntable videos (`MP4`, `MOV`, `WEBM`) into 3D perspective shadow-box ("SpaceFrame") showcase creatives, multi-tile digital signage video walls (`1x1` to `3x3`), and 360° interactive turntable assets.

### Key Audit Findings
- **Active Rendering Architecture:** All production image and video exports currently execute on the **Python/OpenCV/Pillow/FFmpeg ("Legacy") CPU pipeline** (`compositor.py`, `video.py`, `video_keyer.py`, `video_core.py`, `campaign_video.py`, `rotate_export.py`).
- **Three.js / WebGL Renderer Status:** Although `three` (`^0.187.0`) and `@types/three` (`^0.187.0`) are listed in `frontend/package.json`, **zero files in `frontend/src` import `three`**. There is no `Dockerfile.three-worker`, no `three_worker.py`, no `/three-prototype` route, and no headless Chromium/WebGL export worker in the current codebase. Interactive 3D box preview in the UI is implemented via **CSS 3D (`transform-style: preserve-3d`)** in `SpaceFrame3DBoxViewer.tsx` and **HTML5 2D Canvas** in `SpaceFrameLiveVideoStage.tsx`, while `.glb` turntable rendering in `backend/app/pipeline/glb_renderer.py` uses headless Blender (if configured) or a **Numba `@njit` CPU Z-buffered triangle rasterizer**.
- **Video Audio:** `video_keyer.py` and `video_core.py` extract video frames via `cv2.VideoCapture` and pipe raw `rgb24` frames to `ffmpeg` (`libx264`, `yuv420p`, `+faststart`). **Input audio streams are not extracted, preserved, or muxed.**
- **Critical Packaging/Config Gaps:**
  1. `backend/app/pipeline/glb_renderer.py` imports `from numba import njit`, but `numba` is **missing from `backend/requirements.txt`**.
  2. `docker-compose.yml` references `env_file: - .env.example`, which **does not exist** in the repository root.
  3. **Zero authentication/authorization** on API endpoints; job ownership is not enforced.
  4. **No storage TTL/cleanup policy** (`backend/data/storage/jobs/` has already accumulated `1.9 GB` locally).

---

## 2. Product Overview

- **Problem Solved:** Converts ordinary flat product photography or black-background/raw product clips into depth-illusion 3D shadow-box digital signage assets, social vertical ads (`9:16`, `4:5`, `1:1`, `16:9`), and synchronized multi-screen video walls while preserving product/logo pixel fidelity.
- **Intended Users:** Performance marketing teams, e-commerce creative studios, retail/DOOH (digital out-of-home) signage operators, and luxury/consumer brand designers.
- **Generated Outputs:**
  - Static composites: `PNG`, `JPG` (`1080p` / `4K`), optional `bezel_preview.png`, `mockup.png`, `enclosure.png`, `cutout.png`.
  - Video outputs: `H.264 MP4` (`libx264`, `yuv420p`, `+faststart`), `WebM` (in 360 mode), per-tile `MP4`/`PNG` crops (`1x1`..`3x3`), `spritesheet.png` + `spritesheet.json`, standalone `viewer.html`, and binary `model.glb`.
  - Batch archive: `spaceframe_<job>.zip`.
- **Rendering Modes (`RenderSettings.mode`):**
  1. `hybrid` (default): Deterministic cutout + procedural 3D SpaceFrame niche + LAB color-matched backdrop + optional floating MP4 or keyed video-in-box MP4.
  2. `ai_premium`: Runs `hybrid` first, then sends composite + cutout to OpenAI (`gpt-image-1`) or Gemini (`gemini-2.5-flash-image`), guarded by `compute_masked_ssim` (`AI_SSIM_WARNING_THRESHOLD`).
  3. `campaign`: 4-layer themed ad creative with 10 JSON themes (`themes/*.json`), Unicode/RTL/Devanagari typography (`app/assets/fonts`), optional AI background plate, `1x1`..`3x3` video-wall tiling, and lobby mockups.
  4. `rotate360`: Turntable video/multi-photo temporal cutout (`turntable`) or single-photo 3D mesh (`single_3d` -> `.glb` + `glb_renderer.py`).
- **Implementation Maturity:**
  - **Fully Implemented:** Batch upload & validation, `rembg` cutout + reflection suppression, `key_black_bg` / `original_in_box` / `ambient_cover` video modes, `hybrid` compositor, `campaign` 4-layer pipeline + 10 themes + video-wall splitting + lobby mockups, `rotate360` turntable + Numba GLB rasterizer, `libx264` + `ffprobe` validation + SSIM gating, SQLite/PostgreSQL persistence, Local/S3 storage backends, Celery/Redis + `BackgroundTasks` fallback.
  - **Partially Implemented:** `ai_premium` / `copy` / `plate` / `meshy` / `triposr` / `sf3d` / `hunyuan3d` cloud integrations (gracefully degrade or error if API keys/endpoints are unset), `S3StorageBackend` (implemented, unused in `docker-compose.yml`).
  - **Missing / Reverted vs. Historical Reference:** Headless Chromium + Three.js export worker (`three_v1`), `Dockerfile.three-worker`, `/three-prototype` route, audio muxing, user auth, and automated storage retention.

---

## 3. Complete Technology Stack

| Layer | Technology / Library | Source Reference |
|---|---|---|
| Frontend Framework | Next.js `15.1.6`, React `^19.0.0`, TypeScript `^5.7.2`, Tailwind CSS `^3.4.17`, `lucide-react` | `frontend/package.json` |
| Frontend 3D / Stage | CSS 3D (`preserve-3d`) + HTML5 2D Canvas (`three` `^0.187.0` in `package.json`, unused in `src/`) | `SpaceFrame3DBoxViewer.tsx`, `SpaceFrameLiveVideoStage.tsx` |
| Backend Web API | FastAPI `>=0.115.0`, Uvicorn `>=0.32.0`, Pydantic `>=2.9.0`, `pydantic-settings` | `backend/requirements.txt`, `backend/app/main.py` |
| Database / ORM | SQLAlchemy `>=2.0.35`, SQLite (dev: `spaceframe.db`, 584 KB) / PostgreSQL 16 (`psycopg[binary]`) | `backend/app/db/models.py`, `docker-compose.yml` |
| Task Queue | Celery `>=5.4.0` + Redis 7 (`celery_enabled=true`), or in-process `BackgroundTasks` + `ThreadPoolExecutor(max_workers=2)` | `backend/app/workers/tasks.py`, `celery_app.py` |
| Image / CV / ML | Pillow `>=11.0.0`, `opencv-python-headless >=4.10.0.84`, NumPy `>=1.26.4,<2.3.0`, `rembg[cpu] >=2.0.59` (`isnet-general-use.onnx`, 170 MB) | `backend/app/pipeline/cutout.py`, `backend/data/u2net/` |
| 3D / Rasterization | `numba` (`@njit` CPU rasterizer — **missing from `requirements.txt`**), optional headless `blender` | `backend/app/pipeline/glb_renderer.py` |
| Video / Encoding | System `ffmpeg` + `ffprobe` (`libx264`, `yuv420p`, `+faststart`, `libvpx-vp9` for WebM) | `backend/Dockerfile`, `backend/app/pipeline/video_core.py` |
| Object Storage | `LocalStorageBackend` (atomic `mkstemp` + `os.replace`) or `S3StorageBackend` (`boto3`) | `backend/app/storage/local.py`, `s3.py` |

---

## 4. Repository & Module Map

### Frontend (`frontend/src/`)
| File Path | Responsibility | Key Exports / Symbols | Callers |
|---|---|---|---|
| `app/page.tsx` | Main studio workspace, state management, polling (`1.2s`), preset/theme loading | `SpaceFrameStudioPage`, `DEFAULT_SETTINGS` | Next.js App Router |
| `lib/api.ts` | REST client for FastAPI (`/jobs`, `/presets`, `/themes`, `/analyze/color`, `/copy/suggest`) | `createJob`, `fetchJob`, `retryJob`, `apiAssetUrl` | `page.tsx`, panels |
| `types/studio.ts` | TypeScript contracts mirroring Pydantic schemas | `RenderSettings`, `BackgroundConfig`, `Job`, `JobItem` | All frontend components |
| `components/UploadDropzone.tsx` | Drag/drop validation (`<=15 MB` image, `<=150 MB` video, `<=50`/`72` files) | `UploadDropzone` | `page.tsx` |
| `components/SettingsPanel.tsx` | Mode, frame material, aspect ratio, `1080p`/`4K`, scale (`35%–100%` + Full Box), shadow, quality | `SettingsPanel`, `DEFAULT_BACKGROUND` | `page.tsx` |
| `components/BackgroundPanel.tsx` | `auto`/`strategy`/`manual` palette, effects, `video_display_mode`, `display_mount` | `BackgroundPanel` | `SettingsPanel.tsx` |
| `components/PreviewGrid.tsx` | Result cards, `Video`/`Master`/`360° Drag`/`Original` tabs, playback controls, downloads | `PreviewGrid`, `ItemCard` | `page.tsx` |
| `components/SpaceFrameLiveVideoStage.tsx` | Live 2D Canvas preview compositing enclosure + video + wall light spill + reflection | `SpaceFrameLiveVideoStage` | `PreviewGrid.tsx` |
| `components/SpaceFrame3DBoxViewer.tsx` | Interactive CSS 3D 6-face showcase box (`yaw`/`pitch` drag, presets, turntable iframe) | `SpaceFrame3DBoxViewer` | `PreviewGrid.tsx` |

### Backend (`backend/app/`)
| File Path | Responsibility | Key Exports / Symbols | Callers |
|---|---|---|---|
| `main.py` | FastAPI app initialization, CORS, router mounting, `/health`, DB/preset seeding | `app`, `lifespan`, `health_check` | Uvicorn |
| `api/jobs.py` | `POST /jobs`, `GET /jobs/estimate-video`, `GET /jobs/{id}`, `POST /jobs/{id}/retry`, `download`, `preview` | `create_job`, `download_job_output`, `preview_job_item` | Frontend `api.ts` |
| `api/deps.py` & `core/security.py` | Sliding-window IP rate limiter, magic-byte + Pillow/video validation, filename sanitization | `SlidingWindowRateLimiter`, `validate_image_upload`, `validate_video_upload` | `api/jobs.py`, `job_service.py` |
| `services/job_service.py` | Batch job staging, routing (`rotate360` / video / `campaign` / `hybrid` / `ai_premium`), ZIP builder | `create_batch_job`, `process_job_item`, `build_job_zip_bytes` | `api/jobs.py`, `workers/tasks.py` |
| `workers/tasks.py` & `celery_app.py` | Celery task (`max_retries=2`) or local `ThreadPoolExecutor(max_workers=2)` dispatch | `enqueue_job_items`, `process_job_item_task` | `api/jobs.py` |
| `templates/generator.py` & `specs.py` | Procedural 5-wall 1-point perspective niche + frame materials (`gold`, `black`, `silver`, `wood`) | `build_spaceframe_template_with_backdrop`, `get_canvas_size` | `compositor.py`, `video.py`, `video_keyer.py` |
| `pipeline/cutout.py` | `rembg` ONNX (`CoreML`/`CPU`), largest-component isolation, reflection suppression, defringing | `get_rembg_session`, `extract_product_cutout`, `clean_cutout_edges` | `job_service.py`, `turntable.py`, `video_keyer.py` |
| `pipeline/compositor.py` | Static image placement, shadow, floor reflection, rim light, exact alpha composite, caption | `compute_placement`, `composite_product_into_spaceframe` | `job_service.py` |
| `pipeline/video_keyer.py` | Video frame extraction, dark-bg flood-fill/barrier keying, `rembg`+DIS flow keying, full-box 3D composite | `export_video_with_enclosure`, `key_dark_background_frame`, `_extract_universal_video_keyed_frames` | `job_service.py` |
| `pipeline/video_core.py` | `VideoEncodeSpec`, `ffmpeg` raw `rgb24` stdin pipe, `ffprobe` validation, SSIM/loop gates, retry fallback | `resolve_encode_spec`, `stream_encode_video_and_tiles`, `validate_mp4_with_ffprobe` | `video.py`, `video_keyer.py`, `campaign_video.py`, `rotate_export.py` |
| `pipeline/glb_renderer.py` | Bilateral depth mesh `.glb` builder + headless Blender / Numba `@njit` rasterizer | `build_depth_bilateral_glb`, `render_glb_turntable_frames` | `providers/rotator.py` |

---

## 5. System Architecture & End-to-End Workflows

### 5.1 Overall System & Job Lifecycle

```mermaid
flowchart TB
    UI["Next.js Studio UI (localhost:3000)"]
    API["FastAPI Gateway (port 8000)\nCORS + SlidingWindowRateLimiter"]
    DB[("SQLAlchemy DB\nSQLite (dev) / PostgreSQL 16 (prod)")]
    ST[("StorageBackend\nLocal Disk / S3")]
    Q["Task Dispatch\nCelery+Redis (prod) / ThreadPoolExecutor(2) (dev)"]
    W["Job Worker (process_job_item)"]

    UI -->|"POST /jobs (multipart)"| API
    API -->|"Validate magic bytes + size"| ST
    API -->|"Insert Job + JobItems"| DB
    API -->|"enqueue_job_items"| Q
    Q --> W
    W -->|"Update progress & status"| DB
    W -->|"Read inputs / Write outputs"| ST
    UI -->|"Poll GET /jobs/{id} every 1.2s"| API
    UI -->|"GET preview / download?format=..."| API
```

### 5.2 Image Rendering Pipeline (`hybrid` / `ai_premium` / `campaign`)

```mermaid
flowchart LR
    In["Input Image (<=15MB)"] --> Cut["cutout.py: extract_product_cutout\nrembg ONNX + largest component + defringe"]
    Cut --> Pal["palette.py: LAB k-means (k=5)\nCIEDE2000 >= 25 + WCAG >= 4.5"]
    Pal --> Tpl["generator.py: 5-wall 3D niche\n1080p or 4K"]
    Tpl --> Comp["compositor.py: shadow + reflection + rim light\nexact alpha composite + caption"]
    Comp -->|"mode == hybrid"| SSIM["quality.py: compute_masked_ssim"]
    Comp -->|"mode == ai_premium"| AI["OpenAI / Gemini Image Edit"] --> SSIM
    SSIM --> Out["Store PNG + JPG (+ optional MP4 via video.py)"]
```

### 5.3 Video Rendering Pipeline (`video_keyer.py` -> `video_core.py`)

```mermaid
flowchart LR
    VIn["Input Video (<=150MB, MP4/MOV/WEBM)"] --> Dec["extract_video_frames_with_fps\ncv2.VideoCapture (max 900 frames, 15..60fps)"]
    Dec --> Dark{"detect_dark_background\n& video_display_mode"}
    Dark -->|"key_black_bg + dark bg"| KeyD["key_dark_background_frame\nMORPH_ELLIPSE(17,17) barrier + floodFill\ninterior alpha=255 RGB untouched"]
    Dark -->|"key_black_bg + non-dark"| KeyU["_extract_universal_video_keyed_frames\nrembg keyframes + DIS optical flow"]
    Dark -->|"original_in_box / ambient_cover"| Raw["Untouched RGB frames"]
    KeyD --> Crop["Tight union crop_box\nfilter components < 2.5% hero"]
    KeyU --> Crop
    Crop --> CompV["_composite_single\nouter_box 4.5% margin + dynamic floor shadow\n+ reflection + 3D depth shadow + lip occlusion"]
    Raw --> CompV
    CompV --> Pipe["video_core.py: stream_encode_video_and_tiles\nstdin rgb24 -> ffmpeg libx264 yuv420p"]
    Pipe --> Probe["ffprobe validation + SSIM >= 0.97 (1080p)"]
    Probe --> VOut["Store MP4 + rep PNG/JPG (+ enclosure.png)"]
```

### 5.4 Failure & Retry Flow

```mermaid
flowchart TD
    P["process_job_item"] -->|"Try render"| Enc["stream_encode_video_and_tiles"]
    Enc -->|"Fail & attempt < 1 + ffmpeg_max_retries"| Fallback["Retry in compatibility_mode\nMain Profile L4.0, <=30 fps"]
    Fallback -->|"Pass"| Done["Item status=completed (progress=100)"]
    Fallback -->|"Fail"| Err["Item status=failed + error_message\nrecalculate_job_status -> failed / partial_failed"]
    P -->|"Provider/ValueError/RuntimeError"| Err
    Err -->|"POST /jobs/{id}/retry"| Reset["Reset failed items to pending\nre-enqueue"]
```

---

## 6. Legacy vs. Three.js Renderer Comparison

> **Critical Audit Note:** The Three.js headless Chromium export worker (`three_v1`, `three_worker.py`, `Dockerfile.three-worker`) is **not present** in the current repository. The "Three.js / WebGL" column below reflects the actual state in the repository (`frontend/package.json` dependency only, zero runtime usage).

| Metric | Legacy (Python / OpenCV / FFmpeg) | Three.js Headless Worker (`three_v1`) |
|---|---|---|
| Rendering technology | Pillow + OpenCV + NumPy + `ffmpeg` (`libx264`) | **Not implemented in current codebase** (`three` unused in `frontend/src`) |
| Execution environment | FastAPI `BackgroundTasks` or Celery worker (`python:3.11-slim`) | N/A (absent from repo & `docker-compose.yml`) |
| CPU requirements | High (ONNX `rembg`, DIS flow, NumPy/CV2 per-frame ops, `libx264` CPU encode) | N/A |
| GPU requirements | None (optional CoreML on macOS via `onnxruntime`; CPU in Linux Docker) | N/A |
| RAM requirements | Unmeasured in prod; streaming `ffmpeg` pipe keeps frame buffer O(1), while `raw_frames` + `keyed_frames` list holds up to `900` frames in RAM | N/A |
| Rendering speed | Unmeasured formally; observed local dev 1.5–2s `720p` `key_black_bg` ~94–102s on CPU (`rembg` path) | N/A |
| Video support | `MP4`, `MOV`, `WEBM` up to `150 MB`, max `900` frames, duration clamped to `1.0–30.0s` | N/A |
| Image support | `JPG`, `PNG`, `WEBP` up to `15 MB`, `<=12000px` | N/A |
| Audio preservation | **None** — video-only `rgb24` stdin pipe | N/A |
| Export quality | `1080p`/`4K`, `CRF 16/18/24`, `yuv420p`, SSIM gate (`>=0.97` at 1080p) | N/A |
| Scaling limitations | `raw_frames` held in Python list RAM; single-process `ThreadPoolExecutor(2)` in dev | N/A |
| Operational complexity | Moderate (`ffmpeg`, `ffprobe`, `onnxruntime` `170 MB` model) | N/A |

---

## 7. Video Processing & Performance Analysis

- **Input Limits (`config.py`, `security.py`, `video_keyer.py`):**
  - Formats/MIME: `.mp4`, `.mov`, `.webm` (`video/mp4`, `video/quicktime`, `video/webm`, `application/octet-stream`), magic-byte verified (`ftyp` in first 32 bytes or `\x1a\x45\xdf\xa3`).
  - Max upload size: `150 MB` (`max_video_size_mb`, configurable `5–500 MB`).
  - Frame & duration cap: `extract_video_frames_with_fps(..., max_frames=900)` (`video_keyer.py:54`); `duration_s` clamped to `[1.0, 30.0]` in `video_keyer.py:704` (`resolve_encode_spec` allows up to `300.0s` for other pipelines).
  - Aspect ratios: `9:16`, `16:9`, `1:1`, `4:5` (`1080p` and `4K` tiers in `specs.py`).
  - FPS: Clamped to `[15, 60]` from source (`<=30` in `compatibility_mode`).
- **Color, Codec, Bitrate:**
  - Raw `rgb24` frames piped to `ffmpeg` -> `libx264`, `pix_fmt=yuv420p`, `+faststart`, `-g <fps>`, CRF `24` (`preview`, max edge `1280px`, `fast`), CRF `18` (`standard`, native res, `medium`), CRF `16` (`high`, native res, `slow`). Bitrate is CRF-controlled (not fixed CBR).
  - Note: `video_core.py` does **not** explicitly emit `-colorspace bt709 -color_primaries bt709 -color_trc bt709` metadata flags.
- **Latency Breakdown:**
  - `Total Job Time` = `Queue Wait` + `Input Read` + `Frame Decode (cv2)` + `Keying (dark key or rembg + DIS flow)` + `Per-Frame Composite` + `FFmpeg Encode` + `ffprobe + SSIM Validation` + `Storage Write`.
  - **Important:** Processing time does **not** equal input video duration. Because `key_dark_background_frame` / `_extract_universal_video_keyed_frames` and `_composite_single` run on CPU per frame, a 10s (`300` frame) 1080p clip with `rembg` keying takes significantly longer than 10s on CPU, whereas `dark_key` or `original_in_box` is much faster.
- **Scenario Estimates (10s, 30s, 60s, 5m):**
  - *Measured:* Local `1.5s`–`2.0s` (`36–48` frames) `720p` `butterfly_mp4.mp4` (`rembg` universal path) completed in **94s–102s** (`~1.9–2.1s/frame` end-to-end on local Mac CPU). `pytest` 23-test suite completed in **29.5s–50.9s**.
  - *Derived / Unknown:*
    - `10s` (`300` frames at `30fps`): **Unknown on Linux prod**. Linear scaling from local `rembg` CPU timing implies several minutes unless `key_dark_background_frame` runs or keyframes are strided (`stride=4..7` in `_extract_universal_video_keyed_frames` caps `rembg` calls to `<=45` keyframes!).
    - `30s` (`900` frames): Hits `max_frames=900` and `duration_s=30.0` cap in `video_keyer.py`.
    - `60s` and `5-minute` (`300s`): **Truncated at 30s / 900 frames** in `video_keyer.py` (`extract_video_frames_with_fps` & `duration_s` clamp). `video_core.py` supports `300s`, but `video_keyer.py` cannot process 60s or 5m videos without removing those caps, and holding `9000` `1080p` RGB frames in `raw_frames` (`9000 * 1920 * 1080 * 3` ≈ **55.9 GB RAM**) would OOM any worker!

---

## 8. Infrastructure, Storage & Security Audit

### 8.1 Storage & Data Lifecycle
- **Storage Paths:** `LocalStorageBackend` (`./data/storage` -> `jobs/{job_id}/inputs/`, `cutouts/`, `outputs/`, `brand_palette.json`, `cache/glb/`). `S3StorageBackend` uses `boto3` (`put_object`/`get_object`).
- **Temporary Directories:** `stream_encode_video_and_tiles` uses `tempfile.TemporaryDirectory(prefix="sf_video_")`, auto-cleaned on exit. `extract_video_frames_with_fps` uses `NamedTemporaryFile(delete=True)`.
- **Retention:** **No retention/TTL deletion exists.** `backend/data/storage/jobs/` is currently `1.9 GB` on disk and grows monotonically.

### 8.2 Security & Reliability Findings
| Severity | Finding | Location |
|---|---|---|
| **Critical** | **No Authentication / Authorization:** Any unauthenticated client can create jobs, view any `job_id`, retry jobs, or download any job's assets (`GET /jobs/{id}`, `POST /jobs`, `GET /themes`, `POST /presets`). | `backend/app/api/*.py` |
| **High** | **Unbounded RAM on Long/4K Videos:** `extract_video_frames_with_fps` appends up to `900` full-res RGB numpy frames into a Python `list`. At `4K` (`3840x2160x3` ≈ `24.9 MB/frame`), 900 frames = **~22.4 GB RAM** in a single task, risking OOM kills. | `video_keyer.py:52-77` |
| **High** | **Missing `numba` in `requirements.txt` & Missing `.env.example`:** Fresh Docker builds fail on `glb_renderer.py` import (`numba`) and `docker compose up` fails if `.env.example` is absent. | `requirements.txt`, `docker-compose.yml` |
| **Medium** | **In-Memory Rate Limiter Not Shared Across Workers:** `SlidingWindowRateLimiter` uses process-local `threading.Lock` + `defaultdict(deque)`, bypassed across multiple Uvicorn workers or containers; trusts `X-Forwarded-For` unconditionally. | `backend/app/core/security.py:170-203` |
| **Medium** | **No Output Cleanup / Storage Quota:** `jobs/` grows indefinitely (`1.9 GB` locally) with zero S3 lifecycle or disk eviction. | `storage/local.py`, `job_service.py` |
| **Low** | **Silent Audio Drop & Uncapped 4K Video Upload Check:** Audio is silently dropped; `video_keyer` truncates clips >30s / >900 frames silently. | `video_keyer.py`, `video_core.py` |

---

## 9. Complete Product & Feature Inventory

| Feature | Implemented | Partially Implemented | Missing | Source File |
|---|---|---|---|---|
| Image upload (`JPG/PNG/WEBP`, `<=15MB`) | Yes | — | — | `UploadDropzone.tsx`, `security.py` |
| Video upload (`MP4/MOV/WEBM`, `<=150MB`) | Yes | — | — | `UploadDropzone.tsx`, `security.py` |
| Batch processing (`<=50` / `<=72` files) | Yes | — | — | `job_service.py` |
| Live canvas video preview | Yes | — | — | `SpaceFrameLiveVideoStage.tsx` |
| 360-degree drag viewer (CSS 3D + HTML viewer) | Yes | — | — | `SpaceFrame3DBoxViewer.tsx`, `rotate_export.py` |
| Original preview tab | Yes | — | — | `PreviewGrid.tsx` |
| Background customization (`auto`/`strategy`/`manual`) | Yes | — | — | `BackgroundPanel.tsx`, `palette.py` |
| Frame materials (`gold`, `black`, `silver`, `wood`) | Yes | — | — | `specs.py`, `generator.py` |
| Product scaling (`35%–100%` + `Full Box`) | Yes | — | — | `SettingsPanel.tsx`, `video_keyer.py` |
| Lighting & procedural effects | Yes | — | — | `effects.py`, `video_keyer.py` |
| Shadows & floor reflections | Yes | — | — | `compositor.py`, `video_keyer.py` |
| Playback controls (play/pause/loop/speed) | Yes | — | — | `PreviewGrid.tsx` |
| Export formats (`PNG`, `JPG`, `MP4`, `WebM`, `GLB`, tiles) | Yes | — | — | `api/jobs.py`, `job_service.py` |
| ZIP download | Yes | — | — | `job_service.py:build_job_zip_bytes` |
| Resolution/FPS settings (`1080p`/`4K`, `preview`/`standard`/`high`) | Yes | — | — | `video_core.py`, `SettingsPanel.tsx` |
| Presets CRUD & seeding | Yes | — | — | `api/presets.py`, `preset_service.py` |
| Legacy renderer (OpenCV/Pillow/FFmpeg) | Yes | — | — | `compositor.py`, `video_keyer.py`, `video_core.py` |
| Three.js headless export worker (`three_v1`) | — | — | **Missing** (`three` unused) | `frontend/package.json` only |
| Job progress (`0–100%` polling) | Yes | — | — | `JobProgressBar.tsx`, `job_service.py` |
| Retry & rollback | — | Retry failed items (`POST /jobs/{id}/retry`) | Renderer rollback | `api/jobs.py:92-123` |
| Audio preservation in video exports | — | — | **Missing** | `video_core.py` |

---

## 10. Technical Risks, Scalability & Prioritized Roadmap

### Top Technical Risks (Ranked by Business Impact)
1. **Worker OOM on 4K / High-FPS Videos (Critical):** `raw_frames` + `keyed_frames` stored in memory in `video_keyer.py` can consume multi-GB RAM per job.
2. **Broken Clean Docker Build (Critical):** Missing `numba` in `backend/requirements.txt` and missing `.env.example` block clean `docker compose up --build`.
3. **Silent Audio Loss on Ad Videos (High):** Commercial video ads uploaded with music/voiceover export silent.
4. **No Auth / Tenant Isolation (High):** Required before any multi-user SaaS rollout.
5. **Unbounded Disk Growth & Unverified Linux Prod Benchmarks (High):** `1.9 GB` local accumulation; zero Linux CPU/RAM/duration benchmarks exist yet.

### Prioritized Engineering Roadmap
- **P0 (Immediate Fixes):** Add `numba` to `backend/requirements.txt`; add `.env.example`; stream-decode frames in `video_keyer.py` instead of buffering `900` frames in RAM; add BT.709 color metadata flags to `video_core.py`.
- **P1 (Ad Product Readiness):** Add optional audio extraction/remuxing in `video_core.py`; add TTL cleanup cron/worker for `jobs/` storage; instrument Prometheus/OpenTelemetry metrics (`queue_wait_ms`, `keying_ms`, `encode_ms`, `peak_rss_mb`).
- **P2 (SaaS & Scale):** Add JWT/API-key auth + per-user job ownership; move rate limiting to Redis; enforce S3 storage in production; benchmark Linux worker capacity on target VM shapes before scaling Celery concurrency.

---

## 11. Reproducible Benchmark Plan (Proposed — Not Executed)

To establish measured production baselines on Linux (`python:3.11-slim` container):
- **Matrix:** Images (`1080x1350`, `1080x1920`), Videos (`10s 720p`, `10s 1080p`, `60s 720p`, `60s 1080p`, `5m 720p`, `5m 1080p` — note `60s`/`5m` require lifting `video_keyer.py`'s `900`-frame / `30s` cap and streaming decode).
- **Protocol:** 1 warm-up run (loads `isnet-general-use.onnx` into memory) + 3 measured repetitions per case at `concurrency=1`; sample `/proc/<pid>/status` (`VmHWM`, `VmRSS`), `psutil` CPU%, wall-clock stage timers (`decode`, `keying`, `composite`, `ffmpeg_encode`, `ffprobe`), temp disk peak (`du`), and validate output dimensions, frame count, FPS, `yuv420p`, and SSIM `>= 0.97`.

---

## 12. Unknowns & Missing Evidence

- **Unmeasured in Linux Staging:** Actual Linux container CPU/RAM/wall-clock timings for `1080p` and `4K` videos, peak ONNX + FFmpeg RSS under Celery `concurrency=2`, and `rembg` throughput without CoreML.
- **Unverified Infrastructure:** `S3StorageBackend` and PostgreSQL 16 under concurrent multi-worker load have not been load-tested in this workspace.
- **Product Owner Decisions Needed:** Target cloud provider & GPU vs. CPU budget, audio preservation policy (keep original audio vs. mute toggle), and data retention TTL (e.g., 24h vs. 30 days).
