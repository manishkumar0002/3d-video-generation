# SpaceFrame Studio — Architecture & API Specification

## 1. System Architecture

```mermaid
flowchart TB
    User["User Browser (Next.js + Tailwind)"]
    API["FastAPI API\n(Validation and rate limits)"]
    DB[("SQLAlchemy DB\nSQLite / PostgreSQL")]
    Storage[("StorageBackend\nLocal Disk / S3")]
    Queue["Task Dispatch\nCelery + Redis / local worker pool"]
    Worker["Image Processing Worker"]

    subgraph Pipeline["Deterministic Hybrid & AI Pipeline"]
        Cutout["1. Cutout Engine\nrembg + Auto-crop + 1-2px Feather & Defringe"]
        Template["2. Procedural Niche Generator\nOne-point Perspective Walls, Ceiling LED, Frame"]
        Composite["3. Hybrid Compositor\nExact Pixel Product + Soft Shadow + Reflection + Caption"]
        AI["3b. AI Premium Provider (Optional)\nOpenAI gpt-image-1 / Google Gemini"]
        SSIM["4. Integrity Post-Check\nSSIM Comparison on Product Region"]
        Video["5. Video Exporter (Optional)\n10s Floating/Zoom MP4 Loop via ffmpeg"]
    end

    User -->|"Multipart Upload (<=50 files, <=15MB)\n+ Render Settings / Preset"| API
    API -->|"Persist Job & Item Metadata"| DB
    API -->|"Store Originals"| Storage
    API -->|"Enqueue Batch / Item Tasks"| Queue
    Queue --> Worker
    Worker -->|"Read Original"| Storage
    Worker --> Cutout
    Cutout --> Template
    Template --> Composite
    Cutout --> AI
    AI --> SSIM
    Composite --> Video
    SSIM --> Video
    Worker -->|"Write PNG / JPG / MP4 / ZIP"| Storage
    Worker -->|"Update Progress & Status"| DB
    User -->|"Poll GET /jobs/{id}\nDownload PNG / JPG / MP4 / ZIP"| API
```

## 2. Clean Layer Boundaries

- `app/api/`: HTTP routers (`jobs`, `presets`), multipart validation, response serialization, rate limiting.
- `app/services/`: Upload validation and persistence (`job_submission`), render orchestration and ZIP export (`job_service`), presets, and themes.
- `app/workers/`: Async queue abstraction (`celery_app`, `tasks`) supporting Celery+Redis and in-process fallback.
- `app/pipeline/`: Pure image/video processing modules (`cutout`, `compositor`, `video`, `quality`) decoupled from HTTP/DB.
- `app/templates/`: Procedural 3D shadow-box niche renderer (`specs`, `generator`) with in-memory template caching.
- `app/providers/`: Swappable `ImageEditProvider` interface (`base`, `openai_provider`, `gemini_provider`, `factory`).
- `app/storage/`: Swappable `StorageBackend` interface (`base`, `local`, `s3`).
- `app/db/`: SQLAlchemy 2.0 ORM models (`Job`, `JobItem`, `Preset`) and session management.

## 3. API Specification

### `POST /jobs`
Creates a rendering job from uploaded media and shared render settings. Hybrid and AI Premium accept photos and videos. Campaign accepts images. Rotate360 accepts a photo sequence, a turntable video, or a single image for Quick 3D.

- **Content-Type**: `multipart/form-data`
- **Form Fields**:
  - `files`: JPG, PNG, WebP, MP4, MOV, or WebM where supported by the selected mode. Default limits are 50 files per batch, 15 MB per image, and 150 MB per video. Turntable sequences can contain up to 72 images.
  - `settings`: JSON string matching `RenderSettings`:
    ```json
    {
      "mode": "hybrid",
      "ai_provider": "openai",
      "frame_color": "gold",
      "niche_wall_color": "#F3F4F6",
      "aspect_ratio": "9:16",
      "output_size": "1080p",
      "shadow_strength": 0.65,
      "product_scale": 0.60,
      "color_grade_strength": 0.0,
      "caption": "NEW ARRIVAL",
      "export_mp4": false,
      "preset_id": null
    }
    ```
  - `captions`: Optional JSON object mapping original filename or index to a per-item caption override.
- **Response (`201 Created`)**: `JobResponse` with `id`, `status`, `total_items`, `completed_items`, `failed_items`, `settings`, and `items[]`.

### `GET /jobs/{job_id}`
Returns current batch progress, per-item status (`pending`, `processing`, `completed`, `failed`), output URLs, SSIM integrity scores/warnings (AI mode), and clear error messages.

### `POST /jobs/{job_id}/retry`
Re-queues all failed items (or a specific `item_id` query param) in the batch.

### `POST /analyze/color`
Extracts LAB-space `k=5` color profile (`dominant_color`, `secondary_color`, `average_luminance`, `saturation`, `is_neutral`) and returns 4 CIEDE2000-verified (`>= 25`) & WCAG-verified (`>= 4.5:1`) palette suggestions.

### `GET /jobs/{job_id}/download`
Downloads rendered outputs:
- `?format=zip` (default): ZIP archive of completed masters (PNG + MP4 + WebM + Spritesheet + HTML Viewer + GLB), video-wall tiles (`_tiles/tile_r*_c*.png|mp4`), bezel preview, and lobby mockup preview.
- `?format=png|jpg|mp4|webm|spritesheet|spritesheet_json|viewer|glb&item_id={id}`: Single item output asset.
- `?format=tile_png&item_id={id}&tile=tile_r1_c1` / `?format=tile_mp4&item_id={id}&tile=tile_r1_c1`: Individual bezel-compensated screen tile.
- `?format=mockup&item_id={id}` / `?format=bezel&item_id={id}`: Lobby perspective mockup or bezel-overlay preview.

### `GET /themes` & `POST /themes` & `POST /themes/suggest`
- `GET /themes`: Lists the 10 validated `/themes/*.json` presets plus custom saved themes.
- `POST /themes`: Creates, duplicates, or edits a custom Campaign Creative theme.
- `POST /themes/suggest`: Extracts dominant product color via k-means (`cv2.kmeans`) and ranks themes by hue similarity.

### `POST /copy/suggest`
Generates 3 character-bounded `(headline, subtext, cta_tag)` options via Anthropic Claude (`ANTHROPIC_API_KEY`) or editable fallback templates.

### `POST /mockup`
Perspective-warps an uploaded master creative or rendered `job_id` + `item_id` onto a selected lobby/mall architectural scene (`cv2.getPerspectiveTransform`).

### `GET /presets`, `POST /presets`, `DELETE /presets/{preset_id}`
Manages saved rendering presets (built-in system presets are protected).

