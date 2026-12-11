# SpaceFrame Studio

SpaceFrame Studio turns product images and videos into spatial shadow-box media for digital signage. It supports photo compositing, finished-video playback, AI-assisted edits, campaign creatives, tiled video walls, and 360° exports. The 32-inch Spatial Display preset targets 1080 × 1920 portrait exports and supports Natural Wood, Black Walnut, and Teak finishes. Recessed playback can suspend artwork in front of the rear wall or composite an isolated subject inside the enclosure.

Recessed playback defaults to **Full Box**, which fits the whole video into the aperture and shades all four sides. Select **Suspended Picture** for an inset panel with a rear gap and floor reflection. Isolated subjects can also be composited in front of the chamber walls.

Hybrid photo motion uses the original product cutout with a shallow perspective sway, lit box walls, and a moving floor shadow. Use **360° Turntable** with captured views when you need to show the actual back of a product.

## Run with Docker Compose

Install Docker with Compose v2.24 or newer, then run:

```sh
cp .env.example .env
docker compose up --build
```

Studio runs at [localhost:3000](http://localhost:3000) and the API docs at [localhost:8000/docs](http://localhost:8000/docs). Compose starts the frontend, FastAPI, a Celery worker, Redis, and PostgreSQL. Docker volumes persist the database, rendered assets, and segmentation models.

## Run locally

Install Python 3.11+, Node.js 20+, and FFmpeg with `ffprobe` and `libx264`.

```sh
cd backend
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --reload --port 8000
```

In a second terminal from the repository root:

```sh
cd frontend
npm ci
npm run dev
```

Local defaults use SQLite, local storage, and an in-process worker. A fresh segmentation model cache may need a download when rendering the first photo. Full Devanagari and RTL text shaping requires Pillow with libraqm support.

## Configuration and deployment

See [`.env.example`](.env.example) for database, storage, queue, and optional provider settings. Compose combines `.env.example` and the root `.env` for the API and worker, then applies its service-specific settings. For local backend runs, set environment variables in your shell or provide `backend/.env`. Use `frontend/.env.local` for local browser configuration. Set `NEXT_PUBLIC_API_URL` before building the frontend because Next.js embeds the URL in browser assets.

Set deployment-specific PostgreSQL credentials, CORS origins, and a public API URL before serving Studio. Keep the API behind an authenticating proxy or on a private network. The application has no built-in user authentication. Configure trusted proxies at the ASGI server and enforce request body limits at the proxy. Set provider credentials only for enabled integrations.

## Checks and production build

```sh
cd backend
.venv/bin/python -m pytest
```

```sh
cd frontend
npm run lint
npm run typecheck
npm run build
npm start
```

See [Architecture](ARCHITECTURE.md) for the rendering path and API, and [Operational metrics and costs](docs/SPACEFRAME_METRICS_AND_COST_MODEL.md) for sizing notes.
