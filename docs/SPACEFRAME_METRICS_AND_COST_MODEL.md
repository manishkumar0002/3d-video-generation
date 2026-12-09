# SpaceFrame Studio — Metrics, Capacity & Cost Model

> **Evidence Policy:** All measured figures below come directly from inspected repository files, disk sizes, or local Mac dev observations. Any production Linux/cloud figure not yet benchmarked is explicitly marked **Estimated** or **Unknown** with an empty worksheet cell for target cloud provider pricing.

---

## 1. Per-Video Cost Formula

$$\text{Cost per Video} = C_{\text{compute}} + C_{\text{temp\_storage}} + C_{\text{perm\_storage}} + C_{\text{egress}} + C_{\text{api}} + C_{\text{infra\_overhead}}$$

Where:
1. **$C_{\text{compute}}$** = $\left(\frac{T_{\text{job\_sec}}}{3600}\right) \times \left(\frac{R_{\text{hourly\_node}}}{N_{\text{concurrent\_jobs}}}\right)$
2. **$C_{\text{temp\_storage}}$** = Peak temporary disk footprint ($\text{GB}$) $\times$ duration fraction $\times$ block/ephemeral storage rate (negligible on instance SSD; relevant if burst EBS/disk is provisioned).
3. **$C_{\text{perm\_storage}}$** = $(S_{\text{input}} + S_{\text{cutout}} + S_{\text{outputs}})_{\text{GB}} \times \text{Retention}_{\text{months}} \times P_{\text{storage\_GB\_mo}}$
4. **$C_{\text{egress}}$** = $(S_{\text{downloads\_GB}}) \times P_{\text{egress\_GB}}$ (multiplied by number of preview + download fetches).
5. **$C_{\text{api}}$** = External AI calls per job (only non-zero when `mode=ai_premium`, `use_ai_plate=true`, `POST /copy/suggest`, or `image_to_3d_provider=meshy`). **$0.00** for default `hybrid` video/image jobs.
6. **$C_{\text{infra\_overhead}}$** = Shared control plane (FastAPI, PostgreSQL, Redis, NAT/LB, logging/monitoring) allocated over monthly video volume.

---

## 2. Measured vs. Unknown Resource Baselines

| Metric | Value | Classification | Source / Basis |
|---|---|---|---|
| ONNX model size (`isnet-general-use.onnx`) | `170 MB` | **Measured** | `ls -lh backend/data/u2net/` |
| Local SQLite DB size (`spaceframe.db`) | `584 KB` | **Measured** | `ls -lh backend/data/` |
| Local accumulated job storage (`jobs/`) | `1.9 GB` | **Measured** | `du -sh backend/data/storage/jobs/` |
| Max video upload size | `150 MB` (`max_video_size_mb`) | **Measured (Config)** | `backend/app/core/config.py:78` |
| Max video frames / duration (`video_keyer.py`) | `900` frames / `30.0s` | **Measured (Code)** | `video_keyer.py:54, 704` |
| Local Mac CPU time (`1.5–2.0s` `720p` `key_black_bg` `rembg` path) | `94s–102s` | **Measured (Local Dev)** | Observed in session (`task-4180`, `task-4214`) |
| `est_size_mb` formula (`1080p`, `30fps`, `10s`, `standard` CRF 18) | `~4.24 MB` | **Calculated (Code Formula)** | `video_core.py:176-180` (`1920*1080*0.055*30*10 / 8 / 1024^2`) |
| `est_size_mb` formula (`4K`, `30fps`, `10s`, `standard` CRF 18) | `~16.95 MB` | **Calculated (Code Formula)** | `video_core.py:176-180` |
| Linux container peak RSS (`rembg` + `raw_frames` + `ffmpeg`) | **Unknown** | **Unknown (Needs Linux Benchmark)** | No Linux worker benchmark run yet |
| Linux CPU utilization & `dark_key` vs `rembg` wall-clock time | **Unknown** | **Unknown (Needs Linux Benchmark)** | No Linux worker benchmark run yet |

---

## 3. Cloud Cost Calculation Worksheets (Provider-Agnostic)

### 3.1 Compute Cost Worksheet
| Parameter | Symbol | Example Value / Formula | Provider Rate Input |
|---|---|---|---|
| Worker VM hourly rate | $P_{\text{vm}}$ | `_____ $/hr` (e.g., AWS/GCP/Azure 4–8 vCPU node) | `[Enter $/hr]` |
| Concurrency per worker | $N_{\text{conc}}$ | `2` (`docker-compose.yml` Celery `--concurrency=2`) | `2` (or `1` for 4K) |
| Measured job duration (sec) | $T_{\text{job}}$ | `_____ sec` (benchmarked per tier) | `[Benchmark]` |
| **Compute Cost / Video** | $C_{\text{compute}}$ | $(T_{\text{job}} / 3600) \times (P_{\text{vm}} / N_{\text{conc}})$ | `$_____` |

### 3.2 Storage Cost Worksheet (Per Video)
| Artifact | Typical Size (Est./Calc.) | Retention (Months) | Rate (`$/GB-mo`) | Cost (`$`) |
|---|---|---|---|---|
| Input video (`jobs/{id}/inputs/`) | `5–150 MB` (`0.005–0.15 GB`) | `R_mo` | `[Enter S3/Disk rate]` | `$_____` |
| Representative cutout + PNG/JPG | `~3–12 MB` (`0.003–0.012 GB`) | `R_mo` | `[Enter S3/Disk rate]` | `$_____` |
| Output MP4 (`10s 1080p` CRF 18) | `~4.24 MB` (`0.0041 GB`) | `R_mo` | `[Enter S3/Disk rate]` | `$_____` |
| **Total Permanent Storage / Video** | `~0.012–0.166 GB` | `R_mo` | `sum * rate * R_mo` | `$_____` |

### 3.3 Network Egress & External API Worksheet
| Component | Formula | Unit Rate Input | Cost / Video (`$`) |
|---|---|---|---|
| Output download + UI preview egress | $(S_{\text{mp4}} + S_{\text{png}} + S_{\text{input\_preview}})_{\text{GB}} \times N_{\text{views}}$ | `[Enter $/GB egress]` | `$_____` |
| External AI (`ai_premium` / `plate` / `copy` / `meshy`) | `$0.00` for `hybrid`; provider per-image/token fee if enabled | `[API price if enabled]` | `$0.00` (hybrid) |

---

## 4. Worker Capacity & Daily/Monthly Volume Scenarios

> **Assumptions (Explicitly Marked):**
> - **A1:** Assumes `concurrency = 2` per worker node (`docker-compose.yml:67`) on an 8-vCPU / 16 GB RAM Linux node.
> - **A2:** Assumes average `10s 1080p` job duration $T_{\text{avg}} \in [20\text{s}, 90\text{s}]$ depending on `dark_key` vs `rembg` path (**unverified on Linux**). At $T_{\text{avg}} = 45\text{s}$ and `concurrency=2`, throughput $\approx 160\text{ videos/hr/worker}$ (`~3,840/day` at 100% saturation, or `~2,688/day` at 70% target utilization).
> - **A3:** Assumes average stored footprint of `~30 MB` (`0.03 GB`) per video job with a **30-day retention TTL** (note: TTL is currently **not implemented** in code).

| Daily Volume | Monthly Volume | Est. Workers Needed (at 70% util, $T_{\text{avg}}=45\text{s}$) | Est. Monthly Storage (`30 MB/job`, 30d TTL) | Primary Bottleneck |
|---|---|---|---|---|
| **10 videos/day** | `300/mo` | `1` worker (shared node OK) | `~0.3 GB` | Cold-start ONNX model load (`170 MB`) |
| **100 videos/day** | `3,000/mo` | `1` worker | `~3.0 GB` | Bursty batch uploads (`<=50` items/batch) |
| **500 videos/day** | `15,000/mo` | `1–2` workers | `~15 GB` | CPU contention between `rembg` & `libx264` |
| **1,000 videos/day** | `30,000/mo` | `2` workers (HA pair) | `~30 GB` | Local disk I/O if S3 not enabled; 4K RAM spikes |
| **10,000 videos/day** | `300,000/mo` | `4–8+` workers (autoscaled) | `~300 GB/mo` | FastAPI single-process rate limiter, S3 egress, DB pool |

---

## 5. Missing Observability & Telemetry Checklist

Currently, `JobItem.processing_ms` (`backend/app/db/models.py:68`) is the **only** persisted timing metric, and `backend/app/core/logging.py` only emits stdout text logs. To achieve accurate FinOps costing and P50/P95/P99 SLOs, instrument:

- [ ] **HTTP & Queue Metrics:** `upload_duration_ms`, `queue_wait_ms` (`started_at - created_at`), `download_duration_ms`.
- [ ] **Pipeline Stage Timers:** `frame_decode_ms`, `keying_ms` (`dark_key` vs `rembg`), `composite_ms`, `ffmpeg_encode_ms`, `ffprobe_ssim_ms`.
- [ ] **Resource Gauges:** Peak worker RSS (`VmHWM`), `ffmpeg` peak RSS, CPU seconds per job, temp disk peak bytes.
- [ ] **Payload & Business Counters:** Input bytes, output MP4/PNG bytes, `renderer_mode`, `video_display_mode`, `quality_preset`, failure/retry counts by exception type.
- [ ] **Percentiles & Dashboards:** Export OpenTelemetry/Prometheus histograms for `P50`, `P95`, `P99` total job latency by resolution tier (`720p` / `1080p` / `4K`).
