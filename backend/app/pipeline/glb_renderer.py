"""Headless GLB turntable renderer (Blender headless + Numba Z-buffered triangle rasterizer)."""

from __future__ import annotations

import io
import json
import logging
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from numba import njit
from PIL import Image

logger = logging.getLogger(__name__)


@njit(cache=True)
def _rasterize_mesh_frame_jit(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    uvs: np.ndarray,
    v_shade: np.ndarray,
    v_spec: np.ndarray,
    v_nz_obj: np.ndarray,
    indices: np.ndarray,
    tex_rgba: np.ndarray,
    back_row_rgb: np.ndarray,
    frame_size: int,
    turn_mix: float = 1.0,
) -> np.ndarray:
    """Rasterize indexed 3D triangles into an SSAA 1x RGBA buffer with Z-buffer and bilinear UV."""
    ss = 2
    sw = frame_size * ss
    sh = frame_size * ss
    th, tw = tex_rgba.shape[0], tex_rgba.shape[1]

    zbuf = np.full((sh, sw), -1e9, dtype=np.float32)
    ss_rgba = np.zeros((sh, sw, 4), dtype=np.float32)

    n_tris = indices.shape[0]
    for t in range(n_tris):
        i0 = indices[t, 0]
        i1 = indices[t, 1]
        i2 = indices[t, 2]

        x0 = sx[i0] * ss
        y0 = sy[i0] * ss
        z0 = sz[i0]
        x1 = sx[i1] * ss
        y1 = sy[i1] * ss
        z1 = sz[i1]
        x2 = sx[i2] * ss
        y2 = sy[i2] * ss
        z2 = sz[i2]

        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-4:
            continue
        inv_area = 1.0 / area

        min_x = int(math.floor(min(x0, min(x1, x2))))
        max_x = int(math.ceil(max(x0, max(x1, x2))))
        min_y = int(math.floor(min(y0, min(y1, y2))))
        max_y = int(math.ceil(max(y0, max(y1, y2))))

        if max_x < 0 or max_y < 0 or min_x >= sw or min_y >= sh:
            continue
        if min_x < 0:
            min_x = 0
        if min_y < 0:
            min_y = 0
        if max_x >= sw:
            max_x = sw - 1
        if max_y >= sh:
            max_y = sh - 1

        u0, vv0 = uvs[i0, 0], uvs[i0, 1]
        u1, vv1 = uvs[i1, 0], uvs[i1, 1]
        u2, vv2 = uvs[i2, 0], uvs[i2, 1]
        s0, s1, s2 = v_shade[i0], v_shade[i1], v_shade[i2]
        sp0, sp1, sp2 = v_spec[i0], v_spec[i1], v_spec[i2]
        nz0, nz1, nz2 = v_nz_obj[i0], v_nz_obj[i1], v_nz_obj[i2]

        for py in range(min_y, max_y + 1):
            py_c = py + 0.5
            for px in range(min_x, max_x + 1):
                px_c = px + 0.5
                w0 = ((x1 - px_c) * (y2 - py_c) - (y1 - py_c) * (x2 - px_c)) * inv_area
                w1 = ((x2 - px_c) * (y0 - py_c) - (y2 - py_c) * (x0 - px_c)) * inv_area
                w2 = 1.0 - w0 - w1

                if w0 < -1e-4 or w1 < -1e-4 or w2 < -1e-4:
                    continue

                z = w0 * z0 + w1 * z1 + w2 * z2
                if z <= zbuf[py, px]:
                    continue

                u = w0 * u0 + w1 * u1 + w2 * u2
                v = w0 * vv0 + w1 * vv1 + w2 * vv2
                if u < 0.0:
                    u = 0.0
                elif u > 1.0:
                    u = 1.0
                if v < 0.0:
                    v = 0.0
                elif v > 1.0:
                    v = 1.0

                tx = u * (tw - 1)
                ty = v * (th - 1)
                tx0 = int(math.floor(tx))
                ty0 = int(math.floor(ty))
                tx1 = tx0 + 1 if tx0 + 1 < tw else tx0
                ty1 = ty0 + 1 if ty0 + 1 < th else ty0
                fx = tx - tx0
                fy = ty - ty0

                c00_a = tex_rgba[ty0, tx0, 3]
                c10_a = tex_rgba[ty0, tx1, 3]
                c01_a = tex_rgba[ty1, tx0, 3]
                c11_a = tex_rgba[ty1, tx1, 3]
                a = (
                    (c00_a * (1.0 - fx) + c10_a * fx) * (1.0 - fy)
                    + (c01_a * (1.0 - fx) + c11_a * fx) * fy
                )

                nz_obj = w0 * nz0 + w1 * nz1 + w2 * nz2
                # Smooth cubic blend across the outer rim cylinder as product rotates away from front
                if nz_obj >= 0.26:
                    raw_back_w = 0.0
                elif nz_obj <= -0.04:
                    raw_back_w = 1.0
                else:
                    t_b = (0.26 - nz_obj) / 0.30
                    raw_back_w = t_b * t_b * (3.0 - 2.0 * t_b)
                back_w = raw_back_w * turn_mix

                if back_w < 0.08 and a < 18.0:
                    continue
                if (v < 0.012 or v > 0.988) and a < 18.0:
                    continue

                zbuf[py, px] = z
                shade = w0 * s0 + w1 * s1 + w2 * s2
                spec = w0 * sp0 + w1 * sp1 + w2 * sp2

                for ch in range(3):
                    c00 = tex_rgba[ty0, tx0, ch]
                    c10 = tex_rgba[ty0, tx1, ch]
                    c01 = tex_rgba[ty1, tx0, ch]
                    c11 = tex_rgba[ty1, tx1, ch]
                    front_col = (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy
                    back_col = back_row_rgb[ty0, ch] * (1.0 - fy) + back_row_rgb[ty1, ch] * fy
                    col = front_col * (1.0 - back_w) + back_col * back_w
                    lit = col * shade + spec * (255.0 - col * 0.45)
                    ss_rgba[py, px, ch] = min(255.0, max(0.0, lit))
                # Seal side/back geometry smoothly without touching 0-deg front silhouette anti-aliasing
                eff_a = a * (1.0 - back_w) + 255.0 * back_w
                ss_rgba[py, px, 3] = min(255.0, eff_a)

    # 2x2 box-filter SSAA downsample to crisp native frame_size RGBA
    out = np.zeros((frame_size, frame_size, 4), dtype=np.uint8)
    for y in range(frame_size):
        y2 = y * 2
        for x in range(frame_size):
            x2 = x * 2
            a_sum = (
                ss_rgba[y2, x2, 3]
                + ss_rgba[y2, x2 + 1, 3]
                + ss_rgba[y2 + 1, x2, 3]
                + ss_rgba[y2 + 1, x2 + 1, 3]
            )
            if a_sum <= 1.0:
                continue
            out[y, x, 3] = min(255, int(round(a_sum * 0.25)))
            for ch in range(3):
                # Premultiplied SSAA average avoids dark halo on edges
                c_sum = (
                    ss_rgba[y2, x2, ch] * ss_rgba[y2, x2, 3]
                    + ss_rgba[y2, x2 + 1, ch] * ss_rgba[y2, x2 + 1, 3]
                    + ss_rgba[y2 + 1, x2, ch] * ss_rgba[y2 + 1, x2, 3]
                    + ss_rgba[y2 + 1, x2 + 1, ch] * ss_rgba[y2 + 1, x2 + 1, 3]
                )
                out[y, x, ch] = min(255, int(round(c_sum / a_sum)))
    return out


def _compute_volumetric_depth_profile(fg_mask: np.ndarray, half_w: float, half_h: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth cylindrical/elliptical depth AND exact per-row edge coordinates."""
    h, w = fg_mask.shape
    rx_map = np.zeros((h, w), dtype=np.float32)
    row_bounds = np.full((h, 2), -1, dtype=np.int32)

    for r in range(h):
        xs = np.where(fg_mask[r] > 0)[0]
        if len(xs) < 2:
            continue
        x0_i, x1_i = int(xs[0]), int(xs[-1])
        row_bounds[r, 0] = x0_i
        row_bounds[r, 1] = x1_i
        cx = 0.5 * (x0_i + x1_i)
        row_half_px = max(1.0, 0.5 * (x1_i - x0_i))
        row_half_world = (row_half_px / max(1.0, (w - 1) * 0.5)) * half_w
        for c in range(x0_i, x1_i + 1):
            u = (c - cx) / row_half_px
            val = row_half_world * 0.82 * math.sqrt(max(0.0, 1.0 - u * u))
            # Snap exact perimeter endpoints to z = 0.0 so front and back shells seal seamlessly
            if c == x0_i or c == x1_i:
                val = 0.0
            rx_map[r, c] = val

    # Light vertical blur ONLY on interior so boundary z=0 stays sealed
    k_y = max(3, (h // 14) | 1)
    rx_smooth = cv2.GaussianBlur(rx_map, (3, k_y), 0)
    for r in range(h):
        x0_i, x1_i = int(row_bounds[r, 0]), int(row_bounds[r, 1])
        if x0_i >= 0:
            rx_smooth[r, x0_i] = 0.0
            rx_smooth[r, x1_i] = 0.0
    return rx_smooth * (fg_mask > 0).astype(np.float32), row_bounds


def build_depth_bilateral_glb(cutout_rgba: Image.Image) -> bytes:
    """Create a watertight volumetric binary glTF 2.0 (.glb) 3D mesh via angular silhouette ribbons."""
    rgba = cutout_rgba.convert("RGBA")
    grid_h = 128
    num_cols = 65
    hi_w = 512
    hi_rgba = rgba.resize((hi_w, grid_h), Image.Resampling.BILINEAR)
    hi_alpha = np.array(hi_rgba, dtype=np.uint8)[..., 3]

    aspect = rgba.width / max(1.0, float(rgba.height))
    half_h = 0.90
    half_w = half_h * aspect
    step_y = (2.0 * half_h) / max(1, grid_h - 1)

    u_left = np.zeros(grid_h, dtype=np.float32)
    u_right = np.zeros(grid_h, dtype=np.float32)
    active = np.zeros(grid_h, dtype=bool)
    for r in range(grid_h):
        xs = np.where(hi_alpha[r] >= 145)[0]
        if len(xs) >= 4:
            u_left[r] = float(xs[0]) / float(hi_w - 1)
            u_right[r] = float(xs[-1]) / float(hi_w - 1)
            active[r] = True

    active_rows = np.where(active)[0]
    if len(active_rows) >= 4:
        r_first, r_last = int(active_rows[0]), int(active_rows[-1])
        # Fill any isolated single inactive row inside active span and apply light 3-tap smoothing
        for r in range(r_first + 1, r_last):
            if not active[r] and active[r - 1] and active[r + 1]:
                u_left[r] = 0.5 * (u_left[r - 1] + u_left[r + 1])
                u_right[r] = 0.5 * (u_right[r - 1] + u_right[r + 1])
                active[r] = True
        ul_s = u_left.copy()
        ur_s = u_right.copy()
        for r in range(r_first + 2, r_last - 1):
            if active[r - 1] and active[r] and active[r + 1]:
                ul_s[r] = 0.2 * u_left[r - 1] + 0.6 * u_left[r] + 0.2 * u_left[r + 1]
                ur_s[r] = 0.2 * u_right[r - 1] + 0.6 * u_right[r] + 0.2 * u_right[r + 1]
        u_left, u_right = ul_s, ur_s

    row_half_w = np.maximum(1e-4, half_w * (u_right - u_left))
    row_cx = half_w * (u_left + u_right - 1.0)
    row_depth = row_half_w * 0.84
    if len(active_rows) >= 4:
        # Feather top/bottom extremes slightly so rounded caps taper gently into z=0
        r_first, r_last = int(active_rows[0]), int(active_rows[-1])
        row_depth[r_first] *= 0.25
        row_depth[r_last] *= 0.25

    positions: list[list[float]] = []
    normals: list[list[float]] = []
    uvs: list[list[float]] = []
    indices: list[int] = []

    front_idx = np.full((grid_h, num_cols), -1, dtype=np.int32)
    back_idx = np.full((grid_h, num_cols), -1, dtype=np.int32)

    for r in range(grid_h):
        if not active[r]:
            continue
        v = r / float(grid_h - 1)
        y = half_h * (1.0 - 2.0 * v)
        d_prev = row_depth[r - 1] if r > 0 and active[r - 1] else row_depth[r]
        d_next = row_depth[r + 1] if r + 1 < grid_h and active[r + 1] else row_depth[r]
        dz_dy_r = (d_prev - d_next) / max(1e-4, 2.0 * step_y)
        ny_base = max(-0.42, min(0.42, dz_dy_r * 0.28))

        hw_r = float(row_half_w[r])
        cx_r = float(row_cx[r])
        d_r = float(row_depth[r])
        u_c = 0.5 * float(u_left[r] + u_right[r])
        u_hw = 0.5 * float(u_right[r] - u_left[r])

        for c in range(num_cols):
            ang = -0.5 * math.pi + math.pi * (c / float(num_cols - 1))
            s = math.sin(ang)
            co = 0.0 if (c == 0 or c == num_cols - 1) else math.sqrt(max(0.0, 1.0 - s * s))
            x = cx_r + hw_r * s
            z = d_r * co
            u = u_c + u_hw * s

            ny_c = ny_base * co
            nlen = math.sqrt(s * s + ny_c * ny_c + co * co) + 1e-6
            nx = s / nlen
            ny = ny_c / nlen
            nz = co / nlen

            front_idx[r, c] = len(positions)
            positions.append([x, y, z])
            normals.append([nx, ny, nz])
            uvs.append([u, v])

            back_idx[r, c] = len(positions)
            positions.append([x, y, -z])
            normals.append([nx, ny, -nz])
            uvs.append([u, v])

    if not positions:
        positions = [
            [-0.5, -0.5, 0.25], [0.5, -0.5, 0.25], [0.5, 0.5, 0.25], [-0.5, 0.5, 0.25],
            [-0.5, -0.5, -0.25], [0.5, -0.5, -0.25], [0.5, 0.5, -0.25], [-0.5, 0.5, -0.25],
        ]
        normals = [[0, 0, 1]] * 4 + [[0, 0, -1]] * 4
        uvs = [[0, 1], [1, 1], [1, 0], [0, 0]] * 2
        indices = [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6]
    else:
        for r in range(grid_h - 1):
            if not (active[r] and active[r + 1]):
                continue
            for c in range(num_cols - 1):
                f00, f01 = int(front_idx[r, c]), int(front_idx[r, c + 1])
                f10, f11 = int(front_idx[r + 1, c]), int(front_idx[r + 1, c + 1])
                indices.extend([f00, f10, f11, f00, f11, f01])

                b00, b01 = int(back_idx[r, c]), int(back_idx[r, c + 1])
                b10, b11 = int(back_idx[r + 1, c]), int(back_idx[r + 1, c + 1])
                indices.extend([b00, b11, b10, b00, b01, b11])

        # Seal top and bottom end-caps seamlessly between front and back halves
        active_indices = np.where(active)[0]
        if len(active_indices) >= 2:
            rt = int(active_indices[0])
            rb = int(active_indices[-1])
            for c in range(num_cols - 1):
                indices.extend([
                    int(front_idx[rt, c]), int(front_idx[rt, c + 1]), int(back_idx[rt, c + 1]),
                    int(front_idx[rt, c]), int(back_idx[rt, c + 1]), int(back_idx[rt, c]),
                ])
                indices.extend([
                    int(front_idx[rb, c]), int(back_idx[rb, c + 1]), int(front_idx[rb, c + 1]),
                    int(front_idx[rb, c]), int(back_idx[rb, c]), int(back_idx[rb, c + 1]),
                ])

    tex_img = rgba.resize((512, 512), Image.Resampling.LANCZOS)
    tex_buf = io.BytesIO()
    tex_img.save(tex_buf, format="PNG")
    tex_bytes = tex_buf.getvalue()

    pos_arr = np.array(positions, dtype=np.float32)
    norm_arr = np.array(normals, dtype=np.float32)
    uv_arr = np.array(uvs, dtype=np.float32)
    idx_arr = np.array(indices, dtype=np.uint32)

    pos_bytes = pos_arr.tobytes()
    norm_bytes = norm_arr.tobytes()
    uv_bytes = uv_arr.tobytes()
    idx_bytes = idx_arr.tobytes()

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem)) if rem else b

    bin_chunks = []
    offset = 0
    views = []
    for raw_b in (pos_bytes, norm_bytes, uv_bytes, idx_bytes, tex_bytes):
        padded = _pad4(raw_b)
        views.append((offset, len(raw_b)))
        bin_chunks.append(padded)
        offset += len(padded)
    bin_blob = b"".join(bin_chunks)

    p_min = pos_arr.min(axis=0).tolist()
    p_max = pos_arr.max(axis=0).tolist()

    gltf = {
        "asset": {"version": "2.0", "generator": "SpaceFrame Studio 3D"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "ProductMesh"}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.45,
                },
                "doubleSided": True,
            }
        ],
        "textures": [{"source": 0}],
        "images": [{"bufferView": 4, "mimeType": "image/png"}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": views[0][0], "byteLength": views[0][1], "target": 34962},
            {"buffer": 0, "byteOffset": views[1][0], "byteLength": views[1][1], "target": 34962},
            {"buffer": 0, "byteOffset": views[2][0], "byteLength": views[2][1], "target": 34962},
            {"buffer": 0, "byteOffset": views[3][0], "byteLength": views[3][1], "target": 34963},
            {"buffer": 0, "byteOffset": views[4][0], "byteLength": views[4][1]},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(pos_arr),
                "type": "VEC3",
                "min": p_min,
                "max": p_max,
            },
            {"bufferView": 1, "componentType": 5126, "count": len(norm_arr), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv_arr), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(idx_arr), "type": "SCALAR"},
        ],
    }

    json_raw = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_raw) % 4 != 0:
        json_raw += b" "

    total_len = 12 + 8 + len(json_raw) + 8 + len(bin_blob)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_raw), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_blob), 0x004E4942)
    return header + json_hdr + json_raw + bin_hdr + bin_blob


def _parse_glb(glb_bytes: bytes) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray | None]:
    """Parse vertices, normals, UVs, triangle indices, and baseColor texture from binary GLB."""
    magic, _, _ = struct.unpack("<III", glb_bytes[:12])
    if magic != 0x46546C67:
        raise ValueError("Invalid GLB file header.")

    offset = 12
    gltf_json: dict | None = None
    bin_data = b""
    while offset < len(glb_bytes):
        chunk_len, chunk_type = struct.unpack("<II", glb_bytes[offset : offset + 8])
        chunk_body = glb_bytes[offset + 8 : offset + 8 + chunk_len]
        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(chunk_body.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_data = chunk_body
        offset += 8 + chunk_len

    if not gltf_json or not gltf_json.get("meshes"):
        raise ValueError("GLB contains no renderable mesh.")

    prim = gltf_json["meshes"][0]["primitives"][0]
    accessors = gltf_json["accessors"]
    views = gltf_json["bufferViews"]

    def _read_acc(acc_idx: int) -> np.ndarray:
        acc = accessors[acc_idx]
        bv = views[acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        comp = acc["componentType"]
        dtype = np.float32 if comp == 5126 else (np.uint32 if comp == 5125 else np.uint16)
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * width, offset=start)
        return arr.reshape((count, width)) if width > 1 else arr

    pos = _read_acc(prim["attributes"]["POSITION"]).astype(np.float32)
    norm_idx = prim["attributes"].get("NORMAL")
    norms = _read_acc(norm_idx).astype(np.float32) if norm_idx is not None else None
    uv_idx = prim["attributes"].get("TEXCOORD_0")
    uvs = _read_acc(uv_idx).astype(np.float32) if uv_idx is not None else np.zeros((len(pos), 2), dtype=np.float32)
    indices = _read_acc(prim["indices"]).astype(np.int32).reshape(-1, 3)

    tex_rgba: np.ndarray | None = None
    if gltf_json.get("images"):
        img_def = gltf_json["images"][0]
        if "bufferView" in img_def:
            bv = views[img_def["bufferView"]]
            raw_img = bin_data[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
            with Image.open(io.BytesIO(raw_img)) as im:
                tex_rgba = np.array(im.convert("RGBA"), dtype=np.uint8)

    return pos, norms, uvs, indices, tex_rgba


def _render_glb_with_blender(
    glb_bytes: bytes,
    num_frames: int,
    frame_size: int,
    direction: str,
    blender_bin: str,
) -> list[Image.Image] | None:
    """Optionally render GLB turntable frames using headless Blender if installed."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        glb_path = tmp_dir / "model.glb"
        out_dir = tmp_dir / "frames"
        out_dir.mkdir()
        glb_path.write_bytes(glb_bytes)

        sign = -1.0 if direction == "cw" else 1.0
        script = f"""
import bpy, math
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=r"{glb_path}")
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = {frame_size}
scene.render.resolution_y = {frame_size}
scene.render.film_transparent = True
scene.render.image_settings.file_format = 'PNG'
bpy.ops.object.light_add(type='AREA', location=(2.5, -2.5, 3.0))
bpy.context.active_object.data.energy = 450
bpy.ops.object.camera_add(location=(0.0, -3.2, 0.2), rotation=(math.radians(87), 0, 0))
scene.camera = bpy.context.active_object
root = bpy.data.objects[0]
for i in range({num_frames}):
    ang = {sign} * 2.0 * math.pi * (i / {num_frames})
    root.rotation_euler[2] = ang
    scene.render.filepath = r"{out_dir}/f_%03d.png" % i
    bpy.ops.render.render(write_still=True)
"""
        script_path = tmp_dir / "render.py"
        script_path.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [blender_bin, "--background", "--python", str(script_path)],
                capture_output=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0:
                return None
            files = sorted(out_dir.glob("f_*.png"))
            if len(files) < num_frames:
                return None
            return [Image.open(p).convert("RGBA") for p in files]
        except Exception:
            return None


def _compute_smooth_normals(pos: np.ndarray, indices: np.ndarray) -> np.ndarray:
    norms = np.zeros_like(pos, dtype=np.float32)
    v0 = pos[indices[:, 0]]
    v1 = pos[indices[:, 1]]
    v2 = pos[indices[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(norms, indices[:, 0], face_n)
    np.add.at(norms, indices[:, 1], face_n)
    np.add.at(norms, indices[:, 2], face_n)
    lens = np.linalg.norm(norms, axis=1, keepdims=True) + 1e-6
    return norms / lens


def render_glb_turntable_frames(
    glb_bytes: bytes,
    num_frames: int = 36,
    frame_size: int = 512,
    direction: str = "cw",
    blender_bin: str | None = None,
) -> list[Image.Image]:
    """Render solid, hole-free 360-degree Y-axis turntable RGBA cutouts from a GLB asset.

    Uses headless Blender when available, falling back to a Numba 2x SSAA Z-buffered
    triangle rasterizer with bilinear UV texture lookup and studio shading.
    """
    resolved_blender = blender_bin or shutil.which("blender")
    if resolved_blender:
        blender_frames = _render_glb_with_blender(glb_bytes, num_frames, frame_size, direction, resolved_blender)
        if blender_frames:
            return blender_frames

    pos, norms, uvs, indices, tex_rgba = _parse_glb(glb_bytes)
    if tex_rgba is None:
        tex_rgba = np.full((256, 256, 4), 200, dtype=np.uint8)
    if norms is None or len(norms) != len(pos):
        norms = _compute_smooth_normals(pos, indices)

    # Normalize & center mesh cleanly inside view frustum
    p_min = pos.min(axis=0)
    p_max = pos.max(axis=0)
    center = 0.5 * (p_min + p_max)
    pos_c = (pos - center).astype(np.float32)
    span_y = max(1e-4, float(p_max[1] - p_min[1]))
    scale = 1.72 / span_y
    pos_c *= scale

    # Defringe outer 2px texture alpha and bleed pure interior RGB outward into rim fringe
    from app.pipeline.video_core import defringe_cutout_rgba

    tex_clean = defringe_cutout_rgba(Image.fromarray(tex_rgba, mode="RGBA"))
    tex_rgba = np.array(tex_clean, dtype=np.uint8)
    pure_mask = tex_rgba[..., 3] >= 240
    rgb_bleed = tex_rgba[..., :3].copy()
    if np.any(pure_mask):
        # Iterative 3x3 morphological smear of pure interior RGB outward into semi-transparent edges
        valid = pure_mask.copy()
        kernel = np.ones((3, 3), dtype=np.uint8)
        for _ in range(5):
            dil_mask = cv2.dilate(valid.astype(np.uint8), kernel, iterations=1) > 0
            new_ring = dil_mask & (~valid)
            if not np.any(new_ring):
                break
            blurred = cv2.blur(rgb_bleed.astype(np.float32) * valid[..., None], (3, 3))
            counts = np.maximum(1e-4, cv2.blur(valid.astype(np.float32), (3, 3)))
            fill_rgb = np.clip(blurred / counts[..., None], 0.0, 255.0).astype(np.uint8)
            rgb_bleed[new_ring] = fill_rgb[new_ring]
            valid = dil_mask
        tex_rgba[..., :3] = np.where((tex_rgba[..., 3:4] > 0) & (~pure_mask[..., None]), rgb_bleed, tex_rgba[..., :3])

    v_nz_obj = norms[:, 2].astype(np.float32)
    tex_f = tex_rgba.astype(np.float32)

    # Precompute clean per-row cylinder wrap color (ignoring white decals & bright highlights)
    th, tw = tex_rgba.shape[:2]
    all_opaque = tex_rgba[tex_rgba[..., 3] >= 220, :3]
    if len(all_opaque):
        chroma = all_opaque.max(axis=1).astype(np.int16) - all_opaque.min(axis=1).astype(np.int16)
        lum = all_opaque.mean(axis=1)
        vivid = all_opaque[(chroma >= 40) & (lum >= 55) & (lum <= 215)]
        global_dom = np.median(vivid if len(vivid) >= 32 else all_opaque, axis=0).astype(np.float32)
    else:
        global_dom = np.array([180.0, 180.0, 180.0], dtype=np.float32)

    back_row_rgb = np.tile(global_dom[None, :], (th, 1)).astype(np.float32)
    for r_i in range(th):
        xs_op = np.where(tex_rgba[r_i, :, 3] >= 230)[0]
        if len(xs_op) >= 6:
            margin = max(2, min(5, len(xs_op) // 24))
            left_sl = tex_rgba[r_i, xs_op[2 : 2 + margin], :3]
            right_sl = tex_rgba[r_i, xs_op[-2 - margin : -2], :3]
            rim_px = np.concatenate([left_sl, right_sl], axis=0) if len(left_sl) and len(right_sl) else tex_rgba[r_i, xs_op, :3]
            is_cap_row = (r_i < int(th * 0.14)) or (r_i > int(th * 0.90))
            if is_cap_row:
                row_med = np.median(rim_px, axis=0).astype(np.float32)
                if float(np.max(row_med) - np.min(row_med)) < 45.0 and float(np.mean(row_med)) > 125.0:
                    back_row_rgb[r_i] = row_med
                    continue
            # Keep strictly pixels close in hue & brightness to main product shell (reject white ovals)
            diffs = np.linalg.norm(rim_px.astype(np.float32) - global_dom[None, :], axis=1)
            clean_rim = rim_px[diffs <= 38.0]
            if len(clean_rim) >= 2:
                back_row_rgb[r_i] = np.median(clean_rim, axis=0).astype(np.float32)
    back_row_rgb = cv2.GaussianBlur(back_row_rgb[:, None, :], (1, 17), 0)[:, 0, :]

    light_dir = np.array([-0.26, 0.36, 0.90], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    half_vec = np.array([-0.15, 0.20, 0.96], dtype=np.float32)
    half_vec /= np.linalg.norm(half_vec)
    rim_vec = np.array([0.82, 0.25, -0.51], dtype=np.float32)
    rim_vec /= np.linalg.norm(rim_vec)

    # Slight 4.5-deg studio camera elevation pitch reveals curved 3D top/rim as it rotates
    pitch = math.radians(-4.5)
    cos_p, sin_p = math.cos(pitch), math.sin(pitch)

    frames: list[Image.Image] = []
    sign = 1.0 if direction == "cw" else -1.0
    cam_dist = 7.50
    focal = frame_size * 3.55

    px_x = pos_c[:, 0]
    px_y = pos_c[:, 1]
    px_z = pos_c[:, 2]
    nx_a = norms[:, 0]
    ny_a = norms[:, 1]
    nz_a = norms[:, 2]

    for idx in range(num_frames):
        theta = sign * 2.0 * math.pi * (idx / float(num_frames))
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        rx = px_x * cos_t + px_z * sin_t
        ry0 = px_y
        rz0 = -px_x * sin_t + px_z * cos_t
        ry = ry0 * cos_p - rz0 * sin_p
        rz = ry0 * sin_p + rz0 * cos_p

        rnx = nx_a * cos_t + nz_a * sin_t
        rny0 = ny_a
        rnz0 = -nx_a * sin_t + nz_a * cos_t
        rny = rny0 * cos_p - rnz0 * sin_p
        rnz = rny0 * sin_p + rnz0 * cos_p

        ndotl = np.maximum(0.0, rnx * light_dir[0] + rny * light_dir[1] + rnz * light_dir[2])
        ndoth = np.maximum(0.0, rnx * half_vec[0] + rny * half_vec[1] + rnz * half_vec[2])
        ndot_rim = np.maximum(0.0, rnx * rim_vec[0] + rny * rim_vec[1] + rnz * rim_vec[2])
        fresnel = np.power(np.clip(1.0 - np.abs(rnz), 0.0, 1.0), 3.0)

        # Studio diffuse + glossy softbox sheen + crisp 3D Fresnel rim as it turns away from 0 deg
        turn_mix = min(1.0, abs(math.sin(theta)) * 1.4 + (0.0 if cos_t > 0.85 else 1.0))
        shade = 0.72 + 0.28 * (ndotl ** 0.72)
        spec_curve = (0.24 * (ndoth ** 22) + 0.14 * fresnel * ndot_rim) * turn_mix

        z_cam = np.maximum(0.4, cam_dist - rz)
        sx = (rx / z_cam) * focal + frame_size * 0.5
        sy = (-ry / z_cam) * focal + frame_size * 0.5

        rgba_arr = _rasterize_mesh_frame_jit(
            sx=sx.astype(np.float32),
            sy=sy.astype(np.float32),
            sz=rz.astype(np.float32),
            uvs=uvs.astype(np.float32),
            v_shade=shade.astype(np.float32),
            v_spec=spec_curve.astype(np.float32),
            v_nz_obj=v_nz_obj,
            indices=indices.astype(np.int32),
            tex_rgba=tex_f,
            back_row_rgb=back_row_rgb,
            frame_size=frame_size,
            turn_mix=float(turn_mix),
        )
        frames.append(Image.fromarray(rgba_arr, mode="RGBA"))

    return frames
