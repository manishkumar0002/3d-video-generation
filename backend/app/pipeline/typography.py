"""Bundled Unicode font loading, auto-fit typography, RTL mirroring, and seam safe-zone checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from app.pipeline.video_core import composite_subpixel_premul_sprite
from app.schemas.campaign import VideoWallConfig
from app.schemas.theme import CampaignLayout, ThemeDefinition
from app.templates.specs import hex_to_rgb

logger = logging.getLogger(__name__)

_FONTS_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"
_RAQM_AVAILABLE = features.check("raqm")

_WEIGHT_AXIS_MAP = {
    "regular": 400,
    "bold": 700,
    "black": 900,
}


def is_rtl_text(text: str | None) -> bool:
    """Detect Arabic/Hebrew RTL scripts so layout mirrors automatically."""
    if not text:
        return False
    for ch in text:
        code = ord(ch)
        if (0x0590 <= code <= 0x08FF) or (0xFB50 <= code <= 0xFEFF):
            return True
    return False


def _contains_devanagari(text: str) -> bool:
    return any(0x0900 <= ord(ch) <= 0x097F for ch in text)


def _select_font_file(text: str, font_family: str) -> Path:
    if is_rtl_text(text):
        p = _FONTS_DIR / "NotoSansArabic-Variable.ttf"
        if p.is_file():
            return p
    if _contains_devanagari(text):
        p = _FONTS_DIR / "NotoSansDevanagari-Variable.ttf"
        if p.is_file():
            return p

    family_map = {
        "noto_sans": "NotoSans-Variable.ttf",
        "noto_serif": "NotoSerif-Variable.ttf",
        "noto_mono": "NotoSansMono-Variable.ttf",
    }
    candidate = _FONTS_DIR / family_map.get(font_family, "NotoSans-Variable.ttf")
    if candidate.is_file():
        return candidate
    fallback = _FONTS_DIR / "NotoSans-Variable.ttf"
    return fallback


@lru_cache(maxsize=96)
def load_font(
    font_path_str: str,
    size_px: int,
    weight: str = "bold",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load and cache a bundled Noto TTF font with variable weight axis & optional raqm."""
    path = Path(font_path_str)
    if not path.is_file():
        return ImageFont.load_default()

    kwargs: dict[str, object] = {"size": max(10, size_px)}
    if _RAQM_AVAILABLE:
        kwargs["layout_engine"] = ImageFont.Layout.RAQM

    font = ImageFont.truetype(str(path), **kwargs)  # type: ignore[arg-type]
    axis_weight = _WEIGHT_AXIS_MAP.get(weight, 700)
    try:
        axes = font.get_variation_axes()
        if axes:
            vals = []
            for ax in axes:
                name = ax.get("name", b"")
                if isinstance(name, bytes):
                    name = name.decode("ascii", errors="ignore")
                if "weight" in name.lower() or ax.get("tag") == b"wght":
                    vals.append(max(ax["minimum"], min(ax["maximum"], axis_weight)))
                else:
                    vals.append(ax["default"])
            font.set_variation_by_axes(vals)
    except Exception:
        pass
    return font


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        trial = f"{current} {word}"
        bbox = draw.textbbox((0, 0), trial, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = trial
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


@dataclass(frozen=True)
class TextBlockLayout:
    """Positioned text block with exact bounding box for rendering, animation, and seam checks."""

    kind: str  # "cta" | "headline" | "divider" | "subtext"
    lines: tuple[str, ...]
    font_path: str
    font_size: int
    weight: str
    box: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    align: str  # "left" | "center" | "right"
    line_height: int


def resolve_effective_layout(layout: CampaignLayout, rtl: bool) -> CampaignLayout:
    """Mirror horizontal split layouts automatically when RTL text is supplied."""
    if not rtl:
        return layout
    if layout == "text_left_product_right":
        return "product_left_text_right"
    if layout == "product_left_text_right":
        return "text_left_product_right"
    return layout


def fit_text_blocks(
    canvas_size: tuple[int, int],
    text_region: tuple[int, int, int, int],
    theme: ThemeDefinition,
    headline: str | None,
    subtext: str | None,
    cta_tag: str | None,
    uppercase_headline: bool = True,
    align: str = "left",
) -> list[TextBlockLayout]:
    """Auto-fit up to 3 text blocks (CTA tag, headline, subtext) + divider inside `text_region`."""
    rx0, ry0, rx1, ry1 = text_region
    region_w = max(80, rx1 - rx0)
    region_h = max(80, ry1 - ry0)

    dummy = Image.new("RGB", (16, 16))
    draw = ImageDraw.Draw(dummy)
    blocks: list[TextBlockLayout] = []

    norm_cta = cta_tag.strip().upper() if cta_tag and cta_tag.strip() else None
    norm_head = headline.strip() if headline and headline.strip() else None
    if norm_head and uppercase_headline and not _contains_devanagari(norm_head) and not is_rtl_text(norm_head):
        norm_head = norm_head.upper()
    norm_sub = subtext.strip() if subtext and subtext.strip() else None

    if not any([norm_cta, norm_head, norm_sub]):
        return []

    # Scale down font sizes gracefully until all blocks fit within region_h
    base_scale = 1.0
    for _ in range(10):
        candidate_blocks: list[TextBlockLayout] = []
        cursor_y = ry0
        gap_sm = max(10, int(round(canvas_size[1] * 0.016 * base_scale)))

        if norm_cta:
            cta_size = max(14, int(round(min(canvas_size) * 0.022 * base_scale)))
            cta_font_path = str(_select_font_file(norm_cta, theme.font_family))
            cta_font = load_font(cta_font_path, cta_size, "bold")
            bbox = draw.textbbox((0, 0), norm_cta, font=cta_font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            pad_x = max(16, int(round(cta_size * 0.9)))
            pad_y = max(8, int(round(cta_size * 0.45)))
            pill_w = min(region_w, tw + pad_x * 2)
            pill_h = th + pad_y * 2
            bx0 = rx0 if align == "left" else (rx1 - pill_w if align == "right" else rx0 + (region_w - pill_w) // 2)
            candidate_blocks.append(
                TextBlockLayout(
                    kind="cta",
                    lines=(norm_cta,),
                    font_path=cta_font_path,
                    font_size=cta_size,
                    weight="bold",
                    box=(bx0, cursor_y, bx0 + pill_w, cursor_y + pill_h),
                    align=align,
                    line_height=pill_h,
                )
            )
            cursor_y += pill_h + gap_sm

        if norm_head:
            head_size = max(22, int(round(min(canvas_size) * 0.068 * base_scale)))
            head_font_path = str(_select_font_file(norm_head, theme.font_family))
            head_font = load_font(head_font_path, head_size, theme.font_weight)
            lines = _wrap_text(draw, norm_head, head_font, region_w)
            # Shrink headline if it exceeds 3 lines
            while len(lines) > 3 and head_size > 20:
                head_size = int(head_size * 0.88)
                head_font = load_font(head_font_path, head_size, theme.font_weight)
                lines = _wrap_text(draw, norm_head, head_font, region_w)

            lh = int(round(head_size * 1.18))
            total_h = lh * len(lines)
            max_line_w = max(
                (draw.textbbox((0, 0), ln, font=head_font)[2] - draw.textbbox((0, 0), ln, font=head_font)[0])
                for ln in lines
            )
            bx0 = rx0 if align == "left" else (rx1 - max_line_w if align == "right" else rx0 + (region_w - max_line_w) // 2)
            candidate_blocks.append(
                TextBlockLayout(
                    kind="headline",
                    lines=tuple(lines),
                    font_path=head_font_path,
                    font_size=head_size,
                    weight=theme.font_weight,
                    box=(bx0, cursor_y, bx0 + max_line_w, cursor_y + total_h),
                    align=align,
                    line_height=lh,
                )
            )
            cursor_y += total_h + gap_sm

            # Thin accent divider line under headline
            div_w = min(region_w, max(60, int(round(region_w * 0.28))))
            div_h = max(3, int(round(min(canvas_size) * 0.004)))
            dx0 = rx0 if align == "left" else (rx1 - div_w if align == "right" else rx0 + (region_w - div_w) // 2)
            candidate_blocks.append(
                TextBlockLayout(
                    kind="divider",
                    lines=(),
                    font_path=head_font_path,
                    font_size=head_size,
                    weight="regular",
                    box=(dx0, cursor_y, dx0 + div_w, cursor_y + div_h),
                    align=align,
                    line_height=div_h,
                )
            )
            cursor_y += div_h + gap_sm

        if norm_sub:
            sub_size = max(14, int(round(min(canvas_size) * 0.028 * base_scale)))
            sub_font_path = str(_select_font_file(norm_sub, theme.font_family))
            sub_font = load_font(sub_font_path, sub_size, "regular")
            lines = _wrap_text(draw, norm_sub, sub_font, region_w)
            lh = int(round(sub_size * 1.32))
            total_h = lh * len(lines)
            max_line_w = max(
                (draw.textbbox((0, 0), ln, font=sub_font)[2] - draw.textbbox((0, 0), ln, font=sub_font)[0])
                for ln in lines
            )
            bx0 = rx0 if align == "left" else (rx1 - max_line_w if align == "right" else rx0 + (region_w - max_line_w) // 2)
            candidate_blocks.append(
                TextBlockLayout(
                    kind="subtext",
                    lines=tuple(lines),
                    font_path=sub_font_path,
                    font_size=sub_size,
                    weight="regular",
                    box=(bx0, cursor_y, bx0 + max_line_w, cursor_y + total_h),
                    align=align,
                    line_height=lh,
                )
            )
            cursor_y += total_h

        used_h = cursor_y - ry0
        blocks = candidate_blocks
        if used_h <= region_h:
            break
        base_scale *= 0.86

    # Vertically center text stack inside text_region
    if blocks:
        stack_top = blocks[0].box[1]
        stack_bottom = blocks[-1].box[3]
        shift_y = max(0, (region_h - (stack_bottom - stack_top)) // 2)
        shifted: list[TextBlockLayout] = []
        for b in blocks:
            x0, y0, x1, y1 = b.box
            shifted.append(
                TextBlockLayout(
                    kind=b.kind,
                    lines=b.lines,
                    font_path=b.font_path,
                    font_size=b.font_size,
                    weight=b.weight,
                    box=(x0, y0 + shift_y, x1, y1 + shift_y),
                    align=b.align,
                    line_height=b.line_height,
                )
            )
        blocks = shifted
    return blocks


def check_text_seam_safety(
    blocks: list[TextBlockLayout],
    wall: VideoWallConfig,
) -> list[str]:
    """Detect whether any text block crosses a video-wall horizontal or vertical tile seam."""
    if wall.rows == 1 and wall.cols == 1:
        return []

    warnings: list[str] = []
    gap = wall.bezel_gap_px
    margin = max(8, gap // 2)

    v_seams = [c * wall.screen_width + max(0, c - 1) * gap for c in range(1, wall.cols)]
    h_seams = [r * wall.screen_height + max(0, r - 1) * gap for r in range(1, wall.rows)]

    for block in blocks:
        if block.kind == "divider":
            continue
        x0, y0, x1, y1 = block.box
        for idx, sx in enumerate(v_seams, start=1):
            seam_start = sx - margin
            seam_end = sx + gap + margin
            if x0 < seam_end and x1 > seam_start:
                warnings.append(
                    f"Text block '{block.kind}' crosses vertical video-wall seam #{idx} (x≈{sx}px)."
                )
        for idx, sy in enumerate(h_seams, start=1):
            seam_start = sy - margin
            seam_end = sy + gap + margin
            if y0 < seam_end and y1 > seam_start:
                warnings.append(
                    f"Text block '{block.kind}' crosses horizontal video-wall seam #{idx} (y≈{sy}px)."
                )
    return warnings


def render_text_block_sprite_2x(
    block: TextBlockLayout,
    theme: ThemeDefinition,
) -> tuple[np.ndarray, float, float]:
    """Render a single text block once at 2x supersampling as a premultiplied float32 RGBA sprite.

    Returns (sprite_2x_premul_rgba [0..1], center_x, center_y) in canvas coordinates.
    Static renders align strictly to whole pixels; animating renders use sub-pixel affine warps.
    """
    ss = 2
    pad = 8
    x0, y0, x1, y1 = block.box
    bw = max(4, x1 - x0)
    bh = max(4, y1 - y0)
    ov_w = (bw + pad * 2) * ss
    ov_h = (bh + pad * 2) * ss
    overlay = Image.new("RGBA", (ov_w, ov_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    accent_rgb = hex_to_rgb(theme.accent_color)
    text_rgb = hex_to_rgb(theme.text_color)
    sub_rgb = hex_to_rgb(theme.subtext_color)
    cta_bg_rgb = hex_to_rgb(theme.cta_bg_color or theme.accent_color)
    cta_txt_rgb = hex_to_rgb(theme.cta_text_color)

    ox0, oy0 = pad * ss, pad * ss
    ox1, oy1 = ox0 + bw * ss, oy0 + bh * ss

    if block.kind == "cta":
        radius = max(6 * ss, (oy1 - oy0) // 2)
        draw.rounded_rectangle((ox0, oy0, ox1, oy1), radius=radius, fill=(*cta_bg_rgb, 255))
        font = load_font(block.font_path, block.font_size * ss, block.weight)
        label = block.lines[0]
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = ox0 + ((ox1 - ox0) - tw) // 2 - bbox[0]
        ty = oy0 + ((oy1 - oy0) - th) // 2 - bbox[1]
        draw.text((tx, ty), label, font=font, fill=(*cta_txt_rgb, 255))
    elif block.kind == "divider":
        draw.rounded_rectangle((ox0, oy0, ox1, oy1), radius=2 * ss, fill=(*accent_rgb, 255))
    elif block.kind in ("headline", "subtext"):
        font = load_font(block.font_path, block.font_size * ss, block.weight)
        color = text_rgb if block.kind == "headline" else sub_rgb
        region_w = ox1 - ox0
        for idx, line in enumerate(block.lines):
            bbox = draw.textbbox((0, 0), line, font=font)
            lw = bbox[2] - bbox[0]
            if block.align == "right":
                tx = ox1 - lw - bbox[0]
            elif block.align == "center":
                tx = ox0 + (region_w - lw) // 2 - bbox[0]
            else:
                tx = ox0 - bbox[0]
            ty = oy0 + idx * block.line_height * ss
            draw.text((tx + ss, ty + 2 * ss), line, font=font, fill=(0, 0, 0, 90))
            draw.text((tx, ty), line, font=font, fill=(*color, 255))

    arr = np.array(overlay, dtype=np.float32) / 255.0
    arr[..., :3] *= arr[..., 3:4]
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    return arr, cx, cy


def draw_text_blocks(
    image: Image.Image,
    blocks: list[TextBlockLayout],
    theme: ThemeDefinition,
    opacity: float = 1.0,
    y_offset: float = 0.0,
) -> Image.Image:
    """Render 2x supersampled code-fitted text blocks onto an RGBA/RGB image with sub-pixel offset."""
    if not blocks or opacity <= 0.01:
        return image

    canvas_f32 = np.array(image.convert("RGB"), dtype=np.float32)
    op = float(np.clip(opacity, 0.0, 1.0))

    for block in blocks:
        sprite_2x, cx, cy = render_text_block_sprite_2x(block, theme)
        eff_sprite = sprite_2x if op >= 0.999 else (sprite_2x * op)
        # Whole-pixel snap when static (|y_offset| < 1e-4) keeps baselines razor-sharp
        eff_cy = cy if abs(y_offset) < 1e-4 else (cy + float(y_offset))
        composite_subpixel_premul_sprite(
            canvas_rgb_f32=canvas_f32,
            sprite_2x_premul_rgba=eff_sprite,
            cx=cx,
            cy=eff_cy,
            scale=1.0,
            angle_deg=0.0,
        )

    return Image.fromarray(np.clip(np.round(canvas_f32), 0, 255).astype(np.uint8), mode="RGB")
