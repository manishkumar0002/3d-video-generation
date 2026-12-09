"""Video wall splitting with bezel gap compensation and bezel overlay preview."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image, ImageDraw

from app.schemas.campaign import VideoWallConfig


@dataclass(frozen=True)
class TileRect:
    """Crop coordinates of a single screen inside the virtual video-wall master canvas."""

    row: int  # 1-indexed
    col: int  # 1-indexed
    label: str
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


@dataclass(frozen=True)
class TileImage:
    """Cropped PNG-ready image for a single video-wall display."""

    rect: TileRect
    image: Image.Image


def compute_tile_rects(wall: VideoWallConfig) -> list[TileRect]:
    """Compute bezel-compensated crop rectangles for every row x col display tile (even dims enforced)."""
    rects: list[TileRect] = []
    gap = wall.bezel_gap_px
    sw = (wall.screen_width // 2) * 2
    sh = (wall.screen_height // 2) * 2
    for r in range(wall.rows):
        for c in range(wall.cols):
            x0 = c * (sw + gap)
            y0 = r * (sh + gap)
            x1 = x0 + sw
            y1 = y0 + sh
            rects.append(
                TileRect(
                    row=r + 1,
                    col=c + 1,
                    label=f"tile_r{r + 1}_c{c + 1}",
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                )
            )
    return rects


def split_master_into_tiles(master_rgb: Image.Image, wall: VideoWallConfig) -> list[TileImage]:
    """Split a rendered master canvas into N bezel-compensated display tile images."""
    expected_w = wall.cols * wall.screen_width + max(0, wall.cols - 1) * wall.bezel_gap_px
    expected_h = wall.rows * wall.screen_height + max(0, wall.rows - 1) * wall.bezel_gap_px
    if master_rgb.size != (expected_w, expected_h):
        master_rgb = master_rgb.resize((expected_w, expected_h), Image.Resampling.LANCZOS)

    tiles: list[TileImage] = []
    for rect in compute_tile_rects(wall):
        cropped = master_rgb.crop((rect.x0, rect.y0, rect.x1, rect.y1))
        tiles.append(TileImage(rect=rect, image=cropped))
    return tiles


def render_bezel_overlay_preview(
    master_rgb: Image.Image,
    wall: VideoWallConfig,
    seam_warnings: list[str] | None = None,
) -> Image.Image:
    """Render master canvas with thin bezel seam lines and safe-zone indicators for review."""
    preview = master_rgb.convert("RGBA")
    overlay = Image.new("RGBA", preview.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = preview.size
    gap = max(2, wall.bezel_gap_px)

    # Vertical seams
    for c in range(1, wall.cols):
        sx = c * wall.screen_width + (c - 1) * wall.bezel_gap_px
        draw.rectangle((sx, 0, sx + gap, h), fill=(10, 12, 18, 220))
        # Safe-zone guide lines
        draw.line((sx - 12, 0, sx - 12, h), fill=(250, 204, 21, 130), width=2)
        draw.line((sx + gap + 12, 0, sx + gap + 12, h), fill=(250, 204, 21, 130), width=2)

    # Horizontal seams
    for r in range(1, wall.rows):
        sy = r * wall.screen_height + (r - 1) * wall.bezel_gap_px
        draw.rectangle((0, sy, w, sy + gap), fill=(10, 12, 18, 220))
        draw.line((0, sy - 12, w, sy - 12), fill=(250, 204, 21, 130), width=2)
        draw.line((0, sy + gap + 12, w, sy + gap + 12), fill=(250, 204, 21, 130), width=2)

    if seam_warnings:
        draw.rectangle((16, 16, min(w - 16, 780), 54), fill=(180, 30, 30, 210))
        draw.text((28, 28), f"SEAM WARNING: {seam_warnings[0]}", fill=(255, 255, 255, 255))

    return Image.alpha_composite(preview, overlay).convert("RGB")

