"""Template dimensions, frame material palettes, and niche geometry specs."""

from dataclasses import dataclass

ASPECT_DIMENSIONS: dict[tuple[str, str], tuple[int, int]] = {
    ("9:16", "1080p"): (1080, 1920),
    ("9:16", "4K"): (2160, 3840),
    ("16:9", "1080p"): (1920, 1080),
    ("16:9", "4K"): (3840, 2160),
    ("1:1", "1080p"): (1080, 1080),
    ("1:1", "4K"): (2160, 2160),
    ("4:5", "1080p"): (1080, 1350),
    ("4:5", "4K"): (2160, 2700),
}


@dataclass(frozen=True)
class FramePalette:
    """RGB color stops for brushed/matte outer shadow-box frames."""

    highlight: tuple[int, int, int]
    mid: tuple[int, int, int]
    shadow: tuple[int, int, int]
    bevel_edge: tuple[int, int, int]
    inner_reveal: tuple[int, int, int]
    grain_strength: float = 0.04


FRAME_PALETTES: dict[str, FramePalette] = {
    "gold": FramePalette(
        highlight=(241, 211, 146),
        mid=(198, 152, 76),
        shadow=(118, 82, 32),
        bevel_edge=(252, 232, 184),
        inner_reveal=(20, 18, 16),
        grain_strength=0.045,
    ),
    "black": FramePalette(
        highlight=(54, 54, 56),
        mid=(28, 28, 30),
        shadow=(14, 14, 16),
        bevel_edge=(76, 76, 80),
        inner_reveal=(6, 6, 8),
        grain_strength=0.012,
    ),
    "silver": FramePalette(
        highlight=(236, 240, 244),
        mid=(176, 182, 190),
        shadow=(108, 114, 122),
        bevel_edge=(248, 250, 252),
        inner_reveal=(24, 26, 30),
        grain_strength=0.04,
    ),
    "wood": FramePalette(
        highlight=(176, 122, 76),
        mid=(132, 84, 48),
        shadow=(76, 46, 24),
        bevel_edge=(198, 146, 98),
        inner_reveal=(26, 18, 12),
        grain_strength=0.09,
    ),
    "natural_wood": FramePalette(
        highlight=(231, 199, 151),
        mid=(203, 158, 106),
        shadow=(148, 101, 60),
        bevel_edge=(246, 220, 179),
        inner_reveal=(53, 39, 26),
        grain_strength=0.07,
    ),
    "black_walnut": FramePalette(
        highlight=(109, 77, 60),
        mid=(72, 49, 38),
        shadow=(38, 26, 23),
        bevel_edge=(132, 96, 77),
        inner_reveal=(20, 15, 13),
        grain_strength=0.08,
    ),
}


@dataclass(frozen=True)
class NicheGeometry:
    """Pixel coordinates describing the recessed 3D shadow-box niche."""

    width: int
    height: int
    frame_thickness: int
    reveal_thickness: int
    outer_box: tuple[int, int, int, int]  # (x0, y0, x1, y1) inside frame reveal
    back_box: tuple[int, int, int, int]   # (bx0, by0, bx1, by1) recessed back wall
    ceiling_light_center: tuple[int, int]
    floor_center_y: int

    @property
    def back_width(self) -> int:
        return self.back_box[2] - self.back_box[0]

    @property
    def back_height(self) -> int:
        return self.back_box[3] - self.back_box[1]

    @property
    def aperture_width(self) -> int:
        return self.outer_box[2] - self.outer_box[0]

    @property
    def aperture_height(self) -> int:
        return self.outer_box[3] - self.outer_box[1]


def get_canvas_size(aspect_ratio: str, output_size: str) -> tuple[int, int]:
    """Resolve pixel (width, height) from aspect ratio and output resolution tier."""
    key = (aspect_ratio, output_size)
    if key not in ASPECT_DIMENSIONS:
        raise ValueError(f"Unsupported aspect_ratio/output_size combination: {key}")
    return ASPECT_DIMENSIONS[key]


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex string into an (R, G, B) tuple."""
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        raise ValueError(f"Invalid hex color: {hex_color}")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))

