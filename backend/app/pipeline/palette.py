"""Product-aware color analysis (LAB k-means k=5), CIEDE2000 contrast safety, and backdrop rendering."""

from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np
from PIL import Image

from app.pipeline.effects import render_procedural_effect
from app.schemas.palette import (
    BackgroundConfig,
    ColorAnalysisResult,
    PaletteSuggestion,
)

# Neutral-product category fallback palettes: (bg_color_1, bg_color_2, accent_color)
CATEGORY_ACCENT_MAP: dict[str, tuple[str, str, str]] = {
    "perfume": ("#5B1026", "#23050F", "#FB7185"),
    "fragrance": ("#5B1026", "#23050F", "#FB7185"),
    "watch": ("#122B5C", "#061026", "#60A5FA"),
    "watches": ("#122B5C", "#061026", "#60A5FA"),
    "tech": ("#0C3559", "#041224", "#22D3EE"),
    "electronics": ("#0C3559", "#041224", "#22D3EE"),
    "audio": ("#632609", "#240C02", "#FB923C"),
    "food": ("#7A2E0B", "#2D0F03", "#FB923C"),
    "beverage": ("#0E3A4D", "#041620", "#38BDF8"),
    "fashion": ("#27272A", "#0E0E11", "#D4D4D8"),
    "jewellery": ("#3D1866", "#150726", "#D8B4FE"),
    "jewelry": ("#3D1866", "#150726", "#D8B4FE"),
    "nature": ("#134E2E", "#051C10", "#4ADE80"),
    "cosmetics": ("#68143F", "#260616", "#F472B6"),
    "automotive": ("#1E2430", "#090B10", "#EF4444"),
    "general": ("#16335B", "#081428", "#60A5FA"),
}


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    clean = hex_color.lstrip("#")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{int(np.clip(rgb[0], 0, 255)):02X}{int(np.clip(rgb[1], 0, 255)):02X}{int(np.clip(rgb[2], 0, 255)):02X}"


def _hsv_to_hex(h: float, s: float, v: float) -> str:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, max(0.0, min(1.0, s)), max(0.0, min(1.0, v)))
    return rgb_to_hex((int(round(r * 255)), int(round(g * 255)), int(round(b * 255))))


def _hex_to_hsv(hex_color: str) -> tuple[float, float, float]:
    r, g, b = hex_to_rgb(hex_color)
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)


def _rgb_to_cie_lab(rgb_arr: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB array (..., 3) into true CIE L*a*b* float64."""
    shape = rgb_arr.shape
    flat = rgb_arr.reshape(-1, 1, 3).astype(np.uint8)
    lab_u8 = cv2.cvtColor(flat, cv2.COLOR_RGB2LAB).astype(np.float64)
    lab = np.empty_like(lab_u8)
    lab[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab_u8[..., 1] - 128.0
    lab[..., 2] = lab_u8[..., 2] - 128.0
    return lab.reshape(shape)


def _cie_lab_to_rgb(lab: tuple[float, float, float]) -> tuple[int, int, int]:
    l_u8 = int(np.clip(round(lab[0] * (255.0 / 100.0)), 0, 255))
    a_u8 = int(np.clip(round(lab[1] + 128.0), 0, 255))
    b_u8 = int(np.clip(round(lab[2] + 128.0), 0, 255))
    px = np.array([[[l_u8, a_u8, b_u8]]], dtype=np.uint8)
    rgb = cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0]
    return (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _hex_to_cie_lab(hex_color: str) -> tuple[float, float, float]:
    r, g, b = hex_to_rgb(hex_color)
    lab = _rgb_to_cie_lab(np.array([[[r, g, b]]], dtype=np.uint8))[0, 0]
    return (float(lab[0]), float(lab[1]), float(lab[2]))


def delta_e_ciede2000(lab1: tuple[float, float, float], lab2: tuple[float, float, float]) -> float:
    """Compute perceptual CIEDE2000 color difference between two CIE L*a*b* colors."""
    l1, a1, b1 = lab1
    l2, a2, b2 = lab2

    c1 = math.hypot(a1, b1)
    c2 = math.hypot(a2, b2)
    c_bar = 0.5 * (c1 + c2)
    c_bar7 = c_bar ** 7
    g = 0.5 * (1.0 - math.sqrt(c_bar7 / (c_bar7 + 25.0 ** 7)))

    a1_p = (1.0 + g) * a1
    a2_p = (1.0 + g) * a2
    c1_p = math.hypot(a1_p, b1)
    c2_p = math.hypot(a2_p, b2)

    def _hp(b_val: float, a_p: float) -> float:
        if b_val == 0.0 and a_p == 0.0:
            return 0.0
        deg = math.degrees(math.atan2(b_val, a_p))
        return deg + 360.0 if deg < 0.0 else deg

    h1_p = _hp(b1, a1_p)
    h2_p = _hp(b2, a2_p)

    dl_p = l2 - l1
    dc_p = c2_p - c1_p

    if c1_p * c2_p == 0.0:
        dh_p = 0.0
    else:
        dh = h2_p - h1_p
        if abs(dh) <= 180.0:
            dh_p = dh
        elif dh > 180.0:
            dh_p = dh - 360.0
        else:
            dh_p = dh + 360.0

    d_h_p = 2.0 * math.sqrt(c1_p * c2_p) * math.sin(math.radians(dh_p / 2.0))

    l_bar_p = 0.5 * (l1 + l2)
    c_bar_p = 0.5 * (c1_p + c2_p)
    if c1_p * c2_p == 0.0:
        h_bar_p = h1_p + h2_p
    else:
        h_sum = h1_p + h2_p
        if abs(h1_p - h2_p) <= 180.0:
            h_bar_p = 0.5 * h_sum
        elif h_sum < 360.0:
            h_bar_p = 0.5 * (h_sum + 360.0)
        else:
            h_bar_p = 0.5 * (h_sum - 360.0)

    t = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )

    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    c_bar_p7 = c_bar_p ** 7
    r_c = 2.0 * math.sqrt(c_bar_p7 / (c_bar_p7 + 25.0 ** 7))
    l_diff_sq = (l_bar_p - 50.0) ** 2
    s_l = 1.0 + (0.015 * l_diff_sq) / math.sqrt(20.0 + l_diff_sq)
    s_c = 1.0 + 0.045 * c_bar_p
    s_h = 1.0 + 0.015 * c_bar_p * t
    r_t = -math.sin(math.radians(2.0 * d_theta)) * r_c

    term_l = dl_p / s_l
    term_c = dc_p / s_c
    term_h = d_h_p / s_h
    return math.sqrt(term_l ** 2 + term_c ** 2 + term_h ** 2 + r_t * term_c * term_h)


def _relative_luminance(hex_color: str) -> float:
    r, g, b = [c / 255.0 for c in hex_to_rgb(hex_color)]

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def wcag_contrast_ratio(hex1: str, hex2: str) -> float:
    """Compute WCAG 2.1 contrast ratio between two hex colors (1.0 .. 21.0)."""
    l1 = _relative_luminance(hex1)
    l2 = _relative_luminance(hex2)
    bright, dark = max(l1, l2), min(l1, l2)
    return (bright + 0.05) / (dark + 0.05)


def pick_accessible_text_color(bg_hex_1: str, bg_hex_2: str) -> tuple[str, float]:
    """Auto-pick light or dark text achieving >= 4.5:1 WCAG contrast against the backdrop."""
    light = "#F8FAFC"
    dark = "#0F172A"
    light_min = min(wcag_contrast_ratio(light, bg_hex_1), wcag_contrast_ratio(light, bg_hex_2))
    dark_min = min(wcag_contrast_ratio(dark, bg_hex_1), wcag_contrast_ratio(dark, bg_hex_2))
    if light_min >= dark_min:
        return light, round(light_min, 2)
    return dark, round(dark_min, 2)


def _describe_color_name(hex_color: str, is_neutral: bool) -> str:
    h, s, v = _hex_to_hsv(hex_color)
    if is_neutral or s < 0.12:
        if v > 0.78:
            return "white"
        if v < 0.22:
            return "black"
        return "silver"
    deg = h * 360.0
    if deg < 18 or deg >= 342:
        return "crimson red"
    if deg < 45:
        return "warm orange"
    if deg < 70:
        return "gold"
    if deg < 160:
        return "emerald green"
    if deg < 195:
        return "teal"
    if deg < 255:
        return "cobalt blue"
    if deg < 295:
        return "royal purple"
    return "rose pink"


def analyze_product_colors(cutout_rgba: Image.Image) -> tuple[ColorAnalysisResult, tuple[float, float, float]]:
    """Run LAB-space k-means (k=5) on opaque product pixels, skipping edges and specular highlights.

    Returns:
        (ColorAnalysisResult, edge_mean_lab)
    """
    rgba = np.array(cutout_rgba.convert("RGBA"), dtype=np.uint8)
    alpha = rgba[..., 3]
    rgb = rgba[..., :3]

    # Ignore semi-transparent border pixels
    eroded = cv2.erode((alpha >= 220).astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    core_mask = eroded if int(np.sum(eroded)) >= 64 else (alpha >= 180)
    if not np.any(core_mask):
        core_mask = alpha > 20
    if not np.any(core_mask):
        fallback_res = ColorAnalysisResult(
            dominant_color="#3B82F6",
            secondary_color="#1D4ED8",
            palette_colors=["#3B82F6"],
            average_luminance=0.45,
            saturation=0.5,
            is_neutral=False,
            product_color_name="cobalt blue",
        )
        return fallback_res, _hex_to_cie_lab("#3B82F6")

    core_rgb = rgb[core_mask]
    # Subsample cleanly before LAB conversion
    if len(core_rgb) > 5000:
        step = max(1, len(core_rgb) // 5000)
        core_rgb = core_rgb[::step]

    core_lab = _rgb_to_cie_lab(core_rgb.reshape(-1, 1, 3)).reshape(-1, 3)

    # Ignore specular highlights (L* > 94 and low chroma < 8) when non-highlight body pixels exist
    chroma = np.hypot(core_lab[:, 1], core_lab[:, 2])
    non_spec = ~((core_lab[:, 0] > 94.0) & (chroma < 8.0))
    if int(np.sum(non_spec)) >= max(32, int(len(core_lab) * 0.2)):
        sample_lab = core_lab[non_spec]
        sample_rgb = core_rgb[non_spec]
    else:
        sample_lab = core_lab
        sample_rgb = core_rgb

    # Edge pixels ring for CIEDE2000 boundary contrast check
    edge_ring = (alpha >= 180) & (~eroded)
    if np.any(edge_ring):
        edge_rgb = rgb[edge_ring][:1500]
        edge_lab_arr = _rgb_to_cie_lab(edge_rgb.reshape(-1, 1, 3)).reshape(-1, 3)
        edge_mean_lab = tuple(float(v) for v in np.median(edge_lab_arr, axis=0))
    else:
        edge_mean_lab = tuple(float(v) for v in np.median(sample_lab, axis=0))

    unique_count = len(np.unique(sample_rgb, axis=0))
    k = max(1, min(5, unique_count))
    if k == 1:
        mean_lab = tuple(float(v) for v in np.mean(sample_lab, axis=0))
        dom_hex = rgb_to_hex(_cie_lab_to_rgb(mean_lab))  # type: ignore[arg-type]
        palette_hex = [dom_hex]
    else:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
        _, labels, centers = cv2.kmeans(
            sample_lab.astype(np.float32),
            k,
            None,
            criteria,
            attempts=4,
            flags=cv2.KMEANS_PP_CENTERS,
        )
        counts = np.bincount(labels.flatten(), minlength=k)
        order = np.argsort(-counts)
        total = float(np.sum(counts))

        palette_hex = []
        vibrant_pick: str | None = None
        for idx in order:
            c_lab = (float(centers[idx][0]), float(centers[idx][1]), float(centers[idx][2]))
            hex_c = rgb_to_hex(_cie_lab_to_rgb(c_lab))
            palette_hex.append(hex_c)
            _, sat, val = _hex_to_hsv(hex_c)
            if vibrant_pick is None and (counts[idx] / total) >= 0.12 and sat >= 0.18 and val >= 0.12:
                vibrant_pick = hex_c

        dom_hex = vibrant_pick or palette_hex[0]

    sec_hex = next((c for c in palette_hex if c != dom_hex), dom_hex)
    _, dom_s, _ = _hex_to_hsv(dom_hex)

    # Compute true mean saturation & luminance across sampled product pixels
    sats = []
    lums = []
    for px in sample_rgb[:: max(1, len(sample_rgb) // 400)]:
        _, ps, pv = colorsys.rgb_to_hsv(px[0] / 255.0, px[1] / 255.0, px[2] / 255.0)
        sats.append(ps)
        lums.append(pv)
    avg_sat = float(np.mean(sats)) if sats else dom_s
    avg_lum = float(np.mean(lums)) if lums else 0.5
    effective_sat = max(dom_s, avg_sat) if dom_s >= 0.14 else avg_sat
    is_neutral = effective_sat < 0.12

    res = ColorAnalysisResult(
        dominant_color=dom_hex,
        secondary_color=sec_hex,
        palette_colors=palette_hex,
        average_luminance=round(avg_lum, 4),
        saturation=round(effective_sat, 4),
        is_neutral=is_neutral,
        product_color_name=_describe_color_name(dom_hex, is_neutral),
    )
    return res, edge_mean_lab  # type: ignore[return-value]


def _enforce_ciede2000_contrast(
    bg_hex: str,
    prod_lab: tuple[float, float, float],
    edge_lab: tuple[float, float, float],
    min_delta_e: float = 25.0,
) -> tuple[str, float]:
    """Shift background lightness/value while preserving hue until CIEDE2000 >= 25 AND WCAG >= 4.5:1."""
    bg_lab = _hex_to_cie_lab(bg_hex)
    cur_de = min(delta_e_ciede2000(bg_lab, prod_lab), delta_e_ciede2000(bg_lab, edge_lab))
    cur_wcag = max(wcag_contrast_ratio("#F8FAFC", bg_hex), wcag_contrast_ratio("#0F172A", bg_hex))
    if cur_de >= min_delta_e and cur_wcag >= 4.5:
        return bg_hex, round(cur_de, 2)

    h, s, _ = _hex_to_hsv(bg_hex)
    avg_prod_l = 0.5 * (prod_lab[0] + edge_lab[0])
    # Preserve hue `h`; avoid mid-gray WCAG dead-zone (~V 0.45-0.65)
    if avg_prod_l >= 28.0:
        val_candidates = [0.24, 0.20, 0.16, 0.12, 0.08, 0.80, 0.86, 0.92]
    else:
        val_candidates = [0.80, 0.86, 0.92, 0.14, 0.10]

    best_hex = bg_hex
    best_de = cur_de
    for cand_v in val_candidates:
        for cand_s in (s, max(0.25, s * 0.75), min(0.95, s * 1.15)):
            cand_hex = _hsv_to_hex(h, cand_s, cand_v)
            cand_lab = _hex_to_cie_lab(cand_hex)
            de = min(delta_e_ciede2000(cand_lab, prod_lab), delta_e_ciede2000(cand_lab, edge_lab))
            wcag = max(wcag_contrast_ratio("#F8FAFC", cand_hex), wcag_contrast_ratio("#0F172A", cand_hex))
            if wcag >= 4.5 and de >= min_delta_e:
                return cand_hex, round(de, 2)
            if wcag >= 4.5 and de > best_de:
                best_de = de
                best_hex = cand_hex

    return best_hex, round(best_de, 2)


def _resolve_category_colors(category: str, custom_accent: str | None) -> tuple[str, str, str]:
    if custom_accent:
        h, s, _ = _hex_to_hsv(custom_accent)
        return (
            _hsv_to_hex(h, max(0.35, s * 0.85), 0.36),
            _hsv_to_hex(h, max(0.42, s * 0.92), 0.16),
            custom_accent,
        )
    key = category.strip().lower()
    for map_k, palette in CATEGORY_ACCENT_MAP.items():
        if map_k in key:
            return palette
    return CATEGORY_ACCENT_MAP["general"]


def generate_palette_suggestions(
    analysis: ColorAnalysisResult,
    edge_lab: tuple[float, float, float],
    category: str = "general",
    custom_accent: str | None = None,
) -> list[PaletteSuggestion]:
    """Generate 4 contrast-safe background palettes for a product."""
    prod_lab = _hex_to_cie_lab(analysis.dominant_color)
    h, s, _ = _hex_to_hsv(analysis.dominant_color)

    if analysis.is_neutral:
        base_1, base_2, base_acc = _resolve_category_colors(category, custom_accent)
        h, s, _ = _hex_to_hsv(base_acc)
        raw_specs = [
            ("monochrome_deep", "Category Signature", base_1, base_2, base_acc),
            (
                "analogous",
                "Analogous Tone",
                _hsv_to_hex(h + 30.0 / 360.0, max(0.40, s * 0.75), 0.34),
                _hsv_to_hex(h - 30.0 / 360.0, max(0.45, s * 0.85), 0.15),
                _hsv_to_hex(h + 25.0 / 360.0, min(0.85, s + 0.15), 0.85),
            ),
            (
                "complementary",
                "Complementary Soft",
                _hsv_to_hex(h + 0.5, max(0.24, s * 0.55), 0.32),
                _hsv_to_hex(h + 0.5, max(0.28, s * 0.62), 0.14),
                _hsv_to_hex(h + 0.5, max(0.35, s * 0.70), 0.78),
            ),
            (
                "triadic_soft",
                "Triadic Studio",
                _hsv_to_hex(h + 120.0 / 360.0, max(0.26, s * 0.58), 0.33),
                _hsv_to_hex(h - 120.0 / 360.0, max(0.32, s * 0.65), 0.14),
                _hsv_to_hex(h + 120.0 / 360.0, max(0.40, s * 0.72), 0.82),
            ),
        ]
    else:
        eff_s = max(0.38, min(0.86, s))
        raw_specs = [
            (
                "monochrome_deep",
                "Monochrome Deep",
                _hsv_to_hex(h, min(0.88, eff_s * 0.92), 0.28),
                _hsv_to_hex(h, min(0.95, eff_s * 1.05), 0.12),
                _hsv_to_hex(h, min(0.95, eff_s * 1.0), 0.88),
            ),
            (
                "analogous",
                "Analogous (±30°)",
                _hsv_to_hex(h + 30.0 / 360.0, eff_s * 0.80, 0.36),
                _hsv_to_hex(h - 30.0 / 360.0, eff_s * 0.90, 0.15),
                _hsv_to_hex(h + 28.0 / 360.0, min(0.90, eff_s * 0.95), 0.88),
            ),
            (
                "complementary",
                "Complementary Soft",
                _hsv_to_hex(h + 0.5, max(0.20, eff_s * 0.72), 0.34),
                _hsv_to_hex(h + 0.5, max(0.24, eff_s * 0.78), 0.15),
                _hsv_to_hex(h + 0.5, max(0.30, eff_s * 0.75), 0.82),
            ),
            (
                "triadic_soft",
                "Triadic Soft",
                _hsv_to_hex(h + 120.0 / 360.0, max(0.22, eff_s * 0.68), 0.34),
                _hsv_to_hex(h - 120.0 / 360.0, max(0.26, eff_s * 0.74), 0.15),
                _hsv_to_hex(h + 120.0 / 360.0, max(0.35, eff_s * 0.78), 0.84),
            ),
        ]

    suggestions: list[PaletteSuggestion] = []
    for strat, label, c1, c2, acc in raw_specs:
        safe_c1, de1 = _enforce_ciede2000_contrast(c1, prod_lab, edge_lab, min_delta_e=25.0)
        safe_c2, de2 = _enforce_ciede2000_contrast(c2, prod_lab, edge_lab, min_delta_e=25.0)
        text_hex, text_ratio = pick_accessible_text_color(safe_c1, safe_c2)
        suggestions.append(
            PaletteSuggestion(
                strategy=strat,  # type: ignore[arg-type]
                label=label,
                bg_color_1=safe_c1,
                bg_color_2=safe_c2,
                accent_color=acc,
                text_color=text_hex,
                contrast_delta_e=round(min(de1, de2), 2),
                text_contrast_ratio=text_ratio,
            )
        )
    return suggestions


def select_palette_for_product(
    cutout_rgba: Image.Image,
    bg_config: BackgroundConfig | None = None,
) -> tuple[ColorAnalysisResult, PaletteSuggestion, list[PaletteSuggestion]]:
    """Analyze product colors and return (analysis, chosen_palette, all_4_suggestions)."""
    cfg = bg_config or BackgroundConfig()
    analysis, edge_lab = analyze_product_colors(cutout_rgba)
    suggestions = generate_palette_suggestions(
        analysis,
        edge_lab=edge_lab,
        category=cfg.category,
        custom_accent=cfg.custom_accent,
    )

    if cfg.mode == "manual" and cfg.manual_bg_color_1:
        c1 = cfg.manual_bg_color_1
        c2 = cfg.manual_bg_color_2 or _hsv_to_hex(_hex_to_hsv(c1)[0], _hex_to_hsv(c1)[1], max(0.10, _hex_to_hsv(c1)[2] * 0.45))
        acc = cfg.custom_accent or c1
        prod_lab = _hex_to_cie_lab(analysis.dominant_color)
        de = min(
            delta_e_ciede2000(_hex_to_cie_lab(c1), prod_lab),
            delta_e_ciede2000(_hex_to_cie_lab(c2), prod_lab),
        )
        txt, ratio = pick_accessible_text_color(c1, c2)
        chosen = PaletteSuggestion(
            strategy="monochrome_deep",
            label="Manual Custom",
            bg_color_1=c1,
            bg_color_2=c2,
            accent_color=acc,
            text_color=txt,
            contrast_delta_e=round(de, 2),
            text_contrast_ratio=ratio,
        )
        return analysis, chosen, suggestions

    if cfg.strategy == "auto":
        # Always match the product's own color family (monochrome_deep / category signature)
        # whenever it clears CIEDE2000 >= 22 (with lightness shift already applied on same hue).
        by_strategy = {s.strategy: s for s in suggestions}
        mono = by_strategy["monochrome_deep"]
        best = max(suggestions, key=lambda s: s.contrast_delta_e)
        chosen = mono if mono.contrast_delta_e >= 22.0 else best
        return analysis, chosen, suggestions

    chosen = next((s for s in suggestions if s.strategy == cfg.strategy), suggestions[0])
    return analysis, chosen, suggestions


def render_product_aware_backdrop(
    width: int,
    height: int,
    palette: PaletteSuggestion,
    focus_center: tuple[int, int] | None = None,
    effect_type: str = "none",
    glow_intensity: float = 0.45,
    phase: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Render radial product-aware gradient (lighter behind product, dark vignette edges) + noise + glow."""
    c1 = np.array(hex_to_rgb(palette.bg_color_1), dtype=np.float32)
    c2 = np.array(hex_to_rgb(palette.bg_color_2), dtype=np.float32)
    fcx, fcy = focus_center or (width // 2, int(round(height * 0.48)))

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = (xx - fcx) / max(1.0, width * 0.55)
    dy = (yy - fcy) / max(1.0, height * 0.55)
    rad = np.clip(np.sqrt(dx * dx + dy * dy), 0.0, 1.35)

    mix = np.clip(rad ** 1.15, 0.0, 1.0)[..., None]
    canvas = c1[None, None, :] * (1.0 - mix) + c2[None, None, :] * mix

    from app.pipeline.video_core import apply_tpdf_dither

    # Dark vignette edges
    edge_dist = np.sqrt(((xx - width * 0.5) / max(1.0, width * 0.5)) ** 2 + ((yy - height * 0.5) / max(1.0, height * 0.5)) ** 2)
    vignette = np.clip(1.03 - 0.28 * (edge_dist ** 1.8), 0.60, 1.03)[..., None]
    canvas = canvas * vignette

    # Triangular PDF dither prevents gradient banding across 8-bit and yuv420p exports
    canvas = apply_tpdf_dither(canvas, seed=seed, lsb_amplitude=1.8)

    if effect_type != "none" or glow_intensity > 0.02:
        canvas = render_procedural_effect(
            canvas_rgb=canvas,
            effect_type=effect_type,
            accent_color=palette.accent_color,
            glow_intensity=glow_intensity,
            focus_center=(fcx, fcy),
            phase=phase,
            seed=seed,
        )
    return canvas


def apply_product_rim_light(
    canvas_rgb: np.ndarray,
    cutout_rgba: Image.Image,
    px: int,
    py: int,
    accent_hex: str,
    strength: float = 0.35,
) -> np.ndarray:
    """Add subtle accent-colored rim light on the outer 2-3px product silhouette edge.

    Opaque interior product pixels (eroded interior) are never tinted or altered.
    """
    if strength <= 0.01:
        return canvas_rgb

    h, w, _ = canvas_rgb.shape
    cut_arr = np.asarray(cutout_rgba if cutout_rgba.mode == "RGBA" else cutout_rgba.convert("RGBA"))
    cw, ch = cutout_rgba.size
    alpha = cut_arr[..., 3].astype(np.float32) / 255.0

    pad = max(12, int(round(min(cw, ch) * 0.04)))
    a_pad = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0.0)
    k = max(11, (pad * 2 - 1) | 1)
    glow = cv2.GaussianBlur(a_pad, (k, k), 0)
    # Keep glow strictly outside solid interior
    outer_rim = np.maximum(0.0, glow - a_pad * 0.88)

    accent = np.array(hex_to_rgb(accent_hex), dtype=np.float32)
    out = canvas_rgb.copy()

    dx0, dy0 = px - pad, py - pad
    dx1, dy1 = dx0 + a_pad.shape[1], dy0 + a_pad.shape[0]
    cx0, cy0 = max(0, dx0), max(0, dy0)
    cx1, cy1 = min(w, dx1), min(h, dy1)
    if cx1 > cx0 and cy1 > cy0:
        sx0, sy0 = cx0 - dx0, cy0 - dy0
        sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
        rim_patch = outer_rim[sy0:sy1, sx0:sx1, None] * (0.65 * strength)
        out[cy0:cy1, cx0:cx1] = np.clip(out[cy0:cy1, cx0:cx1] + rim_patch * accent[None, None, :], 0, 255)

    return out
