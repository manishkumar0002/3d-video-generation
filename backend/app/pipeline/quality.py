"""Image integrity checks (SSIM) to detect altered logos or text."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def compute_masked_ssim(
    reference_rgba: Image.Image,
    candidate_rgb: Image.Image,
    alpha_threshold: int = 200,
) -> float:
    """Compute Structural Similarity Index (SSIM) over opaque foreground pixels.

    Used to verify that logos, labels, and product text were preserved.
    Returns a float in [0.0, 1.0], where 1.0 indicates pixel-identical structure.
    """
    ref_rgba = np.array(reference_rgba.convert("RGBA"), dtype=np.uint8)
    cand_rgb = np.array(candidate_rgb.convert("RGB").resize(reference_rgba.size, Image.Resampling.LANCZOS), dtype=np.uint8)

    mask = ref_rgba[..., 3] >= alpha_threshold
    if int(np.sum(mask)) < 16:
        return 1.0

    ref_gray = cv2.cvtColor(ref_rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float64)
    cand_gray = cv2.cvtColor(cand_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)

    # Neutralize background difference outside the product mask so 11x11 Gaussian windows
    # near the silhouette edge do not penalize identical product pixels against bright/dark walls.
    alpha_f = (ref_rgba[..., 3].astype(np.float64)) / 255.0
    ref_gray = ref_gray * alpha_f + cand_gray * (1.0 - alpha_f)

    eroded_mask = cv2.erode(mask.astype(np.uint8), np.ones((11, 11), dtype=np.uint8), iterations=1) > 0
    eval_mask = eroded_mask if int(np.sum(eroded_mask)) >= 32 else mask

    # Standard Wang et al. (2004) SSIM constants for 8-bit luminance
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = cv2.GaussianBlur(ref_gray, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(cand_gray, (11, 11), 1.5)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(ref_gray * ref_gray, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(cand_gray * cand_gray, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(ref_gray * cand_gray, (11, 11), 1.5) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)

    score = float(np.mean(ssim_map[eval_mask]))
    return max(0.0, min(1.0, score))

