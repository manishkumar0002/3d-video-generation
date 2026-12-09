"""Recover an opaque product and a separate soft effects matte from RGB footage."""

import cv2
import numpy as np
from PIL import Image


def video_shot_boundaries(frames: list[np.ndarray]) -> list[int]:
    """Locate hard edits using a small RGB image so motion inside a shot can stay continuous."""
    boundaries = [0]
    previous = cv2.resize(frames[0], (60, 100), interpolation=cv2.INTER_AREA)
    for i, frame in enumerate(frames[1:], 1):
        current = cv2.resize(frame, (60, 100), interpolation=cv2.INTER_AREA)
        delta = cv2.absdiff(current, previous)
        if delta.mean() >= 25.0 and (delta.max(axis=2) > 35).mean() >= 0.40:
            boundaries.append(i)
        previous = current
    return boundaries + [len(frames)]


def stabilize_subject_mask(mask: np.ndarray) -> np.ndarray:
    """Fill segmentation gaps inside a mostly convex product silhouette."""
    core = (mask >= 128).astype(np.uint8)
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    main = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(main)
    area, hull_area = cv2.contourArea(main), cv2.contourArea(hull)
    # Repair wedge-shaped gaps in reflective products. Keep the original contour
    # for strongly concave silhouettes so open spaces between parts remain open.
    outline = hull if area >= 0.79 * hull_area else main
    interior = np.zeros_like(core)
    cv2.drawContours(interior, [outline], -1, 1, thickness=cv2.FILLED)
    interior = cv2.erode(interior, np.ones((5, 5), dtype=np.uint8))
    return np.maximum(mask, interior.astype(np.float32) * 255.0)


def _align_visible_body(reference: np.ndarray, target: np.ndarray) -> np.ndarray | None:
    """Align the upper body even when texture motion or a missing base confuses optical flow."""
    _, y_ref, _, height = cv2.boundingRect(reference)
    _, y_target, _, target_height = cv2.boundingRect(target)
    shift_y = y_target - y_ref
    if abs(shift_y) > height * 0.10 or target_height < height * 0.55:
        return None
    rows = np.rint(y_ref + height * np.linspace(0.18, 0.50, 12)).astype(int)
    samples = []
    for row in rows:
        source_x = np.flatnonzero(reference[row])
        target_x = np.flatnonzero(target[row + shift_y])
        if source_x.size > 2 and target_x.size > 2:
            samples.append((row, (source_x[0] + source_x[-1]) * 0.5,
                            (target_x[0] + target_x[-1]) * 0.5,
                            (target_x[-1] - target_x[0]) / (source_x[-1] - source_x[0])))
    if len(samples) < 8:
        return None
    y, source_midpoints, target_midpoints, ratios = np.array(samples).T
    scale_x = float(np.median(ratios))
    if not 0.84 <= scale_x <= 1.16 or np.std(ratios) > 0.12:
        return None
    deltas = target_midpoints - scale_x * source_midpoints
    shear, shift_x = np.polyfit(y, deltas, 1)
    if abs(shear) > 0.30 or np.max(np.abs(deltas - (shear * y + shift_x))) > 4.0:
        return None
    return np.array([[scale_x, shear, shift_x], [0, 1, shift_y]], dtype=np.float32)


def repair_subject_keyframes(
    masks: dict[int, np.ndarray], grays: list[np.ndarray], flow: cv2.DISOpticalFlow,
) -> None:
    """Use neighboring views to repair abrupt area changes on a stable subject."""
    if len(masks) < 5:
        return
    indices = np.array(list(masks))
    h, w = next(iter(masks.values())).shape
    fw, fh = grays[0].shape[::-1]
    small_masks = {
        i: (cv2.resize(mask, (fw, fh), interpolation=cv2.INTER_AREA) >= 128).astype(np.uint8)
        for i, mask in masks.items()
    }
    areas = np.array([small_masks[i].sum() for i in indices], dtype=np.float32)
    median = float(np.median(areas))
    q1, q3 = np.percentile(areas, (25, 75))
    if q1 < 0.85 * q3 or median < 50:
        return
    stable = indices[np.abs(areas - median) <= 0.08 * median]
    max_gap = max(4, int(np.median(np.diff(indices)) * 6))

    for i, area in zip(indices, areas):
        if 0.92 * median <= area <= 1.08 * median:
            continue
        left, right = stable[stable < i], stable[stable > i]
        candidates = [int(side) for side in (
            left[-1] if left.size else i, right[0] if right.size else i,
        ) if 0 < abs(side - i) <= max_gap]
        guides, weights = [], []
        for ref in candidates:
            ref_gray, target_gray = grays[ref], grays[i]
            if cv2.absdiff(ref_gray, target_gray).mean() > 42:
                continue
            matrix = _align_visible_body(small_masks[ref], small_masks[i])
            if matrix is None:
                field = flow.calc(ref_gray, target_gray, None)
                ys, xs = np.nonzero(cv2.erode(small_masks[ref], np.ones((9, 9), dtype=np.uint8)))
                if xs.size < 30:
                    continue
                step = max(1, xs.size // 900)
                ys, xs = ys[::step], xs[::step]
                points = np.column_stack((xs, ys)).astype(np.float32)
                moved = points + field[ys, xs]
                matrix, inliers = cv2.estimateAffinePartial2D(points, moved, ransacReprojThreshold=2.0)
                if matrix is None or inliers.mean() < 0.45:
                    continue
            guide = cv2.warpAffine(small_masks[ref], matrix, (fw, fh), flags=cv2.INTER_NEAREST)
            body_overlap = np.count_nonzero(guide & small_masks[i])
            if body_overlap < 0.83 * min(area, guide.sum()):
                continue
            # Flow is computed at a smaller size. Convert the affine to source coordinates.
            matrix[0, 1] *= (w / fw) / (h / fh)
            matrix[1, 0] *= (h / fh) / (w / fw)
            matrix[:, 2] *= (w / fw, h / fh)
            aligned = cv2.warpAffine(masks[ref], matrix, (w, h), flags=cv2.INTER_LINEAR)
            guides.append(aligned)
            weights.append(1.0 / abs(ref - i))
        if not guides:
            continue
        guide = np.average(guides, axis=0, weights=weights).astype(np.float32)
        if area < median:
            support = np.clip((guide - 146.0) / 82.0, 0, 1)
            masks[i] = np.maximum(masks[i], 255.0 * support)
        else:
            permitted = cv2.dilate(guide, np.ones((9, 9), dtype=np.uint8))
            masks[i] = np.minimum(masks[i], permitted)


def _clean_plate(
    frames: list[np.ndarray], masks: list[np.ndarray], indices: list[int], size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    samples = np.stack([cv2.resize(frames[i], size, interpolation=cv2.INTER_AREA) for i in indices])
    exclusion = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    available = np.stack([
        cv2.dilate(cv2.resize(masks[i], size, interpolation=cv2.INTER_AREA), exclusion) < 20
        for i in indices
    ])
    luminance = np.stack([cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY) for sample in samples])
    order = np.argsort(np.where(available, luminance, 256), axis=0)
    counts = available.sum(axis=0)
    yy, xx = np.indices(counts.shape)
    observed_plate = samples[order[np.maximum(counts - 1, 0) // 3, yy, xx], yy, xx]
    missing = (counts == 0).astype(np.uint8)
    if missing.all():
        return np.zeros_like(observed_plate), np.zeros_like(counts, dtype=np.float32)
    filled = cv2.inpaint(observed_plate, missing, 3, cv2.INPAINT_TELEA)
    # Remove texture and residual particles from the plate without spreading a thin
    # band of questionable colors into the region frequently covered by the product.
    plate = cv2.GaussianBlur(cv2.medianBlur(filled, 5), (0, 0), 4.0)
    confidence = np.clip(counts.astype(np.float32) / max(3, len(indices) * 0.22), 0, 1)
    return plate, cv2.GaussianBlur(confidence, (0, 0), 2)


def _solid_particle_shapes(
    frame: np.ndarray, contrast: np.ndarray, residual: np.ndarray, separation: np.ndarray, scale: float,
) -> np.ndarray:
    """Trace compact objects across both the lit and dark halves of their silhouette."""
    shape = (residual >= 17.0) & ((contrast >= 15.0) | (residual >= 48.0)) & (separation >= 0.58)
    strong = (contrast >= 38.0) & (residual >= 34.0)
    k = max(3, int(round(3.0 / scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(closed)
    max_area = closed.size * 0.036
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 24, 58), np.ones((5, 5), dtype=np.uint8)) > 0
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        large = area >= closed.size * 0.006
        max_aspect = 2.35 if large else 3.0
        if not (8 <= area <= max_area and max(w, h) <= max_aspect * min(w, h) and area >= 0.32 * w * h):
            continue
        if np.count_nonzero(strong[y:y + h, x:x + w]) < 0.22 * area:
            continue
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 1.50 * area:
            continue
        # Join highlight and shadow over small concavities. Keep a more irregular
        # silhouette inside its observed boundary.
        boundary = hull if hull_area <= 1.24 * area else contour
        outline = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(outline, [boundary], -1, 1, thickness=1, offset=(-x, -y))
        # The matte should follow a visible source edge. Large smooth lighting
        # patches can otherwise pass the clean-plate residual test as particles.
        source_edges = edges[y:y + h, x:x + w]
        minimum_support = 0.57 if large else 0.38
        if np.count_nonzero(source_edges & (outline > 0)) < minimum_support * np.count_nonzero(outline):
            continue
        cv2.drawContours(filled, [boundary], -1, 255, thickness=cv2.FILLED)
    return cv2.GaussianBlur(filled, (3, 3), 0).astype(np.float32) / 255.0


def _local_background(
    frame: np.ndarray, subject: np.ndarray, size: tuple[int, int],
) -> np.ndarray:
    reduced = cv2.resize(frame, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    outside = 1.0 - cv2.resize(subject, size, interpolation=cv2.INTER_AREA)
    # Normalize the blur by visible background samples so the main product cannot
    # create a duplicate highlight or silhouette in the estimated background.
    weight = cv2.GaussianBlur(outside, (0, 0), 4.5)
    surround = cv2.GaussianBlur(reduced * outside[..., None], (0, 0), 4.5)
    local = surround / np.maximum(weight[..., None], 0.025)
    return cv2.resize(local, frame.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)


def recover_video_effects(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    sample_indices: list[int],
    black_background: np.ndarray | None = None,
) -> list[Image.Image]:
    """Build source-aligned RGBA without keying dark product pixels by their color."""
    source_h, source_w = frames[0].shape[:2]
    effect_scale = min(1.0, 900 / max(source_h, source_w))
    w, h = max(1, round(source_w * effect_scale)), max(1, round(source_h * effect_scale))
    downsample = (w, h) != (source_w, source_h)
    scale = min(1.0, 320 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    if black_background is None:
        plate, confidence = _clean_plate(frames, masks, sample_indices, size)
        plate = cv2.resize(plate, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        confidence = cv2.resize(confidence, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        plate = np.broadcast_to(black_background.astype(np.float32), (h, w, 3))

    # Fade effects out at the source boundary, where film grain and broad spill
    # otherwise reveal a rectangular crop on a new background.
    yy = np.minimum(np.arange(h), np.arange(h)[::-1]) / max(1.0, h * 0.033)
    xx = np.minimum(np.arange(w), np.arange(w)[::-1]) / max(1.0, w * 0.022)
    edge = np.minimum(np.clip(xx, 0, 1)[None, :], np.clip(yy, 0, 1)[:, None]).astype(np.float32)
    upper = np.maximum(255.0 - plate, 24.0)
    output: list[Image.Image] = []
    for frame, mask in zip(frames, masks):
        native_subject = np.clip((mask - 40.0) / 144.0, 0.0, 1.0)
        subject = cv2.resize(native_subject, (w, h), interpolation=cv2.INTER_AREA) if downsample else native_subject
        effect_frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if downsample else frame
        rgb = effect_frame.astype(np.float32)
        delta = rgb - plate
        positive = np.maximum.reduce(cv2.split(delta / upper))
        local_delta = rgb - _local_background(effect_frame, subject, size)
        contrast = np.maximum.reduce([np.abs(channel) for channel in cv2.split(local_delta)])
        magnitude = np.maximum.reduce([np.abs(channel) for channel in cv2.split(delta)])
        near = cv2.distanceTransform((subject < 0.65).astype(np.uint8), cv2.DIST_L2, 5)
        separation = np.clip((near - 2.0) / max(4.0, 4.5 / scale), 0, 1)
        # The solid layer traces detached textured objects across both their
        # highlight and shadow. A distinct layer represents translucent smoke.
        solid = _solid_particle_shapes(effect_frame, contrast, magnitude, separation, scale)

        if black_background is not None:
            # Soft light on black is premultiplied. Recover the light contribution
            # outside the opaque subject and keep the original body color inside.
            light = np.clip((positive - 0.025) / 0.975, 0, 1)
            effect = light * (1.0 + 0.55 * (1.0 - light)) * edge
            foreground = np.clip(plate + delta / np.maximum(light[..., None], 0.04), 0.0, 255.0)
        else:
            local_luma = cv2.cvtColor(local_delta, cv2.COLOR_RGB2GRAY)
            plate_luma = cv2.cvtColor(delta, cv2.COLOR_RGB2GRAY)

            # Particles need independent structure in the live frame. Plate
            # differences alone readily turn the old product position into a ghost.
            detail = np.clip((contrast - 9.0) / 30.0, 0, 1)
            concurs = (local_luma * plate_luma > 0).astype(np.float32)
            particle = detail * np.clip((magnitude - 16.0) / 48.0, 0, 1) * concurs
            particle *= np.clip((np.abs(local_luma) - 8.0) / 28.0, 0, 1)
            particle = np.maximum(
                confidence * particle,
                (1.0 - confidence) * np.clip((np.abs(local_luma) - 13.0) / 55.0, 0, 0.85),
            )
            # Reconstruct soft smoke and glints separately from solid particles.
            # Constrain the color correction so weak plate errors can't create fringe colors.
            light = np.clip((positive - 0.025) * 1.20, 0, 0.76)
            vapour = light * np.clip((local_luma - 1.0) / 25.0, 0, 1) * confidence
            vapour = np.maximum(vapour, (1.0 - confidence) * np.clip((local_luma - 4.0) / 105.0, 0, 0.38))
            effect = np.maximum(particle, vapour) * separation * edge
            lift = np.clip(delta * (1.0 / np.maximum(light[..., None], 0.16) - 1.0), -32.0, 65.0)
            lift_weight = (confidence * vapour / np.maximum(np.maximum(particle, vapour), 0.05))[..., None]
            foreground = np.clip(rgb + lift * lift_weight, 0, 255)

        color_shift = foreground - rgb
        if downsample:
            effect = cv2.resize(effect, (source_w, source_h), interpolation=cv2.INTER_LINEAR)
            solid = cv2.resize(solid, (source_w, source_h), interpolation=cv2.INTER_LINEAR)
            color_shift = cv2.resize(color_shift, (source_w, source_h), interpolation=cv2.INTER_LINEAR)
        # Opaque bodies and particles take their source RGB directly. Rematting
        # only applies to the translucent effect contribution outside that coverage.
        source_coverage = np.maximum(native_subject, solid)
        effect *= 1.0 - source_coverage
        alpha = source_coverage + effect
        rgba = np.empty((source_h, source_w, 4), dtype=np.uint8)
        rgba[..., :3] = frame
        rgba[..., 3] = np.rint(alpha * 255.0).astype(np.uint8)
        adjust = (effect > 1 / 255) & (rgba[..., 3] < 255)
        fraction = effect[adjust] / alpha[adjust]
        color = frame[adjust] + color_shift[adjust] * fraction[:, None]
        rgba[adjust, :3] = np.clip(np.rint(color), 0, 255).astype(np.uint8)
        # Keep a few source-color pixels around the edge for chroma subsampling.
        # Empty distant RGB otherwise consumes bits on backdrop the viewer can't see.
        visible = cv2.dilate((rgba[..., 3] > 0).astype(np.uint8), np.ones((5, 5), dtype=np.uint8))
        rgba[visible == 0, :3] = 0
        output.append(Image.fromarray(rgba))
    return output
