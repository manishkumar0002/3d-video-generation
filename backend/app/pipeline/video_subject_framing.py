"""Fit isolated moving subjects to a box while preserving their motion."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app.pipeline.compositor import PlacementPlan


def subject_bounds(cutout: Image.Image) -> np.ndarray | None:
    """Return normalized bounds of the main subject and its substantial features."""
    alpha = np.asarray(cutout.getchannel("A"))
    height, width = alpha.shape
    scale = min(1.0, 240 / max(width, height))
    reduced = cv2.resize(alpha, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    count, _, stats, _ = cv2.connectedComponentsWithStats((reduced >= 96).astype(np.uint8))
    if count < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 8:
        return None
    parts = stats[1:]
    parts = parts[parts[:, cv2.CC_STAT_AREA] >= max(8, parts[:, cv2.CC_STAT_AREA].max() * 0.018)]
    x, y, w, h = parts[:, :4].T
    return np.array([x.min(), y.min(), (x + w).max(), (y + h).max()]) / np.tile(reduced.shape[::-1], 2)


@dataclass(frozen=True)
class SubjectMotion:
    times: np.ndarray
    track: np.ndarray
    opening: tuple[int, int, int, int]
    floor_start: int
    floor_end: int
    source_size: tuple[int, int]
    fill: float
    reference_extent: float
    grounded: bool
    depth_track: np.ndarray

    @classmethod
    def from_samples(
        cls,
        samples: list[Image.Image],
        opening: tuple[int, int, int, int],
        floor_start: int,
        floor_end: int,
        source_size: tuple[int, int],
        product_scale: float,
    ) -> "SubjectMotion":
        positions = np.linspace(0, 1, len(samples))
        observations = [(t, box) for t, image in zip(positions, samples) if (box := subject_bounds(image)) is not None]
        if observations:
            times, boxes = zip(*observations)
            track = np.array(boxes)
        else:
            times, track = (0.0,), np.array([[0.0, 0.0, 1.0, 1.0]])
        # Convex smoothing keeps jumps in noisy key edges out of the camera motion.
        padded = np.pad(track, ((1, 1), (0, 0)), mode="edge")
        track = padded[:-2] * 0.18 + track * 0.64 + padded[2:] * 0.18
        sizes = (track[:, 2:] - track[:, :2]) * source_size
        x0, y0, x1, y1 = opening
        extents = np.max(sizes / (x1 - x0, y1 - y0), axis=1)
        tall = sizes[:, 1] > 1.20 * sizes[:, 0]
        floorward = (track[:, 3] > 0.89) & (sizes[:, 1] > 0.65 * source_size[1])
        widths = sizes[:, 0] / (x1 - x0)
        far, near = np.percentile(widths, (10, 90))
        depth_track = np.full(len(track), 0.54)
        if near - far >= max(0.025, far * 0.12):
            depth_track = 0.27 + 0.51 * np.clip((widths - far) / (near - far), 0, 1)
        return cls(
            np.array(times), track, opening, floor_start, floor_end, source_size,
            0.90 + 0.08 * (product_scale - 0.35) / 0.65,
            float(np.percentile(extents, 85)), bool(np.mean(tall & floorward) >= 0.70), depth_track,
        )

    def place(self, cutout: Image.Image, time: float) -> tuple[PlacementPlan, Image.Image, bool]:
        x0, y0, x1, y1 = self.opening
        width, height = x1 - x0, y1 - y0
        source_w, source_h = self.source_size
        tracked = np.array([np.interp(time, self.times, column) for column in self.track.T])
        actual = subject_bounds(cutout)
        present = actual is not None
        bounds = tracked if actual is None else actual
        actual_w, actual_h = (bounds[2:] - bounds[:2]) * self.source_size
        extent = max((tracked[2] - tracked[0]) * source_w / width, (tracked[3] - tracked[1]) * source_h / height)

        # Compress extreme changes in distance, while preserving the subject's approach.
        zoom = self.fill / self.reference_extent * (self.reference_extent / extent) ** 0.68
        # Keep a clear approach across the floor as the subject grows. A fixed
        # contact point makes an approaching animal look like it walks in place.
        floor_progress = np.interp(time, self.times, self.depth_track) if self.grounded else 0.54
        floor_y = round(self.floor_start + (self.floor_end - self.floor_start) * floor_progress)
        available_h = floor_y - y0 if self.grounded else height
        zoom = min(zoom, width / actual_w, available_h / actual_h)

        close_up = 0.0
        if present and not self.grounded:
            # An already cropped approach should meet the opening, not end in a
            # rectangular source edge floating in the middle of the box.
            source_edges = np.maximum(bounds[:2], 1 - bounds[2:])
            close_up = float(np.clip((0.07 - source_edges.max()) / 0.045, 0, 1))
            cover = max(width / source_w, height / source_h)
            zoom += close_up * max(0, cover - zoom)

        center_x, center_y = (tracked[:2] + tracked[2:]) / 2
        target_x = x0 + width * (0.5 + 0.40 * (center_x - 0.5) * (1 - close_up))
        target_y = y0 + height * (0.5 + 0.48 * (center_y - 0.5) * (1 - close_up))
        dx = target_x - (bounds[0] + bounds[2]) * source_w * zoom / 2
        dy = target_y - (bounds[1] + bounds[3]) * source_h * zoom / 2
        if self.grounded:
            # Keep the stance near the floor while retaining a little paw lift.
            contact = 0.70 * bounds[3] + 0.30 * tracked[3]
            dy = floor_y - contact * source_h * zoom
        if actual_w * zoom <= width:
            dx = float(np.clip(dx, x0 - bounds[0] * source_w * zoom, x1 - bounds[2] * source_w * zoom))
        if actual_h * zoom <= height:
            dy = float(np.clip(dy, y0 - bounds[1] * source_h * zoom, y1 - bounds[3] * source_h * zoom))

        px, py = max(x0, round(dx)), max(y0, round(dy))
        right, bottom = min(x1, round(dx + source_w * zoom)), min(y1, round(dy + source_h * zoom))
        # Resample only the visible region, even when the source is enlarged past the lip.
        image = cutout.transform(
            (right - px, bottom - py), Image.Transform.EXTENT,
            ((px - dx) / zoom, (py - dy) / zoom, (right - dx) / zoom, (bottom - dy) / zoom),
            Image.Resampling.BICUBIC,
        )
        subject_center = (bounds[0] + bounds[2]) * source_w / 2
        if self.grounded and present:
            foot_bottom = min(source_h, round(bounds[3] * source_h))
            foot_top = max(0, foot_bottom - max(3, round(actual_h * 0.045)))
            foot_alpha = np.asarray(cutout.crop((0, foot_top, source_w, foot_bottom)).getchannel("A"))
            _, foot_x = np.where(foot_alpha > 150)
            if foot_x.size:
                subject_center = float(foot_x.mean())
        subject_center = round(dx + subject_center * zoom)
        contact_y = round(dy + bounds[3] * source_h * zoom)
        plan = PlacementPlan(
            px, py, image.width, image.height,
            int(np.clip(subject_center, x0, x1 - 1)),
            int(np.clip(contact_y + 2, self.floor_start, self.floor_end - 1)) if self.grounded else floor_y,
            max(10, round(actual_w * zoom * (0.21 if self.grounded else 0.42))),
            max(4, round((self.floor_end - self.floor_start) * (0.055 if self.grounded else 0.10))),
        )
        return plan, image, present
