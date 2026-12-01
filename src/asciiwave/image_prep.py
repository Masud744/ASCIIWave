from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class PreparedFigure:
    rgb: np.ndarray          # (H, W, 3) float32 in [0, 1]
    luma: np.ndarray         # (H, W) float32 in [0, 1]
    silhouette: np.ndarray   # (H, W) bool
    wind_weight: np.ndarray  # (H, W) float32 in [0, 1]
    crimson_mask: np.ndarray # (H, W) bool
    blade_hilt: tuple[float, float]
    blade_tip: tuple[float, float]
    blade_mask: np.ndarray   # (H, W) bool


def _box_blur(field: np.ndarray, radius: int) -> np.ndarray:
    img = Image.fromarray(np.clip(field * 255.0, 0, 255).astype(np.uint8))
    blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
    return np.asarray(blurred, dtype=np.float32) / 255.0


def _distance_to_segment(
    xs: np.ndarray,
    ys: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    vx, vy = p1[0] - p0[0], p1[1] - p0[1]
    seg_len_sq = max(vx * vx + vy * vy, 1e-6)
    proj = ((xs - p0[0]) * vx + (ys - p0[1]) * vy) / seg_len_sq
    t = np.clip(proj, 0.0, 1.0)
    dx = xs - (p0[0] + t * vx)
    dy = ys - (p0[1] + t * vy)
    return np.hypot(dx, dy), proj


def _build_wind_masks(
    rgb: np.ndarray,
    silhouette: np.ndarray,
    blade_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    h, w, _ = rgb.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = xs / max(w - 1, 1)
    ny = ys / max(h - 1, 1)

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    redness = r - 0.5 * (g + b)
    crimson = silhouette & (redness > 0.11) & (r > 0.14)

    # Dilate crimson slightly so thin silver rim highlights on billowing cloak edges move with the fabric
    cloak_glow = _box_blur(crimson.astype(np.float32), radius=3) > 0.14
    cloak_zone = cloak_glow & silhouette & ~blade_mask

    # Keep central torso, both gauntlets/hands, and legs anchored, while freeing all crimson dress folds
    armor_pin = (nx > 0.27) & (nx < 0.54) & (ny > 0.24) & (ny < 0.64) & ~crimson
    legs_pin = (nx > 0.30) & (nx < 0.52) & (ny >= 0.60) & ~crimson
    left_hand_pin = (nx > 0.54) & (nx < 0.64) & (ny > 0.43) & (ny < 0.58) & (redness < 0.09)

    anchor_dist = np.hypot((nx - 0.41) * 1.15, np.maximum(ny - 0.36, 0.0) * 0.85)
    cloak_dist = np.clip((anchor_dist - 0.08) / 0.34, 0.25, 1.0)
    cloak_weight = np.where(
        cloak_zone & ~armor_pin & ~legs_pin & ~left_hand_pin,
        cloak_dist,
        0.0,
    )

    # Flowing silver hair sweeps out to the right above the shoulder pauldron
    pauldron_pin = (nx > 0.36) & (nx < 0.54) & (ny > 0.235) & (ny < 0.36)
    hair_region = (
        silhouette
        & (nx >= 0.43)
        & (ny >= 0.12)
        & (ny <= 0.335)
        & ~pauldron_pin
    )
    hair_ramp = np.clip((nx - 0.43) / 0.25, 0.0, 1.0)
    hair_weight = np.where(hair_region, hair_ramp, 0.0)

    # Subtle bottom coat-tail sway without moving knees, boots, or left hand
    coat_tail = (
        silhouette
        & (nx >= 0.48)
        & (nx <= 0.74)
        & (ny >= 0.59)
        & (ny <= 0.74)
        & ~blade_mask
        & ~left_hand_pin
    )
    tail_weight = np.where(coat_tail, np.clip((nx - 0.48) / 0.24, 0.0, 0.58), 0.0)

    combined = np.maximum.reduce([cloak_weight, hair_weight, tail_weight])
    combined = np.where(blade_mask | left_hand_pin | pauldron_pin | armor_pin | legs_pin, 0.0, combined)
    smoothed = _box_blur(combined, radius=2)
    wind_weight = np.clip(
        np.where(silhouette & ~blade_mask & ~left_hand_pin & ~armor_pin & ~legs_pin, smoothed, 0.0),
        0.0,
        1.0,
    )

    return wind_weight.astype(np.float32), crimson


def load_figure(
    image_path: Path,
    sample_cols: int,
    sample_rows: int,
    supersample: int = 3,
) -> PreparedFigure:
    """Load and segment the source character into supersampled arrays for clean UV warping."""
    if not image_path.exists():
        raise FileNotFoundError(f"Character artwork not found: {image_path}")

    w = sample_cols * supersample
    h = sample_rows * supersample
    img = Image.open(image_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    rgb = np.asarray(img, dtype=np.float32) / 255.0

    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    max_ch = rgb.max(axis=2)
    silhouette = max_ch > 0.045

    # Normalized rapier endpoints measured from assets/scarlet_huntress.png
    hilt = (0.256 * (w - 1), 0.482 * (h - 1))
    tip = (0.815 * (w - 1), 0.797 * (h - 1))

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dist, proj = _distance_to_segment(xs, ys, hilt, tip)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    redness = r - 0.5 * (g + b)
    blade_mask = (
        silhouette
        & (dist <= 1.25 * supersample)
        & (proj >= 0.0)
        & (proj <= 1.01)
        & (luma > 0.25)
        & (redness < 0.10)
    )

    wind_weight, crimson_mask = _build_wind_masks(rgb, silhouette, blade_mask)

    return PreparedFigure(
        rgb=rgb,
        luma=luma.astype(np.float32),
        silhouette=silhouette,
        wind_weight=wind_weight,
        crimson_mask=crimson_mask,
        blade_hilt=hilt,
        blade_tip=tip,
        blade_mask=blade_mask,
    )
