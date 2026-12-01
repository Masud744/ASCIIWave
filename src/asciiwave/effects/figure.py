from math import tau

import numpy as np

from asciiwave.config import (
    DARK_TO_BRIGHT_RAMP,
    EnvironmentConfig,
    FigureLayout,
    Palette,
    WindConfig,
)
from asciiwave.image_prep import PreparedFigure
from asciiwave.renderer import FrameGrid


def compute_wind_strength(t: float, wind: WindConfig) -> float:
    """Slow, smooth one-directional breeze swell in [0.40, 0.94]."""
    primary = 0.5 + 0.5 * np.sin(0.24 * t + 0.35)
    gust = 0.5 + 0.5 * np.sin(0.54 * t + 1.1)
    raw = wind.base_speed * (0.70 + 0.30 * primary) + wind.gust_speed * (gust ** 2)
    return float(np.clip(raw, 0.40, 0.94))


def render_figure_layer(
    grid: FrameGrid,
    fig: PreparedFigure,
    layout: FigureLayout,
    wind_cfg: WindConfig,
    env_cfg: EnvironmentConfig,
    palette: Palette,
    t: float,
    wind_strength: float,
    supersample: int = 3,
) -> np.ndarray:
    """Composite the Scarlet Huntress onto the grid without wiping background layers."""
    sh, sw, _ = fig.rgb.shape
    rows, cols = layout.rows, layout.cols

    v_grid, u_grid = np.mgrid[0:rows, 0:cols].astype(np.float32)
    u = u_grid / max(cols - 1, 1)
    v = v_grid / max(rows - 1, 1)

    # Sample baseline weights at cell centers so pinned armor never shears into moving cloth
    cy = np.clip(np.round((v_grid + 0.5) * supersample - 0.5).astype(np.int32), 0, sh - 1)
    cx = np.clip(np.round((u_grid + 0.5) * supersample - 0.5).astype(np.int32), 0, sw - 1)
    cell_weight = fig.wind_weight[cy, cx]

    # Coherent single-direction silk cloth wave flowing across cloak and hair
    phase = tau * (1.75 * u + 0.95 * v - t / wind_cfg.wave_period)
    ripple = 0.76 * np.sin(phase) + 0.24 * np.sin(2.0 * phase + 0.45)

    # Combine steady rightward wind stretch with full traveling vertical & horizontal billows
    dx_cells = (0.35 + 0.85 * ripple) * wind_strength * wind_cfg.max_dx_cells * cell_weight
    dy_cells = np.sin(phase + 1.35) * wind_strength * wind_cfg.max_dy_cells * cell_weight

    # Bilinear interpolation in supersampled space keeps curved cloak waves smooth rather than stair-stepped
    fx = np.clip((u_grid + 0.5 - dx_cells) * supersample - 0.5, 0.0, float(sw - 1))
    fy = np.clip((v_grid + 0.5 - dy_cells) * supersample - 0.5, 0.0, float(sh - 1))
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, sw - 1)
    y1 = np.minimum(y0 + 1, sh - 1)
    wx = (fx - x0)[:, :, None]
    wy = (fy - y0)[:, :, None]

    sampled_rgb = (
        fig.rgb[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + fig.rgb[y0, x1] * wx * (1.0 - wy)
        + fig.rgb[y1, x0] * (1.0 - wx) * wy
        + fig.rgb[y1, x1] * wx * wy
    )
    sampled_luma = (
        fig.luma[y0, x0] * (1.0 - wx[:, :, 0]) * (1.0 - wy[:, :, 0])
        + fig.luma[y0, x1] * wx[:, :, 0] * (1.0 - wy[:, :, 0])
        + fig.luma[y1, x0] * (1.0 - wx[:, :, 0]) * wy[:, :, 0]
        + fig.luma[y1, x1] * wx[:, :, 0] * wy[:, :, 0]
    )

    sx = np.rint(fx).astype(np.int32)
    sy = np.rint(fy).astype(np.int32)
    sampled_sil = fig.silhouette[sy, sx]
    sampled_blade = fig.blade_mask[sy, sx]
    sampled_crimson = fig.crimson_mask[sy, sx]
    sampled_weight = fig.wind_weight[sy, sx]

    # Traveling cloth-fold crest highlights make wave ripples clearly visible inside the red fabric
    wave_crest = np.sin(phase + 0.6)
    cloth_shimmer = np.where(sampled_weight > 0.08, 1.0 + 0.34 * wave_crest * sampled_weight, 1.0)

    sampled_rgb = np.power(np.clip(sampled_rgb, 0.0, 1.0), 0.78)
    crimson_lifted = np.clip(sampled_rgb * np.array([1.65, 0.95, 1.0], dtype=np.float32), 0.0, 1.0)
    crimson_lifted = np.maximum(crimson_lifted, np.array([0.24, 0.03, 0.045], dtype=np.float32))
    crimson_lifted = np.clip(crimson_lifted * cloth_shimmer[:, :, None], 0.0, 1.0)

    sampled_rgb = np.where(
        sampled_crimson[:, :, None],
        crimson_lifted,
        np.clip(sampled_rgb * 1.22 * np.where(sampled_weight[:, :, None] > 0.08, cloth_shimmer[:, :, None], 1.0), 0.0, 1.0),
    )

    sampled_luma = np.clip(np.power(np.clip(sampled_luma, 0.0, 1.0), 0.70) * 1.20, 0.0, 1.0)
    sampled_luma = np.where(sampled_crimson, np.maximum(sampled_luma, 0.25), sampled_luma)
    sampled_luma = np.clip(sampled_luma * np.where(sampled_weight > 0.08, 1.0 + 0.36 * wave_crest * sampled_weight, 1.0), 0.0, 1.0)

    # Periodic rapier glint sweep from hilt to tip
    hx, hy = fig.blade_hilt[0] / supersample, fig.blade_hilt[1] / supersample
    tx, ty = fig.blade_tip[0] / supersample, fig.blade_tip[1] / supersample
    vx, vy = tx - hx, ty - hy
    seg_len_sq = max(vx * vx + vy * vy, 1e-6)
    blade_proj = ((u_grid + 0.5 - hx) * vx + (v_grid + 0.5 - hy) * vy) / seg_len_sq

    glint_phase = (t % env_cfg.glint_interval) / env_cfg.glint_duration
    glint_active = 0.0 <= glint_phase <= 1.25
    glint_head_rc: tuple[int, int] | None = None

    if glint_active:
        band = np.exp(-((blade_proj - glint_phase) / 0.08) ** 2) * (blade_proj >= -0.05) * (blade_proj <= 1.08)
        glint_mask = sampled_blade * band
        warm = np.array(palette.warm_white, dtype=np.float32)
        sampled_rgb = np.clip(sampled_rgb + glint_mask[:, :, None] * warm * 1.05, 0.0, 1.0)
        sampled_luma = np.clip(sampled_luma + glint_mask * 0.90, 0.0, 1.0)
        if 0.0 <= glint_phase <= 1.0:
            gr = int(round(layout.row_offset + hy + glint_phase * vy))
            gc = int(round(layout.col_offset + hx + glint_phase * vx))
            glint_head_rc = (gr, gc)

    ramp_len = len(DARK_TO_BRIGHT_RAMP)
    ramp_indices = np.array([ord(c) - 32 for c in DARK_TO_BRIGHT_RAMP], dtype=np.int32)
    bright_idx = np.clip((sampled_luma * (ramp_len - 1)).astype(np.int32), 1, ramp_len - 1)
    glyph_codes = np.where(sampled_sil, ramp_indices[bright_idx], 0)

    r0, r1 = layout.row_offset, layout.row_offset + rows
    c0, c1 = layout.col_offset, layout.col_offset + cols

    rr0, rr1 = max(0, r0), min(grid.rows, r1)
    cc0, cc1 = max(0, c0), min(grid.cols, c1)
    sr0, sr1 = rr0 - r0, rr1 - r0
    sc0, sc1 = cc0 - c0, cc1 - c0

    slice_sil = sampled_sil[sr0:sr1, sc0:sc1]
    grid.glyphs[rr0:rr1, cc0:cc1] = np.where(
        slice_sil,
        glyph_codes[sr0:sr1, sc0:sc1],
        grid.glyphs[rr0:rr1, cc0:cc1],
    )
    grid.rgb[rr0:rr1, cc0:cc1] = np.where(
        slice_sil[:, :, None],
        sampled_rgb[sr0:sr1, sc0:sc1],
        grid.rgb[rr0:rr1, cc0:cc1],
    )

    canvas_sil = np.zeros((grid.rows, grid.cols), dtype=bool)
    canvas_sil[rr0:rr1, cc0:cc1] = slice_sil

    if glint_head_rc is not None:
        _draw_star_flare(grid, glint_head_rc[0], glint_head_rc[1], palette.warm_white)

    return canvas_sil


def _draw_star_flare(
    grid: FrameGrid,
    row: int,
    col: int,
    color: tuple[float, float, float],
) -> None:
    offsets = (
        (0, 0, "*", 1.0),
        (-1, 0, "|", 0.78),
        (1, 0, "|", 0.78),
        (0, -1, "-", 0.78),
        (0, 1, "-", 0.78),
        (0, -2, ".", 0.48),
        (0, 2, ".", 0.48),
    )
    for dr, dc, ch, intensity in offsets:
        c_scaled = (color[0] * intensity, color[1] * intensity, color[2] * intensity)
        grid.set_cell(row + dr, col + dc, ch, c_scaled)
