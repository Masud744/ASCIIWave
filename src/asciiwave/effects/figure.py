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
    """Smooth oscillatory breeze with rolling gusts in [0.12, 1.0]."""
    primary = 0.5 + 0.5 * np.sin(0.65 * t)
    gust = 0.5 + 0.5 * np.sin(1.45 * t + 0.9)
    raw = wind.base_speed * (0.55 + 0.45 * primary) + wind.gust_speed * (gust ** 2)
    return float(np.clip(raw, 0.12, 1.0))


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
    """Render the Scarlet Huntress onto the ASCII grid and return her canvas silhouette."""
    sh, sw, _ = fig.rgb.shape
    rows, cols = layout.rows, layout.cols

    v_grid, u_grid = np.mgrid[0:rows, 0:cols].astype(np.float32)
    u = u_grid / max(cols - 1, 1)
    v = v_grid / max(rows - 1, 1)

    # Sample baseline weights at cell centers so pinned armor never shears into moving cloth
    cy = np.clip(np.round((v_grid + 0.5) * supersample - 0.5).astype(np.int32), 0, sh - 1)
    cx = np.clip(np.round((u_grid + 0.5) * supersample - 0.5).astype(np.int32), 0, sw - 1)
    cell_weight = fig.wind_weight[cy, cx]

    phase1 = tau * (1.35 * u + 0.72 * v - t / wind_cfg.wave_period)
    phase2 = tau * (2.55 * u - 1.15 * v - 1.45 * t / wind_cfg.wave_period)

    dx_cells = (
        (0.72 * np.sin(phase1) + 0.28 * np.sin(phase2) + 0.28)
        * wind_strength
        * wind_cfg.max_dx_cells
        * cell_weight
    )
    dy_cells = (
        (0.65 * np.cos(0.9 * phase1) + 0.35 * np.sin(phase2))
        * wind_strength
        * wind_cfg.max_dy_cells
        * cell_weight
    )

    sx = np.clip(np.round((u_grid + 0.5 - dx_cells) * supersample - 0.5).astype(np.int32), 0, sw - 1)
    sy = np.clip(np.round((v_grid + 0.5 - dy_cells) * supersample - 0.5).astype(np.int32), 0, sh - 1)

    sampled_rgb = fig.rgb[sy, sx].copy()
    sampled_luma = fig.luma[sy, sx].copy()
    sampled_sil = fig.silhouette[sy, sx]
    sampled_blade = fig.blade_mask[sy, sx]
    sampled_crimson = fig.crimson_mask[sy, sx]

    # Gamma lift and crimson saturation boost keep dark armor folds and red cape vivid in ASCII
    sampled_rgb = np.power(np.clip(sampled_rgb, 0.0, 1.0), 0.80)
    sampled_rgb = np.where(
        sampled_crimson[:, :, None],
        np.clip(sampled_rgb * np.array([1.48, 0.90, 0.94], dtype=np.float32), 0.0, 1.0),
        np.clip(sampled_rgb * 1.18, 0.0, 1.0),
    )
    sampled_luma = np.clip(np.power(np.clip(sampled_luma, 0.0, 1.0), 0.72) * 1.18, 0.0, 1.0)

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
        band = np.exp(-((blade_proj - glint_phase) / 0.075) ** 2) * (blade_proj >= -0.05) * (blade_proj <= 1.08)
        glint_mask = sampled_blade * band
        warm = np.array(palette.warm_white, dtype=np.float32)
        sampled_rgb = np.clip(
            sampled_rgb + glint_mask[:, :, None] * warm * 0.95,
            0.0,
            1.0,
        )
        sampled_luma = np.clip(sampled_luma + glint_mask * 0.85, 0.0, 1.0)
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

    # Protect edge cases where layout sits near grid bounds
    rr0, rr1 = max(0, r0), min(grid.rows, r1)
    cc0, cc1 = max(0, c0), min(grid.cols, c1)
    sr0, sr1 = rr0 - r0, rr1 - r0
    sc0, sc1 = cc0 - c0, cc1 - c0

    grid.glyphs[rr0:rr1, cc0:cc1] = glyph_codes[sr0:sr1, sc0:sc1]
    grid.rgb[rr0:rr1, cc0:cc1] = np.where(
        sampled_sil[sr0:sr1, sc0:sc1, None],
        sampled_rgb[sr0:sr1, sc0:sc1],
        0.0,
    )

    canvas_sil = np.zeros((grid.rows, grid.cols), dtype=bool)
    canvas_sil[rr0:rr1, cc0:cc1] = sampled_sil[sr0:sr1, sc0:sc1]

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
        (-1, 0, "|", 0.72),
        (1, 0, "|", 0.72),
        (0, -1, "-", 0.72),
        (0, 1, "-", 0.72),
        (0, -2, ".", 0.42),
        (0, 2, ".", 0.42),
    )
    for dr, dc, ch, intensity in offsets:
        c_scaled = (color[0] * intensity, color[1] * intensity, color[2] * intensity)
        grid.set_cell(row + dr, col + dc, ch, c_scaled)
