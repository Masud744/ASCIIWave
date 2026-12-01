from dataclasses import dataclass

import numpy as np

from asciiwave.config import CanvasConfig, EnvironmentConfig, PETAL_GLYPHS
from asciiwave.renderer import FrameGrid


@dataclass(frozen=True)
class StarField:
    rows: np.ndarray
    cols: np.ndarray
    phase: np.ndarray
    speed: np.ndarray
    base_glow: np.ndarray
    is_bright: np.ndarray


@dataclass(frozen=True)
class GrassField:
    base_row: np.ndarray
    col: np.ndarray
    height: np.ndarray
    depth: np.ndarray
    stiffness: np.ndarray
    phase: np.ndarray
    tint: np.ndarray


@dataclass(frozen=True)
class PetalSystem:
    x0: np.ndarray
    y0: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    sway_amp: np.ndarray
    sway_freq: np.ndarray
    spin_speed: np.ndarray
    phase: np.ndarray
    front: np.ndarray
    brightness: np.ndarray
    is_spark: np.ndarray


def build_stars(canvas: CanvasConfig, env: EnvironmentConfig, seed: int = 17) -> StarField:
    rng = np.random.default_rng(seed)
    horizon_row = int(canvas.rows * canvas.horizon)
    rows = rng.integers(0, max(1, horizon_row - 2), size=env.n_stars)
    cols = rng.integers(0, canvas.cols, size=env.n_stars)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=env.n_stars)
    speed = rng.uniform(0.8, 2.6, size=env.n_stars)
    base_glow = 0.16 + 0.36 * (rng.random(env.n_stars) ** 2.2)
    is_bright = np.zeros(env.n_stars, dtype=bool)
    is_bright[: min(env.n_bright_stars, env.n_stars)] = True
    return StarField(rows, cols, phase, speed, base_glow, is_bright)


def build_grass(canvas: CanvasConfig, env: EnvironmentConfig, seed: int = 41) -> GrassField:
    rng = np.random.default_rng(seed)
    n_blades = canvas.cols * env.grass_density_per_col
    depth = rng.random(n_blades) ** 0.85
    order = np.argsort(depth)
    depth = depth[order]

    horizon_row = canvas.rows * canvas.horizon
    bottom_row = float(canvas.rows - 1)
    base_row = horizon_row + depth * (bottom_row - horizon_row)
    col = rng.uniform(0.0, float(canvas.cols - 1), size=n_blades)
    height = 4.0 + depth * float(env.blade_steps - 4)
    stiffness = rng.uniform(0.7, 1.35, size=n_blades)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_blades)

    # Cool moonlit-silver grass with subtle crimson reflections near foreground
    tint = np.zeros((n_blades, 3), dtype=np.float32)
    tint[:, 0] = 0.34 + 0.28 * depth + rng.uniform(0.0, 0.08, size=n_blades)
    tint[:, 1] = 0.36 + 0.24 * depth
    tint[:, 2] = 0.40 + 0.28 * depth

    return GrassField(base_row, col, height, depth, stiffness, phase, tint)


def build_petals(canvas: CanvasConfig, env: EnvironmentConfig, seed: int = 99) -> PetalSystem:
    rng = np.random.default_rng(seed)
    n = env.n_petals
    x0 = rng.uniform(0.0, float(canvas.cols), size=n)
    y0 = rng.uniform(0.0, float(canvas.rows), size=n)
    vx = rng.uniform(3.8, 10.5, size=n)
    vy = rng.uniform(1.0, 4.2, size=n)
    sway_amp = rng.uniform(1.0, 3.6, size=n)
    sway_freq = rng.uniform(0.6, 1.8, size=n)
    spin_speed = rng.uniform(2.0, 5.5, size=n)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
    front = rng.random(n) < 0.38
    brightness = rng.uniform(0.55, 1.0, size=n)
    is_spark = rng.random(n) < 0.16
    return PetalSystem(x0, y0, vx, vy, sway_amp, sway_freq, spin_speed, phase, front, brightness, is_spark)


def render_stars(grid: FrameGrid, stars: StarField, t: float) -> None:
    twinkle = 0.55 + 0.45 * np.sin(t * stars.speed + stars.phase)
    intensity = np.clip(stars.base_glow * twinkle, 0.05, 1.0)
    for i in range(len(stars.rows)):
        r = int(stars.rows[i])
        c = int(stars.cols[i])
        val = float(intensity[i])
        if stars.is_bright[i]:
            ch = "+" if val > 0.32 else "*"
            color = (val * 0.92, val * 0.95, min(1.0, val * 1.05))
        else:
            ch = "*" if val > 0.35 else "."
            color = (val * 0.78, val * 0.82, val * 0.94)
        grid.set_cell(r, c, ch, color)


def render_grass(
    grid: FrameGrid,
    grass: GrassField,
    t: float,
    wind_strength: float,
    foreground_only: bool,
    silhouette: np.ndarray | None = None,
) -> None:
    cols = float(grid.cols)
    depth_mask = grass.depth >= 0.58 if foreground_only else grass.depth < 0.58
    indices = np.where(depth_mask)[0]

    for idx in indices:
        base_r = float(grass.base_row[idx])
        base_c = float(grass.col[idx])
        height = float(grass.height[idx])
        depth = float(grass.depth[idx])
        stiff = float(grass.stiffness[idx])
        ph = float(grass.phase[idx])

        # Traveling wind gust wave moving left-to-right across the field
        gust = 0.5 + 0.5 * np.sin(0.085 * base_c - 2.1 * t + 0.4 * ph)
        bend = (0.35 + 0.95 * gust) * wind_strength / stiff
        sway = 0.25 * np.sin(3.1 * t + ph + 0.1 * base_c)
        total_lean = bend * 2.8 + sway

        steps = max(2, int(round(height)))
        for s in range(steps):
            frac = s / max(steps - 1, 1)
            curve = frac * frac
            r = int(round(base_r - frac * height * (1.0 - 0.16 * min(1.0, abs(total_lean)))))
            c = int(round(base_c + total_lean * curve * (0.4 + 0.6 * depth)))
            if not (0 <= r < grid.rows and 0 <= c < grid.cols):
                continue
            if silhouette is not None and silhouette[r, c] and not foreground_only:
                continue

            slope = total_lean * frac
            if frac > 0.86:
                ch = "'" if slope > 0.5 else "."
            elif slope > 0.65:
                ch = "/"
            elif slope < -0.55:
                ch = "\\"
            else:
                ch = "|"

            shade = (0.48 + 0.52 * frac) * (0.55 + 0.45 * depth)
            tint = grass.tint[idx]
            color = (float(tint[0] * shade), float(tint[1] * shade), float(tint[2] * shade))
            grid.set_cell(r, c, ch, color)


def render_petals(
    grid: FrameGrid,
    petals: PetalSystem,
    t: float,
    wind_strength: float,
    front: bool,
) -> int:
    """Draw drifting crimson petals and silver sparks; return count drawn."""
    indices = np.where(petals.front == front)[0]
    w = float(grid.cols)
    h = float(grid.rows)
    drawn = 0

    for idx in indices:
        speed_mult = 0.65 + 1.15 * wind_strength
        x = (petals.x0[idx] + petals.vx[idx] * speed_mult * t) % w
        y = (
            petals.y0[idx]
            + petals.vy[idx] * t
            + petals.sway_amp[idx] * np.sin(petals.sway_freq[idx] * t + petals.phase[idx])
        ) % h
        r = int(y)
        c = int(x)
        if not (0 <= r < grid.rows and 0 <= c < grid.cols):
            continue

        b = float(petals.brightness[idx])
        if petals.is_spark[idx]:
            ch = "*" if (int(t * 6 + idx) % 3 == 0) else "."
            color = (0.85 * b, 0.88 * b, 0.98 * b)
        else:
            glyph_idx = int(t * petals.spin_speed[idx] + petals.phase[idx]) % len(PETAL_GLYPHS)
            ch = PETAL_GLYPHS[glyph_idx]
            color = (0.94 * b, 0.14 * b, 0.21 * b)

        grid.set_cell(r, c, ch, color)
        drawn += 1

    return drawn
