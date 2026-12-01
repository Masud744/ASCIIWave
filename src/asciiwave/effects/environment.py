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


@dataclass
class PetalSystem:
    x0: np.ndarray
    y0: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    sway_amp: np.ndarray
    sway_freq: np.ndarray
    spin_speed: np.ndarray
    phase: np.ndarray
    front: np.ndarray
    brightness: np.ndarray
    is_spark: np.ndarray

    def reset(self) -> None:
        self.x[:] = self.x0
        self.y[:] = self.y0


@dataclass(frozen=True)
class ShootingStarEvent:
    start_col: float
    start_row: float
    end_col: float
    end_row: float
    tail_len: int


def build_stars(canvas: CanvasConfig, env: EnvironmentConfig, seed: int = 17) -> StarField:
    rng = np.random.default_rng(seed)
    horizon_row = int(canvas.rows * canvas.horizon)
    rows = rng.integers(1, max(2, horizon_row - 1), size=env.n_stars)
    cols = rng.integers(0, canvas.cols, size=env.n_stars)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=env.n_stars)
    speed = rng.uniform(0.9, 2.4, size=env.n_stars)
    base_glow = 0.24 + 0.56 * (rng.random(env.n_stars) ** 1.9)
    is_bright = np.zeros(env.n_stars, dtype=bool)
    is_bright[: min(env.n_bright_stars, env.n_stars)] = True
    return StarField(rows, cols, phase, speed, base_glow, is_bright)


def build_shooting_stars(canvas: CanvasConfig, count: int = 12, seed: int = 73) -> list[ShootingStarEvent]:
    rng = np.random.default_rng(seed)
    horizon_row = int(canvas.rows * canvas.horizon)
    events: list[ShootingStarEvent] = []
    for _ in range(count):
        sc = float(rng.uniform(0.08 * canvas.cols, 0.72 * canvas.cols))
        sr = float(rng.uniform(2.0, max(6.0, horizon_row * 0.42)))
        dx = float(rng.uniform(22.0, 42.0))
        dy = float(rng.uniform(10.0, 22.0))
        events.append(
            ShootingStarEvent(
                start_col=sc,
                start_row=sr,
                end_col=min(float(canvas.cols - 2), sc + dx),
                end_row=min(float(horizon_row - 4), sr + dy),
                tail_len=int(rng.integers(5, 9)),
            )
        )
    return events


def build_grass(canvas: CanvasConfig, env: EnvironmentConfig, seed: int = 41) -> GrassField:
    rng = np.random.default_rng(seed)
    n_blades = canvas.cols * env.grass_density_per_col
    depth = rng.random(n_blades) ** 0.85
    order = np.argsort(depth)
    depth = depth[order]

    horizon_row = canvas.rows * canvas.horizon
    bottom_row = float(canvas.rows - canvas.bottom_hud_rows - 1)
    base_row = horizon_row + depth * (bottom_row - horizon_row)
    col = rng.uniform(0.0, float(canvas.cols - 1), size=n_blades)
    height = 5.0 + depth * float(env.blade_steps - 5)
    stiffness = rng.uniform(0.78, 1.28, size=n_blades)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n_blades)

    tint = np.zeros((n_blades, 3), dtype=np.float32)
    tint[:, 0] = 0.36 + 0.26 * depth + rng.uniform(0.0, 0.06, size=n_blades)
    tint[:, 1] = 0.39 + 0.24 * depth
    tint[:, 2] = 0.44 + 0.28 * depth

    return GrassField(base_row, col, height, depth, stiffness, phase, tint)


def build_petals(canvas: CanvasConfig, env: EnvironmentConfig, seed: int = 99) -> PetalSystem:
    rng = np.random.default_rng(seed)
    n = env.n_petals
    sky_limit = float(max(20, canvas.rows - canvas.bottom_hud_rows - 4))
    x0 = rng.uniform(0.0, float(canvas.cols), size=n)
    y0 = rng.uniform(0.0, sky_limit, size=n)
    vx = rng.uniform(4.2, 10.5, size=n)
    vy = rng.uniform(0.8, 3.4, size=n)
    sway_amp = rng.uniform(0.8, 2.6, size=n)
    sway_freq = rng.uniform(0.6, 1.5, size=n)
    spin_speed = rng.uniform(1.8, 4.8, size=n)
    phase = rng.uniform(0.0, 2.0 * np.pi, size=n)
    front = rng.random(n) < 0.36
    brightness = rng.uniform(0.55, 1.0, size=n)
    is_spark = rng.random(n) < 0.20
    return PetalSystem(
        x0=x0,
        y0=y0,
        x=x0.copy(),
        y=y0.copy(),
        vx=vx,
        vy=vy,
        sway_amp=sway_amp,
        sway_freq=sway_freq,
        spin_speed=spin_speed,
        phase=phase,
        front=front,
        brightness=brightness,
        is_spark=is_spark,
    )


def step_petals(
    petals: PetalSystem,
    dt: float,
    wind_strength: float,
    canvas: CanvasConfig,
) -> None:
    """Integrate petal positions forward monotonically so wind easing never reverses flow."""
    if dt <= 0.0:
        return
    speed_mult = 0.65 + 0.90 * wind_strength
    sky_limit = float(max(20, canvas.rows - canvas.bottom_hud_rows - 2))
    petals.x = (petals.x + petals.vx * speed_mult * dt) % float(canvas.cols)
    petals.y = (petals.y + petals.vy * (0.75 + 0.35 * wind_strength) * dt) % sky_limit


def render_stars(grid: FrameGrid, stars: StarField, t: float) -> None:
    twinkle = 0.58 + 0.42 * np.sin(t * stars.speed + stars.phase)
    intensity = np.clip(stars.base_glow * twinkle, 0.08, 1.0)
    for i in range(len(stars.rows)):
        r = int(stars.rows[i])
        c = int(stars.cols[i])
        val = float(intensity[i])
        if stars.is_bright[i]:
            ch = "+" if val > 0.45 else "*"
            color = (val * 0.94, val * 0.96, min(1.0, val * 1.08))
        else:
            ch = "*" if val > 0.46 else "."
            color = (val * 0.82, val * 0.86, val * 0.98)
        grid.set_cell(r, c, ch, color)


def render_shooting_stars(
    grid: FrameGrid,
    events: list[ShootingStarEvent],
    env: EnvironmentConfig,
    t: float,
) -> None:
    """Draw occasional diagonal meteor streaks across the upper sky."""
    if not events:
        return
    interval = env.shooting_star_interval
    duration = env.shooting_star_duration
    cycle_idx = int(t // interval)
    local_t = t - cycle_idx * interval
    if not (0.2 <= local_t <= 0.2 + duration):
        return

    prog = (local_t - 0.2) / duration
    ev = events[cycle_idx % len(events)]
    head_c = ev.start_col + (ev.end_col - ev.start_col) * prog
    head_r = ev.start_row + (ev.end_row - ev.start_row) * prog
    dc = (ev.end_col - ev.start_col) / max(ev.tail_len * 3.0, 1.0)
    dr = (ev.end_row - ev.start_row) / max(ev.tail_len * 3.0, 1.0)

    # Smooth fade-in and fade-out along the streak lifetime
    envelope = float(np.sin(np.pi * prog))
    for k in range(ev.tail_len):
        frac = 1.0 - (k / ev.tail_len)
        c = int(round(head_c - k * dc))
        r = int(round(head_r - k * dr))
        glow = envelope * (frac ** 1.6)
        if glow < 0.08:
            continue
        ch = "*" if k == 0 else ("+" if k == 1 else ("-" if k < 4 else "."))
        grid.set_cell(r, c, ch, (0.95 * glow, 0.97 * glow, min(1.0, 1.08 * glow)))


def render_grass(
    grid: FrameGrid,
    grass: GrassField,
    t: float,
    wind_strength: float,
    foreground_only: bool,
    bottom_hud_rows: int = 5,
) -> None:
    depth_mask = grass.depth >= 0.50 if foreground_only else grass.depth < 0.50
    indices = np.where(depth_mask)[0]
    max_grass_row = grid.rows - bottom_hud_rows

    for idx in indices:
        base_r = float(grass.base_row[idx])
        base_c = float(grass.col[idx])
        height = float(grass.height[idx])
        depth = float(grass.depth[idx])
        stiff = float(grass.stiffness[idx])
        ph = float(grass.phase[idx])

        # Coherent left-to-right wind gust wave keeps the whole field flowing in one direction
        gust = 0.5 + 0.5 * np.sin(0.095 * base_c - 2.35 * t)
        micro = 0.14 * np.sin(2.6 * t + ph)
        bend = (0.45 + 0.85 * gust + micro) * wind_strength / stiff
        total_lean = max(0.25, bend * 2.7)

        steps = max(2, int(round(height)))
        for s in range(steps):
            frac = s / max(steps - 1, 1)
            curve = frac * frac
            r = int(round(base_r - frac * height * (1.0 - 0.14 * min(1.0, abs(total_lean)))))
            c = int(round(base_c + total_lean * curve * (0.45 + 0.55 * depth)))
            if not (0 <= r < max_grass_row and 0 <= c < grid.cols):
                continue

            slope = total_lean * frac
            if frac > 0.86:
                ch = "'" if slope > 0.5 else "."
            elif slope > 0.55:
                ch = "/"
            else:
                ch = "|"

            shade = (0.46 + 0.54 * frac) * (0.55 + 0.45 * depth)
            tint = grass.tint[idx]
            color = (float(tint[0] * shade), float(tint[1] * shade), float(tint[2] * shade))
            grid.set_cell(r, c, ch, color)


def render_petals(
    grid: FrameGrid,
    petals: PetalSystem,
    t: float,
    horizon: float,
    bottom_hud_rows: int,
    front: bool,
) -> int:
    """Draw drifting petals and sparks; fade softly near the grass horizon so grass stays clean."""
    indices = np.where(petals.front == front)[0]
    w = float(grid.cols)
    horizon_row = grid.rows * horizon
    max_row = grid.rows - bottom_hud_rows
    drawn = 0

    for idx in indices:
        x = petals.x[idx] % w
        y = petals.y[idx] + petals.sway_amp[idx] * np.sin(petals.sway_freq[idx] * t + petals.phase[idx])
        r = int(round(y))
        c = int(round(x))
        if not (0 <= r < max_row and 0 <= c < grid.cols):
            continue

        # Fade out gradually inside the grass field instead of cutting across grass blades in bright red
        grass_fade = 1.0
        if r > horizon_row:
            grass_fade = float(np.clip(1.0 - (r - horizon_row) / 14.0, 0.0, 1.0))
        if grass_fade <= 0.08:
            continue

        b = float(petals.brightness[idx]) * grass_fade
        if petals.is_spark[idx]:
            ch = "*" if (int(t * 6 + idx) % 3 == 0) else "."
            color = (0.86 * b, 0.90 * b, 1.0 * b)
        else:
            glyph_idx = int(t * petals.spin_speed[idx] + petals.phase[idx]) % len(PETAL_GLYPHS)
            ch = PETAL_GLYPHS[glyph_idx]
            color = (0.92 * b, 0.14 * b, 0.21 * b)

        grid.set_cell(r, c, ch, color)
        drawn += 1

    return drawn
