from dataclasses import dataclass

import numpy as np


def make_tileable_noise(size: int, power: float, seed: int) -> np.ndarray:
    """Generate seamless tileable 2D fractal noise evenly distributed across [0, 1]."""
    rng = np.random.default_rng(seed)
    freq = np.fft.fftfreq(size)
    ky, kx = np.meshgrid(freq, freq, indexing="ij")
    radius = np.hypot(kx, ky)
    radius[0, 0] = 1.0

    spectrum = (rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))) / (radius ** (power * 0.5))
    spectrum[0, 0] = 0.0
    field = np.fft.ifft2(spectrum).real

    flat = field.ravel()
    ranks = np.empty_like(flat)
    ranks[np.argsort(flat)] = np.linspace(0.0, 1.0, flat.size, dtype=np.float32)
    return ranks.reshape(size, size).astype(np.float32)


def sample_noise(noise: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bilinearly sample a tileable [0, 1] noise grid at arbitrary wrapped coordinates."""
    n = noise.shape[0]
    fx = (u % 1.0) * n
    fy = (v % 1.0) * n
    x0 = np.floor(fx).astype(np.int32) % n
    y0 = np.floor(fy).astype(np.int32) % n
    x1 = (x0 + 1) % n
    y1 = (y0 + 1) % n
    wx = fx - np.floor(fx)
    wy = fy - np.floor(fy)

    return (
        noise[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + noise[y0, x1] * wx * (1.0 - wy)
        + noise[y1, x0] * (1.0 - wx) * wy
        + noise[y1, x1] * wx * wy
    )


@dataclass(frozen=True)
class SkyShootingStar:
    start_x: float
    start_y: float
    end_x: float
    end_y: float


@dataclass(frozen=True)
class SkyFrame:
    rgb: np.ndarray
    moon_vis: float
    cloud_cover: np.ndarray
    hero_mask: np.ndarray  # Moon orb, shooting star, and sharp pine treeline stay clean over ASCII


class BlueHourSky:
    """Blue-hour sky with drifting 2-layer clouds, moon occlusion, stars, and pine treeline."""

    def __init__(self, width: int, height: int, horizon_ratio: float = 0.43) -> None:
        self.width = width
        self.height = height
        self.horizon_y = int(round(height * horizon_ratio))

        self.noise_a = make_tileable_noise(256, power=3.5, seed=101)
        self.noise_b = make_tileable_noise(256, power=3.1, seed=209)
        self.mottle_noise = make_tileable_noise(256, power=3.2, seed=317)

        yy, xx = np.mgrid[0 : self.horizon_y, 0:width].astype(np.float32)
        self.sky_u = xx / float(width)
        self.sky_v = yy / float(max(self.horizon_y, 1))
        self.sky_up = 1.0 - self.sky_v

        self.moon_x = 0.67
        self.moon_y = 0.36
        aspect = width / float(max(self.horizon_y, 1))
        self.moon_dist = np.hypot((self.sky_u - self.moon_x) * aspect, self.sky_v - self.moon_y)

        self.zenith = np.array([0.04, 0.10, 0.28], dtype=np.float32)
        self.skyline = np.array([0.15, 0.33, 0.68], dtype=np.float32)
        self.cloud_dark = np.array([0.065, 0.145, 0.35], dtype=np.float32)
        self.cloud_lit = np.array([0.56, 0.74, 1.0], dtype=np.float32)
        self.moon_color = np.array([0.97, 0.99, 1.0], dtype=np.float32)

        rng = np.random.default_rng(55)
        n_stars = 95
        self.star_y = rng.integers(3, max(8, int(self.horizon_y * 0.72)), size=n_stars)
        self.star_x = rng.integers(3, width - 3, size=n_stars)
        self.star_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)
        self.star_speed = rng.uniform(0.9, 2.4, size=n_stars)
        self.star_glow = rng.uniform(0.45, 1.0, size=n_stars)

        self.shooting_stars = self._build_shooting_stars(rng)
        self.treeline_heights = self._build_treeline(rng)

    def _build_shooting_stars(self, rng: np.random.Generator, count: int = 12) -> list[SkyShootingStar]:
        events: list[SkyShootingStar] = []
        for _ in range(count):
            sx = float(rng.uniform(0.08 * self.width, 0.60 * self.width))
            sy = float(rng.uniform(0.06 * self.horizon_y, 0.40 * self.horizon_y))
            dx = float(rng.uniform(0.16 * self.width, 0.30 * self.width))
            dy = float(rng.uniform(0.10 * self.horizon_y, 0.22 * self.horizon_y))
            events.append(SkyShootingStar(sx, sy, min(self.width - 4.0, sx + dx), min(self.horizon_y - 14.0, sy + dy)))
        return events

    def _build_treeline(self, rng: np.random.Generator) -> np.ndarray:
        x = np.arange(self.width, dtype=np.float32)
        heights = np.full(self.width, 5.0, dtype=np.float32)
        n_trees = max(140, int(self.width * 0.45))
        centers = rng.uniform(-4.0, float(self.width) + 4.0, size=n_trees)
        widths = rng.uniform(3.2, 7.8, size=n_trees)
        peaks = rng.uniform(11.0, 32.0, size=n_trees)
        for cx, hw, ph in zip(centers, widths, peaks):
            dist = np.abs(x - cx)
            # Concave conical pine shape gives sharp treetop needles instead of flat blocks
            taper = np.maximum(0.0, 1.0 - dist / hw) ** 1.35
            bough = 0.88 + 0.12 * np.sin(dist * 3.1)
            heights = np.maximum(heights, taper * ph * bough)
        return heights

    def compute_frame(self, t: float) -> SkyFrame:
        """Compute sky RGB, moon visibility [0.05, 1.0], cloud cover, and crisp hero mask."""
        slide_a = t * 0.015
        slide_b = t * 0.024
        ua = self.sky_u * 1.15 - slide_a
        va = self.sky_v * 0.85 + t * 0.002
        ub = self.sky_u * 1.85 - slide_b + 0.31
        vb = self.sky_v * 1.10 - t * 0.001

        dense = 0.62 * sample_noise(self.noise_a, ua, va) + 0.38 * sample_noise(self.noise_b, ub, vb)

        moon_cloud = float(
            0.62 * sample_noise(
                self.noise_a,
                np.array([self.moon_x * 1.15 - slide_a]),
                np.array([self.moon_y * 0.85 + t * 0.002]),
            )[0]
            + 0.38 * sample_noise(
                self.noise_b,
                np.array([self.moon_x * 1.85 - slide_b + 0.31]),
                np.array([self.moon_y * 1.10 - t * 0.001]),
            )[0]
        )
        moon_vis = float(np.clip((0.68 - moon_cloud) / 0.24, 0.05, 1.0))

        moon_halo_far = np.exp(-self.moon_dist / 0.28)
        moon_halo_near = np.exp(-self.moon_dist / 0.095)
        cover = np.clip((dense - 0.42) / 0.30, 0.0, 1.0)
        cover = np.clip(cover * (1.0 - 0.32 * moon_halo_near * moon_vis), 0.0, 1.0)

        # Fluffy bright cloud ridges with silver rim lighting near the moon
        ridge = np.clip((0.72 - dense) * 1.8, 0.0, 1.0)
        edge_glow = np.clip(1.0 - np.abs(dense - 0.53) * 3.4, 0.0, 1.0)
        lit = np.clip(
            0.22 * ridge
            + (0.62 * moon_halo_far + 0.48 * edge_glow * moon_halo_far) * (0.25 + 0.75 * moon_vis),
            0.0,
            1.0,
        )
        cloud_rgb = self.cloud_dark[None, None, :] + lit[:, :, None] * (self.cloud_lit - self.cloud_dark)[None, None, :]

        clear_sky = self.skyline[None, None, :] + (self.sky_up[:, :, None] ** 0.82) * (self.zenith - self.skyline)[None, None, :]
        clear_sky = np.clip(
            clear_sky + moon_halo_far[:, :, None] * np.array([0.14, 0.22, 0.36], dtype=np.float32) * moon_vis,
            0.0,
            1.0,
        )

        # Crisp moon orb + soft glow halo
        disc = np.clip((0.044 - self.moon_dist) / 0.007, 0.0, 1.0)
        moon_glow = 0.55 * np.exp(-self.moon_dist / 0.085)
        moon_layer = np.clip(disc * 1.25 + moon_glow, 0.0, 1.0)[:, :, None] * self.moon_color[None, None, :]

        sky_behind = np.clip(clear_sky + moon_layer * (0.25 + 0.75 * moon_vis), 0.0, 1.0)
        sky = sky_behind * (1.0 - cover[:, :, None] * 0.86) + cloud_rgb * (cover[:, :, None] * 0.86)

        # Let crisp moon orb shine cleanly through thin cloud haze
        sky = np.clip(sky + disc[:, :, None] * self.moon_color[None, None, :] * (0.18 + 0.82 * moon_vis), 0.0, 1.0)

        twinkle = 0.55 + 0.45 * np.sin(t * self.star_speed + self.star_phase)
        star_vis = self.star_glow * twinkle * (1.0 - cover[self.star_y, self.star_x] * 0.92)
        sky[self.star_y, self.star_x] = np.clip(
            sky[self.star_y, self.star_x] + star_vis[:, None] * np.array([0.90, 0.95, 1.0], dtype=np.float32),
            0.0,
            1.0,
        )

        meteor_mask = self._draw_shooting_star(sky, t)

        yy_sky = np.arange(self.horizon_y, dtype=np.float32)[:, None]
        tree_top = self.horizon_y - self.treeline_heights[None, :]
        in_tree = yy_sky >= tree_top
        tree_rgb = np.array([0.018, 0.036, 0.082], dtype=np.float32) + moon_vis * np.array([0.012, 0.024, 0.052], dtype=np.float32)
        sky = np.where(in_tree[:, :, None], tree_rgb[None, None, :], sky)

        hero_mask = (disc > 0.35) | in_tree | meteor_mask
        return SkyFrame(rgb=np.clip(sky, 0.0, 1.0), moon_vis=moon_vis, cloud_cover=cover, hero_mask=hero_mask)

    def _draw_shooting_star(self, sky: np.ndarray, t: float) -> np.ndarray:
        mask = np.zeros((self.horizon_y, self.width), dtype=bool)
        interval = 4.2
        duration = 0.65
        idx = int(t // interval)
        local_t = t - idx * interval
        if not (0.15 <= local_t <= 0.15 + duration):
            return mask

        prog = (local_t - 0.15) / duration
        ev = self.shooting_stars[idx % len(self.shooting_stars)]
        hx = ev.start_x + (ev.end_x - ev.start_x) * prog
        hy = ev.start_y + (ev.end_y - ev.start_y) * prog
        dx = (ev.end_x - ev.start_x) * 0.28
        dy = (ev.end_y - ev.start_y) * 0.28
        env = float(np.sin(np.pi * prog))

        steps = 20
        for s in range(steps):
            frac = 1.0 - s / steps
            px = int(round(hx - dx * (s / steps)))
            py = int(round(hy - dy * (s / steps)))
            if 0 <= py < self.horizon_y and 0 <= px < self.width:
                glow = env * (frac ** 1.45)
                sky[py, px] = np.clip(sky[py, px] + glow * np.array([0.95, 0.98, 1.0], dtype=np.float32), 0.0, 1.0)
                mask[py, px] = True
                if s < 5 and py + 1 < self.horizon_y:
                    sky[py + 1, px] = np.clip(sky[py + 1, px] + glow * 0.55, 0.0, 1.0)
        return mask
