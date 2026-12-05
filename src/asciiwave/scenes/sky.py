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
    hero_mask: np.ndarray


class BlueHourSky:
    """Volumetric blue-hour sky with billowing cumulus clouds, moon occlusion, stars, and pine forest."""

    def __init__(self, width: int, height: int, horizon_ratio: float = 0.44) -> None:
        self.width = width
        self.height = height
        self.horizon_y = int(round(height * horizon_ratio))

        self.noise_a = make_tileable_noise(256, power=3.4, seed=101)
        self.noise_b = make_tileable_noise(256, power=2.9, seed=209)
        self.noise_c = make_tileable_noise(256, power=2.5, seed=419)
        self.mottle_noise = make_tileable_noise(256, power=3.2, seed=317)

        yy, xx = np.mgrid[0 : self.horizon_y, 0:width].astype(np.float32)
        self.sky_u = xx / float(width)
        self.sky_v = yy / float(max(self.horizon_y, 1))
        self.sky_up = 1.0 - self.sky_v

        self.moon_x = 0.66
        self.moon_y = 0.34
        aspect = width / float(max(self.horizon_y, 1))
        self.moon_dist = np.hypot((self.sky_u - self.moon_x) * aspect, self.sky_v - self.moon_y)

        self.zenith = np.array([0.022, 0.060, 0.195], dtype=np.float32)
        self.skyline = np.array([0.090, 0.235, 0.545], dtype=np.float32)
        self.cloud_belly = np.array([0.032, 0.072, 0.215], dtype=np.float32)
        self.cloud_mid = np.array([0.135, 0.305, 0.655], dtype=np.float32)
        self.cloud_lit = np.array([0.52, 0.72, 1.0], dtype=np.float32)
        self.moon_color = np.array([0.96, 0.98, 1.0], dtype=np.float32)

        rng = np.random.default_rng(55)
        n_stars = 160
        self.star_y = rng.integers(3, max(10, int(self.horizon_y * 0.82)), size=n_stars)
        self.star_x = rng.integers(3, width - 3, size=n_stars)
        self.star_phase = rng.uniform(0.0, 2.0 * np.pi, size=n_stars)
        self.star_speed = rng.uniform(0.9, 2.5, size=n_stars)
        self.star_glow = rng.uniform(0.42, 0.98, size=n_stars)

        self.shooting_stars = self._build_shooting_stars(rng)
        self.treeline_heights, self.tree_alpha = self._build_treeline(rng)

    def _build_shooting_stars(self, rng: np.random.Generator, count: int = 12) -> list[SkyShootingStar]:
        events: list[SkyShootingStar] = []
        for _ in range(count):
            sx = float(rng.uniform(0.06 * self.width, 0.52 * self.width))
            sy = float(rng.uniform(0.05 * self.horizon_y, 0.34 * self.horizon_y))
            dx = float(rng.uniform(0.18 * self.width, 0.34 * self.width))
            dy = float(rng.uniform(0.10 * self.horizon_y, 0.22 * self.horizon_y))
            events.append(
                SkyShootingStar(sx, sy, min(self.width - 4.0, sx + dx), min(self.horizon_y - 18.0, sy + dy))
            )
        return events

    def _build_treeline(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Build classic triangular spruce/pine silhouettes with stepped boughs."""
        x = np.arange(self.width, dtype=np.float32)
        heights = 9.0 + 4.0 * np.sin(x * 0.038) + 2.8 * np.sin(x * 0.11 + 1.2) + 1.5 * np.sin(x * 0.29)

        n_trees = max(175, int(self.width * 0.34))
        centers = rng.uniform(-12.0, float(self.width) + 12.0, size=n_trees)
        widths = rng.uniform(10.0, 20.0, size=n_trees)
        peaks = rng.uniform(18.0, 50.0, size=n_trees)
        tiers_list = rng.integers(4, 7, size=n_trees)

        for cx, hw, ph, n_tiers in zip(centers, widths, peaks, tiers_list):
            dx = np.abs(x - cx)
            tree_h = np.zeros_like(x)
            for tier in range(int(n_tiers)):
                frac = (tier + 1) / float(n_tiers)
                tier_w = hw * (0.24 + 0.76 * frac)
                tier_peak = ph * (1.0 - 0.56 * (frac - 1.0 / n_tiers))
                cone = np.maximum(0.0, 1.0 - dx / tier_w)
                bough = 0.88 + 0.12 * np.cos(dx * 2.2 + tier * 1.4)
                tree_h = np.maximum(tree_h, (cone ** 0.92) * tier_peak * bough)
            heights = np.maximum(heights, tree_h)

        yy_sky = np.arange(self.horizon_y, dtype=np.float32)[:, None]
        tree_top = self.horizon_y - heights[None, :]
        tree_alpha = np.clip((yy_sky - tree_top + 1.0) / 1.8, 0.0, 1.0).astype(np.float32)
        return heights, tree_alpha

    def _cloud_density(self, u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        # Three multi-scale octaves prevent horizontal scanline repetition
        slide_a = t * 0.014
        slide_b = t * 0.023
        d_a = sample_noise(self.noise_a, u * 0.82 - slide_a, v * 2.1 + 0.1 * u + t * 0.0014)
        d_b = sample_noise(self.noise_b, u * 1.65 - slide_b + 0.31, v * 3.1 - 0.12 * u - t * 0.001)
        d_c = sample_noise(self.noise_c, u * 3.2 - slide_b * 1.3 + 0.57, v * 4.4 + 0.18 * u)
        band_weight = 0.80 + 0.24 * np.sin(v * np.pi * 1.2)
        return np.clip((0.54 * d_a + 0.32 * d_b + 0.14 * d_c) * band_weight, 0.0, 1.0)

    def compute_frame(self, t: float) -> SkyFrame:
        """Render volumetric clouds, moon occlusion, stars, shooting stars, and pine forest."""
        dense = self._cloud_density(self.sky_u, self.sky_v, t)
        dense_above = self._cloud_density(self.sky_u, np.maximum(0.0, self.sky_v - 0.026), t)
        top_light = np.clip((dense - dense_above) * 4.0 + 0.26, 0.0, 1.0)

        mx = np.array([[self.moon_x]], dtype=np.float32)
        my = np.array([[self.moon_y]], dtype=np.float32)
        moon_cloud = float(self._cloud_density(mx, my, t)[0, 0])
        moon_vis = float(np.clip((0.76 - moon_cloud) / 0.28, 0.08, 1.0))

        moon_halo_far = np.exp(-self.moon_dist / 0.28)
        moon_halo_near = np.exp(-self.moon_dist / 0.095)

        cover = np.clip((dense - 0.44) / 0.30, 0.0, 1.0)
        cover = np.clip(cover * (1.0 - 0.22 * moon_halo_near * moon_vis), 0.0, 1.0)

        mid_mix = np.clip(top_light * 0.82 + 0.18 * (1.0 - dense), 0.0, 1.0)
        cloud_rgb = self.cloud_belly[None, None, :] + mid_mix[:, :, None] * (self.cloud_mid - self.cloud_belly)[None, None, :]

        rim_boost = np.clip(top_light * (0.42 + 0.88 * moon_halo_far * (0.30 + 0.70 * moon_vis)), 0.0, 1.0)
        cloud_rgb = cloud_rgb + (rim_boost[:, :, None] ** 1.35) * (self.cloud_lit - self.cloud_mid)[None, None, :]

        clear_sky = self.skyline[None, None, :] + (self.sky_up[:, :, None] ** 0.85) * (self.zenith - self.skyline)[None, None, :]
        clear_sky = np.clip(
            clear_sky + moon_halo_far[:, :, None] * np.array([0.12, 0.20, 0.36], dtype=np.float32) * moon_vis,
            0.0,
            1.0,
        )

        disc = np.clip((0.041 - self.moon_dist) / 0.007, 0.0, 1.0)
        moon_glow = 0.52 * np.exp(-self.moon_dist / 0.085)
        moon_layer = np.clip(disc * 1.20 + moon_glow, 0.0, 1.0)[:, :, None] * self.moon_color[None, None, :]

        sky_behind = np.clip(clear_sky + moon_layer * (0.18 + 0.82 * moon_vis), 0.0, 1.0)
        sky = sky_behind * (1.0 - cover[:, :, None] * 0.90) + cloud_rgb * (cover[:, :, None] * 0.90)
        sky = np.clip(sky + disc[:, :, None] * self.moon_color[None, None, :] * (0.08 + 0.88 * moon_vis), 0.0, 1.0)

        twinkle = 0.50 + 0.50 * np.sin(t * self.star_speed + self.star_phase)
        star_vis = self.star_glow * twinkle * (1.0 - cover[self.star_y, self.star_x] * 0.95)
        sky[self.star_y, self.star_x] = np.clip(
            sky[self.star_y, self.star_x] + star_vis[:, None] * np.array([0.92, 0.96, 1.0], dtype=np.float32),
            0.0,
            1.0,
        )

        meteor_mask = self._draw_shooting_star(sky, t)

        tree_rgb = np.array([0.010, 0.022, 0.062], dtype=np.float32) + moon_vis * np.array([0.008, 0.018, 0.040], dtype=np.float32)
        ta = self.tree_alpha[:, :, None]
        sky = sky * (1.0 - ta) + tree_rgb[None, None, :] * ta

        # Protect moon orb, its immediate smooth glow, trees, and meteors from square ASCII patches
        moon_clean = moon_halo_near > 0.28
        hero_mask = (disc > 0.25) | moon_clean | (self.tree_alpha > 0.20) | meteor_mask
        return SkyFrame(rgb=np.clip(sky, 0.0, 1.0), moon_vis=moon_vis, cloud_cover=cover, hero_mask=hero_mask)

    def _draw_shooting_star(self, sky: np.ndarray, t: float) -> np.ndarray:
        mask = np.zeros((self.horizon_y, self.width), dtype=bool)
        interval = 4.2
        duration = 0.68
        idx = int(t // interval)
        local_t = t - idx * interval
        if not (0.2 <= local_t <= 0.2 + duration):
            return mask

        prog = (local_t - 0.2) / duration
        ev = self.shooting_stars[idx % len(self.shooting_stars)]
        hx = ev.start_x + (ev.end_x - ev.start_x) * prog
        hy = ev.start_y + (ev.end_y - ev.start_y) * prog
        dx = (ev.end_x - ev.start_x) * 0.34
        dy = (ev.end_y - ev.start_y) * 0.34
        env = float(np.sin(np.pi * prog))

        steps = 38
        for s in range(steps):
            frac = 1.0 - s / steps
            px = int(round(hx - dx * (s / steps)))
            py = int(round(hy - dy * (s / steps)))
            if 1 <= py < self.horizon_y and 1 <= px < self.width - 1:
                glow = env * (frac ** 1.5)
                col = glow * np.array([0.96, 0.98, 1.0], dtype=np.float32)
                sky[py, px] = np.clip(sky[py, px] + col, 0.0, 1.0)
                mask[py, px] = True
                if s < 6:
                    sky[py - 1 : py + 2, px - 1 : px + 2] = np.clip(
                        sky[py - 1 : py + 2, px - 1 : px + 2] + col * (0.45 * (1.0 - s / 6.0)),
                        0.0,
                        1.0,
                    )
        return mask
