from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter
import pygame

from asciiwave.config import CanvasConfig, DEFAULT_MEADOW_IMAGE_PATH, Palette
from asciiwave.effects.hud import format_meadow_hud_lines
from asciiwave.renderer import AsciiRenderer, FrameGrid
from asciiwave.scenes.sky import make_tileable_noise, sample_noise


MEADOW_ASCII_RAMP = " .,:;-~=+*o"


@dataclass(frozen=True)
class ShootingStarEvent:
    start_x: float
    start_y: float
    end_x: float
    end_y: float


def _make_firefly_halo(size: int = 44) -> pygame.Surface:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    r = np.hypot(xx - c, yy - c) / max(c, 1.0)
    halo = np.exp(-r * r * 5.2) * np.clip(1.0 - r, 0.0, 1.0)
    core = np.exp(-r * r * 30.0)

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip((halo * 225 + core * 255), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip((halo * 245 + core * 255), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip((halo * 95 + core * 195), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip((halo * 200 + core * 255), 0, 255).astype(np.uint8)

    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.surfarray.pixels3d(surf)[:] = rgba[:, :, :3].transpose(1, 0, 2)
    pygame.surfarray.pixels_alpha(surf)[:] = rgba[:, :, 3].T
    return surf


def _bilinear_sample(arr: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    fx_c = np.clip(fx, 0.0, float(w - 1))
    fy_c = np.clip(fy, 0.0, float(h - 1))
    x0 = np.floor(fx_c).astype(np.int32)
    y0 = np.floor(fy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = fx_c - x0
    wy = fy_c - y0
    if arr.ndim == 3:
        wx = wx[:, :, None]
        wy = wy[:, :, None]
    return (
        arr[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + arr[y0, x1] * wx * (1.0 - wy)
        + arr[y1, x0] * (1.0 - wx) * wy
        + arr[y1, x1] * wx * wy
    )


def _cosine_crossfade_loop(strip: np.ndarray, overlap: int = 180) -> np.ndarray:
    """Create a seamless periodic horizontal loop via cosine crossfade."""
    w = strip.shape[1]
    loop_w = max(64, w - overlap)
    fade = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, overlap, dtype=np.float32))
    if strip.ndim == 3:
        fade = fade[None, :, None]
    else:
        fade = fade[None, :]
    loop = strip[:, :loop_w].copy()
    loop[:, :overlap] = strip[:, :overlap] * fade + strip[:, loop_w : loop_w + overlap] * (1.0 - fade)
    return loop


class DreamcoreMeadowScene:
    """Layered 16-bit pixel-art night meadow with drifting clouds, moon occlusion, rigid daisy sway, mist, and fireflies."""

    def __init__(
        self,
        image_path: Path = DEFAULT_MEADOW_IMAGE_PATH,
        canvas: CanvasConfig | None = None,
        palette: Palette | None = None,
        enable_ascii: bool = False,
    ) -> None:
        if not image_path.exists():
            raise FileNotFoundError(f"Meadow artwork not found: {image_path}")

        self.canvas = canvas or CanvasConfig()
        self.palette = palette or Palette()
        self.enable_ascii = enable_ascii
        self.show_hud = True

        self.grid = FrameGrid(self.canvas.rows, self.canvas.cols)
        self.renderer = AsciiRenderer(self.canvas, self.palette)
        self.ramp_codes = np.array([ord(c) - 32 for c in MEADOW_ASCII_RAMP], dtype=np.int32)

        self._prepare_layers(image_path)
        self._init_sky_elements()
        self._init_fireflies()
        self._init_ascii_dither()

    def reset(self) -> None:
        self.renderer.reset_trail()

    def _prepare_layers(self, image_path: Path) -> None:
        im = Image.open(image_path).convert("RGB").resize(
            (self.canvas.width, self.canvas.height),
            Image.Resampling.LANCZOS,
        )
        u8 = np.asarray(im, dtype=np.uint8)
        arr = u8.astype(np.float32) / 255.0
        h, w, _ = arr.shape

        # 1. Remove frozen shooting star in upper-left sky using clean neighboring sky
        patch_h, patch_w = 300, 215
        donor = arr[:patch_h, 235 : 235 + patch_w].copy()
        feather = np.linspace(1.0, 0.0, 24, dtype=np.float32)[None, :, None]
        arr[:patch_h, : patch_w - 24] = donor[:, :-24]
        arr[:patch_h, patch_w - 24 : patch_w] = (
            donor[:, -24:] * feather + arr[:patch_h, patch_w - 24 : patch_w] * (1.0 - feather)
        )

        # 2. Extract the original crisp pixel-art Moon before cleaning it out of the drifting cloud layer
        moon_patch = arr[:340, 420:]
        moon_core = (moon_patch[:, :, 0] > 0.72) & (moon_patch[:, :, 1] > 0.75) & (moon_patch[:, :, 2] > 0.82)
        mys, mxs = np.where(moon_core)
        if len(mxs):
            self.moon_cx = float(420 + mxs.mean())
            self.moon_cy = float(mys.mean())
            self.moon_r = float(max(18.0, 0.55 * max(mxs.max() - mxs.min(), mys.max() - mys.min())))
        else:
            self.moon_cx, self.moon_cy, self.moon_r = 594.0, 142.0, 24.0

        yy_s, xx_s = np.mgrid[0:h, 0:w].astype(np.float32)
        m_dist = np.hypot(xx_s - self.moon_cx, yy_s - self.moon_cy)
        self.moon_rgb = arr.copy()
        self.moon_alpha = np.clip((self.moon_r * 1.15 - m_dist) / 4.5, 0.0, 1.0).astype(np.float32)
        self.moon_halo = np.exp(-m_dist / (self.moon_r * 2.8)).astype(np.float32)

        # Inpaint moon orb + glare out of cloud strip and keep alpha zeroed at the cleared spot
        moon_inpaint_mask = (m_dist < self.moon_r * 1.65).astype(np.uint8) * 255
        arr_u8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
        arr_u8 = cv2.inpaint(arr_u8, moon_inpaint_mask, inpaintRadius=14, flags=cv2.INPAINT_TELEA)

        # 3. Remove isolated static yellow firefly dots without touching daisy centers
        arr_f = arr_u8.astype(np.float32) / 255.0
        r, g, b = arr_f[:, :, 0], arr_f[:, :, 1], arr_f[:, :, 2]
        white_petals = ((b > 0.54) & (r > 0.34) & ((r + g + b) > 1.32)).astype(np.uint8)
        near_petals = cv2.dilate(white_petals, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
        yellow_glow = (r > 0.45) & (g > 0.38) & ((r - b) > 0.08) & (yy_s > 540)
        static_ff_mask = (yellow_glow & ~near_petals).astype(np.uint8) * 255
        static_ff_mask = cv2.dilate(static_ff_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        arr_u8 = cv2.inpaint(arr_u8, static_ff_mask, inpaintRadius=6, flags=cv2.INPAINT_TELEA)
        clean_art = arr_u8.astype(np.float32) / 255.0

        # 4. Locate pine treeline silhouette cleanly inside 44%-51% horizon band
        clean_luma = 0.2126 * clean_art[:, :, 0] + 0.7152 * clean_art[:, :, 1] + 0.0722 * clean_art[:, :, 2]
        is_pine_dark = (clean_luma < 0.13) & (clean_art[:, :, 0] < 0.055)

        band_y0, band_y1 = int(0.44 * h), int(0.515 * h)
        band_pine = is_pine_dark[band_y0:band_y1]
        tree_top = np.full(w, int(0.465 * h), dtype=np.int32)
        tree_bottom = np.full(w, int(0.498 * h), dtype=np.int32)
        for col in range(w):
            dark_ys = np.where(band_pine[:, col])[0]
            if len(dark_ys):
                tree_top[col] = band_y0 + int(dark_ys.min())
                tree_bottom[col] = band_y0 + int(dark_ys.max())

        self.tree_top_mean = int(np.median(tree_top))
        self.horizon_y = int(np.median(tree_bottom))

        raw_tree = (yy_s >= tree_top[None, :]) & (yy_s <= self.horizon_y + 2)
        tree_blur = Image.fromarray((raw_tree.astype(np.float32) * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=0.7)
        )
        self.tree_mask = np.asarray(tree_blur, dtype=np.float32) / 255.0
        # Replace any bright speck inside pine forest silhouette with dark pine tone
        pine_tone = np.array([0.015, 0.045, 0.115], dtype=np.float32)
        self.tree_rgb = np.where(clean_art.max(axis=2, keepdims=True) > 0.20, pine_tone, clean_art)

        # 5. Prepare pure starry night sky backdrop + seamless cloud loop
        self.sky_h = int(tree_bottom.max()) + 4
        sky_src = clean_art[: self.sky_h].copy()
        dark_sky_profile = np.percentile(sky_src[: int(0.44 * h)], 18, axis=1)
        full_profile = np.vstack([
            dark_sky_profile,
            np.repeat(dark_sky_profile[-1:], self.sky_h - len(dark_sky_profile), axis=0),
        ])
        self.sky_backdrop = np.repeat(full_profile[:, None, :], w, axis=1).astype(np.float32)

        sky_diff = np.linalg.norm(np.maximum(0.0, sky_src - self.sky_backdrop), axis=2)
        cloud_alpha = np.clip((sky_diff - 0.045) / 0.24, 0.0, 1.0).astype(np.float32)
        # Smooth Gaussian moon-glare damping prevents residual circular glare drifting with clouds
        glare_damp = 1.0 - 0.65 * np.exp(-((m_dist[: self.sky_h] / (self.moon_r * 1.45)) ** 2))
        yy_cloud = np.arange(self.sky_h, dtype=np.float32)[:, None]
        horizon_fade = np.clip((float(band_y0) - yy_cloud) / 26.0, 0.0, 1.0)
        cloud_alpha = cv2.GaussianBlur(cloud_alpha * glare_damp * horizon_fade, (7, 7), 0)

        self.cloud_rgb_loop1 = _cosine_crossfade_loop(sky_src, overlap=180)
        self.cloud_alpha_loop1 = _cosine_crossfade_loop(cloud_alpha, overlap=180)
        lw = self.cloud_rgb_loop1.shape[1]
        self.cloud_rgb_loop2 = np.roll(self.cloud_rgb_loop1, shift=lw // 2, axis=1)
        self.cloud_alpha_loop2 = np.roll(self.cloud_alpha_loop1, shift=lw // 2, axis=1) * 0.55

        # 6. Prepare meadow layer with rigid daisy-component centroids so flowers never rubber-stretch
        self.meadow_base = clean_art.copy()
        meadow_slice = clean_art[self.horizon_y :]
        mr, mg, mb = meadow_slice[:, :, 0], meadow_slice[:, :, 1], meadow_slice[:, :, 2]
        daisy_px = ((mb > 0.56) & (mr > 0.34) & ((mb - mg) > 0.01) & ((mr + mg + mb) > 1.32)) | (
            (mr > 0.62) & (mg > 0.50) & (mb < 0.48)
        )
        daisy_dil = cv2.dilate(daisy_px.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        num_labels, labels, _, centroids = cv2.connectedComponentsWithStats(daisy_dil)
        self.daisy_count = max(180, int(num_labels - 1))

        mh, mw = meadow_slice.shape[:2]
        yy_m, xx_m = np.mgrid[self.horizon_y : h, 0:w].astype(np.float32)
        self.m_x = xx_m
        self.m_y = yy_m

        # Build per-pixel rigid anchor coordinates: daisy pixels sample wind at their flower centroid
        eff_x = xx_m.copy()
        eff_y = yy_m.copy()
        daisy_mask_f = (labels > 0).astype(np.float32)
        # Soften 2px stem transition around daisy heads
        daisy_blend = cv2.GaussianBlur(daisy_mask_f, (5, 5), 0)
        for lbl in range(1, num_labels):
            mask = labels == lbl
            cx_lbl, cy_lbl = float(centroids[lbl, 0]), float(self.horizon_y + centroids[lbl, 1])
            eff_x[mask] = cx_lbl
            eff_y[mask] = cy_lbl

        eff_x = eff_x * daisy_blend + xx_m * (1.0 - daisy_blend)
        eff_y = eff_y * daisy_blend + yy_m * (1.0 - daisy_blend)

        self.m_u_eff = eff_x / float(w)
        depth_eff = np.clip((eff_y - float(self.horizon_y)) / max(1.0, float(h - self.horizon_y)), 0.0, 1.0)
        self.m_v_eff = depth_eff
        self.m_weight_eff = (depth_eff ** 0.85).astype(np.float32)

        self.m_u = xx_m / float(w)
        self.m_v = (yy_m - float(self.horizon_y)) / max(1.0, float(h - self.horizon_y))
        self.mottle_noise = make_tileable_noise(256, power=3.2, seed=317)
        self.mist_noise = make_tileable_noise(256, power=3.4, seed=503)

    def _init_sky_elements(self) -> None:
        w = self.canvas.width
        rng = np.random.default_rng(77)
        n_stars = 155
        self.star_y = rng.integers(6, max(24, self.tree_top_mean - 16), size=n_stars)
        self.star_x = rng.integers(6, w - 6, size=n_stars)
        self.star_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_stars)
        self.star_speed = rng.uniform(1.1, 2.8, size=n_stars)
        self.star_bright = rng.random(n_stars) < 0.22

        self.shooting_stars: list[ShootingStarEvent] = []
        for _ in range(12):
            sx = float(rng.uniform(0.06 * w, 0.56 * w))
            sy = float(rng.uniform(22.0, self.tree_top_mean * 0.42))
            dx = float(rng.uniform(150.0, 260.0))
            dy = float(rng.uniform(60.0, 130.0))
            self.shooting_stars.append(
                ShootingStarEvent(sx, sy, min(w - 8.0, sx + dx), min(self.tree_top_mean - 24.0, sy + dy))
            )

    def _init_fireflies(self) -> None:
        rng = np.random.default_rng(2027)
        n = 44
        self.ff_x0 = rng.uniform(0.04 * self.canvas.width, 0.96 * self.canvas.width, size=n).astype(np.float32)
        self.ff_depth = rng.uniform(0.02, 0.92, size=n).astype(np.float32)
        self.ff_vx = rng.uniform(4.0, 12.5, size=n).astype(np.float32)
        self.ff_amp_x = rng.uniform(8.0, 26.0, size=n).astype(np.float32)
        self.ff_amp_y = rng.uniform(4.0, 14.0, size=n).astype(np.float32)
        self.ff_freq = rng.uniform(0.85, 1.95, size=n).astype(np.float32)
        self.ff_phase = rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)

        self.firefly_halo = _make_firefly_halo(44)
        self.firefly_cache: dict[int, pygame.Surface] = {}
        self.ff_surf = pygame.Surface((self.canvas.width, self.canvas.height), pygame.SRCALPHA)

    def _init_ascii_dither(self) -> None:
        rng = np.random.default_rng(13)
        self.cell_jitter = rng.uniform(-0.04, 0.04, size=(self.canvas.rows, self.canvas.cols)).astype(np.float32)
        self.cell_gate = rng.random((self.canvas.rows, self.canvas.cols)).astype(np.float32)

    def _get_firefly_sprite(self, px_size: int) -> pygame.Surface:
        q = max(8, min(44, int(round(px_size / 2.0) * 2)))
        cached = self.firefly_cache.get(q)
        if cached is None:
            cached = pygame.transform.smoothscale(self.firefly_halo, (q, q))
            self.firefly_cache[q] = cached
        return cached

    def _render_sky(self, t: float) -> tuple[np.ndarray, float]:
        w = self.canvas.width
        sky = self.sky_backdrop.copy()

        # Draw twinkling stars on the midnight sky behind the clouds
        twinkle = 0.45 + 0.55 * np.sin(t * self.star_speed + self.star_phase)
        sky[self.star_y, self.star_x] = np.clip(
            sky[self.star_y, self.star_x] + twinkle[:, None] * np.array([0.82, 0.90, 1.0], dtype=np.float32),
            0.0,
            1.0,
        )
        for i in np.where(self.star_bright)[0]:
            sy, sx = int(self.star_y[i]), int(self.star_x[i])
            g = float(twinkle[i]) * 0.45
            sky[sy - 1 : sy + 2, sx] = np.clip(sky[sy - 1 : sy + 2, sx] + g, 0.0, 1.0)
            sky[sy, sx - 1 : sx + 2] = np.clip(sky[sy, sx - 1 : sx + 2] + g, 0.0, 1.0)

        # Live diagonal pixel-art shooting star
        self._draw_shooting_star(sky, t)

        # Two independent cloud layers visibly drifting across the sky at different speeds
        lw1 = self.cloud_rgb_loop1.shape[1]
        s1 = int(round(t * 14.0)) % lw1
        idx1 = (np.arange(w) - s1) % lw1
        c1_rgb = self.cloud_rgb_loop1[:, idx1]
        c1_a = self.cloud_alpha_loop1[:, idx1]

        lw2 = self.cloud_rgb_loop2.shape[1]
        s2 = int(round(t * 26.0)) % lw2
        idx2 = (np.arange(w) - s2) % lw2
        # Shift mid-altitude cloud band up slightly so thick clouds pass right across the moon
        c2_rgb = np.roll(self.cloud_rgb_loop2[:, idx2], shift=-110, axis=0)
        c2_a = np.roll(self.cloud_alpha_loop2[:, idx2], shift=-110, axis=0) * 1.15
        c2_a = np.clip(c2_a, 0.0, 0.92)

        # Composite far cloud layer behind the Moon
        sky = sky * (1.0 - c1_a[:, :, None] * 0.72) + c1_rgb * (c1_a[:, :, None] * 0.72)

        # Measure drifting cloud density over the Moon to drive real moon occlusion %
        mx, my = int(round(self.moon_cx)), int(round(self.moon_cy))
        moon_cloud_a = float(c2_a[max(0, my - 12) : my + 12, max(0, mx - 12) : mx + 12].mean())
        moon_vis = float(np.clip(1.10 - moon_cloud_a * 1.35, 0.16, 1.0))

        # Place crisp pixel-art Moon behind the foreground cloud veil
        ma = self.moon_alpha[: self.sky_h]
        mh = self.moon_halo[: self.sky_h]
        moon_src = self.moon_rgb[: self.sky_h]
        sky = np.clip(
            sky * (1.0 - ma[:, :, None])
            + moon_src * ma[:, :, None] * (0.24 + 0.76 * moon_vis)
            + mh[:, :, None] * np.array([0.24, 0.38, 0.68], dtype=np.float32) * (0.26 + 0.54 * moon_vis),
            0.0,
            1.0,
        )

        # Foreground drifting clouds veil the moon and catch silver-cobalt rim light around it
        rim = mh * np.clip(c2_a * 1.5, 0.0, 1.0) * (0.25 + 0.60 * moon_vis)
        c2_lit = np.clip(c2_rgb + rim[:, :, None] * np.array([0.45, 0.62, 0.98], dtype=np.float32), 0.0, 1.0)
        sky = sky * (1.0 - c2_a[:, :, None] * 0.88) + c2_lit * (c2_a[:, :, None] * 0.88)
        return np.clip(sky, 0.0, 1.0), moon_vis

    def _draw_shooting_star(self, sky: np.ndarray, t: float) -> None:
        interval = 4.2
        duration = 0.68
        idx = int(t // interval)
        local_t = t - idx * interval
        if not (0.2 <= local_t <= 0.2 + duration):
            return

        prog = (local_t - 0.2) / duration
        ev = self.shooting_stars[idx % len(self.shooting_stars)]
        hx = ev.start_x + (ev.end_x - ev.start_x) * prog
        hy = ev.start_y + (ev.end_y - ev.start_y) * prog
        dx = (ev.end_x - ev.start_x) * 0.36
        dy = (ev.end_y - ev.start_y) * 0.36
        env = float(math.sin(math.pi * prog))

        steps = 46
        for s in range(steps):
            frac = 1.0 - s / steps
            px = int(round(hx - dx * (s / steps)))
            py = int(round(hy - dy * (s / steps)))
            if 2 <= py < self.tree_top_mean and 2 <= px < self.canvas.width - 2:
                glow = env * (frac ** 1.55)
                col = glow * np.array([0.96, 0.98, 1.0], dtype=np.float32)
                sky[py, px] = np.clip(sky[py, px] + col, 0.0, 1.0)
                if s < 10:
                    r_box = 1 if s >= 3 else 2
                    sky[py - r_box : py + r_box + 1, px - r_box : px + r_box + 1] = np.clip(
                        sky[py - r_box : py + r_box + 1, px - r_box : px + r_box + 1]
                        + col * (0.42 * (1.0 - s / 10.0)),
                        0.0,
                        1.0,
                    )

    def _render_meadow(self, t: float, moon_vis: float) -> np.ndarray:
        # Strong visible breeze sweeping across the meadow while rigid flower centroids prevent stretching
        phase = math.tau * (1.75 * self.m_u_eff - 0.85 * self.m_v_eff - t / 1.85)
        gust = np.sin(phase)

        # Noticeable foreground/midground sway so wind motion reads clearly in every frame
        sway_amp = 0.25 + 0.75 * self.m_weight_eff
        dx = (2.5 + 11.5 * gust) * sway_amp
        dy = (4.2 * np.cos(phase + 0.45)) * sway_amp

        map_x = (self.m_x - dx).astype(np.float32)
        map_y = (self.m_y - dy).astype(np.float32)
        warped = cv2.remap(self.meadow_base, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        # Subtle drifting valley mist wisps instead of a thick static smudge bar
        mist_tex = sample_noise(self.mist_noise, self.m_u * 1.8 - t * 0.045, self.m_v * 2.8)
        mist_band = np.exp(-((self.m_v - 0.04) / 0.075) ** 2)
        mist_alpha = np.clip(mist_band * np.maximum(0.0, mist_tex - 0.35) * 0.32 * (0.65 + 0.35 * moon_vis), 0.0, 0.16)
        mist_rgb = np.array([0.36, 0.54, 0.82], dtype=np.float32)

        # Visible sweeping wind-gust highlight waves and drifting cloud shadows
        mottle = sample_noise(self.mottle_noise, self.m_u * 1.4 - t * 0.032, self.m_v * 1.1 + t * 0.014)
        cloud_shadow = 0.78 + 0.26 * mottle * (0.30 + 0.70 * moon_vis)
        gust_shimmer = 1.0 + 0.18 * np.sin(phase + 0.35) * sway_amp
        moon_scale = 0.74 + 0.28 * moon_vis

        lit = warped * cloud_shadow[:, :, None] * gust_shimmer[:, :, None] * moon_scale
        lit = lit * (1.0 - mist_alpha[:, :, None]) + mist_rgb[None, None, :] * mist_alpha[:, :, None]
        return np.clip(lit, 0.0, 1.0)

    def _draw_fireflies(self, frame_f32: np.ndarray, t: float) -> int:
        self.ff_surf.fill((0, 0, 0, 0))
        w = float(self.canvas.width)
        h = float(self.canvas.height)
        hud_limit = h - self.canvas.bottom_hud_rows * self.canvas.cell_h - 10
        drawn = 0

        for i in range(len(self.ff_x0)):
            pulse = max(0.0, math.sin(float(self.ff_freq[i]) * t + float(self.ff_phase[i]))) ** 1.5
            if pulse < 0.14:
                continue

            d = float(self.ff_depth[i])
            base_y = (self.horizon_y - 16) + d * (hud_limit - (self.horizon_y - 16))
            x = (
                float(self.ff_x0[i])
                + float(self.ff_vx[i]) * t
                + float(self.ff_amp_x[i]) * math.sin(0.9 * t + float(self.ff_phase[i]))
            ) % w
            y = base_y + float(self.ff_amp_y[i]) * math.cos(1.3 * t + float(self.ff_phase[i]))
            if not (self.tree_top_mean <= y < hud_limit):
                continue

            halo_px = int(round((10.0 + 22.0 * d) * (0.75 + 0.4 * pulse)))
            halo = self._get_firefly_sprite(halo_px).copy()
            halo.set_alpha(int(min(255, 245 * pulse * (0.60 + 0.40 * d))))
            self.ff_surf.blit(
                halo,
                (int(x - halo.get_width() // 2), int(y - halo.get_height() // 2)),
            )
            drawn += 1

        ff_rgb = pygame.surfarray.pixels3d(self.ff_surf).transpose(1, 0, 2).astype(np.float32) / 255.0
        ff_alpha = pygame.surfarray.pixels_alpha(self.ff_surf).T.astype(np.float32) / 255.0
        np.copyto(frame_f32, np.clip(frame_f32 + ff_rgb * ff_alpha[:, :, None] * 1.15, 0.0, 1.0))
        return drawn

    def _overlay_optional_ascii(self, base_rgb: np.ndarray) -> tuple[np.ndarray, int]:
        grid_h = self.canvas.rows * self.canvas.cell_h
        grid_w = self.canvas.cols * self.canvas.cell_w
        view = base_rgb[:grid_h, :grid_w]
        cells = view.reshape(self.canvas.rows, self.canvas.cell_h, self.canvas.cols, self.canvas.cell_w, 3)
        cell_rgb = cells.mean(axis=(1, 3))
        luma = 0.2126 * cell_rgb[:, :, 0] + 0.7152 * cell_rgb[:, :, 1] + 0.0722 * cell_rgb[:, :, 2]

        horizon_row = int(round(self.horizon_y / self.canvas.cell_h))
        is_daisy = (cell_rgb[:, :, 2] > 0.56) & (cell_rgb[:, :, 0] > 0.36) & (
            np.arange(self.canvas.rows)[:, None] > horizon_row
        )
        active_rows = self.canvas.rows - self.canvas.bottom_hud_rows
        row_idx = np.arange(self.canvas.rows)[:, None]
        in_sky = row_idx < horizon_row

        gate = np.where(in_sky, (luma > 0.26) | (self.cell_gate < 0.16), (luma > 0.12) & (self.cell_gate < 0.58))
        is_lit = (row_idx < active_rows) & gate & ~is_daisy & (luma > 0.09)

        dithered = np.clip(luma + self.cell_jitter, 0.0, 1.0)
        ramp_idx = np.clip((dithered * (len(self.ramp_codes) - 1)).astype(np.int32), 1, len(self.ramp_codes) - 1)
        self.grid.glyphs[:] = np.where(is_lit, self.ramp_codes[ramp_idx], 0)
        self.grid.rgb[:] = np.where(is_lit[:, :, None], np.clip(cell_rgb * 1.22 + 0.04, 0.0, 1.0), 0.0)

        masks = self.renderer.atlas[self.grid.glyphs]
        lit = masks[:, :, :, :, None] * self.grid.rgb[:, :, None, None, :]
        fg_grid = lit.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        fg_canvas = np.zeros((self.canvas.height, self.canvas.width, 3), dtype=np.float32)
        y_pad = (self.canvas.height - grid_h) // 2
        x_pad = (self.canvas.width - grid_w) // 2
        fg_canvas[y_pad : y_pad + grid_h, x_pad : x_pad + grid_w] = fg_grid

        return np.clip(base_rgb * 0.92 + fg_canvas * 0.26, 0.0, 1.0), self.grid.active_count()

    def step_frame(self, t: float) -> np.ndarray:
        sky_rgb, moon_vis = self._render_sky(t)
        meadow_rgb = self._render_meadow(t, moon_vis)

        frame = np.zeros((self.canvas.height, self.canvas.width, 3), dtype=np.float32)
        frame[: self.sky_h] = sky_rgb
        frame[self.horizon_y :] = meadow_rgb

        # Composite anchored pine treeline sharply over drifting clouds and mist boundary
        tm = self.tree_mask[:, :, None]
        frame = frame * (1.0 - tm) + self.tree_rgb * tm

        fireflies_drawn = self._draw_fireflies(frame, t)

        active_glyphs = 0
        if self.enable_ascii:
            frame, active_glyphs = self._overlay_optional_ascii(frame)

        # Fast downsampled OpenCV Gaussian bloom around moon, shooting star, and fireflies
        highlights = np.clip((frame - 0.45) / 0.55, 0.0, 1.0)
        small = cv2.resize(highlights, (self.canvas.width // 4, self.canvas.height // 4), interpolation=cv2.INTER_LINEAR)
        blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=5.0)
        bloom = cv2.resize(blurred, (self.canvas.width, self.canvas.height), interpolation=cv2.INTER_LINEAR)
        frame = np.clip(frame + bloom * 0.32, 0.0, 1.0)

        fade_rows = 76
        grad = np.linspace(1.0, 0.16, fade_rows, dtype=np.float32)[:, None, None]
        frame[-fade_rows:, :, :] *= grad

        out_u8 = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
        if self.show_hud:
            hud = format_meadow_hud_lines(t, self.daisy_count, moon_vis, fireflies_drawn, active_glyphs)
            out_u8 = self.renderer.draw_hud(out_u8, hud)
        return out_u8
