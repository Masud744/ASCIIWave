from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import pygame

from asciiwave.config import CanvasConfig, DEFAULT_MEADOW_IMAGE_PATH, Palette
from asciiwave.effects.hud import format_meadow_hud_lines
from asciiwave.renderer import AsciiRenderer, FrameGrid
from asciiwave.scenes.sky import make_tileable_noise, sample_noise


# Delicate structural ASCII glyphs blend into clouds and grass without obscuring daisies
MEADOW_ASCII_RAMP = " .,:;-~=+*o"


@dataclass(frozen=True)
class ShootingStarEvent:
    start_x: float
    start_y: float
    end_x: float
    end_y: float


def _make_firefly_halo(size: int = 48) -> pygame.Surface:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    r = np.hypot(xx - c, yy - c) / max(c, 1.0)
    halo = np.exp(-r * r * 5.0) * np.clip(1.0 - r, 0.0, 1.0)
    core = np.exp(-r * r * 26.0)

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip((halo * 225 + core * 255), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip((halo * 245 + core * 255), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip((halo * 95 + core * 195), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip((halo * 205 + core * 255), 0, 255).astype(np.uint8)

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


class DreamcoreMeadowScene:
    """Animates the reference blue-hour daisy meadow artwork with drifting clouds, moon, wind, and ASCII texture."""

    def __init__(
        self,
        image_path: Path = DEFAULT_MEADOW_IMAGE_PATH,
        canvas: CanvasConfig | None = None,
        palette: Palette | None = None,
    ) -> None:
        if not image_path.exists():
            raise FileNotFoundError(f"Meadow artwork not found: {image_path}")

        self.canvas = canvas or CanvasConfig()
        self.palette = palette or Palette()
        self.show_hud = True

        self.grid = FrameGrid(self.canvas.rows, self.canvas.cols)
        self.renderer = AsciiRenderer(self.canvas, self.palette)
        self.ramp_codes = np.array([ord(c) - 32 for c in MEADOW_ASCII_RAMP], dtype=np.int32)

        self._prepare_artwork_layers(image_path)
        self._init_sky_elements()
        self._init_fireflies()
        self._init_ascii_dither()

    def reset(self) -> None:
        self.renderer.reset_trail()

    def _prepare_artwork_layers(self, image_path: Path) -> None:
        raw = Image.open(image_path).convert("RGB")
        rw, rh = raw.size
        # Crop cleanly to 640x1024 -> 720x1152 (5:8) so bottom reaches y=1280 with zero reflection seam
        crop_w = int(round(rw * (640.0 / 768.0)))
        x_start = (rw - crop_w) // 2
        cropped = raw.crop((x_start, 0, x_start + crop_w, rh))

        # Remove frozen top-left shooting star fragment inside cropped image using adjacent clean sky
        arr_c = np.asarray(cropped, dtype=np.float32) / 255.0
        patch_h = min(118, arr_c.shape[0])
        patch_w = min(115, arr_c.shape[1])
        donor = arr_c[:patch_h, 190 : 190 + patch_w].copy()
        feather = np.linspace(1.0, 0.0, 20, dtype=np.float32)[None, :, None]
        arr_c[:patch_h, : patch_w - 20] = donor[:, :-20]
        arr_c[:patch_h, patch_w - 20 : patch_w] = (
            donor[:, -20:] * feather + arr_c[:patch_h, patch_w - 20 : patch_w] * (1.0 - feather)
        )

        # Resize proportionally so width = 720 and height = 1152 (flush to bottom edge y=1280)
        target_h = int(round(self.canvas.width * (rh / crop_w)))
        resized = Image.fromarray((np.clip(arr_c, 0, 1) * 255).astype(np.uint8)).resize(
            (self.canvas.width, target_h),
            Image.Resampling.LANCZOS,
        )
        art = np.asarray(resized, dtype=np.float32) / 255.0

        w, h = self.canvas.width, self.canvas.height
        canvas_art = np.zeros((h, w, 3), dtype=np.float32)
        y_offset = max(0, h - target_h)
        canvas_art[y_offset:h] = art[: h - y_offset]

        # Fill top margin seamlessly with deep starry zenith gradient and soft cloud fade-out
        if y_offset > 0:
            top_sky_col = np.percentile(art[:50], 25, axis=(0, 1))
            zenith_blue = np.array([0.022, 0.062, 0.20], dtype=np.float32)
            t_top = np.linspace(0.0, 1.0, y_offset, dtype=np.float32)[:, None, None]
            canvas_art[:y_offset] = zenith_blue[None, None, :] * (1.0 - t_top) + top_sky_col[None, None, :] * t_top

            blend_h = min(72, target_h)
            blend_alpha = np.linspace(0.0, 1.0, blend_h, dtype=np.float32)[:, None, None]
            canvas_art[y_offset : y_offset + blend_h] = (
                top_sky_col[None, None, :] * (1.0 - blend_alpha)
                + canvas_art[y_offset : y_offset + blend_h] * blend_alpha
            )

        # Locate the exact pine treeline silhouette band around 50%-56% height
        band_y0 = int(0.49 * h)
        band_y1 = int(0.57 * h)
        band = canvas_art[band_y0:band_y1]
        band_luma = band.max(axis=2)

        tree_top = np.full(w, int(0.520 * h), dtype=np.int32)
        tree_bottom = np.full(w, int(0.550 * h), dtype=np.int32)
        for col in range(w):
            dark_ys = np.where(band_luma[:, col] < 0.145)[0]
            if len(dark_ys):
                tree_top[col] = band_y0 + int(dark_ys.min())
                tree_bottom[col] = band_y0 + int(dark_ys.max())

        self.horizon_y = int(np.median(tree_bottom))
        self.tree_top_mean = int(np.median(tree_top))

        # Build crisp pine treeline mask & static silhouette layer
        yy_full = np.arange(h, dtype=np.int32)[:, None]
        raw_tree = (yy_full >= tree_top[None, :]) & (yy_full <= tree_bottom[None, :] + 2) & (canvas_art.max(axis=2) < 0.19)
        tree_img = Image.fromarray((raw_tree.astype(np.float32) * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=0.8)
        )
        self.tree_mask = (np.asarray(tree_img, dtype=np.float32) / 255.0)
        self.tree_rgb = canvas_art.copy()

        # Build a smooth horizontal cosine-crossfaded sky loop (avoids mirror butterfly seams)
        sky_h = int(tree_bottom.max()) + 4
        sky_src = canvas_art[:sky_h].copy()
        for col in range(w):
            ty = max(6, int(tree_top[col]) - 4)
            fill_rgb = sky_src[ty - 4 : ty, col].mean(axis=0)
            sky_src[ty:sky_h, col] = fill_rgb

        overlap = 180
        loop_w = w - overlap
        t_fade = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, overlap, dtype=np.float32)))[None, :, None]
        sky_loop = sky_src[:, :loop_w].copy()
        sky_loop[:, :overlap] = sky_src[:, :overlap] * t_fade + sky_src[:, loop_w:] * (1.0 - t_fade)

        self.sky_h = sky_h
        self.sky_loop = sky_loop

        # Estimate static daisy count in the artwork for accurate HUD telemetry
        meadow = canvas_art[self.horizon_y :]
        white_daisies = (meadow[:, :, 2] > 0.58) & (meadow[:, :, 0] > 0.40)
        self.daisy_count = max(180, int(round(white_daisies.sum() / 58.0)))

        self.meadow_base = canvas_art.copy()
        self.mottle_noise = make_tileable_noise(256, power=3.2, seed=317)
        self.cloud_veils = make_tileable_noise(256, power=3.4, seed=409)

        # Precompute meadow wave weight & normalized coordinates
        yy_m, xx_m = np.mgrid[self.horizon_y : h, 0:w].astype(np.float32)
        self.m_x = xx_m
        self.m_y = yy_m
        self.m_u = xx_m / float(w)
        depth = (yy_m - float(self.horizon_y)) / max(1.0, float(h - self.horizon_y))
        self.m_v = depth
        self.m_weight = (depth ** 0.82).astype(np.float32)

    def _init_sky_elements(self) -> None:
        w = self.canvas.width
        rng = np.random.default_rng(77)

        # Glowing moon sits right along the drifting cloud bands for organic cloud occlusion
        self.moon_x = 0.70
        self.moon_y = 0.34
        yy, xx = np.mgrid[0 : self.sky_h, 0:w].astype(np.float32)
        aspect = w / float(max(self.sky_h, 1))
        self.moon_dist = np.hypot((xx / w - self.moon_x) * aspect, yy / self.sky_h - self.moon_y)
        self.moon_disc = np.clip((0.038 - self.moon_dist) / 0.006, 0.0, 1.0)
        self.moon_halo_near = np.exp(-self.moon_dist / 0.095)
        self.moon_halo_far = np.exp(-self.moon_dist / 0.27)

        # Twinkling stars in dark sky gaps
        n_stars = 120
        self.star_y = rng.integers(8, max(24, self.tree_top_mean - 16), size=n_stars)
        self.star_x = rng.integers(6, w - 6, size=n_stars)
        self.star_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_stars)
        self.star_speed = rng.uniform(1.1, 2.8, size=n_stars)

        self.shooting_stars: list[ShootingStarEvent] = []
        for _ in range(12):
            sx = float(rng.uniform(0.06 * w, 0.62 * w))
            sy = float(rng.uniform(18.0, self.tree_top_mean * 0.42))
            dx = float(rng.uniform(140.0, 250.0))
            dy = float(rng.uniform(60.0, 130.0))
            self.shooting_stars.append(
                ShootingStarEvent(sx, sy, min(w - 8.0, sx + dx), min(self.tree_top_mean - 24.0, sy + dy))
            )

    def _init_fireflies(self) -> None:
        rng = np.random.default_rng(2027)
        n = 38
        self.ff_x0 = rng.uniform(0.04 * self.canvas.width, 0.96 * self.canvas.width, size=n).astype(np.float32)
        self.ff_depth = rng.uniform(0.08, 0.94, size=n).astype(np.float32)
        self.ff_vx = rng.uniform(4.0, 13.0, size=n).astype(np.float32)
        self.ff_amp_x = rng.uniform(8.0, 26.0, size=n).astype(np.float32)
        self.ff_amp_y = rng.uniform(5.0, 16.0, size=n).astype(np.float32)
        self.ff_freq = rng.uniform(0.8, 1.9, size=n).astype(np.float32)
        self.ff_phase = rng.uniform(0.0, 2.0 * math.pi, size=n).astype(np.float32)

        self.firefly_halo = _make_firefly_halo(48)
        self.firefly_cache: dict[int, pygame.Surface] = {}
        self.ff_surf = pygame.Surface((self.canvas.width, self.canvas.height), pygame.SRCALPHA)

    def _init_ascii_dither(self) -> None:
        rng = np.random.default_rng(13)
        self.cell_jitter = rng.uniform(-0.045, 0.045, size=(self.canvas.rows, self.canvas.cols)).astype(np.float32)
        self.cell_gate = rng.random((self.canvas.rows, self.canvas.cols)).astype(np.float32)

    def _get_firefly_sprite(self, px_size: int) -> pygame.Surface:
        q = max(8, min(48, int(round(px_size / 2.0) * 2)))
        cached = self.firefly_cache.get(q)
        if cached is None:
            cached = pygame.transform.smoothscale(self.firefly_halo, (q, q))
            self.firefly_cache[q] = cached
        return cached

    def _render_sky(self, t: float) -> tuple[np.ndarray, float]:
        w = self.canvas.width
        loop_w = self.sky_loop.shape[1]
        shift = int(round(t * 11.0)) % loop_w
        idx_x = (np.arange(w) - shift) % loop_w
        sky = self.sky_loop[:, idx_x].copy()

        # Subtle drifting wispy cloud veil creates evolving cloud shapes and moon occlusion
        u_grid = (np.arange(w, dtype=np.float32)[None, :] / w) * 1.3 - t * 0.014
        v_grid = np.arange(self.sky_h, dtype=np.float32)[:, None] / max(self.sky_h, 1)
        veil = sample_noise(self.cloud_veils, u_grid, v_grid * 0.8 + t * 0.002)

        moon_px = int(round(self.moon_x * w))
        moon_py = int(round(self.moon_y * self.sky_h))
        moon_cloud_luma = float(sky[max(0, moon_py - 10) : moon_py + 10, max(0, moon_px - 10) : moon_px + 10].mean())
        moon_veil = float(veil[moon_py, moon_px])
        # Higher cloud brightness or dense cloud veil smoothly dims the moon behind clouds
        moon_vis = float(np.clip(1.22 - moon_cloud_luma * 1.45 - max(0.0, moon_veil - 0.38) * 1.05, 0.14, 1.0))

        # Silver-blue moon orb and cloud rim glow behind the drifting clouds
        sky_luma = sky.max(axis=2)
        cloud_rim = np.clip((sky_luma - 0.25) * 1.9, 0.0, 1.0) * self.moon_halo_far
        moon_rgb = np.array([0.95, 0.98, 1.0], dtype=np.float32)
        rim_rgb = np.array([0.45, 0.65, 1.0], dtype=np.float32)

        sky = np.clip(
            sky * (0.88 + 0.22 * veil[:, :, None])
            + self.moon_disc[:, :, None] * moon_rgb[None, None, :] * (0.20 + 0.80 * moon_vis)
            + self.moon_halo_near[:, :, None] * rim_rgb[None, None, :] * (0.18 + 0.55 * moon_vis)
            + cloud_rim[:, :, None] * rim_rgb[None, None, :] * (0.25 + 0.45 * moon_vis),
            0.0,
            1.0,
        )

        # Twinkling stars in dark sky regions
        twinkle = 0.45 + 0.55 * np.sin(t * self.star_speed + self.star_phase)
        dark_gate = np.clip((0.32 - sky_luma[self.star_y, self.star_x]) / 0.18, 0.0, 1.0)
        star_add = twinkle * dark_gate * 0.72
        sky[self.star_y, self.star_x] = np.clip(
            sky[self.star_y, self.star_x] + star_add[:, None] * np.array([0.85, 0.92, 1.0], dtype=np.float32),
            0.0,
            1.0,
        )

        # Live diagonal shooting star streak
        self._draw_shooting_star(sky, t)
        return sky, moon_vis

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
        dx = (ev.end_x - ev.start_x) * 0.34
        dy = (ev.end_y - ev.start_y) * 0.34
        env = float(math.sin(math.pi * prog))

        steps = 44
        for s in range(steps):
            frac = 1.0 - s / steps
            px = int(round(hx - dx * (s / steps)))
            py = int(round(hy - dy * (s / steps)))
            if 1 <= py < self.tree_top_mean and 1 <= px < self.canvas.width - 1:
                glow = env * (frac ** 1.5)
                col = glow * np.array([0.96, 0.98, 1.0], dtype=np.float32)
                sky[py, px] = np.clip(sky[py, px] + col, 0.0, 1.0)
                if s < 8:
                    sky[py - 1 : py + 2, px - 1 : px + 2] = np.clip(
                        sky[py - 1 : py + 2, px - 1 : px + 2] + col * (0.45 * (1.0 - s / 8.0)),
                        0.0,
                        1.0,
                    )

    def _render_meadow(self, t: float, moon_vis: float) -> np.ndarray:
        # Coherent single-direction wind gusts swaying grass and daisies across the field
        phase1 = math.tau * (1.85 * self.m_u - 0.95 * self.m_v - t / 1.85)
        phase2 = math.tau * (3.1 * self.m_u + 0.5 * self.m_v - t / 1.15)
        gust = 0.68 * np.sin(phase1) + 0.32 * np.sin(phase2)

        dx = (2.0 + 7.2 * gust) * self.m_weight
        dy = (3.0 * np.cos(phase1 + 0.6)) * self.m_weight

        warped = _bilinear_sample(self.meadow_base, self.m_x - dx, self.m_y - dy)

        # Subtle drifting cloud-shadow mottle and breeze crest shimmer
        mottle = sample_noise(self.mottle_noise, self.m_u * 1.4 - t * 0.015, self.m_v * 1.1 + t * 0.008)
        cloud_shadow = 0.78 + 0.26 * mottle * (0.40 + 0.60 * moon_vis)
        gust_shimmer = 1.0 + 0.15 * np.sin(phase1 + 0.4) * self.m_weight
        moon_scale = 0.78 + 0.26 * moon_vis

        return np.clip(warped * cloud_shadow[:, :, None] * gust_shimmer[:, :, None] * moon_scale, 0.0, 1.0)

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
            base_y = self.horizon_y + d * (hud_limit - self.horizon_y)
            x = (float(self.ff_x0[i]) + float(self.ff_vx[i]) * t + float(self.ff_amp_x[i]) * math.sin(0.9 * t + float(self.ff_phase[i]))) % w
            y = base_y + float(self.ff_amp_y[i]) * math.cos(1.3 * t + float(self.ff_phase[i]))
            if not (self.horizon_y - 12 <= y < hud_limit):
                continue

            halo_px = int(round((12.0 + 26.0 * d) * (0.75 + 0.4 * pulse)))
            halo = self._get_firefly_sprite(halo_px).copy()
            halo.set_alpha(int(min(255, 240 * pulse * (0.55 + 0.45 * d))))
            self.ff_surf.blit(
                halo,
                (int(x - halo.get_width() // 2), int(y - halo.get_height() // 2)),
            )
            drawn += 1

        ff_rgb = pygame.surfarray.pixels3d(self.ff_surf).transpose(1, 0, 2).astype(np.float32) / 255.0
        ff_alpha = pygame.surfarray.pixels_alpha(self.ff_surf).T.astype(np.float32) / 255.0
        np.copyto(frame_f32, np.clip(frame_f32 + ff_rgb * ff_alpha[:, :, None] * 1.15, 0.0, 1.0))
        return drawn

    def _overlay_delicate_ascii(self, base_rgb: np.ndarray) -> tuple[np.ndarray, int]:
        """Apply a subtle shimmering ASCII texture over clouds and meadow without burying daisies."""
        grid_h = self.canvas.rows * self.canvas.cell_h
        grid_w = self.canvas.cols * self.canvas.cell_w

        view = base_rgb[:grid_h, :grid_w]
        cells = view.reshape(self.canvas.rows, self.canvas.cell_h, self.canvas.cols, self.canvas.cell_w, 3)
        cell_rgb = cells.mean(axis=(1, 3))
        luma = 0.2126 * cell_rgb[:, :, 0] + 0.7152 * cell_rgb[:, :, 1] + 0.0722 * cell_rgb[:, :, 2]

        # Protect daisy petals/centers and pine trees from heavy ASCII overwrite
        horizon_row = int(round(self.horizon_y / self.canvas.cell_h))
        is_daisy = (cell_rgb[:, :, 2] > 0.56) & (cell_rgb[:, :, 0] > 0.40) & (
            np.arange(self.canvas.rows)[:, None] > horizon_row
        )
        active_rows = self.canvas.rows - self.canvas.bottom_hud_rows
        row_idx = np.arange(self.canvas.rows)[:, None]
        in_sky = row_idx < horizon_row

        # Keep glyphs concentrated on lit cloud edges and meadow wind shimmer
        texture_gate = np.where(in_sky, (luma > 0.24) | (self.cell_gate < 0.20), (luma > 0.12) & (self.cell_gate < 0.62))
        is_lit = (row_idx < active_rows) & texture_gate & ~is_daisy & (luma > 0.09)

        dithered = np.clip(luma + self.cell_jitter, 0.0, 1.0)
        ramp_idx = np.clip((dithered * (len(self.ramp_codes) - 1)).astype(np.int32), 1, len(self.ramp_codes) - 1)

        self.grid.glyphs[:] = np.where(is_lit, self.ramp_codes[ramp_idx], 0)
        self.grid.rgb[:] = np.where(is_lit[:, :, None], np.clip(cell_rgb * 1.25 + 0.05, 0.0, 1.0), 0.0)

        masks = self.renderer.atlas[self.grid.glyphs]
        lit = masks[:, :, :, :, None] * self.grid.rgb[:, :, None, None, :]
        fg_grid = lit.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        fg_canvas = np.zeros((self.canvas.height, self.canvas.width, 3), dtype=np.float32)
        y_pad = (self.canvas.height - grid_h) // 2
        x_pad = (self.canvas.width - grid_w) // 2
        fg_canvas[y_pad : y_pad + grid_h, x_pad : x_pad + grid_w] = fg_grid

        blended = np.clip(base_rgb * 0.92 + fg_canvas * 0.28, 0.0, 1.0)
        return blended, self.grid.active_count()

    def step_frame(self, t: float) -> np.ndarray:
        sky_rgb, moon_vis = self._render_sky(t)
        meadow_rgb = self._render_meadow(t, moon_vis)

        frame = np.zeros((self.canvas.height, self.canvas.width, 3), dtype=np.float32)
        frame[: self.sky_h] = sky_rgb
        frame[self.horizon_y :] = meadow_rgb

        # Composite static sharp pine treeline on top of drifting sky and horizon edge
        tm = self.tree_mask[:, :, None]
        frame = frame * (1.0 - tm) + self.tree_rgb * tm

        fireflies_drawn = self._draw_fireflies(frame, t)
        frame, active_glyphs = self._overlay_delicate_ascii(frame)

        # Soft atmospheric bloom and dark footer fade for crisp HUD readability
        small = Image.fromarray((np.clip((frame - 0.36) / 0.64, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
            (self.canvas.width // 4, self.canvas.height // 4),
            Image.Resampling.BILINEAR,
        )
        bloom = np.asarray(
            small.filter(ImageFilter.GaussianBlur(radius=6)).resize(
                (self.canvas.width, self.canvas.height),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        ) / 255.0
        frame = np.clip(frame + bloom * 0.34, 0.0, 1.0)

        fade_rows = 76
        grad = np.linspace(1.0, 0.16, fade_rows, dtype=np.float32)[:, None, None]
        frame[-fade_rows:, :, :] *= grad

        out_u8 = (np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8)
        if self.show_hud:
            hud = format_meadow_hud_lines(t, self.daisy_count, moon_vis, fireflies_drawn, active_glyphs)
            out_u8 = self.renderer.draw_hud(out_u8, hud)
        return out_u8
