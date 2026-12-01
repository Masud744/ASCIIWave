from dataclasses import dataclass
import math

import numpy as np
from PIL import Image, ImageFilter
import pygame

from asciiwave.config import CanvasConfig, DARK_TO_BRIGHT_RAMP, Palette
from asciiwave.effects.hud import format_meadow_hud_lines
from asciiwave.renderer import AsciiRenderer, FrameGrid
from asciiwave.scenes.sky import BlueHourSky, SkyFrame, sample_noise


@dataclass(frozen=True)
class MeadowConfig:
    paint_w: int = 360
    paint_h: int = 640
    horizon_ratio: float = 0.43
    cam_height: float = 1.65
    focal_px: float = 215.0
    forward_speed: float = 1.65
    z_near: float = 0.72
    z_far: float = 25.0
    n_blades: int = 4400
    n_daisies: int = 330
    n_fireflies: int = 44


def _make_daisy_sprite(size: int = 64, n_petals: int = 13, tilt: float = 0.0) -> pygame.Surface:
    """Pre-bake a crisp white-and-gold daisy flower head."""
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    cx = cy = size / 2.0
    outer_r = size * 0.46
    inner_r = size * 0.14

    for i in range(n_petals):
        ang = tilt + (2.0 * math.pi * i) / n_petals
        ca, sa = math.cos(ang), math.sin(ang)
        px, py = -sa, ca
        tip_x = cx + ca * outer_r
        tip_y = cy + sa * outer_r
        mid_x = cx + ca * (outer_r * 0.56)
        mid_y = cy + sa * (outer_r * 0.56)
        base_x = cx + ca * (inner_r * 0.55)
        base_y = cy + sa * (inner_r * 0.55)
        w = size * 0.070
        pts = [
            (base_x + px * w * 0.55, base_y + py * w * 0.55),
            (mid_x + px * w, mid_y + py * w),
            (tip_x, tip_y),
            (mid_x - px * w, mid_y - py * w),
            (base_x - px * w * 0.55, base_y - py * w * 0.55),
        ]
        shade = 236 + int(16 * math.sin(ang + 0.6))
        pygame.draw.polygon(surf, (shade, min(255, shade + 2), 255, 250), pts)

    pygame.draw.circle(surf, (198, 152, 40, 255), (int(cx), int(cy)), max(2, int(size * 0.155)))
    pygame.draw.circle(surf, (248, 212, 86, 255), (int(cx), int(cy)), max(2, int(size * 0.118)))
    return surf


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


class DreamcoreMeadowScene:
    """3D blue-hour infinite daisy meadow rendered through hybrid painted + ASCII textures."""

    def __init__(self, canvas: CanvasConfig | None = None, palette: Palette | None = None) -> None:
        self.canvas = canvas or CanvasConfig()
        self.palette = palette or Palette()
        self.cfg = MeadowConfig()
        self.show_hud = True

        self.sky = BlueHourSky(self.cfg.paint_w, self.cfg.paint_h, self.cfg.horizon_ratio)
        self.grid = FrameGrid(self.canvas.rows, self.canvas.cols)
        self.renderer = AsciiRenderer(self.canvas, self.palette)
        self.paint_surf = pygame.Surface((self.cfg.paint_w, self.cfg.paint_h))
        self.hero_surf = pygame.Surface((self.cfg.paint_w, self.cfg.paint_h), pygame.SRCALPHA)

        self.daisy_variants = [_make_daisy_sprite(64, 13, tilt=i * 0.25) for i in range(4)]
        self.daisy_cache: dict[tuple[int, int, int], pygame.Surface] = {}
        self.firefly_halo = _make_firefly_halo(48)
        self.firefly_cache: dict[int, pygame.Surface] = {}

        self._init_ground_coords()
        self._init_meadow_objects()
        self._build_ramp_lut()

    def reset(self) -> None:
        self.renderer.reset_trail()

    def _build_ramp_lut(self) -> None:
        self.ramp_codes = np.array([ord(c) - 32 for c in DARK_TO_BRIGHT_RAMP], dtype=np.int32)
        rng = np.random.default_rng(7)
        self.cell_jitter = rng.uniform(-0.05, 0.05, size=(self.canvas.rows, self.canvas.cols)).astype(np.float32)
        self.cell_drop = rng.random((self.canvas.rows, self.canvas.cols)).astype(np.float32)

    def _init_ground_coords(self) -> None:
        gh = self.cfg.paint_h - self.sky.horizon_y
        yy, xx = np.mgrid[0:gh, 0 : self.cfg.paint_w].astype(np.float32)
        dy = np.maximum(yy + 1.0, 1.0)
        self.g_z = (self.cfg.cam_height * self.cfg.focal_px) / dy
        self.g_x = ((xx - self.cfg.paint_w * 0.5) * self.g_z) / self.cfg.focal_px
        self.g_near = np.exp(-self.g_z / 16.0).astype(np.float32)

    def _init_meadow_objects(self) -> None:
        rng = np.random.default_rng(2026)
        z_span = self.cfg.z_far - self.cfg.z_near

        self.b_z0 = rng.uniform(0.0, z_span, size=self.cfg.n_blades).astype(np.float32)
        self.b_x_norm = rng.uniform(-1.35, 1.35, size=self.cfg.n_blades).astype(np.float32)
        self.b_tall = rng.uniform(0.28, 0.58, size=self.cfg.n_blades).astype(np.float32)
        self.b_phase = rng.uniform(0.0, 2.0 * math.pi, size=self.cfg.n_blades).astype(np.float32)
        self.b_tint = rng.uniform(0.0, 1.0, size=self.cfg.n_blades).astype(np.float32)

        self.d_z0 = rng.uniform(0.0, z_span, size=self.cfg.n_daisies).astype(np.float32)
        self.d_x_norm = rng.uniform(-1.18, 1.18, size=self.cfg.n_daisies).astype(np.float32)
        self.d_tall = rng.uniform(0.32, 0.56, size=self.cfg.n_daisies).astype(np.float32)
        self.d_size = rng.uniform(0.11, 0.18, size=self.cfg.n_daisies).astype(np.float32)
        self.d_variant = rng.integers(0, len(self.daisy_variants), size=self.cfg.n_daisies)
        self.d_phase = rng.uniform(0.0, 2.0 * math.pi, size=self.cfg.n_daisies).astype(np.float32)

        self.f_z0 = rng.uniform(0.0, z_span, size=self.cfg.n_fireflies).astype(np.float32)
        self.f_x_norm = rng.uniform(-0.90, 0.90, size=self.cfg.n_fireflies).astype(np.float32)
        self.f_hover = rng.uniform(0.28, 1.05, size=self.cfg.n_fireflies).astype(np.float32)
        self.f_phase = rng.uniform(0.0, 2.0 * math.pi, size=self.cfg.n_fireflies).astype(np.float32)
        self.f_freq = rng.uniform(1.1, 2.3, size=self.cfg.n_fireflies).astype(np.float32)

    def _get_daisy_surface(self, variant: int, px_size: int, shade_bucket: int) -> pygame.Surface:
        quant_w = max(4, min(64, int(round(px_size / 2.0) * 2)))
        # Foreshortened 3D perspective makes daisies lie horizontally across the meadow
        quant_h = max(3, int(round(quant_w * 0.60)))
        key = (variant, quant_w, shade_bucket)
        cached = self.daisy_cache.get(key)
        if cached is not None:
            return cached

        base = pygame.transform.smoothscale(self.daisy_variants[variant], (quant_w, quant_h))
        tint_val = 105 + shade_bucket * 25
        tinted = base.copy()
        tinted.fill(
            (tint_val, min(255, int(tint_val * 1.03)), min(255, int(tint_val * 1.08)), 255),
            special_flags=pygame.BLEND_RGBA_MULT,
        )
        self.daisy_cache[key] = tinted
        return tinted

    def _get_firefly_surface(self, px_size: int) -> pygame.Surface:
        quant = max(6, min(48, int(round(px_size / 2.0) * 2)))
        cached = self.firefly_cache.get(quant)
        if cached is None:
            cached = pygame.transform.smoothscale(self.firefly_halo, (quant, quant))
            self.firefly_cache[quant] = cached
        return cached

    def _paint_ground_backdrop(self, t: float, moon_vis: float) -> np.ndarray:
        mottle = sample_noise(
            self.sky.mottle_noise,
            self.g_x * 0.045 - t * 0.014,
            (self.g_z + t * self.cfg.forward_speed) * 0.032,
        )
        far_rgb = np.array([0.05, 0.13, 0.25], dtype=np.float32) + moon_vis * np.array([0.035, 0.065, 0.11], dtype=np.float32)
        near_rgb = np.array([0.045, 0.13, 0.085], dtype=np.float32) + moon_vis * np.array([0.03, 0.075, 0.045], dtype=np.float32)
        tone = 0.64 + 0.36 * mottle * (0.35 + 0.65 * moon_vis)
        ground = far_rgb[None, None, :] + self.g_near[:, :, None] * (near_rgb * tone[:, :, None] - far_rgb[None, None, :])
        return np.clip(ground, 0.0, 1.0)

    def _draw_3d_field(self, t: float, moon_vis: float) -> tuple[int, int]:
        z_span = self.cfg.z_far - self.cfg.z_near
        travel = t * self.cfg.forward_speed
        cx = self.cfg.paint_w * 0.5
        hy = self.sky.horizon_y

        self.hero_surf.fill((0, 0, 0, 0))

        b_z = self.cfg.z_near + ((self.b_z0 - travel) % z_span)
        b_x = self.b_x_norm * (0.9 + b_z * 0.68)

        d_z = self.cfg.z_near + ((self.d_z0 - travel) % z_span)
        d_x = self.d_x_norm * (0.85 + d_z * 0.62)

        n_b = len(b_z)
        all_z = np.concatenate([b_z, d_z])
        order = np.argsort(-all_z)

        b_gust = 0.5 + 0.5 * np.sin(0.28 * b_x - 0.14 * b_z - 1.55 * t)
        d_gust = 0.5 + 0.5 * np.sin(0.28 * d_x - 0.14 * d_z - 1.55 * t)
        b_mottle = sample_noise(self.sky.mottle_noise, b_x * 0.045 - t * 0.014, (b_z + travel) * 0.032)
        d_mottle = sample_noise(self.sky.mottle_noise, d_x * 0.045 - t * 0.014, (d_z + travel) * 0.032)

        far_c = np.array([18.0, 40.0, 68.0], dtype=np.float32) + moon_vis * np.array([12.0, 22.0, 32.0], dtype=np.float32)
        dark_c = np.array([22.0, 64.0, 40.0], dtype=np.float32) + moon_vis * np.array([14.0, 34.0, 20.0], dtype=np.float32)
        light_c = np.array([44.0, 128.0, 70.0], dtype=np.float32) + moon_vis * np.array([34.0, 68.0, 40.0], dtype=np.float32)

        daisies_drawn = 0
        for idx in order:
            if idx < n_b:
                i = int(idx)
                z = float(b_z[i])
                if z > self.cfg.z_far - 0.3:
                    continue
                scale = self.cfg.focal_px / z
                x0 = cx + float(b_x[i]) * scale
                y0 = hy + self.cfg.cam_height * scale
                if not (-20.0 <= x0 <= self.cfg.paint_w + 20.0 and hy - 6 <= y0 <= self.cfg.paint_h + 28.0):
                    continue

                tall = float(self.b_tall[i])
                gust = float(b_gust[i])
                bend = (0.14 + 0.28 * gust + 0.05 * math.sin(2.4 * t + float(self.b_phase[i]))) * tall
                xm = x0 + bend * 0.55 * scale
                ym = y0 - tall * 0.55 * scale
                xt = x0 + bend * scale
                yt = y0 - tall * (1.0 - 0.14 * gust) * scale

                near = math.exp(-z / 11.5)
                fade = min(1.0, (self.cfg.z_far - z) / 4.5)
                lit = (0.30 + 0.44 * gust + 0.26 * float(b_mottle[i])) * (0.48 + 0.52 * moon_vis) * float(0.75 + 0.25 * self.b_tint[i])
                base_col = dark_c + lit * (light_c - dark_c)
                col = far_c + near * fade * (base_col - far_c)
                width = max(1, min(3, int(round(scale * 0.017))))
                pygame.draw.lines(
                    self.paint_surf,
                    (int(col[0]), int(col[1]), int(col[2])),
                    False,
                    [(int(x0), int(y0)), (int(xm), int(ym)), (int(xt), int(yt))],
                    width,
                )
            else:
                i = int(idx - n_b)
                z = float(d_z[i])
                if z > self.cfg.z_far - 1.5:
                    continue
                scale = self.cfg.focal_px / z
                x0 = cx + float(d_x[i]) * scale
                y0 = hy + self.cfg.cam_height * scale
                if not (-28.0 <= x0 <= self.cfg.paint_w + 28.0 and hy - 4 <= y0 <= self.cfg.paint_h + 36.0):
                    continue

                tall = float(self.d_tall[i])
                gust = float(d_gust[i])
                nod = 0.04 * math.sin(2.8 * t + float(self.d_phase[i])) + 0.18 * gust
                hx = x0 + nod * tall * scale
                hy_tip = y0 - tall * scale

                near = math.exp(-z / 12.0)
                fade = min(1.0, (self.cfg.z_far - z) / 4.5)
                stem_col = far_c + near * fade * ((dark_c * 0.85 + light_c * 0.35) - far_c)
                pygame.draw.line(
                    self.paint_surf,
                    (int(stem_col[0]), int(stem_col[1]), int(stem_col[2])),
                    (int(x0), int(y0)),
                    (int(hx), int(hy_tip)),
                    max(1, min(3, int(round(scale * 0.018)))),
                )

                px_size = int(round(float(self.d_size[i]) * scale * 2.0))
                if px_size >= 4:
                    shade_f = near * fade * (0.45 + 0.35 * moon_vis + 0.20 * float(d_mottle[i]))
                    shade_bucket = max(0, min(6, int(round(shade_f * 6))))
                    sprite = self._get_daisy_surface(int(self.d_variant[i]), px_size, shade_bucket)
                    pos = (int(hx - sprite.get_width() // 2), int(hy_tip - sprite.get_height() // 2))
                    self.paint_surf.blit(sprite, pos)
                    if z < 8.5:
                        self.hero_surf.blit(sprite, pos)
                else:
                    glow = int(min(255, (115 + 135 * moon_vis) * near * fade))
                    pygame.draw.circle(self.paint_surf, (glow, glow, min(255, glow + 15)), (int(hx), int(hy_tip)), 1)
                daisies_drawn += 1

        # Drifting golden-chartreuse fireflies
        f_z = self.cfg.z_near + ((self.f_z0 - travel * 0.85) % z_span)
        f_x = self.f_x_norm * (0.85 + f_z * 0.62) + 0.42 * np.sin(0.9 * t + self.f_phase)
        fireflies_drawn = 0
        for i in range(self.cfg.n_fireflies):
            z = float(f_z[i])
            if z > self.cfg.z_far - 2.0:
                continue
            pulse = max(0.0, math.sin(float(self.f_freq[i]) * t + float(self.f_phase[i]))) ** 1.6
            if pulse < 0.12:
                continue
            scale = self.cfg.focal_px / z
            sx = cx + float(f_x[i]) * scale
            y_world = self.cfg.cam_height - float(self.f_hover[i]) - 0.14 * math.sin(1.7 * t + float(self.f_phase[i]))
            sy = hy + y_world * scale
            if not (0.0 <= sx < self.cfg.paint_w and hy * 0.65 <= sy < self.cfg.paint_h):
                continue

            halo_size = int(round(scale * 0.17 * (0.7 + 0.5 * pulse)))
            if halo_size >= 6:
                halo = self._get_firefly_surface(halo_size).copy()
                alpha_scale = int(min(255, 255 * pulse * math.exp(-z / 16.0)))
                halo.set_alpha(alpha_scale)
                pos = (int(sx - halo.get_width() // 2), int(sy - halo.get_height() // 2))
                self.paint_surf.blit(halo, pos, special_flags=pygame.BLEND_RGBA_ADD)
                self.hero_surf.blit(halo, pos, special_flags=pygame.BLEND_RGBA_ADD)
            fireflies_drawn += 1

        return daisies_drawn, fireflies_drawn

    def _compose_hybrid_ascii(
        self,
        painted_rgb: np.ndarray,
        sky_frame: SkyFrame,
        hero_alpha: np.ndarray,
        t: float,
        daisies_drawn: int,
        fireflies_drawn: int,
    ) -> np.ndarray:
        """Weave ASCII glyphs across clouds & meadow while keeping moon, trees, and close daisies crisp."""
        grid_h = self.canvas.rows * self.canvas.cell_h
        grid_w = self.canvas.cols * self.canvas.cell_w

        view = painted_rgb[:grid_h, :grid_w].astype(np.float32) / 255.0
        cells = view.reshape(self.canvas.rows, self.canvas.cell_h, self.canvas.cols, self.canvas.cell_w, 3)
        cell_rgb = cells.mean(axis=(1, 3))
        cell_max = cells.max(axis=(1, 3))

        blended_cell = 0.72 * cell_rgb + 0.28 * cell_max
        luma = 0.2126 * blended_cell[:, :, 0] + 0.7152 * blended_cell[:, :, 1] + 0.0722 * blended_cell[:, :, 2]

        # Build hero-preservation mask at cell resolution (moon orb, pine trees, close daisies, fireflies)
        full_hero = np.zeros((self.cfg.paint_h, self.cfg.paint_w), dtype=np.float32)
        full_hero[: self.sky.horizon_y] = sky_frame.hero_mask.astype(np.float32)
        hero_img = Image.fromarray((np.clip(full_hero, 0, 1) * 255).astype(np.uint8)).resize(
            (self.canvas.cols, self.canvas.rows),
            Image.Resampling.BILINEAR,
        )
        sky_hero = np.asarray(hero_img, dtype=np.float32) / 255.0

        fg_hero_img = Image.fromarray((np.clip(hero_alpha, 0, 1) * 255).astype(np.uint8)).resize(
            (self.canvas.cols, self.canvas.rows),
            Image.Resampling.BILINEAR,
        )
        fg_hero = np.asarray(fg_hero_img, dtype=np.float32) / 255.0
        hero_weight = np.clip(np.maximum(sky_hero, fg_hero), 0.0, 1.0)

        # Keep ASCII glyphs dense on clouds and meadow blades while leaving clear sky smooth
        full_clouds = np.zeros((self.cfg.paint_h, self.cfg.paint_w), dtype=np.float32)
        full_clouds[: self.sky.horizon_y] = sky_frame.cloud_cover
        cloud_cells = np.asarray(
            Image.fromarray((np.clip(full_clouds, 0, 1) * 255).astype(np.uint8)).resize(
                (self.canvas.cols, self.canvas.rows),
                Image.Resampling.BILINEAR,
            ),
            dtype=np.float32,
        ) / 255.0

        active_rows = self.canvas.rows - self.canvas.bottom_hud_rows
        in_sky = np.arange(self.canvas.rows)[:, None] < int(self.canvas.rows * self.cfg.horizon_ratio)
        sky_density_gate = (~in_sky) | (cloud_cells > 0.20) | (luma > 0.44) | (self.cell_drop < 0.14)
        grass_density_gate = in_sky | (luma > 0.14) | (self.cell_drop < 0.45)
        not_hero = hero_weight < 0.28

        luma_dithered = np.clip(luma + self.cell_jitter, 0.0, 1.0)
        ramp_idx = np.clip((luma_dithered * (len(self.ramp_codes) - 1)).astype(np.int32), 1, len(self.ramp_codes) - 1)
        is_lit = (
            (luma > 0.07)
            & (np.arange(self.canvas.rows)[:, None] < active_rows)
            & sky_density_gate
            & grass_density_gate
            & not_hero
        )

        self.grid.glyphs[:] = np.where(is_lit, self.ramp_codes[ramp_idx], 0)
        self.grid.rgb[:] = np.where(is_lit[:, :, None], np.clip(blended_cell * 1.30 + 0.04, 0.0, 1.0), 0.0)

        masks = self.renderer.atlas[self.grid.glyphs]
        lit = masks[:, :, :, :, None] * self.grid.rgb[:, :, None, None, :]
        fg_grid = lit.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        fg_canvas = np.zeros((self.canvas.height, self.canvas.width, 3), dtype=np.float32)
        y_pad = (self.canvas.height - grid_h) // 2
        x_pad = (self.canvas.width - grid_w) // 2
        fg_canvas[y_pad : y_pad + grid_h, x_pad : x_pad + grid_w] = fg_grid

        under_paint = painted_rgb.astype(np.float32) / 255.0
        fade_rows = 76
        grad = np.linspace(1.0, 0.12, fade_rows, dtype=np.float32)[:, None, None]
        under_paint[-fade_rows:, :, :] *= grad

        # Keep painted moon, close daisies, and fireflies luminous underneath the ASCII weave
        composed = np.clip(under_paint * 0.78 + fg_canvas * 0.56, 0.0, 1.0)
        small = Image.fromarray((np.clip((under_paint - 0.34) / 0.66, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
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
        composed = np.clip(composed + bloom * 0.40, 0.0, 1.0)

        frame = (composed * 255.0).astype(np.uint8)
        if self.show_hud:
            hud = format_meadow_hud_lines(t, daisies_drawn, sky_frame.moon_vis, fireflies_drawn, self.grid.active_count())
            frame = self.renderer.draw_hud(frame, hud)
        return frame

    def step_frame(self, t: float) -> np.ndarray:
        sky_frame = self.sky.compute_frame(t)
        ground_rgb = self._paint_ground_backdrop(t, sky_frame.moon_vis)
        backdrop = np.vstack([sky_frame.rgb, ground_rgb])
        backdrop_u8 = (np.clip(backdrop, 0.0, 1.0) * 255.0).astype(np.uint8)
        pygame.surfarray.blit_array(self.paint_surf, backdrop_u8.transpose(1, 0, 2))

        daisies_drawn, fireflies_drawn = self._draw_3d_field(t, sky_frame.moon_vis)

        full_surf = pygame.transform.smoothscale(self.paint_surf, (self.canvas.width, self.canvas.height))
        painted_rgb = pygame.surfarray.array3d(full_surf).transpose(1, 0, 2)
        hero_alpha = pygame.surfarray.array_alpha(self.hero_surf).T.astype(np.float32) / 255.0
        return self._compose_hybrid_ascii(painted_rgb, sky_frame, hero_alpha, t, daisies_drawn, fireflies_drawn)
