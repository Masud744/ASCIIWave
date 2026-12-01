from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from asciiwave.config import CanvasConfig, FONT_CANDIDATES, Palette


def resolve_monospace_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size_px)

    if shutil.which("fc-match"):
        res = subprocess.run(
            ["fc-match", "--format=%{file}", "monospace"],
            capture_output=True,
            text=True,
            check=False,
        )
        matched = res.stdout.strip()
        if matched and Path(matched).is_file():
            return ImageFont.truetype(matched, size=size_px)

    return ImageFont.load_default()


def build_glyph_atlas(cell_w: int, cell_h: int, font_px: int) -> np.ndarray:
    """Pre-render printable ASCII (32..126) into a (95, cell_h, cell_w) float32 mask atlas."""
    font = resolve_monospace_font(font_px)
    atlas = np.zeros((95, cell_h, cell_w), dtype=np.float32)

    # Anchor all glyphs to a shared reference box so dots, commas, and tall chars keep true baselines
    probe_img = Image.new("L", (cell_w * 2, cell_h * 2), 0)
    probe_draw = ImageDraw.Draw(probe_img)
    ref_box = probe_draw.textbbox((0, 0), "Mg|", font=font)
    ref_w = ref_box[2] - ref_box[0]
    ref_h = ref_box[3] - ref_box[1]
    base_x = (cell_w - ref_w / 3.0) / 2.0 - ref_box[0]
    base_y = (cell_h - ref_h) / 2.0 - ref_box[1]

    for idx in range(95):
        ch = chr(32 + idx)
        if ch == " ":
            continue
        img = Image.new("L", (cell_w, cell_h), 0)
        draw = ImageDraw.Draw(img)
        draw.text((base_x, base_y), ch, fill=255, font=font)
        atlas[idx] = np.asarray(img, dtype=np.float32) / 255.0

    return atlas


class FrameGrid:
    """Mutable per-frame character and RGB buffers over the ASCII grid."""

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.glyphs = np.zeros((rows, cols), dtype=np.int32)
        self.rgb = np.zeros((rows, cols, 3), dtype=np.float32)

    def clear(self) -> None:
        self.glyphs.fill(0)
        self.rgb.fill(0.0)

    def set_cell(self, row: int, col: int, char: str, color: tuple[float, float, float]) -> None:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            code = ord(char) - 32
            if 0 <= code < 95:
                self.glyphs[row, col] = code
                self.rgb[row, col] = color

    def active_count(self) -> int:
        return int(np.count_nonzero(self.glyphs))


class AsciiRenderer:
    """Vectorized ASCII atlas renderer with temporal motion trails."""

    def __init__(self, canvas: CanvasConfig, palette: Palette) -> None:
        self.canvas = canvas
        self.palette = palette
        self.atlas = build_glyph_atlas(canvas.cell_w, canvas.cell_h, canvas.font_px)
        self.hud_font = resolve_monospace_font(max(13, canvas.font_px + 2))
        self.trail = np.zeros((canvas.height, canvas.width, 3), dtype=np.float32)
        self.bg_layer = np.full(
            (canvas.height, canvas.width, 3),
            np.array(palette.bg_rgb, dtype=np.float32) / 255.0,
            dtype=np.float32,
        )

    def reset_trail(self) -> None:
        self.trail.fill(0.0)

    def render_rgb(
        self,
        grid: FrameGrid,
        hud_lines: tuple[str, str, str] | None = None,
    ) -> np.ndarray:
        """Render the ASCII grid + trail + optional HUD into a (H, W, 3) uint8 array."""
        masks = self.atlas[grid.glyphs]  # (rows, cols, ch, cw)
        lit = masks[:, :, :, :, None] * grid.rgb[:, :, None, None, :]
        grid_h = grid.rows * self.canvas.cell_h
        grid_w = grid.cols * self.canvas.cell_w
        fg_grid = lit.transpose(0, 2, 1, 3, 4).reshape(grid_h, grid_w, 3)

        fg_canvas = np.zeros((self.canvas.height, self.canvas.width, 3), dtype=np.float32)
        y_pad = (self.canvas.height - grid_h) // 2
        x_pad = (self.canvas.width - grid_w) // 2
        fg_canvas[y_pad : y_pad + grid_h, x_pad : x_pad + grid_w] = fg_grid

        self.trail = np.maximum(fg_canvas, self.trail * self.canvas.trail_decay)
        composed = self.bg_layer + self.trail
        if self.canvas.glow_strength > 0.0:
            composed = composed + self._compute_bloom(self.trail) * self.canvas.glow_strength

        frame = (np.clip(composed, 0.0, 1.0) * 255.0).astype(np.uint8)

        if hud_lines is not None:
            frame = self._draw_hud(frame, hud_lines)
        return frame

    def _compute_bloom(self, fg_buffer: np.ndarray) -> np.ndarray:
        """Fast downsampled Gaussian bloom around bright silver, crimson, and star highlights."""
        small_w = max(32, self.canvas.width // 4)
        small_h = max(32, self.canvas.height // 4)
        highlights = np.clip((fg_buffer - 0.14) / 0.86, 0.0, 1.0)
        small = Image.fromarray((highlights * 255.0).astype(np.uint8)).resize(
            (small_w, small_h),
            Image.Resampling.BILINEAR,
        )
        blurred = small.filter(ImageFilter.GaussianBlur(radius=5))
        upscaled = blurred.resize((self.canvas.width, self.canvas.height), Image.Resampling.BILINEAR)
        return np.asarray(upscaled, dtype=np.float32) / 255.0

    def _draw_hud(self, frame: np.ndarray, hud_lines: tuple[str, str, str]) -> np.ndarray:
        top_right, bottom_left, bottom_hint = hud_lines
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)

        pad = 16
        tr_box = draw.textbbox((0, 0), top_right, font=self.hud_font)
        tr_w = tr_box[2] - tr_box[0]
        draw.text(
            (self.canvas.width - tr_w - pad, pad),
            top_right,
            fill=self.palette.hud_accent,
            font=self.hud_font,
        )

        bl_box = draw.textbbox((0, 0), bottom_left, font=self.hud_font)
        bl_h = bl_box[3] - bl_box[1]
        draw.text(
            (pad, self.canvas.height - bl_h - pad - 18),
            bottom_left,
            fill=self.palette.hud_accent,
            font=self.hud_font,
        )

        hint_box = draw.textbbox((0, 0), bottom_hint, font=self.hud_font)
        hint_w = hint_box[2] - hint_box[0]
        hint_h = hint_box[3] - hint_box[1]
        draw.text(
            ((self.canvas.width - hint_w) // 2, self.canvas.height - hint_h - 8),
            bottom_hint,
            fill=self.palette.hud_dim,
            font=self.hud_font,
        )
        return np.asarray(img, dtype=np.uint8)
