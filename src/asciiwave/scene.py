from pathlib import Path

import numpy as np

from asciiwave.config import (
    CanvasConfig,
    DEFAULT_IMAGE_PATH,
    EnvironmentConfig,
    FigureLayout,
    Palette,
    WindConfig,
)
from asciiwave.effects.environment import (
    build_grass,
    build_petals,
    build_shooting_stars,
    build_stars,
    render_grass,
    render_petals,
    render_shooting_stars,
    render_stars,
    step_petals,
)
from asciiwave.effects.figure import compute_wind_strength, render_figure_layer
from asciiwave.effects.hud import format_hud_lines
from asciiwave.image_prep import load_figure
from asciiwave.renderer import AsciiRenderer, FrameGrid


class AsciiWaveScene:
    """Coordinates figure motion, environment layers, and ASCII frame rendering."""

    def __init__(self, image_path: Path = DEFAULT_IMAGE_PATH) -> None:
        self.canvas = CanvasConfig()
        self.layout = FigureLayout()
        self.wind_cfg = WindConfig()
        self.env_cfg = EnvironmentConfig()
        self.palette = Palette()

        self.figure = load_figure(image_path, self.layout.cols, self.layout.rows, supersample=3)
        self.stars = build_stars(self.canvas, self.env_cfg)
        self.shooting_stars = build_shooting_stars(self.canvas)
        self.grass = build_grass(self.canvas, self.env_cfg)
        self.petals = build_petals(self.canvas, self.env_cfg)

        self.grid = FrameGrid(self.canvas.rows, self.canvas.cols)
        self.renderer = AsciiRenderer(self.canvas, self.palette)
        self.show_hud = True
        self._last_t: float | None = None

    def reset(self) -> None:
        self.renderer.reset_trail()
        self.petals.reset()
        self._last_t = None

    def step_frame(self, t: float) -> np.ndarray:
        if self._last_t is None or t < self._last_t:
            dt = 0.0
            if t == 0.0:
                self.petals.reset()
        else:
            dt = t - self._last_t
        self._last_t = t

        self.grid.clear()
        wind = compute_wind_strength(t, self.wind_cfg)
        step_petals(self.petals, dt, wind, self.canvas)

        render_stars(self.grid, self.stars, t)
        render_shooting_stars(self.grid, self.shooting_stars, self.env_cfg, t)
        back_petals = render_petals(
            self.grid,
            self.petals,
            t,
            self.canvas.horizon,
            self.canvas.bottom_hud_rows,
            front=False,
        )
        render_grass(
            self.grid,
            self.grass,
            t,
            wind,
            foreground_only=False,
            bottom_hud_rows=self.canvas.bottom_hud_rows,
        )

        render_figure_layer(
            self.grid,
            self.figure,
            self.layout,
            self.wind_cfg,
            self.env_cfg,
            self.palette,
            t,
            wind,
        )

        # Foreground grass and front petals overlap the lower figure so she stands in the field
        render_grass(
            self.grid,
            self.grass,
            t,
            wind,
            foreground_only=True,
            bottom_hud_rows=self.canvas.bottom_hud_rows,
        )
        front_petals = render_petals(
            self.grid,
            self.petals,
            t,
            self.canvas.horizon,
            self.canvas.bottom_hud_rows,
            front=True,
        )

        hud = (
            format_hud_lines(t, wind, back_petals + front_petals, self.grid.active_count())
            if self.show_hud
            else None
        )
        return self.renderer.render_rgb(self.grid, hud_lines=hud)
