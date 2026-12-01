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
    build_stars,
    render_grass,
    render_petals,
    render_stars,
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
        self.grass = build_grass(self.canvas, self.env_cfg)
        self.petals = build_petals(self.canvas, self.env_cfg)

        self.grid = FrameGrid(self.canvas.rows, self.canvas.cols)
        self.renderer = AsciiRenderer(self.canvas, self.palette)
        self.show_hud = True

    def reset(self) -> None:
        self.renderer.reset_trail()

    def step_frame(self, t: float) -> np.ndarray:
        self.grid.clear()
        wind = compute_wind_strength(t, self.wind_cfg)

        render_stars(self.grid, self.stars, t)
        back_petals = render_petals(self.grid, self.petals, t, wind, front=False)
        render_grass(self.grid, self.grass, t, wind, foreground_only=False)

        silhouette = render_figure_layer(
            self.grid,
            self.figure,
            self.layout,
            self.wind_cfg,
            self.env_cfg,
            self.palette,
            t,
            wind,
        )

        # Foreground grass and front petals overlap the lower silhouette for depth
        render_grass(self.grid, self.grass, t, wind, foreground_only=True, silhouette=silhouette)
        front_petals = render_petals(self.grid, self.petals, t, wind, front=True)

        hud = (
            format_hud_lines(t, wind, back_petals + front_petals, self.grid.active_count())
            if self.show_hud
            else None
        )
        return self.renderer.render_rgb(self.grid, hud_lines=hud)
