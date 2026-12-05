import numpy as np

from asciiwave.config import (
    CanvasConfig,
    DEFAULT_IMAGE_PATH,
    DEFAULT_MEADOW_IMAGE_PATH,
    EnvironmentConfig,
    FigureLayout,
    Palette,
    WindConfig,
)
from asciiwave.effects.environment import (
    build_petals,
    build_shooting_stars,
    render_shooting_stars,
    step_petals,
)
from asciiwave.effects.figure import compute_wind_strength, render_figure_layer
from asciiwave.effects.hud import format_hud_lines, format_meadow_hud_lines
from asciiwave.image_prep import load_figure
from asciiwave.renderer import FrameGrid
from asciiwave.scene import AsciiWaveScene
from asciiwave.scenes.meadow import DreamcoreMeadowScene
from asciiwave.scenes.sky import make_tileable_noise


def test_figure_masks_pin_armor_and_wave_cloak() -> None:
    layout = FigureLayout()
    fig = load_figure(DEFAULT_IMAGE_PATH, layout.cols, layout.rows, supersample=3)

    assert fig.rgb.shape == (layout.rows * 3, layout.cols * 3, 3)
    assert fig.silhouette.any()
    assert fig.crimson_mask.any()
    assert fig.blade_mask.any()

    h, w = fig.wind_weight.shape
    assert float(fig.wind_weight[int(0.22 * h), int(0.36 * w)]) < 0.05
    assert float(fig.wind_weight[int(0.55 * h), int(0.75 * w)]) > 0.45


def test_figure_compositing_preserves_background_cells() -> None:
    cfg = CanvasConfig()
    layout = FigureLayout()
    fig = load_figure(DEFAULT_IMAGE_PATH, layout.cols, layout.rows, supersample=3)
    grid = FrameGrid(cfg.rows, cfg.cols)

    # Top-left corner of FigureLayout sits outside the figure silhouette
    grid.set_cell(layout.row_offset, layout.col_offset, "|", (0.4, 0.4, 0.4))
    sil = render_figure_layer(
        grid,
        fig,
        layout,
        WindConfig(),
        EnvironmentConfig(),
        Palette(),
        t=0.5,
        wind_strength=0.65,
    )

    assert not sil[layout.row_offset, layout.col_offset]
    assert grid.glyphs[layout.row_offset, layout.col_offset] == ord("|") - 32


def test_petals_never_reverse_when_wind_drops() -> None:
    cfg = CanvasConfig()
    env = EnvironmentConfig()
    petals = build_petals(cfg, env)

    prev_x = petals.x.copy()
    for wind in (0.95, 0.70, 0.40, 0.25):
        step_petals(petals, dt=1.0 / 30.0, wind_strength=wind, canvas=cfg)
        dx = (petals.x - prev_x) % float(cfg.cols)
        assert np.all(dx > 0.0)
        assert np.all(dx < 2.0)
        prev_x = petals.x.copy()


def test_shooting_star_draws_during_active_window() -> None:
    cfg = CanvasConfig()
    env = EnvironmentConfig()
    grid = FrameGrid(cfg.rows, cfg.cols)
    events = build_shooting_stars(cfg)

    render_shooting_stars(grid, events, env, t=0.55)
    assert grid.active_count() > 0


def test_scene_renders_expected_shape_and_variation_over_time() -> None:
    scene = AsciiWaveScene(DEFAULT_IMAGE_PATH)
    cfg = CanvasConfig()

    f0 = scene.step_frame(0.0)
    f1 = scene.step_frame(1.8)

    assert f0.shape == (cfg.height, cfg.width, 3)
    assert f0.dtype == np.uint8
    assert f1.shape == f0.shape
    assert not np.array_equal(f0, f1)


def test_wind_strength_stays_bounded() -> None:
    scene = AsciiWaveScene(DEFAULT_IMAGE_PATH)
    for t in np.linspace(0.0, 20.0, 50):
        w = compute_wind_strength(float(t), scene.wind_cfg)
        assert 0.40 <= w <= 0.94


def test_hud_shows_repo_handle() -> None:
    _, bottom_left, _ = format_hud_lines(1.5, 0.72, 130, 6500)
    assert "@Masud744/ASCIIWave" in bottom_left


def test_tileable_noise_range_and_shape() -> None:
    noise = make_tileable_noise(64, power=3.2, seed=11)
    assert noise.shape == (64, 64)
    assert float(noise.min()) >= 0.0
    assert float(noise.max()) <= 1.0


def test_meadow_scene_renders_expected_shape_and_hud() -> None:
    meadow = DreamcoreMeadowScene(DEFAULT_MEADOW_IMAGE_PATH)
    cfg = CanvasConfig()

    f0 = meadow.step_frame(0.5)
    f1 = meadow.step_frame(4.0)

    assert f0.shape == (cfg.height, cfg.width, 3)
    assert f0.dtype == np.uint8
    assert not np.array_equal(f0, f1)

    _, bottom_left, _ = format_meadow_hud_lines(2.0, 280, 0.75, 22)
    assert "@Masud744/ASCIIWave" in bottom_left
    assert "daisies 280" in bottom_left
    assert "glyphs" not in bottom_left

    _, bottom_ascii, _ = format_meadow_hud_lines(2.0, 280, 0.75, 22, 6200)
    assert "glyphs 6,200" in bottom_ascii
