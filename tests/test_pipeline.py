import numpy as np

from asciiwave.config import CanvasConfig, DEFAULT_IMAGE_PATH, FigureLayout
from asciiwave.effects.figure import compute_wind_strength
from asciiwave.image_prep import load_figure
from asciiwave.scene import AsciiWaveScene


def test_figure_masks_pin_armor_and_wave_cloak() -> None:
    layout = FigureLayout()
    fig = load_figure(DEFAULT_IMAGE_PATH, layout.cols, layout.rows, supersample=3)

    assert fig.rgb.shape == (layout.rows * 3, layout.cols * 3, 3)
    assert fig.silhouette.any()
    assert fig.crimson_mask.any()
    assert fig.blade_mask.any()

    # Center of upper torso/mask stays anchored while outer crimson cloak moves freely
    h, w = fig.wind_weight.shape
    assert float(fig.wind_weight[int(0.22 * h), int(0.36 * w)]) < 0.05
    assert float(fig.wind_weight[int(0.55 * h), int(0.75 * w)]) > 0.45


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
        assert 0.12 <= w <= 1.0
