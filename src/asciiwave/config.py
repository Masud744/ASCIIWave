from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_PATH = ROOT_DIR / "assets" / "scarlet_huntress.png"
DEFAULT_MEADOW_IMAGE_PATH = ROOT_DIR / "assets" / "dreamcore_meadow.png"

# Smooth perceptual luminance ramp avoids boxy letters cluttering faces
DARK_TO_BRIGHT_RAMP = " .,:;~=+*ox#%$@"
PETAL_GLYPHS = "*o.~+'"
GRASS_GLYPHS = "|/\\.,'-"

FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Medium.ttf",
    "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


@dataclass(frozen=True)
class CanvasConfig:
    width: int = 720
    height: int = 1280
    cell_w: int = 6
    cell_h: int = 11
    font_px: int = 10
    fps: int = 30
    trail_decay: float = 0.28
    glow_strength: float = 0.48
    horizon: float = 0.63
    bottom_hud_rows: int = 5

    @property
    def cols(self) -> int:
        return self.width // self.cell_w

    @property
    def rows(self) -> int:
        return self.height // self.cell_h


@dataclass(frozen=True)
class FigureLayout:
    col_offset: int = 2
    row_offset: int = 9
    cols: int = 114
    rows: int = 84


@dataclass(frozen=True)
class WindConfig:
    base_speed: float = 0.62
    gust_speed: float = 0.26
    wave_period: float = 1.65
    max_dx_cells: float = 4.6
    max_dy_cells: float = 2.65


@dataclass(frozen=True)
class EnvironmentConfig:
    n_stars: int = 210
    n_bright_stars: int = 16
    n_petals: int = 175
    shooting_star_interval: float = 3.6
    shooting_star_duration: float = 0.75
    grass_density_per_col: int = 6
    blade_steps: int = 18
    glint_interval: float = 4.0
    glint_duration: float = 0.85


@dataclass(frozen=True)
class Palette:
    bg_rgb: tuple[int, int, int] = (5, 4, 8)
    warm_white: tuple[float, float, float] = (1.0, 0.96, 0.92)
    crimson_accent: tuple[float, float, float] = (0.86, 0.14, 0.19)
    silver_accent: tuple[float, float, float] = (0.78, 0.82, 0.88)
    hud_dim: tuple[int, int, int] = (120, 114, 128)
    hud_accent: tuple[int, int, int] = (212, 185, 192)
