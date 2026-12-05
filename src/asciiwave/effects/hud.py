DEFAULT_HINT = "Space pause · R restart · H hud · S screenshot · Esc quit"


def format_hud_lines(
    t: float,
    wind_strength: float,
    petal_count: int,
    active_glyphs: int,
) -> tuple[str, str, str]:
    top_right = f"t {t:05.2f}s"
    wind_pct = int(round(wind_strength * 100))
    bottom_left = (
        f"@Masud744/ASCIIWave  wind {wind_pct:2d}%  petals {petal_count:3d}  glyphs {active_glyphs:,}"
    )
    return top_right, bottom_left, DEFAULT_HINT


def format_meadow_hud_lines(
    t: float,
    daisies: int,
    moon_vis: float,
    fireflies: int,
    active_glyphs: int = 0,
) -> tuple[str, str, str]:
    top_right = f"t {t:05.2f}s"
    moon_pct = int(round(moon_vis * 100))
    glyph_part = f"  glyphs {active_glyphs:,}" if active_glyphs > 0 else ""
    bottom_left = (
        f"@Masud744/ASCIIWave  daisies {daisies:,}  moon {moon_pct:3d}%  fireflies {fireflies:2d}{glyph_part}"
    )
    return top_right, bottom_left, DEFAULT_HINT
