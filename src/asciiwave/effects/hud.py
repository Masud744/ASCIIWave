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
    bottom_hint = "Space pause · R restart · H hud · S screenshot · Esc quit"
    return top_right, bottom_left, bottom_hint

