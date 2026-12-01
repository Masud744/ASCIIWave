# ASCIIWave

Real-time animated color ASCII character renderer built with Python, NumPy, Pillow, and Pygame.

It turns high-contrast character artwork into a live ASCII scene with:
- Selective wind displacement (crimson cloak and flowing silver hair ripple while armor, face, and weapon stay anchored)
- Traveling rapier glint sweep and star flares
- Depth-layered twinkling starfield, swaying wind-gust grass, and drifting crimson petals
- Pre-baked monospace glyph atlas for fast rendering and optional headless MP4 export via `ffmpeg`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the live window:

```bash
python3 main.py
```

Render a portrait MP4 video (requires `ffmpeg` in `PATH`):

```bash
python3 main.py --export outputs/scarlet_huntress.mp4 --duration 12
```

Capture a single frame at a given timestamp:

```bash
python3 main.py --screenshot screenshots/preview.png --time 3.2
```

## Controls

- `Space` — Pause / resume animation
- `R` — Restart timeline and clear motion trails
- `H` — Toggle corner HUD
- `S` — Save PNG screenshot to `screenshots/`
- `Esc` — Quit

## Tests

```bash
pytest -v
```

