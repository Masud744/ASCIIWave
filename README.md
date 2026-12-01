# ASCIIWave

Real-time animated color ASCII and atmospheric visual scenes built with Python, NumPy, Pillow, and Pygame.

## Scenes

- **`meadow`** — Blue-hour 3D infinite daisy field with drifting cloud occlusion over a glowing moon, pine treeline silhouette, swaying grass, fireflies, shooting stars, and hybrid painted-plus-ASCII rendering.
- **`huntress`** — Dark-fantasy character animation (`Scarlet Huntress`) with selective wind wave physics on crimson cloak and silver hair, blade glint sweeps, starfield, shooting stars, and swaying grass.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run either scene live:

```bash
python3 main.py --scene meadow
python3 main.py --scene huntress
```

Render a 9:16 MP4 video (requires `ffmpeg` in `PATH`):

```bash
python3 main.py --scene meadow --export outputs/dreamcore_meadow.mp4 --duration 15
python3 main.py --scene huntress --export outputs/scarlet_huntress.mp4 --duration 12
```

Capture a single frame at a given timestamp:

```bash
python3 main.py --scene meadow --screenshot screenshots/meadow.png --time 2.5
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
