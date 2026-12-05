import argparse
from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PIL import Image
import pygame

from asciiwave.config import DEFAULT_IMAGE_PATH
from asciiwave.exporter import export_mp4
from asciiwave.scene import AsciiWaveScene
from asciiwave.scenes.meadow import DreamcoreMeadowScene


def _create_scene(scene_name: str, image_path: Path, enable_ascii: bool = False) -> AsciiWaveScene | DreamcoreMeadowScene:
    if scene_name == "meadow":
        return DreamcoreMeadowScene(enable_ascii=enable_ascii)
    if scene_name == "huntress":
        return AsciiWaveScene(image_path=image_path)
    raise ValueError(f"Unknown scene: {scene_name}")


def run_live(scene: AsciiWaveScene | DreamcoreMeadowScene, title: str) -> None:
    pygame.init()
    info = pygame.display.Info()
    max_h = max(640, int(info.current_h * 0.88)) if info.current_h > 0 else scene.canvas.height
    scale = min(1.0, max_h / scene.canvas.height)
    win_w = int(round(scene.canvas.width * scale))
    win_h = int(round(scene.canvas.height * scale))

    screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE)
    pygame.display.set_caption(title)
    clock = pygame.time.Clock()
    canvas_surface = pygame.Surface((scene.canvas.width, scene.canvas.height))

    t = 0.0
    paused = False
    shot_count = 0
    running = True

    while running:
        dt = clock.tick(scene.canvas.fps) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    t = 0.0
                    scene.reset()
                elif event.key == pygame.K_h:
                    scene.show_hud = not scene.show_hud
                elif event.key == pygame.K_s:
                    shot_dir = Path("screenshots")
                    shot_dir.mkdir(exist_ok=True)
                    shot_count += 1
                    frame = scene.step_frame(t)
                    out = shot_dir / f"asciiwave_{shot_count:03d}.png"
                    Image.fromarray(frame).save(out)
                    print(f"Saved screenshot: {out}")

        if not paused:
            t += dt

        frame = scene.step_frame(t)
        pygame.surfarray.blit_array(canvas_surface, frame.transpose(1, 0, 2))
        cur_w, cur_h = screen.get_size()
        if (cur_w, cur_h) != (scene.canvas.width, scene.canvas.height):
            pygame.transform.smoothscale(canvas_surface, (cur_w, cur_h), screen)
        else:
            screen.blit(canvas_surface, (0, 0))
        pygame.display.flip()

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="ASCIIWave animated ASCII art scenes")
    parser.add_argument(
        "--scene",
        choices=("meadow", "huntress"),
        default="meadow",
        help="Scene to run (default: meadow)",
    )
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH, help="Source artwork for huntress scene")
    parser.add_argument("--export", type=Path, default=None, help="Render an MP4 video instead of GUI")
    parser.add_argument("--duration", type=float, default=12.0, help="Export duration in seconds")
    parser.add_argument("--screenshot", type=Path, default=None, help="Save a single PNG frame and exit")
    parser.add_argument("--time", type=float, default=3.2, help="Timestamp in seconds for --screenshot")
    parser.add_argument("--no-hud", action="store_true", help="Hide HUD overlay")
    parser.add_argument("--ascii", action="store_true", help="Overlay subtle ASCII texture on meadow scene")
    args = parser.parse_args()

    scene = _create_scene(args.scene, args.image, enable_ascii=args.ascii)
    scene.show_hud = not args.no_hud

    if args.screenshot is not None:
        args.screenshot.parent.mkdir(parents=True, exist_ok=True)
        warmup_dt = 1.0 / scene.canvas.fps
        for step in range(8, 0, -1):
            scene.step_frame(max(0.0, args.time - step * warmup_dt))
        frame = scene.step_frame(args.time)
        Image.fromarray(frame).save(args.screenshot)
        print(f"Saved frame at t={args.time:.2f}s to {args.screenshot}")
        return

    if args.export is not None:
        total_frames = max(1, int(round(args.duration * scene.canvas.fps)))
        frames = (scene.step_frame(i / scene.canvas.fps) for i in range(total_frames))
        out = export_mp4(frames, args.export, scene.canvas, total_frames)
        print(f"Exported {total_frames} frames ({args.duration:.1f}s) to {out}")
        return

    title = "ASCIIWave — Dreamcore Meadow" if args.scene == "meadow" else "ASCIIWave — Scarlet Huntress"
    run_live(scene, title=title)


if __name__ == "__main__":
    main()
