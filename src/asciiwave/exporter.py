from pathlib import Path
import shutil
import subprocess

import numpy as np

from asciiwave.config import CanvasConfig


def export_mp4(
    frames_iter,
    output_path: Path,
    canvas: CanvasConfig,
    total_frames: int,
) -> Path:
    """Pipe raw RGB frames directly into ffmpeg H.264 MP4 without intermediate PNG clutter."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH; install ffmpeg to export MP4 videos.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{canvas.width}x{canvas.height}",
        "-r", str(canvas.fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "16",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx, frame in enumerate(frames_iter):
            if idx >= total_frames:
                break
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
    except BrokenPipeError as exc:
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        proc.wait()
        raise RuntimeError(f"ffmpeg failed while encoding {output_path}: {stderr}") from exc

    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}: {stderr}")

    return output_path

