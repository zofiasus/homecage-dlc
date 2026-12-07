"""Evaluate a trained shuffle and run it on a short unseen clip.

    uv run scripts/evaluate_and_demo.py                       # shuffle 1, default clip
    uv run scripts/evaluate_and_demo.py --shuffle 2
    uv run scripts/evaluate_and_demo.py --video data/converted/<group>/<file>.mp4 --seconds 60

Steps
  1. deeplabcut.evaluate_network: pixel error on train and held-out test frames,
     plus images with predictions drawn (in the project's evaluation-results*/).
  2. Cut the most active N-second window of a video (motion score from
     pick_active_frames.py) into data/clips/.
  3. Analyse the clip (multi-animal, tracked to 3 individuals) and render a
     labelled video next to it.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pick_active_frames import motion_scores  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "data/converted/MALEGr1.BASELINE/1686650679571_000280_MALEGr1CD1BASELINE.mp4"


def most_active_window(video: Path, seconds: int, fps: float = 25.0) -> float:
    idx, scores, _ = motion_scores(video)
    step = idx[1] - idx[0]
    win = max(1, int(seconds * fps / step))
    sums = np.convolve(scores, np.ones(win), mode="valid")
    return float(idx[int(np.argmax(sums))] / fps)


def cut_clip(video: Path, start: float, seconds: int) -> Path:
    out_dir = ROOT / "data" / "clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{video.stem}_t{int(start)}s_{seconds}s.mp4"
    if not out.exists():
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-v", "error", "-y",
             "-ss", f"{start:.2f}", "-i", str(video), "-t", str(seconds),
             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
            check=True,
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    import deeplabcut

    config = str(next((ROOT / "dlc_projects").glob("*/config.yaml")))

    if not args.skip_eval:
        deeplabcut.evaluate_network(config, shuffles=[args.shuffle], plotting=True, device=args.device)

    start = most_active_window(args.video, args.seconds)
    clip = cut_clip(args.video, start, args.seconds)
    print(f"Clip: {clip.relative_to(ROOT)} (from {start:.0f}s)")

    deeplabcut.analyze_videos(config, [str(clip)], shuffle=args.shuffle, device=args.device,
                              n_tracks=3, auto_track=True, save_as_csv=True)
    deeplabcut.create_labeled_video(config, [str(clip)], shuffle=args.shuffle,
                                    color_by="individual", track_method="ellipse",
                                    draw_skeleton=True)
    print("DEMO DONE")


if __name__ == "__main__":
    main()
