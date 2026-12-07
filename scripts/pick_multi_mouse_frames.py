"""Pick frames where 2-3 mice are visible together, using an existing model.

The first model rarely separates mice because almost all training labels had
one mouse per frame. This script uses that model as a rough "mouse counter" to
find crowded frames, then adds them to the project for labelling.

    uv run scripts/pick_multi_mouse_frames.py VIDEO [VIDEO ...] --n 40

For each video:
  1. make a 1-in-STEP subsampled copy (fast to analyse),
  2. run the model on it (no tracking),
  3. score each frame: number of assembled animals, and the largest number of
     confident detections of any single body part (two heads = two mice),
  4. pick the N most crowded frames, at least MIN_GAP_S apart,
  5. add the video to the DLC project (linked, not copied) and write the frames
     into labeled-data/<video>/ as imgNNNNN.png for labelling.

Existing labelled folders are never touched.
"""

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP = 10           # analyse every 10th frame (0.4 s)
MIN_GAP_S = 5
CONF = 0.5


def subsample(video: Path) -> Path:
    out_dir = ROOT / "data" / "clips" / "_subsampled"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{video.stem}_every{STEP}.mp4"
    if not out.exists():
        subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-v", "error", "-y", "-i", str(video),
             "-vf", f"select=not(mod(n\\,{STEP}))", "-fps_mode", "vfr",
             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
            check=True,
        )
    return out


def crowd_scores(full_pickle: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per subsampled frame: (#assemblies with >=2 keypoints, max #confident peaks of one bodypart)."""
    full = pickle.load(open(full_pickle, "rb"))
    asm_path = Path(str(full_pickle).replace("_full.pickle", "_assemblies.pickle"))
    asm = pickle.load(open(asm_path, "rb")) if asm_path.exists() else {}
    keys = sorted(k for k in full if k.startswith("frame"))
    n_asm, n_peaks = [], []
    for i, k in enumerate(keys):
        a = asm.get(i, []) if isinstance(asm, dict) else []
        n_asm.append(sum(1 for x in a if np.sum(~np.isnan(np.asarray(x)[:, 0])) >= 2))
        n_peaks.append(max((int(np.sum(np.asarray(c).ravel() > CONF)) for c in full[k]["confidence"]), default=0))
    return np.array(n_asm), np.array(n_peaks)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=40, help="frames per video")
    ap.add_argument("--shuffle", type=int, default=1)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    import deeplabcut

    config = next((ROOT / "dlc_projects").glob("*/config.yaml"))
    project = config.parent

    for video in args.videos:
        video = video.resolve()
        folder = project / "labeled-data" / video.stem
        if list(folder.glob("CollectedData_*.h5")):
            print(f"{video.stem}: already has labels, skipping")
            continue

        sub = subsample(video)
        deeplabcut.analyze_videos(str(config), [str(sub)], shuffle=args.shuffle, device=args.device,
                                  auto_track=False)
        full = next(sub.parent.glob(f"{sub.stem}DLC*_full.pickle"))
        n_asm, n_peaks = crowd_scores(full)
        crowd = np.maximum(n_asm, n_peaks)
        # rank: crowd size first, then raw detection count as tie-breaker
        order = np.lexsort((n_peaks + n_asm, crowd))[::-1]
        gap = int(MIN_GAP_S * 25 / STEP)
        chosen = []
        for j in order:
            if crowd[j] < 2:
                break
            if all(abs(j - c) >= gap for c in chosen):
                chosen.append(int(j))
            if len(chosen) == args.n:
                break
        frames = sorted(c * STEP for c in chosen)

        if not (project / "videos" / video.name).exists():
            deeplabcut.add_new_videos(str(config), [str(video)], copy_videos=False, extract_frames=False)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("img*.png"):
            old.unlink()
        cap = cv2.VideoCapture(str(video))
        width = int(np.ceil(np.log10(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))))
        for fi in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, img = cap.read()
            if ok:
                cv2.imwrite(str(folder / f"img{fi:0{width}d}.png"), img)
        cap.release()
        n3 = int(sum(crowd[c] >= 3 for c in chosen))
        print(f"{video.stem}: {len(frames)} frames picked ({n3} with 3 mice seen); "
              f"crowded frames available: {int((crowd >= 2).sum())}/{len(crowd)} samples", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
