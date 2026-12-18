import argparse
from pathlib import Path

import cv2
import numpy as np

from evaluation.video_metrics import warp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "video"
THRESHOLD = 12
MIN_RELIABLE = 0.5


def input_flow(prev_small, next_small, size):
    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_small, cv2.COLOR_BGR2GRAY)
    small = cv2.calcOpticalFlowFarneback(next_gray, prev_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    w, h = size
    return cv2.resize(small, (w, h)) * (w / small.shape[1])


def enlarge(image, size):
    return cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)


def fix_clip(clip, source, alpha):
    names = [p.name for p in sorted((clip / "input").glob("*.png"))]
    out_dir = clip / "outputs" / f"{source}_temporal_{int(alpha * 10):02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    previous_input = cv2.imread(str(clip / "input" / names[0]))
    blended = cv2.imread(str(clip / "outputs" / source / names[0]))
    size = (blended.shape[1], blended.shape[0])
    cv2.imwrite(str(out_dir / names[0]), blended)
    resets = 0

    for name in names[1:]:
        current_input = cv2.imread(str(clip / "input" / name))
        restored = cv2.imread(str(clip / "outputs" / source / name))

        motion = input_flow(previous_input, current_input, size)
        moved_input = warp(enlarge(previous_input, size), motion)
        reliable = cv2.absdiff(moved_input, enlarge(current_input, size)).mean(axis=2) < THRESHOLD

        if reliable.mean() < MIN_RELIABLE:
            blended = restored
            resets += 1
        else:
            mixed = cv2.addWeighted(restored, alpha, warp(blended, motion), 1 - alpha, 0)
            blended = np.where(reliable[..., None], mixed, restored)

        cv2.imwrite(str(out_dir / name), blended)
        previous_input = current_input

    print(f"{clip.name}: {out_dir.name} done, {resets} resets")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="realesrgan")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--clips", nargs="+")
    args = parser.parse_args()

    clips = sorted(p for p in DATA.iterdir() if p.is_dir() and (p / "outputs" / args.source).exists())
    if args.clips:
        clips = [clip for clip in clips if clip.name in args.clips]

    for clip in clips:
        for alpha in args.alphas:
            fix_clip(clip, args.source, alpha)


if __name__ == "__main__":
    main()
