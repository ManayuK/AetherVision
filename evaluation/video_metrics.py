import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from evaluation.metrics import MetricEvaluator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "video"
RESULTS = ROOT / "results" / "video"


def gray_half(image):
    h, w = image.shape[:2]
    return cv2.cvtColor(cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def flow(prev_image, next_image):
    small = cv2.calcOpticalFlowFarneback(gray_half(next_image), gray_half(prev_image), None, 0.5, 3, 15, 3, 5, 1.2, 0)
    h, w = prev_image.shape[:2]
    return cv2.resize(small, (w, h)) * (w / small.shape[1])


def warp(image, motion):
    h, w = motion.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(image, grid_x + motion[..., 0], grid_y + motion[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def warp_error(frame_t, frame_t1, motion, mask):
    difference = cv2.absdiff(warp(frame_t, motion), frame_t1).mean(axis=2)
    return float(difference[mask].mean())


def read(folder, name):
    return cv2.imread(str(folder / name))


def measure_clip(clip, evaluator, threshold, every):
    reference_dir = clip / "reference"
    pipelines = sorted(p.name for p in (clip / "outputs").iterdir() if p.is_dir())
    names = [p.name for p in sorted(reference_dir.glob("*.png"))]

    errors = {name: [] for name in ["reference"] + pipelines}
    kept = []
    for t in range(len(names) - 1):
        ref_t = read(reference_dir, names[t])
        ref_t1 = read(reference_dir, names[t + 1])
        motion = flow(ref_t, ref_t1)
        mask = cv2.absdiff(warp(ref_t, motion), ref_t1).mean(axis=2) < threshold
        kept.append(mask.mean())

        errors["reference"].append(warp_error(ref_t, ref_t1, motion, mask))
        for pipeline in pipelines:
            folder = clip / "outputs" / pipeline
            errors[pipeline].append(warp_error(read(folder, names[t]), read(folder, names[t + 1]), motion, mask))

    rows = []
    reference_error = float(np.mean(errors["reference"]))
    for pipeline in pipelines:
        folder = clip / "outputs" / pipeline
        scores = [evaluator.evaluate(read(reference_dir, n), read(folder, n), "scenes") for n in names[::every]]
        error = float(np.mean(errors[pipeline]))
        rows.append({
            "clip": clip.name,
            "pipeline": pipeline,
            "warp_error": round(error, 3),
            "reference_warp_error": round(reference_error, 3),
            "warp_excess": round(error - reference_error, 3),
            "warp_excess_worst_pair": round(float(np.max(np.array(errors[pipeline]) - np.array(errors["reference"]))), 3),
            "pixels_used": round(float(np.mean(kept)), 3),
            "psnr": round(float(np.mean([s["psnr"] for s in scores])), 3),
            "lpips": round(float(np.mean([s["lpips"] for s in scores])), 4),
        })
        print(f"{clip.name}/{pipeline}: warp excess {error - reference_error:.3f} (error {error:.3f}, reference {reference_error:.3f}), "
              f"psnr {rows[-1]['psnr']:.2f}, lpips {rows[-1]['lpips']:.3f}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--threshold", type=float, default=20)
    parser.add_argument("--every", type=int, default=10)
    args = parser.parse_args()

    clips = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name != "raw" and (p / "outputs").exists())
    if args.clips:
        clips = [clip for clip in clips if clip.name in args.clips]

    evaluator = MetricEvaluator(use_musiq=False, use_identity=False)
    rows = []
    for clip in clips:
        rows += measure_clip(clip, evaluator, args.threshold, args.every)

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "video_metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {RESULTS / 'video_metrics.csv'}")


if __name__ == "__main__":
    main()
