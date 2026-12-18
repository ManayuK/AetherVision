import argparse
import shutil
import subprocess
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "video" / "raw"
OUT = ROOT / "data" / "video"
SECONDS = 5
CRF = 32
FPS = 30
LONG_SIDE = 1920


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def is_done(base):
    reference = list((base / "reference").glob("*.png"))
    damaged = list((base / "input").glob("*.png"))
    return len(reference) > 0 and len(reference) == len(damaged)


def degrade(clip):
    base = OUT / clip.stem
    reference = base / "reference"
    damaged = base / "input"
    shutil.rmtree(base, ignore_errors=True)
    reference.mkdir(parents=True)
    damaged.mkdir(parents=True)

    size = f"w='if(gt(iw,ih),min(iw,{LONG_SIDE}),-4)':h='if(gt(iw,ih),-4,min(ih,{LONG_SIDE}))'"
    run([
        "ffmpeg", "-y", "-i", str(clip), "-t", str(SECONDS),
        "-vf", f"fps={FPS},scale={size}:flags=area", str(reference / "%04d.png"),
    ])
    run([
        "ffmpeg", "-y", "-framerate", str(FPS), "-i", str(reference / "%04d.png"), "-an",
        "-vf", "scale=iw/4:ih/4:flags=area",
        "-c:v", "libx264", "-crf", str(CRF), "-preset", "veryfast", "-pix_fmt", "yuv420p",
        str(base / "input.mp4"),
    ])
    run(["ffmpeg", "-y", "-i", str(base / "input.mp4"), str(damaged / "%04d.png")])

    reference_frames = sorted(reference.glob("*.png"))
    damaged_frames = sorted(damaged.glob("*.png"))
    ref_h, ref_w = cv2.imread(str(reference_frames[0])).shape[:2]
    in_h, in_w = cv2.imread(str(damaged_frames[0])).shape[:2]
    print(f"{clip.stem}: {len(reference_frames)} reference {ref_w}x{ref_h}, {len(damaged_frames)} input {in_w}x{in_h}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    clips = sorted(RAW.glob("*.mp4"))
    if args.clips:
        clips = [clip for clip in clips if clip.stem in args.clips]
    print(f"{len(clips)} clips in {RAW}")

    for clip in clips:
        if not args.force and is_done(OUT / clip.stem):
            print(f"{clip.stem}: already done, skipping (use --force to redo)")
            continue
        degrade(clip)


if __name__ == "__main__":
    main()
