import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "video"
RESULTS = ROOT / "results" / "video"


def label(image, text):
    for color, thickness in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(image, text, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, thickness, cv2.LINE_AA)
    return image


def panels(clip, name, pipelines):
    reference = cv2.imread(str(clip / "reference" / name))
    h, w = reference.shape[:2]
    damaged = cv2.resize(cv2.imread(str(clip / "input" / name)), (w, h), interpolation=cv2.INTER_NEAREST)
    images = [("reference", reference), ("input", damaged)]
    images += [(p, cv2.imread(str(clip / "outputs" / p / name))) for p in pipelines]
    return images


def build_frame(images, zoom, width):
    tiles = []
    for text, image in images:
        if zoom:
            x, y, size = zoom
            image = image[y:y + size, x:x + size]
        h, w = image.shape[:2]
        tile = cv2.resize(image, (width, int(h * width / w)), interpolation=cv2.INTER_AREA if w > width else cv2.INTER_CUBIC)
        tiles.append(label(tile, text))
    return np.hstack(tiles)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clip")
    parser.add_argument("--zoom", type=int, nargs=3, metavar=("X", "Y", "SIZE"))
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()

    clip = DATA / args.clip
    pipelines = sorted(p.name for p in (clip / "outputs").iterdir() if p.is_dir())
    names = [p.name for p in sorted((clip / "reference").glob("*.png"))]

    first = build_frame(panels(clip, names[0], pipelines), args.zoom, args.width)
    h, w = first.shape[:2]
    h -= h % 2
    w -= w % 2

    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = f"__zoom_{args.zoom[0]}_{args.zoom[1]}_{args.zoom[2]}" if args.zoom else ""
    out = RESULTS / f"{args.clip}__compare{suffix}.mp4"
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
         "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    for name in names:
        frame = build_frame(panels(clip, name, pipelines), args.zoom, args.width)
        ffmpeg.stdin.write(frame[:h, :w].tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"saved {out} ({len(names)} frames, {len(pipelines)} pipelines: {', '.join(pipelines)})")


if __name__ == "__main__":
    main()
