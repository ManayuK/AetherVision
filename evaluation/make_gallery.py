import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from evaluation.run_eval import EVAL_DIR, EXTERNAL, EXTERNAL_MODELS, PIPELINES, first_images, output_name, resolve, run_pipeline

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "results" / "gallery"
TILE = 256
PER_ROW = 6

ORDER = [
    "reference", "input", "bicubic", "realesrgan", "bsrgan", "swinir",
    "resshift", "resshift_v2", "sinsr", "resshift_seed1", "resshift_seed2", "seed_difference_x5",
    "realesrgan_gfpgan", "realesrgan_codeformer", "deblur_realesrgan",
]
IN_PROCESS = ["bicubic", "realesrgan", "bsrgan", "swinir", "realesrgan_gfpgan", "realesrgan_codeformer", "deblur_realesrgan"]


def label(image, text):
    tile = cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_AREA)
    for color, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(tile, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, thickness, cv2.LINE_AA)
    return tile


def grid(outputs):
    tiles = [label(outputs[name], name) for name in ORDER if name in outputs]
    while len(tiles) % PER_ROW:
        tiles.append(np.zeros((TILE, TILE, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + PER_ROW]) for i in range(0, len(tiles), PER_ROW)]
    return np.vstack(rows)


def collect(row):
    image = cv2.imread(str(resolve(row["path"])))
    reference = cv2.imread(str(resolve(row["reference"])))
    h, w = reference.shape[:2]
    outputs = {
        "reference": reference,
        "input": cv2.resize(image, (w, h), interpolation=cv2.INTER_NEAREST),
    }

    for name in IN_PROCESS:
        if row["category"] in PIPELINES[name]["categories"]:
            outputs[name] = run_pipeline(name, image)[0]

    for name in EXTERNAL_MODELS:
        path = EXTERNAL / name / output_name(row)
        if path.exists():
            outputs[name] = cv2.imread(str(path))

    if "resshift" in outputs and "resshift_seed1" in outputs:
        difference = cv2.absdiff(outputs["resshift"], outputs["resshift_seed1"]).astype(np.float32) * 5
        outputs["seed_difference_x5"] = np.clip(difference, 0, 255).astype(np.uint8)

    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=10)
    args = parser.parse_args()

    with open(EVAL_DIR / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.images:
        keep = first_images(rows, args.images)
        rows = [row for row in rows if (row["category"], row["image"]) in keep]

    for i, row in enumerate(rows, 1):
        outputs = collect(row)
        name = f"{Path(row['image']).name}__{row['damage']}_{row['level']}"
        folder = GALLERY / row["category"]

        for model, output in outputs.items():
            path = folder / model / f"{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), output)

        (folder / "_grids").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "_grids" / f"{name}.jpg"), grid(outputs), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"[{i}/{len(rows)}] {row['category']}/{name}: {len(outputs)} images")


if __name__ == "__main__":
    main()
