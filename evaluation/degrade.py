import argparse
import csv
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
CATEGORIES = ("faces", "scenes")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CROP = 512


def center_crop(image):
    h, w = image.shape[:2]
    side = min(CROP, h, w)
    side -= side % 4
    top = (h - side) // 2
    left = (w - side) // 2
    return image[top:top + side, left:left + side]


def downscale_x4(image):
    h, w = image.shape[:2]
    return cv2.resize(image, (w // 4, h // 4), interpolation=cv2.INTER_AREA)


def blur(image, sigma):
    kernel = int(round(sigma * 6)) | 1
    return cv2.GaussianBlur(image, (kernel, kernel), sigma)


def add_noise(image, sigma, seed):
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float32) + rng.normal(0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def jpeg(image, quality):
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def make_variants(clean, seed):
    small = downscale_x4(clean)
    variants = [("lowres", "default", small)]
    for sigma in (1, 2, 4):
        variants.append(("blur", f"sigma_{sigma}", downscale_x4(blur(clean, sigma))))
    for sigma in (10, 25):
        variants.append(("noise", f"sigma_{sigma}", add_noise(small, sigma, seed + sigma)))
    for quality in (30, 10):
        variants.append(("jpeg", f"quality_{quality}", jpeg(small, quality)))
    mixed = add_noise(downscale_x4(blur(clean, 2)), 10, seed + 210)
    variants.append(("mixed", "blur2_noise10_jpeg30", jpeg(mixed, 30)))
    return variants


def stable_seed(base, name):
    return base + sum((i + 1) * ord(c) for i, c in enumerate(name))


def pick_images(category, per_category, seed):
    folder = EVAL_DIR / category
    paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if per_category and len(paths) > per_category:
        paths = sorted(random.Random(seed).sample(paths, per_category))
    return paths


parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--per-category", type=int, default=30)
args = parser.parse_args()

for folder in ("clean_512", "degraded"):
    shutil.rmtree(EVAL_DIR / folder, ignore_errors=True)

rows = []
for category in CATEGORIES:
    for path in pick_images(category, args.per_category, args.seed):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print("skipped, unreadable:", path)
            continue

        clean = center_crop(image)
        name = f"{category}/{path.stem}"
        reference = EVAL_DIR / "clean_512" / f"{name}.png"
        reference.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(reference), clean)

        for damage, level, damaged in make_variants(clean, stable_seed(args.seed, name)):
            out = EVAL_DIR / "degraded" / category / damage / f"{path.stem}__{level}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), damaged)
            rows.append({
                "image": name,
                "category": category,
                "damage": damage,
                "level": level,
                "reference": reference.relative_to(EVAL_DIR).as_posix(),
                "path": out.relative_to(EVAL_DIR).as_posix(),
            })

        print(f"{name}: {clean.shape[1]}x{clean.shape[0]}")

with open(EVAL_DIR / "manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

print(f"{len(rows)} degraded images written, manifest at {EVAL_DIR / 'manifest.csv'}")
