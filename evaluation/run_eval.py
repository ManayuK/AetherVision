import argparse
import csv
import time
from pathlib import Path

import cv2
import torch

from backend.tools import preload, restore, upscale_bsrgan, upscale_swinir
from evaluation.metrics import MetricEvaluator

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
OUT_DIR = ROOT / "results" / "eval"
RESULTS = OUT_DIR / "results.csv"
SAMPLES = OUT_DIR / "samples"
EXTERNAL = OUT_DIR / "external"

BOTH = ("faces", "scenes")
PIPELINES = {
    "bicubic": {"steps": [], "models": [], "categories": BOTH},
    "realesrgan": {"steps": ["upscale"], "models": ["upsampler"], "categories": BOTH},
    "realesrgan_gfpgan": {"steps": ["upscale", "restore_faces"], "models": ["upsampler", "gfpgan"], "categories": ("faces",), "face_model": "gfpgan"},
    "realesrgan_codeformer": {"steps": ["upscale", "restore_faces"], "models": ["upsampler", "gfpgan", "codeformer"], "categories": ("faces",), "face_model": "codeformer", "w": 0.7},
    "deblur_realesrgan": {"steps": ["deblur", "upscale"], "models": ["deblur_defocus", "upsampler"], "categories": BOTH},
    "swinir": {"steps": [], "models": ["swinir"], "categories": BOTH},
    "bsrgan": {"steps": [], "models": ["bsrgan"], "categories": BOTH},
}

EXTERNAL_MODELS = ["resshift", "resshift_v2", "resshift_seed1", "resshift_seed2", "sinsr"]
for external_name in EXTERNAL_MODELS:
    PIPELINES[external_name] = {"steps": [], "models": [], "categories": BOTH, "external": True}

DIRECT = {"swinir": upscale_swinir, "bsrgan": upscale_bsrgan}

FIELDS = [
    "image", "category", "damage", "level", "pipeline", "seconds", "peak_vram_mb", "faces_restored",
    "psnr", "ssim", "lpips", "musiq", "identity", "reference_faces_detected", "output_faces_detected",
]


def resolve(value):
    path = ROOT / value
    return path if path.exists() else EVAL_DIR / value


def first_images(rows, count):
    chosen = {}
    for row in rows:
        names = chosen.setdefault(row["category"], [])
        if row["image"] not in names and len(names) < count:
            names.append(row["image"])
    return {(category, name) for category, names in chosen.items() for name in names}


def output_name(row):
    return f"{row['category']}/{row['damage']}/{Path(row['path']).name}"


def load_external(name):
    path = EXTERNAL / name / "times.csv"
    if not path.exists():
        return {}
    with open(path, newline="") as f:
        return {row["output"]: row for row in csv.DictReader(f)}


def external_result(name, row, times):
    timing = times[output_name(row)]
    output = cv2.imread(str(EXTERNAL / name / output_name(row)))
    return output, 0, float(timing["seconds"]), float(timing["peak_vram_mb"])


def run_pipeline(name, image):
    config = PIPELINES[name]
    if name in DIRECT:
        return DIRECT[name](image), 0
    if name == "bicubic":
        h, w = image.shape[:2]
        return cv2.resize(image, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC), 0
    output, report = restore(image, config["steps"], face_model=config.get("face_model", "gfpgan"), w=config.get("w", 0.5))
    return output, sum(step["faces"] or 0 for step in report)


def timed_run(name, image):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    output, faces = run_pipeline(name, image)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak_mb = torch.cuda.max_memory_allocated() / 2**20
    return output, faces, seconds, peak_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=0)
    parser.add_argument("--pipelines", nargs="+", default=list(PIPELINES), choices=list(PIPELINES))
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    with open(EVAL_DIR / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.images:
        keep = first_images(rows, args.images)
        rows = [row for row in rows if (row["category"], row["image"]) in keep]
    sample_images = first_images(rows, args.samples)

    done = set()
    if RESULTS.exists():
        with open(RESULTS, newline="") as f:
            done = {(row["image"], row["category"], row["damage"], row["level"], row["pipeline"]) for row in csv.DictReader(f)}

    external = {name: load_external(name) for name in args.pipelines if PIPELINES[name].get("external")}
    jobs = [
        (row, name)
        for row in rows
        for name in args.pipelines
        if row["category"] in PIPELINES[name]["categories"]
        and (row["image"], row["category"], row["damage"], row["level"], name) not in done
        and (name not in external or output_name(row) in external[name])
    ]
    print(f"{len(jobs)} jobs to run, {len(done)} already done")
    if not jobs:
        return

    models = sorted({model for name in args.pipelines for model in PIPELINES[name]["models"]})
    preload(models)
    evaluator = MetricEvaluator()

    for name in args.pipelines:
        if name in external:
            continue
        row = next((r for r in rows if r["category"] in PIPELINES[name]["categories"]), None)
        if row:
            run_pipeline(name, cv2.imread(str(resolve(row["path"]))))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_file = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        for i, (row, name) in enumerate(jobs, 1):
            reference = cv2.imread(str(resolve(row["reference"])))
            if name in external:
                output, faces, seconds, peak_mb = external_result(name, row, external[name])
            else:
                output, faces, seconds, peak_mb = timed_run(name, cv2.imread(str(resolve(row["path"]))))
            scores = evaluator.evaluate(reference, output, row["category"])

            writer.writerow({
                "image": row["image"],
                "category": row["category"],
                "damage": row["damage"],
                "level": row["level"],
                "pipeline": name,
                "seconds": round(seconds, 4),
                "peak_vram_mb": round(peak_mb, 1),
                "faces_restored": faces,
                **scores,
            })
            f.flush()

            if (row["category"], row["image"]) in sample_images:
                folder = SAMPLES / row["category"] / row["image"]
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / f"{row['damage']}_{row['level']}__{name}.png"), output)

            print(f"[{i}/{len(jobs)}] {row['category']}/{row['image']} {row['damage']} {row['level']} {name}: "
                  f"{seconds:.2f}s psnr {scores['psnr']:.2f} lpips {scores['lpips']:.3f}")


if __name__ == "__main__":
    main()
