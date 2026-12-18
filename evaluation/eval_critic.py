import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from backend.critic import consistency
from backend.tools import preload, restore
from evaluation.metrics import MetricEvaluator

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
RESULTS = ROOT / "results" / "eval"


def resolve(value):
    path = ROOT / value
    return path if path.exists() else EVAL_DIR / value


def main():
    with open(EVAL_DIR / "manifest.csv", newline="") as f:
        rows = [row for row in csv.DictReader(f) if row["category"] == "faces"]

    preload(["upsampler", "gfpgan"])
    evaluator = MetricEvaluator(use_lpips=False, use_musiq=False)

    records = []
    for i, row in enumerate(rows, 1):
        image = cv2.imread(str(resolve(row["path"])))
        plain, _ = restore(image, ["upscale"])
        faced, _ = restore(image, ["upscale", "restore_faces"])
        records.append({
            "image": row["image"], "damage": row["damage"], "level": row["level"],
            "identity_vs_plain": evaluator.identity(plain, faced)[0],
            "consistency_plain": consistency(image, plain),
            "consistency_faced": consistency(image, faced),
        })
        if i % 30 == 0:
            print(f"{i}/{len(rows)}")

    data = pd.DataFrame(records)
    known = pd.read_csv(RESULTS / "results.csv")
    known = known[known.pipeline.isin(["realesrgan", "realesrgan_gfpgan"])]
    known = known.pivot_table(index=["image", "damage", "level"], columns="pipeline", values="identity").reset_index()
    data = data.merge(known, on=["image", "damage", "level"])
    data.to_csv(RESULTS / "critic.csv", index=False)

    data["gfpgan_worse"] = data.realesrgan_gfpgan < data.realesrgan
    print(f"\nGFPGAN lowered identity to the clean reference in {data.gfpgan_worse.mean():.0%} of {len(data)} images")
    print(f"always GFPGAN: mean identity {data.realesrgan_gfpgan.mean():.3f}   never GFPGAN: {data.realesrgan.mean():.3f}\n")
    print("limit  rejected  of_which_gfpgan_was_worse  identity_with_critic")
    for limit in np.arange(0.5, 0.95, 0.05):
        reject = data.identity_vs_plain < limit
        chosen = np.where(reject, data.realesrgan, data.realesrgan_gfpgan)
        precision = data.gfpgan_worse[reject].mean() if reject.any() else float("nan")
        print(f"{limit:.2f}   {reject.sum():8d}  {precision:25.0%}  {chosen.mean():20.3f}")
    print(f"\nconsistency PSNR: plain median {data.consistency_plain.median():.1f} dB, with GFPGAN {data.consistency_faced.median():.1f} dB, lowest {data.consistency_faced.min():.1f} dB")


if __name__ == "__main__":
    main()
