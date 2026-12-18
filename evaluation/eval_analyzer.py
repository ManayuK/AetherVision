import argparse
import csv
from pathlib import Path

import cv2
import pandas as pd

from backend.analyzer import measure

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
OUT = ROOT / "results" / "eval" / "analyzer.csv"

TRUTH = {
    ("blur", "sigma_2"): {"blur"},
    ("blur", "sigma_4"): {"blur"},
    ("noise", "sigma_10"): {"noise"},
    ("noise", "sigma_25"): {"noise"},
    ("jpeg", "quality_30"): {"compression"},
    ("jpeg", "quality_10"): {"compression"},
    ("mixed", "blur2_noise10_jpeg30"): {"blur", "noise", "compression"},
}
LABELS = ["noise", "compression", "blur"]


def resolve(value):
    path = ROOT / value
    return path if path.exists() else EVAL_DIR / value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--faces", action="store_true")
    args = parser.parse_args()

    with open(EVAL_DIR / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    records = []
    for row in rows:
        result = measure(cv2.imread(str(resolve(row["path"]))), faces=args.faces)
        truth = TRUTH.get((row["damage"], row["level"]), set())
        record = {k: row[k] for k in ("image", "category", "damage", "level")}
        record.update({k: result[k] for k in ("noise_sigma", "sharpness", "blockiness", "faces")})
        for label in LABELS:
            record[f"true_{label}"] = label in truth
            record[f"pred_{label}"] = label in result["labels"]
        records.append(record)

    data = pd.DataFrame(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT, index=False)

    print(data.groupby(["damage", "level"])[["noise_sigma", "sharpness", "blockiness"]].median().round(2).to_string())
    print()
    for label in LABELS:
        true, pred = data[f"true_{label}"], data[f"pred_{label}"]
        hits = (true & pred).sum()
        precision = hits / max(pred.sum(), 1)
        recall = hits / max(true.sum(), 1)
        print(f"{label:12s} precision {precision:.2f}  recall {recall:.2f}  ({true.sum()} true, {pred.sum()} predicted)")
    if args.faces:
        faces = data[data.category == "faces"]
        print(f"faces found in {(faces.faces > 0).mean():.0%} of face images, {(data[data.category == 'scenes'].faces > 0).mean():.0%} of scene images")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
