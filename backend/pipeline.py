import argparse
import json
import time
from pathlib import Path

import cv2

from backend.analyzer import analyze
from backend.critic import review
from backend.planner import plan_image
from evaluation.metrics import MetricEvaluator

OUTPUT_DIR = Path("results/outputs")
MAX_SIDE = 1024
evaluator = None


def get_evaluator():
    global evaluator
    if evaluator is None:
        evaluator = MetricEvaluator(use_lpips=False)
    return evaluator


def process_image(path, mode="auto", use_vlm=True, sharper_faces=False):
    start = time.perf_counter()
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image: {path}")

    original_size = [image.shape[1], image.shape[0]]
    scale = MAX_SIDE / max(original_size)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    stages = {}
    mark = time.perf_counter()
    analysis = analyze(image, use_vlm=use_vlm)
    stages["analyze"] = round(time.perf_counter() - mark, 2)

    plan = plan_image(analysis, mode, sharper_faces)

    mark = time.perf_counter()
    evaluator = get_evaluator()
    stages["load_evaluator"] = round(time.perf_counter() - mark, 2)

    mark = time.perf_counter()
    output, critic = review(image, plan, evaluator)
    stages["review"] = round(time.perf_counter() - mark, 2)

    mark = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{Path(path).stem}_restored.png"
    cv2.imwrite(str(output_path), output)
    stages["save"] = round(time.perf_counter() - mark, 2)

    report = {
        "input": str(path),
        "output": str(output_path),
        "original_size": original_size,
        "resized_to": [image.shape[1], image.shape[0]] if scale < 1 else None,
        "analysis": analysis,
        "plan": plan,
        "critic": critic,
        "stage_seconds": stages,
        "total_seconds": round(time.perf_counter() - start, 2),
    }
    return output, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--mode", default="auto", choices=["auto", "safe"])
    parser.add_argument("--sharper-faces", action="store_true")
    parser.add_argument("--no-vlm", action="store_true")
    args = parser.parse_args()
    _, report = process_image(args.path, args.mode, not args.no_vlm, args.sharper_faces)
    print(json.dumps(report, indent=2, default=str))
