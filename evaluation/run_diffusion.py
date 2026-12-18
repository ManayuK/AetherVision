import argparse
import csv
import importlib
import sys
import time
from pathlib import Path

import cv2
import torch
import torchvision.transforms.functional

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "eval"
WEIGHTS = ROOT / "weights"
EXTERNAL = ROOT / "results" / "eval" / "external"

MODELS = {
    "resshift": {"repo": "ResShift", "config": "realsr_swinunet_realesrgan256_journal.yaml", "weights": "resshift_realsrx4_s4_v3.pth"},
    "resshift_v2": {"repo": "ResShift", "config": "realsr_swinunet_realesrgan256.yaml", "weights": "resshift_realsrx4_s15_v2.pth"},
    "sinsr": {"repo": "SinSR", "config": "SinSR.yaml", "weights": "SinSR_v1.pth"},
}


def resolve(value):
    path = ROOT / value
    return path if path.exists() else EVAL_DIR / value


def output_name(row):
    return f"{row['category']}/{row['damage']}/{Path(row['path']).name}"


def build(model, seed):
    spec = MODELS[model]
    repo = ROOT / "external" / spec["repo"]
    sys.path.insert(0, str(repo))
    sys.modules["torchvision.transforms.functional_tensor"] = torchvision.transforms.functional

    from omegaconf import OmegaConf

    for name in ("ldm.modules.attention", "ldm.modules.diffusionmodules.model", "models.unet"):
        importlib.import_module(name).XFORMERS_IS_AVAILBLE = False

    configs = OmegaConf.load(repo / "configs" / spec["config"])
    configs.model.ckpt_path = str(WEIGHTS / spec["weights"])
    configs.autoencoder.ckpt_path = str(WEIGHTS / "autoencoder_vq_f4.pth")
    configs.diffusion.params.sf = 4

    if model == "sinsr":
        from sampler import Sampler

        configs.diffusion.params.timestep_respacing = configs.diffusion.params.steps
        sampler = Sampler(configs, sf=4, use_fp16=True, chop_size=512, chop_stride=448, chop_bs=1, seed=seed)
        return lambda x: sampler.sample_func(x, noise_repeat=True, one_step=True)

    from sampler import ResShiftSampler

    sampler = ResShiftSampler(
        configs,
        sf=4,
        chop_size=512,
        chop_stride=448,
        chop_bs=1,
        use_amp=True,
        seed=seed,
        padding_offset=configs.model.params.get("lq_size", 64),
    )

    def run(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return sampler.sample_func(x, noise_repeat=True, mask=None)

    return run


@torch.no_grad()
def upscale(run, image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).cuda()
    y = run(x * 2 - 1)
    y = (y.float() * 0.5 + 0.5).clamp(0, 1).squeeze(0).permute(1, 2, 0)
    out = y.mul(255).round().byte().cpu().numpy()
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="resshift")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--name", default=None)
    args = parser.parse_args()

    out_dir = EXTERNAL / (args.name or args.model)
    times = out_dir / "times.csv"

    with open(EVAL_DIR / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    done = set()
    if times.exists():
        with open(times, newline="") as f:
            done = {row["output"] for row in csv.DictReader(f)}
    jobs = [row for row in rows if output_name(row) not in done]
    print(f"{out_dir.name}: {len(jobs)} images to run, {len(done)} already done")
    if not jobs:
        return

    run = build(args.model, args.seed)
    upscale(run, cv2.imread(str(resolve(jobs[0]["path"]))))

    out_dir.mkdir(parents=True, exist_ok=True)
    new_file = not times.exists()
    with open(times, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["output", "seconds", "peak_vram_mb"])
        if new_file:
            writer.writeheader()

        for i, row in enumerate(jobs, 1):
            image = cv2.imread(str(resolve(row["path"])))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            output = upscale(run, image)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            peak_mb = torch.cuda.max_memory_allocated() / 2**20

            path = out_dir / output_name(row)
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), output)
            writer.writerow({"output": output_name(row), "seconds": round(seconds, 4), "peak_vram_mb": round(peak_mb, 1)})
            f.flush()
            print(f"[{i}/{len(jobs)}] {output_name(row)}: {seconds:.2f}s")


if __name__ == "__main__":
    main()
