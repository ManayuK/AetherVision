import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

LARGE = sys.argv[1] if len(sys.argv) > 1 else "inputs/wallpaper.jpg"
WEIGHTS = "weights/RealESRGAN_x4plus.pth"
OUT = Path("outputs/benchmark")
OUT.mkdir(parents=True, exist_ok=True)

LARGE_CONFIGS = [(400, True)]
SEAM_PADS = [32]
GPU = torch.cuda.get_device_name(0)


def build(tile, half, tile_pad=32):
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    return RealESRGANer(scale=4, model_path=WEIGHTS, model=model, tile=tile, tile_pad=tile_pad, pre_pad=0, half=half)


def run(upsampler, img):
    upsampler.enhance(img[:64, :64], outscale=4)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        out, _ = upsampler.enhance(img, outscale=4)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, None, None
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 1024**2
    return out, round(seconds, 3), round(peak, 1)


def compare(a, b):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    mse = np.mean(diff ** 2)
    psnr = float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
    return round(float(psnr), 2), float(diff.max()), round(float(diff.mean()), 4), diff


def save_diff(diff, name):
    cv2.imwrite(str(OUT / name), np.clip(diff * 20, 0, 255).astype(np.uint8))


def size(img):
    return f"{img.shape[1]}x{img.shape[0]}"


timing = []
quality = []

large = cv2.imread(LARGE, cv2.IMREAD_COLOR)
h, w = large.shape[:2]
kept = {}

for tile, half in LARGE_CONFIGS:
    upsampler = build(tile, half)
    out, seconds, peak = run(upsampler, large)
    status = "ok" if out is not None else "oom"
    timing.append(["large", size(large), upsampler.tile_size, upsampler.tile_pad, half, status, seconds, peak, GPU])
    print(timing[-1])
    if out is not None:
        cv2.imwrite(str(OUT / f"large_tile{tile}_half{half}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if tile == 400:
            kept[half] = out
    del upsampler
    torch.cuda.empty_cache()

if True in kept and False in kept:
    psnr, max_diff, mean_diff, diff = compare(kept[False], kept[True])
    quality.append(["fp16_vs_fp32", "tile400 FP32", "tile400 FP16", psnr, max_diff, mean_diff])
    print(quality[-1])
    save_diff(diff, "diff_fp16_vs_fp32.png")
kept.clear()

cy, cx = h // 2, w // 2
medium = large[cy - 300:cy + 300, cx - 300:cx + 300]

upsampler = build(0, True)
reference, seconds, peak = run(upsampler, medium)
timing.append(["seam_reference", size(medium), upsampler.tile_size, upsampler.tile_pad, True, "ok", seconds, peak, GPU])
print(timing[-1])
del upsampler
torch.cuda.empty_cache()

for pad in SEAM_PADS:
    upsampler = build(400, True, tile_pad=pad)
    out, seconds, peak = run(upsampler, medium)
    timing.append(["seam", size(medium), upsampler.tile_size, upsampler.tile_pad, True, "ok", seconds, peak, GPU])
    psnr, max_diff, mean_diff, diff = compare(reference, out)
    quality.append(["seam", "untiled", f"tile400 pad{pad}", psnr, max_diff, mean_diff])
    print(timing[-1], quality[-1])
    save_diff(diff, f"diff_seam_pad{pad}.png")
    del upsampler
    torch.cuda.empty_cache()

with open(OUT / "timing.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["experiment", "input", "tile", "tile_pad", "fp16", "status", "seconds", "peak_vram_mb", "gpu"])
    writer.writerows(timing)

with open(OUT / "quality.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["experiment", "reference", "compared", "psnr_db", "max_diff", "mean_diff"])
    writer.writerows(quality)

print("saved", OUT / "timing.csv", OUT / "quality.csv")
