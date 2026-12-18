import time

import cv2
import torch
from skimage.metrics import peak_signal_noise_ratio

from backend.tools import restore, restore_faces

CONSISTENCY_LIMIT = 22.0
MUSIQ_SIDE = 1024


def shrink(image, long_side):
    scale = long_side / max(image.shape[:2])
    if scale >= 1:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def consistency(image, output):
    h, w = image.shape[:2]
    small = cv2.resize(output, (w, h), interpolation=cv2.INTER_AREA)
    return float(peak_signal_noise_ratio(image, small, data_range=255))


@torch.no_grad()
def review(image, plan, evaluator):
    plain, timings = restore(image, ["upscale"], upscaler=plan["upscaler"])
    output, steps = plain, ["upscale"]
    checks, notes = {}, []

    if "restore_faces" in plan["steps"]:
        start = time.perf_counter()
        faced, faces = restore_faces(image, plain)
        timings.append({"step": "restore_faces", "seconds": round(time.perf_counter() - start, 3), "faces": faces})
        output, steps = faced, ["upscale", "restore_faces"]

        if plan.get("keep_faces"):
            notes.append("Face step kept: sharper faces was requested, so the critic did not compare")
        else:
            faced_score = consistency(image, faced)
            plain_score = consistency(image, plain)
            checks["consistency_with_faces"] = round(faced_score, 2)
            checks["consistency_without_faces"] = round(plain_score, 2)
            if plain_score > faced_score:
                output, steps = plain, ["upscale"]
                notes.append(f"Face step removed: the plain upscale matches the input better ({plain_score:.1f} dB vs {faced_score:.1f} dB)")

    checks["consistency_psnr"] = round(consistency(image, output), 2)
    if checks["consistency_psnr"] < CONSISTENCY_LIMIT:
        notes.append(f"Output differs a lot from the input when shrunk back ({checks['consistency_psnr']} dB): check for invented detail")

    checks["musiq"] = round(evaluator.musiq(evaluator.to_tensor(shrink(output, MUSIQ_SIDE))).item(), 1) if evaluator.musiq else None

    return output, {"steps": steps, "checks": checks, "notes": notes, "timings": timings}
