BSRGAN_MAX_PIXELS = 300_000
VIDEO_FACE_RATE = 0.9
VIDEO_ALPHA = 0.3
UNSUPPORTED = {"scratches": "scratch removal", "faded_colour": "colour restoration"}


def plan_image(analysis, mode="auto", sharper_faces=False):
    m = analysis["measurements"]
    labels = m["labels"]
    pixels = m["width"] * m["height"]
    steps, reasons, warnings = ["upscale"], [], []

    if mode == "safe":
        upscaler = "realesrgan"
        reasons.append("Real-ESRGAN: safe mode, the model that was never worst in any damage test")
    elif "noise" in labels:
        upscaler = "realesrgan"
        reasons.append(f"Real-ESRGAN: noise sigma {m['noise_sigma']} detected, BSRGAN falls below bicubic on heavy noise")
    elif pixels > BSRGAN_MAX_PIXELS:
        upscaler = "realesrgan"
        reasons.append(f"Real-ESRGAN: image is {m['width']}x{m['height']}, too large for BSRGAN without tiling on a 6 GB GPU; Real-ESRGAN works in tiles")
    else:
        upscaler = "bsrgan"
        reasons.append("BSRGAN: no noise detected, BSRGAN had the best LPIPS on clean, blurred and JPEG inputs")

    if m["faces"]:
        steps.append("restore_faces")
        reasons.append(f"GFPGAN: {m['faces']} face(s) found, keeps identity better than CodeFormer in 86% of tests")
        if sharper_faces:
            reasons.append("Sharper faces requested: GFPGAN is kept without the critic's check (measured: LPIPS 0.176 vs 0.185, identity 0.838 vs 0.842)")

    if "blur" in labels:
        reasons.append("No deblur step: Restormer lowered PSNR in 92% of tests on this kind of input")

    vlm = analysis.get("vlm") or {}
    for damage in vlm.get("damage", []):
        if damage in UNSUPPORTED:
            warnings.append(f"The image seems to have {damage.replace('_', ' ')}; {UNSUPPORTED[damage]} is not supported")

    return {
        "media": "image",
        "steps": steps,
        "upscaler": upscaler,
        "face_model": "gfpgan" if m["faces"] else None,
        "keep_faces": bool(sharper_faces and m["faces"]),
        "scene": vlm.get("scene"),
        "reasons": reasons,
        "warnings": warnings,
    }


def plan_video(frame_analyses, mode="auto"):
    face_rate = sum(1 for a in frame_analyses if a["measurements"]["faces"]) / len(frame_analyses)
    steps, reasons = ["upscale"], [
        "Real-ESRGAN for video: tested tiling, and BSRGAN's noise failure would flicker in and out between frames",
        f"Temporal blending with alpha {VIDEO_ALPHA}: cut warping error by 36% on average for +0.007 LPIPS",
    ]
    if face_rate >= VIDEO_FACE_RATE:
        steps.append("restore_faces")
        reasons.append(f"GFPGAN: a face was found in {face_rate:.0%} of sampled frames")
    elif face_rate > 0:
        reasons.append(f"No face restoration: a face was found in only {face_rate:.0%} of sampled frames, restoring it would pop in and out")

    return {
        "media": "video",
        "steps": steps,
        "upscaler": "realesrgan",
        "face_model": "gfpgan" if "restore_faces" in steps else None,
        "temporal_alpha": VIDEO_ALPHA,
        "reasons": reasons,
        "warnings": [],
    }
