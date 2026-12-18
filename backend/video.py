import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from backend.analyzer import analyze, describe
from backend.planner import plan_video
from backend.tools import restore
from evaluation.temporal_fix import MIN_RELIABLE, THRESHOLD, enlarge, input_flow
from evaluation.video_metrics import warp

OUTPUT_DIR = Path("results/outputs")
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MAX_SECONDS = 20
MAX_SIDE = 480
SAMPLES = 8


def read_frames(path):
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while len(frames) < MAX_SECONDS * fps:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames, fps


def shrink(frame):
    scale = MAX_SIDE / max(frame.shape[:2])
    if scale >= 1:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def blend(previous_input, current_input, restored, blended, alpha):
    size = (restored.shape[1], restored.shape[0])
    motion = input_flow(previous_input, current_input, size)
    moved_input = warp(enlarge(previous_input, size), motion)
    reliable = cv2.absdiff(moved_input, enlarge(current_input, size)).mean(axis=2) < THRESHOLD
    if reliable.mean() < MIN_RELIABLE:
        return restored, True
    mixed = cv2.addWeighted(restored, alpha, warp(blended, motion), 1 - alpha, 0)
    return np.where(reliable[..., None], mixed, restored), False


def encode(frame_dir, fps, source, output_path):
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", str(frame_dir / "%05d.png"), "-i", str(source),
        "-map", "0:v", "-map", "1:a?", "-shortest",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(output_path),
    ], check=True, capture_output=True)


def process_video(path, mode, use_vlm, progress):
    start = time.perf_counter()
    progress("reading frames")
    frames, fps = read_frames(path)
    if not frames:
        raise ValueError(f"Cannot read video: {path}")

    original_size = [frames[0].shape[1], frames[0].shape[0]]
    frames = [shrink(frame) for frame in frames]

    progress("planning")
    picks = np.linspace(0, len(frames) - 1, SAMPLES).astype(int)
    analyses = [analyze(frames[i], use_vlm=False) for i in picks]
    plan = plan_video(analyses, mode)
    vlm = describe(frames[len(frames) // 2]) if use_vlm else None

    frame_dir = OUTPUT_DIR / f"{Path(path).stem}_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    resets = 0
    model_seconds = 0.0

    for i, frame in enumerate(frames):
        mark = time.perf_counter()
        restored, _ = restore(frame, plan["steps"], upscaler=plan["upscaler"])
        model_seconds += time.perf_counter() - mark
        if i == 0:
            blended = restored
        else:
            blended, reset = blend(frames[i - 1], frame, restored, blended, plan["temporal_alpha"])
            resets += reset
        cv2.imwrite(str(frame_dir / f"{i:05d}.png"), blended)
        progress("restoring", i + 1, len(frames))

    progress("encoding")
    output_path = OUTPUT_DIR / f"{Path(path).stem}_restored.mp4"
    encode(frame_dir, fps, path, output_path)
    shutil.rmtree(frame_dir)

    return {
        "input": str(path),
        "output": str(output_path),
        "original_size": original_size,
        "resized_to": [frames[0].shape[1], frames[0].shape[0]] if frames[0].shape[1] != original_size[0] else None,
        "frames": len(frames),
        "fps": round(fps, 2),
        "analysis": {"sampled_frames": picks.tolist(), "measurements": [a["measurements"] for a in analyses], "vlm": vlm},
        "plan": plan,
        "temporal": {"alpha": plan["temporal_alpha"], "resets": resets},
        "seconds_per_frame": round(model_seconds / len(frames), 3),
        "total_seconds": round(time.perf_counter() - start, 2),
    }
