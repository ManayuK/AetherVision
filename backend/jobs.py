import queue
import threading
import uuid
from pathlib import Path

import torch

from backend.pipeline import get_evaluator, process_image
from backend.tools import preload
from backend.video import VIDEO_TYPES, process_video

jobs = {}
waiting = queue.Queue()
health = {"gpu_error": None}


def submit(path, mode, use_vlm, sharper_faces):
    job_id = uuid.uuid4().hex
    jobs[job_id] = {"state": "PENDING"}
    waiting.put((job_id, path, mode, use_vlm, sharper_faces))
    return job_id


def run_job(job_id, path, mode, use_vlm, sharper_faces):
    def progress(stage, done=0, total=0):
        jobs[job_id]["progress"] = {"stage": stage, "done": done, "total": total}

    if Path(path).suffix.lower() in VIDEO_TYPES:
        return process_video(path, mode, use_vlm, progress)
    progress("restoring")
    _, report = process_image(path, mode, use_vlm, sharper_faces)
    return report


def run_forever():
    preload(["upsampler", "gfpgan"])
    get_evaluator()
    print("models loaded, worker ready")
    while True:
        job_id, path, mode, use_vlm, sharper_faces = waiting.get()
        if health["gpu_error"]:
            jobs[job_id] = {"state": "FAILURE", "error": "GPU unavailable after an earlier CUDA error, restart the server"}
            continue
        jobs[job_id] = {"state": "STARTED"}
        try:
            jobs[job_id] = {"state": "SUCCESS", "report": run_job(job_id, path, mode, use_vlm, sharper_faces)}
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            jobs[job_id] = {"state": "FAILURE", "error": message}
            if isinstance(error, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            elif "CUDA" in message:
                health["gpu_error"] = message


def start_worker():
    threading.Thread(target=run_forever, daemon=True).start()
