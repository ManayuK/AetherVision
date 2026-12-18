import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.jobs import health as worker_health
from backend.jobs import jobs, start_worker, submit, waiting
from backend.video import VIDEO_TYPES

UPLOAD_DIR = Path("data/uploads")
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_BYTES = 20 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024

DESCRIPTION = """Restores damaged images and videos with three agents: an analyzer measures the damage, a planner picks the models and explains why, and a critic checks the result.

Flow: upload with POST /restore, poll GET /jobs/{job_id} until state is SUCCESS or FAILURE, then download GET /jobs/{job_id}/result.

Videos: the first 20 seconds are restored, frames are shrunk to at most 480 px before a 4x upscale, and progress shows frames done out of total.

Jobs run one at a time on a single GPU and are kept in memory, so they are lost when the server restarts."""


class Health(BaseModel):
    status: Literal["ok", "gpu_error"]
    jobs_waiting: int
    gpu_error: str | None = None


class JobCreated(BaseModel):
    job_id: str
    status_url: str


class JobStatus(BaseModel):
    job_id: str
    state: Literal["PENDING", "STARTED", "SUCCESS", "FAILURE"]
    progress: dict | None = None
    report: dict | None = None
    error: str | None = None
    result_url: str | None = None


@asynccontextmanager
async def lifespan(app):
    start_worker()
    yield


app = FastAPI(title="AetherVision API", version="1.0", description=DESCRIPTION, lifespan=lifespan)


@app.get("/health", response_model=Health, summary="Check the server, the GPU and how many jobs are waiting")
def health():
    error = worker_health["gpu_error"]
    return {"status": "gpu_error" if error else "ok", "jobs_waiting": waiting.qsize(), "gpu_error": error}


@app.post("/restore", response_model=JobCreated, summary="Upload an image or video and start a restoration job",
          responses={400: {"description": "Unsupported file type"}, 413: {"description": "File too large"},
                     503: {"description": "GPU failed, the server needs a restart"}})
async def restore(
    file: UploadFile = File(..., description="Image (PNG, JPG, WEBP, BMP, up to 20 MB) or video (MP4, MOV, AVI, MKV, WEBM, up to 200 MB)"),
    mode: Literal["auto", "safe"] = Form("auto", description="auto picks the upscaler for the damage, safe always uses Real-ESRGAN"),
    use_vlm: bool = Form(True, description="Ask the vision-language model to describe the image; the restoration runs even if it fails"),
    sharper_faces: bool = Form(True, description="Always keep GFPGAN on faces: better looking, slightly less faithful to identity"),
):
    if worker_health["gpu_error"]:
        raise HTTPException(503, "The GPU failed on an earlier job, restart the server")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in IMAGE_TYPES | VIDEO_TYPES:
        raise HTTPException(400, f"Unsupported file type {suffix}, use one of {sorted(IMAGE_TYPES | VIDEO_TYPES)}")

    data = await file.read()
    limit = MAX_VIDEO_BYTES if suffix in VIDEO_TYPES else MAX_BYTES
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {limit // (1024 * 1024)} MB")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(data)

    job_id = submit(str(path), mode, use_vlm, sharper_faces)
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}", response_model=JobStatus, summary="Get a job's state, and its full report when finished",
         responses={404: {"description": "No such job"}})
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "No such job")
    job = jobs[job_id]
    if job["state"] == "SUCCESS":
        return {"job_id": job_id, **job, "result_url": f"/jobs/{job_id}/result"}
    return {"job_id": job_id, **job}


@app.get("/jobs/{job_id}/result", response_class=FileResponse, summary="Download the restored image or video",
         responses={200: {"content": {"image/png": {}, "video/mp4": {}}, "description": "PNG for images, MP4 for videos"},
                    404: {"description": "Job not found or not finished"}})
def job_result(job_id: str):
    job = jobs.get(job_id)
    if job is None or job["state"] != "SUCCESS":
        raise HTTPException(404, "No result yet")
    output = job["report"]["output"]
    media_type = "video/mp4" if output.endswith(".mp4") else "image/png"
    return FileResponse(output, media_type=media_type)
