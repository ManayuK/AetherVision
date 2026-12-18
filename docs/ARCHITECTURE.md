# AetherVision architecture

## 1. Overview

AetherVision restores damaged images and short videos. A request goes through three agents, each with one job:

| Agent | Input | Output | Uses an LLM? |
|---|---|---|---|
| Analyzer | The image | Measurements, damage labels, optional scene description | Only for the description |
| Planner | The analysis | Steps, upscaler, reasons, warnings | No, deterministic rules |
| Critic | The input and the restored outputs | Final choice, checks, notes | No |

Every threshold and rule comes from the benchmark in `docs/EVALUATION.md`. The system is designed so that a wrong or missing language-model answer can never change what runs on the GPU.

## 2. Components

```mermaid
flowchart TB
    subgraph frontend [frontend container]
        UI[Streamlit app.py]
    end
    subgraph api [api container, GPU]
        FA[FastAPI api.py]
        JQ[jobs.py<br/>queue.Queue + worker thread]
        PI[pipeline.py<br/>image job]
        VI[video.py<br/>video job]
        AN[analyzer.py]
        PL[planner.py]
        CR[critic.py]
        TO[tools.py<br/>models loaded once]
    end
    VLM[(Qwen via Groq<br/>OpenAI-compatible API)]
    FS[(data/uploads<br/>results/outputs)]

    UI -- HTTP --> FA
    FA --> JQ
    JQ --> PI
    JQ --> VI
    PI --> AN --> PL --> CR
    VI --> AN
    VI --> PL
    CR --> TO
    VI --> TO
    AN -. optional .-> VLM
    FA --- FS
    PI --- FS
    VI --- FS
```

| File | Responsibility |
|---|---|
| `backend/api.py` | HTTP endpoints, validation (type, size, mode), saves uploads under random names |
| `backend/jobs.py` | Job states in memory, one queue, one GPU worker thread, progress, GPU health |
| `backend/pipeline.py` | Image job: read, shrink to 1024 px, analyze, plan, review, save, report |
| `backend/video.py` | Video job: read 20 s, shrink frames to 480 px, plan from 8 samples, restore with temporal blending, encode with audio |
| `backend/analyzer.py` | Noise, blockiness, sharpness, faces, optional VLM description (cached, 15 s timeout) |
| `backend/planner.py` | Chooses the upscaler and the face step, with a reason for each choice |
| `backend/critic.py` | Consistency check and the optional GFPGAN comparison |
| `backend/tools.py` | Loads each model once; `restore()` runs a list of steps |
| `evaluation/temporal_fix.py` | Flow-guided blending, imported by the video job so the product uses the measured method |
| `frontend/app.py` | Upload, options, progress bar, before/after, report |

## 3. Request lifecycle

### Image

1. `POST /restore` checks the extension, size (20 MB) and mode, saves the file as `data/uploads/<uuid>.<ext>`, queues a job and returns its id immediately.
2. The worker thread takes the job. `process_image` shrinks the image to at most 1024 px on the long side (area resampling).
3. **Analyzer:** noise sigma (Immerkaer), blockiness (gradient on the 8 px JPEG grid divided by gradient elsewhere), sharpness (variance of the Laplacian) and face count (GFPGAN's detector). Labels: noise above 5, compression above 1.2, blur below 300 (not when noise is present, because noise creates false edges), low resolution below 1000 px. Optionally, a 512 px copy goes to the VLM for a JSON description.
4. **Planner:**
   - Upscaler: Real-ESRGAN for safe mode, visible noise, or more than 300,000 pixels; otherwise BSRGAN.
   - Face step: GFPGAN when a face is found.
   - Notes: no deblurring (it lowered PSNR in 92% of tests); warnings for damage the VLM saw that the system cannot fix (scratches, faded colour).
5. **Restore and critic:** the critic upscales once, then runs GFPGAN on that upscale.
   - With `sharper_faces` (the default), GFPGAN is kept.
   - Without it, the critic keeps whichever version is more consistent with the input.
   - It warns below 22 dB consistency and records MUSIQ on a 1024 px copy, for information only.
6. The PNG is saved to `results/outputs/` and the full report (analysis, plan, critic, stage timings) is stored with the job.
7. The client polls `GET /jobs/{id}` and downloads `GET /jobs/{id}/result`.

### Video

1. Read up to 20 s and shrink frames to at most 480 px.
2. Analyze 8 evenly spaced frames without the VLM and run `plan_video`: always Real-ESRGAN (tiled, robust to noise, and BSRGAN's noise failure would flicker), plus GFPGAN only if a face is in at least 90% of samples, so faces don't pop in and out. Ask the VLM about the middle frame only.
3. For each frame: restore, then blend with the previous output. Flow comes from the input frames (Farneback), scaled to output size. Pixels whose warped previous input matches the current input within 12 grey levels get `0.3 * new + 0.7 * warped history`; other pixels take the new frame. If under 50% of pixels are reliable (a cut or fast motion), the history resets.
4. Encode H.264 (CRF 18) with ffmpeg and copy the original audio back in.
5. Progress is reported as `reading frames`, `planning`, `restoring` with frames done out of total, then `encoding`.

## 4. Why the models sit where they do

BSRGAN and Real-ESRGAN are general super-resolution networks (the same 23-block RRDB generator) trained on whole natural photos with synthetic damage. They know textures, but treat a face as just another texture. GFPGAN is a face specialist: it works on aligned 512 px face crops with a pretrained StyleGAN2 face prior, and cannot upscale a whole image. The upscaler therefore enlarges everything first, then GFPGAN overwrites only the face regions. A side effect, measured on a portrait: the choice of upscaler changes the result mainly outside the face (38.2 dB between the two outputs, almost no difference inside the face).

The two upscalers differ only in their training damage, which is why BSRGAN is better on blur, JPEG and mixed damage but falls below bicubic on heavy noise.

## 5. Concurrency

One 6 GB GPU can run one job at a time. Jobs therefore go through Python's `queue.Queue` with a single worker thread started by FastAPI's lifespan hook. The thread loads every model once, then runs jobs in order. The API stays responsive while the GPU works, because PyTorch and OpenCV release the GIL during heavy computation.

Trade-offs, accepted for a single-GPU deployment:

- Job state lives in memory, so it is lost when the server restarts.
- The API must run as a single process, without `--reload` or `--workers`.

With several GPUs or machines, the next step is Celery with Redis and one worker per GPU. The endpoints would not change.

## 6. GPU memory strategy

| Limit | Value | Reason |
|---|---|---|
| Image input | 1024 px long side | A 4x output of a phone photo would not fit in 6 GB |
| Video frame input | 480 px long side | The size range the video evaluation used; output about 1920 px |
| BSRGAN | 300,000 input pixels | No tiling; one 64-channel float32 map at 3840x3840 is 3.5 GiB |
| Real-ESRGAN | 400 px tiles, 32 px padding, fp16 | Bounded memory for any image size |
| MUSIQ | Scored on a 1024 px copy | Full-size scoring took about 100 s on a 12 MP output |

## 7. Failure handling

| Failure | Behaviour |
|---|---|
| VLM slow, down or rate-limited | 15 s timeout, one retry, then `vlm` holds an error and restoration continues |
| VLM gives a misleading answer, or text in the image tries to instruct it | It can only add report text and warnings; it cannot choose models or skip steps |
| CUDA out of memory | The job fails with the error, the cache is freed, and the server keeps serving |
| Other CUDA errors | The GPU context is unusable: `/health` reports `gpu_error`, new uploads get 503, queued jobs fail with a clear message, the UI shows a restart notice. Recover with `docker compose restart api` |
| Unsupported file, too large, bad mode | 400, 413 or 422 before anything is queued |

## 8. Security and privacy

- Uploads are saved under random names; only the extension of the user's filename is used.
- API keys live in `.env`, are passed at runtime, and are excluded from git and from Docker images.
- With `use_vlm` on, a 512 px copy of the image leaves the machine. It can be turned off per request.
- Known gaps for a real deployment:
  - No authentication. Job ids are 128 random bits, but anyone with one can read the result.
  - The whole upload is read into memory.
  - A small PNG can decode to a very large image before the size cap applies.
  - Video files are parsed by OpenCV and ffmpeg without a sandbox.

## 9. Deployment

`docker-compose.yml` starts two containers:

- **api:** `python:3.11-slim` with the PyTorch cu128 wheels, ffmpeg and pinned requirements; GPU reserved; health check on `/health`.
- **frontend:** Streamlit only, reaching the API at `http://api:8000`.

Weights, GFPGAN's detector weights and model caches are mounted read-only rather than copied into the image. Uploads and results are mounted so outputs appear on the host.

## 10. Key decisions

| # | Decision | Evidence |
|---|---|---|
| 19 | MUSIQ never decides | It rewards confident hallucination: BSRGAN scored highest MUSIQ even where its PSNR was below bicubic |
| 24 | Flicker reported as a ratio to bicubic | The reference has real grain, so the excess over the reference was biased |
| 25 | Temporal blending at alpha 0.3 | Warping error -36% for +0.007 LPIPS |
| 26 | The VLM informs but never chooses | Non-deterministic, not measurable, and its advice (CodeFormer) contradicted the data |
| 27 | Analyzer thresholds weighted by cost | Missing noise sends a noisy image to BSRGAN, so the noise threshold favours recall |
| 29 | Critic: consistency rule, not face change | Face-change rejections were right only 17-52% of the time; the consistency rule gained +0.004 identity, 95% interval +0.002 to +0.006 |
| 30 | Noise hidden by JPEG is not routed specially | BSRGAN still wins on mixed damage (0.212 vs 0.261 faces) |
| 33 | In-process queue instead of Celery and Redis | One GPU runs one job at a time |
| 36 | GPU failure is reported, not hidden | A broken CUDA context fails every later job |
| 38 | BSRGAN limited by pixel count | A 960x960 input needed a 3.5 GiB tensor |
| 42 | Sharper faces is the default | Best LPIPS (0.176 vs 0.185) for 0.004 identity, and a large visible gain on severely damaged real faces |
| 44 | Diffusion not shipped | On faces GFPGAN overrides it; 11 s, 128 px limit on 6 GB, non-commercial licence |
| 45 | Single VLM provider, Qwen on Groq | Gemini's free tier failed on half its calls and allows 20 requests a day |
