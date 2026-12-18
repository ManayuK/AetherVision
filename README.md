# AetherVision

An autonomous restoration engine for damaged images and short videos. Three agents work in sequence: an **analyzer** measures the damage, a **planner** chooses the models and explains why, and a **critic** checks the result without needing a clean reference. Every rule the agents follow comes from a benchmark of 12 restoration pipelines on 540 damaged images and 9 video clips.

```mermaid
flowchart LR
    U[Upload] --> API[FastAPI<br/>POST /restore]
    API --> Q[(Job queue)]
    Q --> W[GPU worker thread]
    W --> A[Analyzer<br/>noise, blockiness, sharpness,<br/>faces + VLM description]
    A --> P[Planner<br/>upscaler + face step<br/>with reasons]
    P --> R[Restore<br/>BSRGAN / Real-ESRGAN<br/>then GFPGAN]
    R --> C[Critic<br/>consistency check]
    C --> O[Result + report]
    O --> F[Streamlit UI]
```

## What it does

- **Images:** measures noise, JPEG blockiness, blur and faces; picks BSRGAN or Real-ESRGAN for the whole image and GFPGAN for faces; returns a 4x result and a report with the reason for every choice.
- **Videos:** samples frames to plan, restores frame by frame, reduces flicker with optical-flow-guided temporal blending, and keeps the original audio.
- **Explains itself:** each decision cites the measurement behind it, for example *"Real-ESRGAN: noise sigma 7.82 detected, BSRGAN falls below bicubic on heavy noise"*.
- **Fails safely:** the vision-language model is optional (Qwen through Groq's OpenAI-compatible API, 15 s timeout, cached); a broken GPU is reported by `/health` instead of silently failing jobs; large inputs are shrunk to fit a 6 GB GPU.

## Quick start (Docker)

Requirements: an NVIDIA GPU (tested on an RTX 4050 Laptop, 6 GB), Docker with GPU support (Docker Desktop with the WSL 2 engine on Windows, or the NVIDIA Container Toolkit on Linux), and the model weights.

1. Put the weights in `weights/`:
   `RealESRGAN_x4plus.pth`, `BSRGAN.pth`, `GFPGANv1.4.pth`, and in `gfpgan/weights/`: `detection_Resnet50_Final.pth`, `parsing_parsenet.pth`.
2. Copy `.env.example` to `.env` and add a Groq API key if you want image descriptions (optional):
   ```
   VLM_BASE_URL=https://api.groq.com/openai/v1
   VLM_API_KEY=
   VLM_MODEL=qwen/qwen3.8-27b
   ```
   Any OpenAI-compatible vision model works by changing these three values.
3. Build and start:
   ```bash
   docker compose build
   docker compose up
   ```
4. Open **http://localhost:8501** for the UI or **http://localhost:8000/docs** for the interactive API docs.

Check the GPU is visible to Docker first with:
```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## Running without Docker

```bash
python -m venv .ven && source .ven/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install --no-build-isolation -r requirements-api.txt
pip install streamlit requests
uvicorn backend.api:app --port 8000
streamlit run frontend/app.py
```

basicsr 1.4.2 imports `torchvision.transforms.functional_tensor`, which newer torchvision removed. Replace it with `torchvision.transforms.functional` in `basicsr/data/degradations.py` (the Dockerfile does this automatically).

Single image from the command line:
```bash
python -m backend.pipeline path/to/image.png --no-vlm
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Server status, GPU status, jobs waiting |
| POST | `/restore` | Upload an image or video; returns a `job_id` |
| GET | `/jobs/{job_id}` | State (`PENDING`, `STARTED`, `SUCCESS`, `FAILURE`), progress, full report |
| GET | `/jobs/{job_id}/result` | The restored PNG or MP4 |

`POST /restore` form fields: `file` (image up to 20 MB or video up to 200 MB), `mode` (`auto` or `safe`), `use_vlm` (default true), `sharper_faces` (default true).

```bash
curl -F file=@photo.jpg -F use_vlm=false http://localhost:8000/restore
curl http://localhost:8000/jobs/<job_id>
curl -o restored.png http://localhost:8000/jobs/<job_id>/result
```

The full specification is in `docs/openapi.json` and at `/docs` while the server runs.

## How the agents decide

| Agent | What it does | Where its rules come from |
|---|---|---|
| Analyzer | Noise sigma (Immerkaer), blockiness on the 8 px JPEG grid, Laplacian sharpness, face count; optional VLM description | Thresholds calibrated on 540 labelled images: noise precision 0.85 / recall 1.00, compression 1.00 / 0.99, blur 0.81 / 0.70 |
| Planner | Real-ESRGAN for visible noise, large images or safe mode, otherwise BSRGAN; GFPGAN when a face is found | Measured per damage type (table below); the VLM informs the report but never chooses a model |
| Critic | Consistency PSNR (output shrunk back to input size vs the input); optional GFPGAN check | Calibrated on 270 faces; a first rule based on face change was rejected because it was no better than chance |

### Why BSRGAN or Real-ESRGAN for the image, GFPGAN for faces

The upscalers are general super-resolution models trained on whole photos: they know textures but treat a face as one more texture. GFPGAN is a face specialist with a StyleGAN2 face prior that works on aligned 512 px face crops and cannot upscale a whole image. So the upscaler enlarges everything first, and GFPGAN overwrites only the faces.

## Results

Inputs are 128 px, outputs 512 px. 30 FFHQ faces and 30 DIV2K scenes, 9 damage variants each. LPIPS, lower is better:

| Category | Damage | BSRGAN | Real-ESRGAN |
|---|---|---|---|
| Faces | blur | **0.151** | 0.186 |
| Faces | JPEG | **0.223** | 0.282 |
| Faces | low resolution | **0.136** | 0.164 |
| Faces | mixed | **0.212** | 0.261 |
| Faces | noise | 0.249 | 0.250 |
| Scenes | blur | 0.284 | 0.282 |
| Scenes | JPEG | **0.402** | 0.414 |
| Scenes | low resolution | 0.258 | 0.254 |
| Scenes | mixed | **0.381** | 0.387 |
| Scenes | noise | 0.430 | **0.368** |

Other findings:

- **Real-ESRGAN** was never best and never worst across all damage types, so it is the safe default.
- **SwinIR** tied with Real-ESRGAN at 3.3x the time. **ResShift** (diffusion) had the best quality but ran 9x slower, varied by up to 0.18 LPIPS on one image between seeds, needed more memory than a 6 GB GPU allows above 128 px, and is non-commercial. It is evaluated, not shipped.
- **CodeFormer** lost identity against the reference in 86% of pairs, so GFPGAN is the face model.
- **Restormer deblurring** before upscaling lowered PSNR in 92% of tests, so there is no deblur step.
- **Faces, 270 images:** always GFPGAN gives identity 0.838 and LPIPS 0.176; the critic's consistency rule gives 0.842 and 0.185 (bootstrap 95% interval for the identity gain: +0.002 to +0.006). Sharper faces is the default; turning it off enables the critic's identity-first rule.
- **Video:** Real-ESRGAN at 0.79 s per frame; flicker 1.1x to 2.7x that of bicubic depending on the clip; temporal blending at alpha 0.3 cut warping error by 36% on average for +0.007 LPIPS.

Full tables: `results/eval/report_tables.md`. Design decisions and their evidence: `docs/`.

## Limitations

- Detail added by GAN and face models is **predicted, not recovered**. Faces look sharp but may not match the real person exactly.
- **Heavy blur** is not fixed; outputs stay soft or get doubled edges.
- The critic's consistency check cannot see artefacts finer than the input's pixels, because shrinking the output removes them.
- Benchmark damage is synthetic; real damage can behave differently.
- Jobs are kept in memory and lost on restart; one job runs at a time; there is no authentication.
- With `use_vlm` on, a 512 px copy of each image is sent to an external API.

## Project structure

```
backend/      agents, models and API
  analyzer.py   damage measures + VLM description
  planner.py    model choice with reasons
  critic.py     consistency check
  tools.py      model loading and restore()
  pipeline.py   image job: analyze -> plan -> review
  video.py      video job with temporal blending
  jobs.py       queue and GPU worker thread
  api.py        FastAPI endpoints
  archs/        network definitions with their licences
frontend/     Streamlit UI
evaluation/   benchmark, video metrics, temporal fix, agent calibration
docs/         architecture, evaluation report, OpenAPI spec
```

## Licences and data

Code in this repository is for evaluation of the assignment. Third-party models keep their own licences (see `backend/archs/*/LICENSE`): Real-ESRGAN (BSD-3-Clause), BSRGAN, SwinIR and GFPGAN (Apache-2.0). CodeFormer, ResShift and SinSR were used only in the evaluation and are non-commercial.

Datasets (FFHQ, DIV2K, video clips) are not redistributed; sources are listed in `SOURCES.md`.
