# Sources

Datasets and model weights used by this project. None of them are redistributed in this repository; download them from the sources below.

## Image evaluation data

| Data | Used for | Source | Licence |
|---|---|---|---|
| FFHQ (30 faces) | Face references for the image benchmark | https://github.com/NVlabs/ffhq-dataset | CC BY-NC-SA 4.0 (dataset); individual images keep their original licences |
| DIV2K validation set, images 0801 onward (30 scenes) | Scene references for the image benchmark | https://data.vision.ee.ethz.ch/cvl/DIV2K/ | Academic research use |

Damaged inputs were generated from these references by `evaluation/degrade.py` (blur, noise, JPEG, low resolution, mixed).

## Video evaluation data

| Clips | Source | Licence |
|---|---|---|
| Clapping, Walking, Sitting, Street_Crossing | Human Activity Recognition Video Dataset, Kaggle: https://www.kaggle.com/datasets/sharjeelmazhar/human-activity-recognition-video-dataset | Not stated on the dataset page; used for evaluation only |

Each clip was cut to 5 seconds and degraded by `evaluation/degrade_video.py` (quarter size, H.264 at CRF 32).

## Models

| Model | Role | Source | Licence |
|---|---|---|---|
| Real-ESRGAN (RealESRGAN_x4plus) | Upscaler, default | https://github.com/xinntao/Real-ESRGAN | BSD-3-Clause |
| BSRGAN | Upscaler for images without visible noise | https://github.com/cszn/BSRGAN | Apache-2.0 |
| GFPGAN v1.4 | Face restoration | https://github.com/TencentARC/GFPGAN | Apache-2.0 |
| facexlib (RetinaFace detection, ParseNet parsing) | Face detection and alignment for GFPGAN | https://github.com/xinntao/facexlib | MIT |
| SwinIR | Evaluated upscaler | https://github.com/JingyunLiang/SwinIR | Apache-2.0 |
| CodeFormer | Evaluated face model | https://github.com/sczhou/CodeFormer | S-Lab License 1.0 (non-commercial) |
| Restormer | Evaluated deblurring | https://github.com/swz30/Restormer | See its repository |
| ResShift | Evaluated diffusion upscaler | https://github.com/zsyOAOA/ResShift | S-Lab License 1.0 (non-commercial) |
| SinSR | Evaluated one-step diffusion upscaler | https://github.com/wyf0912/SinSR | CC BY-NC-SA 4.0 (non-commercial) |
| Qwen (via Groq) | Image description in the analyzer | https://console.groq.com | Groq terms of service |

## Metrics

| Metric | Source |
|---|---|
| LPIPS | https://github.com/richzhang/PerceptualSimilarity |
| MUSIQ (KonIQ checkpoint, via pyiqa) | https://github.com/chaofengc/IQA-PyTorch |
| ArcFace identity (InsightFace) | https://github.com/deepinsight/insightface |
| PSNR, SSIM | scikit-image |
