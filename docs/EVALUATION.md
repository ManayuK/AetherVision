# AetherVision evaluation report

Everything the system decides is backed by a measurement in this report. All runs were on an RTX 4050 Laptop GPU (6 GB) under WSL 2.

## 1. Setup

### Image benchmark

- **References:** 30 FFHQ faces and 30 DIV2K validation scenes (0801 onward), cut to 512x512.
- **Damage (`evaluation/degrade.py`):** each reference shrunk to 128x128 with area resampling, then 9 damage variants across five types: blur (sigma 2 and 4), noise (sigma 10 and 25), JPEG (quality 30 and 10), low resolution only, and mixed (blur sigma 2, then noise sigma 10, then JPEG quality 30). 540 damaged inputs in total; every model outputs 512x512.
- **Metrics (`evaluation/metrics.py`):**
  - PSNR and SSIM: pixel fidelity.
  - LPIPS (AlexNet): perceptual distance to the reference.
  - MUSIQ (KonIQ checkpoint): no-reference quality.
  - Identity: ArcFace cosine similarity between the output's and the reference's face. Both images are padded with a 128 px border, and the output's embedding is read at the reference's landmarks, so blurry outputs still get a score instead of silently dropping out.

### Video benchmark

- **Clips:** 9 clips of 5 s (150 frames at 30 fps): 4 with people (Clapping, Walking, Sitting, Street_Crossing) and 5 scenes (Forest_Drone, Lake_Autumn, City_Square, Street_Night, River_Stream). References are capped at 1920 px and never enlarged.
- **Damage:** a quarter-size input made with area resampling, then H.264 at CRF 32.
- **Flicker:** warping error. Flow (Farneback) is computed on the reference at half size; each output frame is warped onto the next; the absolute difference is averaged only where the reference itself matches after warping (under 20 grey levels). Reported as a ratio to bicubic, because the reference contains real film grain.

## 2. Image results

### Averages over all damage types

| Category | Pipeline | PSNR | SSIM | LPIPS | MUSIQ | Identity | Time |
|---|---|---|---|---|---|---|---|
| Faces | Bicubic | 27.09 | 0.709 | 0.516 | 29.4 | 0.887 | <1 ms |
| Faces | Real-ESRGAN | 27.18 | 0.772 | 0.228 | 65.4 | 0.840 | 93 ms |
| Faces | BSRGAN | 26.95 | 0.753 | 0.194 | 74.2 | 0.840 | 104 ms |
| Faces | SwinIR | 27.17 | 0.766 | 0.230 | 63.4 | 0.846 | 289 ms |
| Faces | ResShift v3 (4 steps) | **27.56** | 0.749 | 0.190 | 67.8 | 0.860 | 826 ms |
| Faces | Deblur + Real-ESRGAN | 24.90 | 0.738 | 0.247 | 65.5 | 0.830 | 144 ms |
| Faces | Real-ESRGAN + GFPGAN | 27.39 | **0.775** | 0.176 | 72.8 | 0.838 | 374 ms |
| Faces | Real-ESRGAN + CodeFormer (w 0.7) | 27.11 | 0.761 | **0.175** | **73.6** | 0.800 | 463 ms |
| Scenes | Bicubic | 23.93 | 0.574 | 0.666 | 25.1 | | <1 ms |
| Scenes | Real-ESRGAN | 23.51 | 0.592 | 0.339 | 62.5 | | 80 ms |
| Scenes | BSRGAN | 23.43 | 0.572 | 0.351 | **63.5** | | 89 ms |
| Scenes | SwinIR | 23.56 | **0.593** | 0.332 | 61.0 | | 264 ms |
| Scenes | ResShift v3 (4 steps) | **23.59** | 0.573 | **0.299** | 62.2 | | 817 ms |
| Scenes | Deblur + Real-ESRGAN | 22.09 | 0.561 | 0.346 | 63.2 | | 144 ms |

Times are median restoration time per image, from runs with different models loaded, so they are approximate.

Bicubic has the highest identity on faces because it invents nothing: the face stays blurry but unaltered. Learned models trade some identity for much better LPIPS.

### By damage type: BSRGAN vs Real-ESRGAN (LPIPS)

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

At noise sigma 25, BSRGAN falls below bicubic: PSNR 20.86 vs 21.38 on faces and 18.75 vs 20.39 on scenes, identity 0.66. The two models share the same network; only their training damage differs. This is the basis for the planner's noise rule.

### Head to head on faces (270 pairs each)

| Comparison | Better LPIPS | Better identity | Better PSNR |
|---|---|---|---|
| GFPGAN vs Real-ESRGAN alone | 99.3% | 44.1% | 68.5% |
| GFPGAN vs CodeFormer w 0.7 | 47.8% | 85.9% | 73.3% |
| Real-ESRGAN vs deblur + Real-ESRGAN | 71.9% | 69.6% | 91.5% |

GFPGAN is chosen over CodeFormer: the same perceptual quality, but CodeFormer lost identity in 86% of pairs. Deblurring before upscaling is removed: it lowered PSNR in 92% of pairs.

### Diffusion

| Category | Model | Steps | PSNR | LPIPS | MUSIQ | Identity | Time | Peak VRAM |
|---|---|---|---|---|---|---|---|---|
| Faces | ResShift v3 | 4 | **27.56** | **0.190** | 67.8 | 0.860 | 826 ms | 2,684 MB |
| Faces | ResShift v2 | 15 | 26.89 | 0.198 | 72.9 | 0.841 | 1,572 ms | 2,684 MB |
| Faces | SinSR | 1 | 27.22 | 0.197 | 72.9 | 0.843 | 439 ms | 1,775 MB |
| Scenes | ResShift v3 | 4 | **23.59** | **0.299** | 62.2 | | 817 ms | 2,684 MB |
| Scenes | ResShift v2 | 15 | 23.29 | 0.324 | 64.2 | | 1,560 ms | 2,684 MB |
| Scenes | SinSR | 1 | 23.26 | 0.317 | 66.1 | | 439 ms | 1,775 MB |

- ResShift v3 has the best quality of any upscaler, and more steps (v2) did not help.
- Across seeds, averages were stable, but a single image changed by up to 0.18 LPIPS: a different seed gives different invented detail.
- **Not shipped**, for four reasons:
  - It is about 9x slower than Real-ESRGAN.
  - It is seed-dependent, which would flicker in video.
  - Its licence is non-commercial.
  - Inside the running system, a 240 px image requested 8 GiB on a 6 GB GPU. The benchmark's constant 2.7 GB held only because every benchmark input was 128 px.
- On a 128 px portrait, ResShift + GFPGAN and BSRGAN + GFPGAN were nearly identical (38.2 dB PSNR between the two outputs), with almost no difference inside the face: GFPGAN overwrites the face either way.

### MUSIQ is not trusted

BSRGAN had the highest MUSIQ of every model, 69.8 even at noise sigma 25, where its PSNR was below bicubic: sharpened noise looks like detail. The same restored selfie scored 35.4 at 12 megapixels and 69.2 at 1024 px. MUSIQ is reported but never used to decide.

## 3. Agent calibration

### Analyzer (540 labelled images, `evaluation/eval_analyzer.py`)

| Label | Rule | Precision | Recall | Note |
|---|---|---|---|---|
| Noise | sigma > 5 | 0.85 | 1.00 | All 21 false alarms were textured clean scenes; a false alarm only switches to Real-ESRGAN |
| Compression | blockiness > 1.2 | 1.00 | 0.99 | |
| Blur | sharpness < 300 | 0.81 | 0.70 | Blur sigma 4 detected 98% of the time |
| Faces | detector | | | Found in 100% of face images and 2% of scenes |

Mixed images had a median noise reading of 1.15, because JPEG smooths the noise away. Before adding a rule for that, the effect was checked: BSRGAN still beats Real-ESRGAN on mixed damage (0.212 vs 0.261 on faces), so no special routing is needed.

### Critic (270 face images, `evaluation/eval_critic.py`, `evaluation/check_rule.py`)

**First idea, rejected: drop GFPGAN when it changes the face a lot.** Here, "face change" is ArcFace identity between the GFPGAN output and the plain upscale.

| Limit | Rejected | Of which GFPGAN was truly worse | Identity with critic |
|---|---|---|---|
| 0.60 | 6 | 17% | 0.837 |
| 0.70 | 31 | 42% | 0.836 |
| 0.80 | 88 | 45% | 0.836 |
| 0.90 | 191 | 52% | 0.838 |

No better than chance. GFPGAN changes faces most when the input is badly damaged, which is exactly when a big change is often correct.

**Adopted: keep whichever version, with or without GFPGAN, shrinks back closer to the input.**

| Choice | Identity | LPIPS |
|---|---|---|
| Always GFPGAN | 0.838 | 0.176 |
| Never GFPGAN | 0.840 | 0.228 |
| Consistency rule | **0.842** | 0.185 |

- Bootstrap 95% interval for the identity gain over always-GFPGAN: +0.002 to +0.006 (2,000 resamples).
- The rule drops GFPGAN in 17% of images: 33% of mixed, 27% of JPEG and low resolution, 13% of blur, 2% of noise.

**Margin test:** drop GFPGAN only when the plain version is better by more than the margin.

| Margin (dB) | Dropped | Identity | LPIPS |
|---|---|---|---|
| 0 | 17% | **0.8423** | 0.1846 |
| 0.1 | 14% | 0.8415 | 0.1831 |
| 0.25 | 11% | 0.8410 | 0.1822 |
| 0.5 | 6% | 0.8399 | 0.1792 |
| 1.0 | 3% | 0.8394 | **0.1777** |

Identity falls steadily as the margin grows, so small consistency differences carry real information. Margin 0 is kept.

**Final default: sharper faces (always GFPGAN).** All the differences above are within 0.004 identity. On severely damaged real faces outside the benchmark, the visible gain from GFPGAN was dramatic, and the consistency check is biased against cleaning when the input is noisy. The critic's rule remains available by turning sharper faces off.

## 4. Video results

### Flicker (Real-ESRGAN frame by frame)

| Clip | Bicubic warping error | Real-ESRGAN | Ratio | LPIPS bicubic to Real-ESRGAN |
|---|---|---|---|---|
| Sitting_10 | 0.18 | 0.49 | 2.68x | 0.732 to 0.543 |
| Forest_Drone | 1.61 | 3.61 | 2.24x | 0.613 to 0.416 |
| Lake_Autumn | 0.61 | 1.22 | 2.01x | 0.647 to 0.427 |
| City_Square | 1.62 | 3.13 | 1.93x | 0.589 to 0.321 |
| Clapping_1 | 0.48 | 0.79 | 1.62x | 0.290 to 0.239 |
| Street_Crossing | 2.19 | 3.27 | 1.49x | 0.650 to 0.442 |
| Street_Night | 0.42 | 0.53 | 1.26x | 0.247 to 0.178 |
| Walking_10 | 1.55 | 1.93 | 1.25x | 0.442 to 0.328 |
| River_Stream | 2.10 | 2.36 | 1.12x | 0.743 to 0.544 |

Restoring each frame independently improves every clip's LPIPS but adds flicker, worst on still shots with fine texture. Speed: 0.79 s per frame (1.27 fps); GFPGAN adds about 0.33 s per frame. On Walking_10, no face was found in 144 of 150 frames, which is why `plan_video` needs a face in 90% of sampled frames before adding GFPGAN.

### Temporal fix (`evaluation/temporal_fix.py`)

| Alpha | Warping error cut (mean, range) | Warping error vs bicubic | LPIPS change (mean, worst) |
|---|---|---|---|
| 0.7 | 14% (8-28%) | | +0.002 (+0.011 Forest_Drone) |
| 0.5 | 28% (16-45%) | 1.22x | +0.003 (+0.018 Forest_Drone) |
| **0.3** | **36% (20-60%)** | **1.07x** | +0.007 (+0.031 Forest_Drone) |

Alpha 0.3 brings flicker to within 7% of bicubic for a small perceptual cost, with no visible ghosting on the clapping hands. It is the shipped setting.

## 5. Real-world checks

Inputs from outside the benchmark, run through the full system:

- **Anime frame, 159 px:** clearly sharper lines and cleaner flat colours.
- **Heavily blurred cartoon:** doubled contours appeared, but consistency was 33.5 dB and the critic kept the result. The consistency check cannot see artefacts finer than the input's pixels, because shrinking the output removes them.
- **Noisy 240 px face:** without GFPGAN the result was smooth and waxy; with sharper faces it was dramatically better. That detail is predicted by GFPGAN's face prior, not recovered.
- **Animated clip, 100 frames, 480x270 to 1920x1080:** clean output, 0.81 s per frame, temporal resets at shot changes as designed.

## 6. Limitations

- Damage in the benchmark is synthetic; real damage can behave differently, as the real-world checks show.
- 30 faces and 30 scenes is a small set. Large gaps (86%, 92%) are robust; small ones were tested with a bootstrap interval.
- The critic's rule was evaluated on the same images it was chosen on. It has no tuned threshold, which limits overfitting, but a held-out set would be the proper test.
- No human preference study; metrics and people disagree most on hallucinated detail.

## 7. Reproducing

```bash
python -m evaluation.degrade
python -m evaluation.run_eval
python -m evaluation.run_diffusion --model resshift
python -m evaluation.summarize
python -m evaluation.eval_analyzer
python -m evaluation.eval_critic
python -m evaluation.check_rule
python -m evaluation.degrade_video
python -m evaluation.run_video
python -m evaluation.video_metrics
python -m evaluation.temporal_fix --alphas 0.3 0.5 0.7
```

Results are written to `results/eval/` and `results/video/`; `results/eval/report_tables.md` holds the full per-damage tables.
