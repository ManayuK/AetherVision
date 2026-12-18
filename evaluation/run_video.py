import argparse
import subprocess
import time
from pathlib import Path

import cv2
import torch

from backend.tools import preload, restore

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "video"
RESULTS = ROOT / "results" / "video"

PIPELINES = {
    "bicubic": [],
    "realesrgan": ["upscale"],
    "realesrgan_gfpgan": ["upscale", "restore_faces"],
}


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def run_pipeline(pipeline, image):
    if pipeline == "bicubic":
        h, w = image.shape[:2]
        return cv2.resize(image, (w * 4, h * 4), interpolation=cv2.INTER_CUBIC), None
    result, report = restore(image, PIPELINES[pipeline])
    return result, sum(step["faces"] or 0 for step in report)


def make_videos(clip, pipeline, output_dir):
    video_path = RESULTS / f"{clip.name}__{pipeline}.mp4"
    side_path = RESULTS / f"{clip.name}__{pipeline}__side.mp4"
    run([
        "ffmpeg", "-y", "-framerate", "30", "-i", str(output_dir / "%04d.png"),
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(video_path),
    ])
    run([
        "ffmpeg", "-y", "-i", str(clip / "input.mp4"), "-i", str(video_path),
        "-filter_complex", "[0:v]scale=iw*4:ih*4:flags=neighbor[a];[a][1:v]hstack",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(side_path),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipelines", nargs="+", choices=list(PIPELINES), default=list(PIPELINES))
    parser.add_argument("--clips", nargs="+")
    args = parser.parse_args()

    clips = sorted(p for p in DATA.iterdir() if p.is_dir() and p.name != "raw")
    if args.clips:
        clips = [clip for clip in clips if clip.name in args.clips]
    RESULTS.mkdir(parents=True, exist_ok=True)

    if any(PIPELINES[p] for p in args.pipelines):
        preload(["upsampler", "gfpgan"])
        first = cv2.imread(str(sorted((clips[0] / "input").glob("*.png"))[0]))
        for pipeline in args.pipelines:
            run_pipeline(pipeline, first)

    for clip in clips:
        frames = sorted((clip / "input").glob("*.png"))

        for pipeline in args.pipelines:
            output_dir = clip / "outputs" / pipeline
            output_dir.mkdir(parents=True, exist_ok=True)
            timings = []
            no_face = 0

            for frame_path in frames:
                output_path = output_dir / frame_path.name
                if output_path.exists():
                    continue

                image = cv2.imread(str(frame_path))
                torch.cuda.synchronize()
                start = time.perf_counter()
                result, faces = run_pipeline(pipeline, image)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - start)

                if "restore_faces" in PIPELINES[pipeline] and faces == 0:
                    no_face += 1
                cv2.imwrite(str(output_path), result)

            if timings:
                avg = sum(timings) / len(timings)
                faces_note = f", no face in {no_face} frames" if "restore_faces" in PIPELINES[pipeline] else ""
                print(f"{clip.name}/{pipeline}: {len(timings)} frames, {avg:.3f} s/frame, {1 / avg:.2f} fps{faces_note}")

            make_videos(clip, pipeline, output_dir)


if __name__ == "__main__":
    main()
