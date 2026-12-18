import base64
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache" / "vlm"
load_dotenv(ROOT / ".env")

NOISE_LIMIT = 5.0
BLOCK_LIMIT = 1.2
BLUR_LIMIT = 300.0
LOW_RES_LIMIT = 1000
VLM_TIMEOUT = 15
KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)

PROMPT = """You are the analyzer of an image restoration system. Look at the image and reply with JSON only, no other text, in exactly this form:
{"scene": "one short sentence", "content": "portrait | group | landscape | city | indoor | text | other", "faces_visible": true or false, "text_visible": true or false, "damage": ["blur", "noise", "compression", "low_resolution", "scratches", "faded_colour"], "severity": "none | mild | moderate | severe", "notes": "short advice for the restorer"}
List in damage only the problems you can actually see."""


def noise_sigma(gray):
    h, w = gray.shape
    response = np.abs(cv2.filter2D(gray.astype(np.float32), -1, KERNEL))[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * response.sum() / (6 * (w - 2) * (h - 2)))


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def blockiness(gray):
    g = gray.astype(np.float32)
    dx = np.abs(np.diff(g, axis=1))
    dy = np.abs(np.diff(g, axis=0))
    on_grid = dx[:, 7::8].mean() + dy[7::8, :].mean()
    off_grid = np.delete(dx, np.s_[7::8], axis=1).mean() + np.delete(dy, np.s_[7::8], axis=0).mean()
    return float(on_grid / (off_grid + 1e-6))


def count_faces(image):
    from backend.tools import load

    helper = load("gfpgan").face_helper
    helper.clean_all()
    helper.read_image(image)
    return helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)


def measure(image, faces=True):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    result = {
        "width": w,
        "height": h,
        "noise_sigma": round(noise_sigma(gray), 2),
        "sharpness": round(sharpness(gray), 1),
        "blockiness": round(blockiness(gray), 3),
        "faces": count_faces(image) if faces else None,
    }
    labels = []
    if result["noise_sigma"] > NOISE_LIMIT:
        labels.append("noise")
    if result["blockiness"] > BLOCK_LIMIT:
        labels.append("compression")
    if result["sharpness"] < BLUR_LIMIT and "noise" not in labels:
        labels.append("blur")
    if max(h, w) < LOW_RES_LIMIT:
        labels.append("low_resolution")
    result["labels"] = labels
    return result


def to_data_url(image, long_side=512):
    h, w = image.shape[:2]
    scale = min(1.0, long_side / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode()


def parse_json(text):
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    return json.loads(text)


def describe(image):
    key = hashlib.sha256(image.tobytes()).hexdigest()[:16]
    cached = CACHE / f"{key}.json"
    if cached.exists():
        return json.loads(cached.read_text())

    from openai import OpenAI

    model = os.environ.get("VLM_MODEL")
    try:
        client = OpenAI(base_url=os.environ["VLM_BASE_URL"], api_key=os.environ["VLM_API_KEY"], timeout=VLM_TIMEOUT, max_retries=1)
        response = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": PROMPT},
                {"type": "image_url", "image_url": {"url": to_data_url(image)}},
            ]}],
        )
        answer = parse_json(response.choices[0].message.content)
        answer["model"] = model
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}

    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(answer, indent=2))
    return answer


def analyze(image, use_vlm=True, faces=True):
    return {
        "measurements": measure(image, faces),
        "vlm": describe(image) if use_vlm else None,
    }
