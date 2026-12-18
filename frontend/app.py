import os
import time
from io import BytesIO

import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("API_URL", "http://localhost:8000")
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]
ARROW = " → "


def check_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except requests.RequestException:
        return None


def submit(upload, mode, use_vlm, sharper_faces):
    files = {"file": (upload.name, upload.getvalue(), upload.type)}
    data = {"mode": mode, "use_vlm": str(use_vlm).lower(), "sharper_faces": str(sharper_faces).lower()}
    response = requests.post(f"{API_URL}/restore", files=files, data=data, timeout=120)
    response.raise_for_status()
    return response.json()["job_id"]


def wait_for(job_id, bar):
    while True:
        job = requests.get(f"{API_URL}/jobs/{job_id}", timeout=10).json()
        progress = job.get("progress") or {}
        stage = progress.get("stage", job["state"].lower())
        if progress.get("total"):
            bar.progress(progress["done"] / progress["total"], text=f"{stage}: frame {progress['done']} of {progress['total']}")
        else:
            bar.progress(0.0, text=stage)
        if job["state"] in ("SUCCESS", "FAILURE"):
            return job
        time.sleep(1)


def same_size(before_bytes, after_bytes):
    before = Image.open(BytesIO(before_bytes)).convert("RGB")
    after = Image.open(BytesIO(after_bytes))
    return before.resize(after.size, Image.BICUBIC)


def show_result(upload, job_id, is_video):
    result = requests.get(f"{API_URL}/jobs/{job_id}/result", timeout=120).content
    before, after = st.columns(2)
    with before:
        if is_video:
            st.subheader("Before")
            st.video(upload.getvalue())
        else:
            st.subheader("Before (bicubic, same size)")
            st.image(same_size(upload.getvalue(), result))
    with after:
        st.subheader("After")
        if is_video:
            st.video(result)
        else:
            st.image(result)
    name = "restored.mp4" if is_video else "restored.png"
    st.download_button("Download result", result, file_name=name)


def show_report(report, is_video):
    plan = report["plan"]
    st.header("What the agents decided")
    st.write(f"**Steps:** {' → '.join(plan['steps'])}  |  **Upscaler:** {plan['upscaler']}")
    for reason in plan["reasons"]:
        st.markdown(f"- {reason}")
    for warning in plan["warnings"]:
        st.warning(warning)

    vlm = report["analysis"]["vlm"]
    if vlm and "error" not in vlm:
        st.info(f"**Scene ({vlm.get('model', 'VLM')}):** {vlm.get('scene')}  \n**Damage seen:** {', '.join(vlm.get('damage', []))}  \n**Notes:** {vlm.get('notes')}")
    elif vlm:
        st.caption(f"Vision-language model unavailable, restoration ran without it: {vlm['error']}")

    if is_video:
        a, b, c = st.columns(3)
        a.metric("Frames", report["frames"])
        b.metric("Seconds per frame", report["seconds_per_frame"])
        c.metric("Temporal resets", report["temporal"]["resets"])
    else:
        critic = report["critic"]
        st.subheader("Critic")
        if critic["steps"] != plan["steps"]:
            st.write(f"**Final steps:** {' → '.join(critic['steps'])}")
        for note in critic["notes"]:
            st.warning(note)
        if not critic["notes"]:
            st.success("The critic kept the plan.")
        st.json(critic["checks"])
        st.subheader("Measurements")
        st.json(report["analysis"]["measurements"])

    st.caption(f"Total time: {report['total_seconds']} s")
    with st.expander("Full report (JSON)"):
        st.json(report)


st.set_page_config(page_title="AetherVision", layout="wide")
st.title("AetherVision")
st.write("Upload a damaged photo or a short video. Three agents measure the damage, choose the models and check the result.")

health = check_health()
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["auto", "safe"], help="auto picks the upscaler for the damage; safe always uses Real-ESRGAN")
    sharper_faces = st.checkbox("Prefer sharper faces", value=True,
                                help="Always keep GFPGAN. Measured: better looking (LPIPS 0.176 vs 0.185) but slightly less like the person (identity 0.838 vs 0.842)")
    use_vlm = st.checkbox("Describe the image with a vision-language model", value=True,
                          help="Sends a 512 px copy to an external API. The restoration works without it.")
    if health is None:
        st.error(f"API not reachable at {API_URL}")
    elif health["status"] == "gpu_error":
        st.error("The GPU failed on an earlier job. Restart the API server.")
    else:
        st.success(f"API online, {health['jobs_waiting']} job(s) waiting")

upload = st.file_uploader("Image (up to 20 MB) or video (first 20 s, up to 200 MB)", type=IMAGE_TYPES + VIDEO_TYPES)

if upload and st.button("Restore", type="primary", disabled=health is None or health["status"] != "ok"):
    is_video = upload.name.rsplit(".", 1)[-1].lower() in VIDEO_TYPES
    job_id = submit(upload, mode, use_vlm, sharper_faces)
    bar = st.progress(0.0, text="queued")
    job = wait_for(job_id, bar)
    bar.empty()
    if job["state"] == "FAILURE":
        st.error(f"Restoration failed: {job['error']}")
    else:
        show_result(upload, job_id, is_video)
        show_report(job["report"], is_video)
