import cv2
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

FACE_PAD = 128


class MetricEvaluator:
    def __init__(self, device="cuda", use_lpips=True, use_musiq=True, use_identity=True):
        self.device = torch.device(device)
        self.lpips = None
        self.musiq = None
        self.face_app = None

        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()

        if use_musiq:
            import pyiqa
            self.musiq = pyiqa.create_metric("musiq", device=self.device)

        if use_identity:
            from insightface.app import FaceAnalysis
            self.face_app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
            self.face_app.prepare(ctx_id=-1, det_size=(640, 640))

    def to_tensor(self, image_bgr):
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
        return tensor.unsqueeze(0).to(self.device)

    def largest_face(self, image_bgr):
        faces = self.face_app.get(image_bgr)
        if not faces:
            return None, 0
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest, len(faces)

    def identity(self, reference_bgr, output_bgr):
        reference_bgr = cv2.copyMakeBorder(reference_bgr, FACE_PAD, FACE_PAD, FACE_PAD, FACE_PAD, cv2.BORDER_CONSTANT)
        output_bgr = cv2.copyMakeBorder(output_bgr, FACE_PAD, FACE_PAD, FACE_PAD, FACE_PAD, cv2.BORDER_CONSTANT)
        reference_face, reference_count = self.largest_face(reference_bgr)
        _, output_count = self.largest_face(output_bgr)
        if reference_face is None:
            return None, reference_count, output_count

        reference_embedding = reference_face.normed_embedding.copy()
        output_embedding = self.face_app.models["recognition"].get(output_bgr, reference_face)
        output_embedding = output_embedding / np.linalg.norm(output_embedding)
        return float(np.dot(reference_embedding, output_embedding)), reference_count, output_count

    @torch.no_grad()
    def evaluate(self, reference_bgr, output_bgr, category):
        if reference_bgr.shape != output_bgr.shape:
            raise ValueError(f"shape mismatch: {reference_bgr.shape} vs {output_bgr.shape}")

        reference_rgb = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB)
        output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

        result = {
            "psnr": peak_signal_noise_ratio(reference_rgb, output_rgb, data_range=255),
            "ssim": structural_similarity(reference_rgb, output_rgb, channel_axis=2, data_range=255),
            "lpips": None,
            "musiq": None,
            "identity": None,
            "reference_faces_detected": None,
            "output_faces_detected": None,
        }

        if self.lpips:
            reference = self.to_tensor(reference_bgr) * 2 - 1
            output = self.to_tensor(output_bgr) * 2 - 1
            result["lpips"] = self.lpips(reference, output).item()

        if self.musiq:
            result["musiq"] = self.musiq(self.to_tensor(output_bgr)).item()

        if self.face_app and category == "faces":
            identity, reference_count, output_count = self.identity(reference_bgr, output_bgr)
            result["identity"] = identity
            result["reference_faces_detected"] = reference_count
            result["output_faces_detected"] = output_count

        return result
