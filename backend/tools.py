import time

import cv2
import torch
import torch.nn.functional as F
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils import img2tensor, tensor2img
from gfpgan import GFPGANer
from realesrgan import RealESRGANer
from torchvision.transforms.functional import normalize

from backend.settings import DEBLUR_OVERLAP, DEBLUR_TILE, HALF, SCALE, TILE, TILE_PAD, WEIGHTS

DEVICE = torch.device("cuda")
_models = {}


def load_upsampler():
    net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=SCALE)
    return RealESRGANer(
        scale=SCALE,
        model_path=str(WEIGHTS / "RealESRGAN_x4plus.pth"),
        model=net,
        tile=TILE,
        tile_pad=TILE_PAD,
        pre_pad=0,
        half=HALF,
    )


def load_gfpgan():
    return GFPGANer(
        model_path=str(WEIGHTS / "GFPGANv1.4.pth"),
        upscale=SCALE,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
    )


def load_codeformer():
    from backend.archs.codeformer_arch import CodeFormer

    net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9, connect_list=["32", "64", "128", "256"])
    checkpoint = torch.load(WEIGHTS / "codeformer.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["params_ema"])
    return net.to(DEVICE).eval()


def load_restormer(weights_name):
    from backend.archs.restormer_arch import Restormer

    net = Restormer(LayerNorm_type="WithBias")
    checkpoint = torch.load(WEIGHTS / weights_name, map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["params"])
    return net.to(DEVICE).eval()


def load_swinir():
    from backend.archs.swinir_arch import SwinIR

    net = SwinIR(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6] * 6,
        embed_dim=180,
        num_heads=[6] * 6,
        mlp_ratio=2,
        upsampler="nearest+conv",
        resi_connection="1conv",
    )
    checkpoint = torch.load(WEIGHTS / "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth", map_location="cpu", weights_only=True)
    net.load_state_dict(checkpoint["params_ema"])
    return net.to(DEVICE).eval()


def load_bsrgan():
    from backend.archs.bsrgan_arch import RRDBNet as BSRGANNet

    net = BSRGANNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32, sf=4)
    net.load_state_dict(torch.load(WEIGHTS / "BSRGAN.pth", map_location="cpu", weights_only=True))
    return net.to(DEVICE).eval()


LOADERS = {
    "upsampler": load_upsampler,
    "gfpgan": load_gfpgan,
    "codeformer": load_codeformer,
    "deblur_defocus": lambda: load_restormer("single_image_defocus_deblurring.pth"),
    "deblur_motion": lambda: load_restormer("motion_deblurring.pth"),
    "swinir": load_swinir,
    "bsrgan": load_bsrgan,
}


def load(name):
    if name not in _models:
        _models[name] = LOADERS[name]()
    return _models[name]


def preload(names):
    for name in names:
        load(name)


def to_tensor(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEVICE)


def to_image(x):
    x = x.clamp(0, 1).squeeze(0).permute(1, 2, 0)
    return cv2.cvtColor(x.mul(255).round().byte().cpu().numpy(), cv2.COLOR_RGB2BGR)


def pad_to(x, multiple):
    h, w = x.shape[2:]
    return F.pad(x, (0, (multiple - h % multiple) % multiple, 0, (multiple - w % multiple) % multiple), mode="reflect")


def upscale(image):
    upsampler = load("upsampler")
    try:
        output, _ = upsampler.enhance(image, outscale=SCALE)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        upsampler.tile_size = TILE // 2
        output, _ = upsampler.enhance(image, outscale=SCALE)
        upsampler.tile_size = TILE
    return output


@torch.no_grad()
def upscale_swinir(image):
    x = to_tensor(image)
    h, w = x.shape[2:]
    return to_image(load("swinir")(pad_to(x, 8))[:, :, :h * SCALE, :w * SCALE])


@torch.no_grad()
def upscale_bsrgan(image):
    return to_image(load("bsrgan")(to_tensor(image)))


def run_padded(net, x):
    h, w = x.shape[2:]
    return net(pad_to(x, 8))[:, :, :h, :w]


def tile_starts(size):
    if size <= DEBLUR_TILE:
        return [0]
    stride = DEBLUR_TILE - DEBLUR_OVERLAP
    return list(range(0, size - DEBLUR_TILE, stride)) + [size - DEBLUR_TILE]


@torch.no_grad()
def deblur(image, kind="defocus"):
    net = load(f"deblur_{kind}")
    x = to_tensor(image)

    out = torch.zeros_like(x)
    count = torch.zeros_like(x)
    for top in tile_starts(x.shape[2]):
        for left in tile_starts(x.shape[3]):
            area = (slice(None), slice(None), slice(top, top + DEBLUR_TILE), slice(left, left + DEBLUR_TILE))
            out[area] += run_padded(net, x[area])
            count[area] += 1

    return to_image(out / count)


@torch.no_grad()
def restore_faces(low_res, background, model="gfpgan", w=0.5):
    gfpgan = load("gfpgan")
    helper = gfpgan.face_helper
    net = gfpgan.gfpgan if model == "gfpgan" else load("codeformer")

    helper.clean_all()
    helper.read_image(low_res)
    faces = helper.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5)
    if faces == 0:
        return background, 0
    helper.align_warp_face()

    for crop in helper.cropped_faces:
        tensor = img2tensor(crop / 255.0, bgr2rgb=True, float32=True)
        normalize(tensor, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True)
        tensor = tensor.unsqueeze(0).to(DEVICE)
        if model == "gfpgan":
            output = net(tensor, return_rgb=False)[0]
        else:
            output = net(tensor, w=w, adain=True)[0]
        face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1)).astype("uint8")
        helper.add_restored_face(face)

    helper.get_inverse_affine(None)
    return helper.paste_faces_to_input_image(upsample_img=background), faces


UPSCALERS = {"realesrgan": upscale, "bsrgan": upscale_bsrgan, "swinir": upscale_swinir}


def restore(image, steps, face_model="gfpgan", w=0.5, deblur_model="defocus", upscaler="realesrgan"):
    current = image
    low_res = None
    report = []

    for step in steps:
        start = time.perf_counter()
        faces = None

        if step == "deblur":
            if low_res is not None:
                raise ValueError("deblur must run before upscaling")
            current = deblur(current, deblur_model)
        elif step == "upscale":
            if low_res is not None:
                raise ValueError("image is already upscaled")
            low_res = current
            current = UPSCALERS[upscaler](current)
        elif step == "restore_faces":
            if low_res is None:
                low_res = current
                current = UPSCALERS[upscaler](current)
            current, faces = restore_faces(low_res, current, face_model, w)
        else:
            raise ValueError(f"unknown step: {step}")

        torch.cuda.synchronize()
        report.append({"step": step, "seconds": round(time.perf_counter() - start, 3), "faces": faces})

    return current, report
