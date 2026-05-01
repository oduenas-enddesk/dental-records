from __future__ import annotations

import base64
import io
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
MODEL_PATH = MODELS_DIR / "best_model.pth"
HF_REPO_ID = "Rukhsar9684/dental-segmentation-api"
HF_REPO_TYPE = "space"
HF_FILE = "best_model.pth"

IMG_SIZE = 640
MASK_PROB = 0.50
MIN_COMPONENT_PX = 60

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

TOOTH_CLASSES = ["Molars", "Premolars", "Canines", "Incisors", "Filling"]
NUM_CLASSES = 1 + len(TOOTH_CLASSES)

CLASS_COLORS = {
    "Molars":    (255,   0, 250),
    "Premolars": (255,   0,   8),
    "Canines":   (  0, 127, 255),
    "Incisors":  ( 42, 255,   0),
    "Filling":   (196, 201, 255),
}
DEFAULT_COLOR = (99, 102, 241)

NAME_MAP = {
    "molar": "Molars", "Molar": "Molars", "Molars": "Molars",
    "premolar": "Premolars", "Premolar": "Premolars", "Premolars": "Premolars",
    "canine": "Canines", "Canine": "Canines", "Canines": "Canines",
    "cannine": "Canines", "canin": "Canines",
    "incisor": "Incisors", "Incisor": "Incisors", "Incisors": "Incisors",
    "incissors": "Incisors", "incissor": "Incisors",
    "filling": "Filling", "Filling": "Filling", "Fillings": "Filling",
}

model: Any = None
device: str = "cpu"
model_load_error: str | None = None


def _select_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_model() -> bool:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        return True

    print(f"⬇️  Downloading {HF_FILE} from HF Space {HF_REPO_ID} (~614 MB)…")
    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(
            repo_id=HF_REPO_ID,
            repo_type=HF_REPO_TYPE,
            filename=HF_FILE,
            local_dir=str(MODELS_DIR),
        )
        downloaded_path = Path(downloaded)
        if downloaded_path.resolve() != MODEL_PATH.resolve():
            try:
                if MODEL_PATH.exists() or MODEL_PATH.is_symlink():
                    MODEL_PATH.unlink()
                MODEL_PATH.symlink_to(downloaded_path.resolve())
            except Exception:
                import shutil
                shutil.copy2(downloaded_path, MODEL_PATH)
        print(f"✅ Model ready at {MODEL_PATH}")
        return True
    except Exception as e:
        print(f"❌ Model download failed: {e}")
        return False


def _build_arch():
    import segmentation_models_pytorch as smp
    return smp.UnetPlusPlus(
        encoder_name="resnet50",
        encoder_weights=None,
        decoder_attention_type="scse",
        in_channels=3,
        classes=NUM_CLASSES,
    )


def _extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            v = ckpt.get(k)
            if isinstance(v, dict):
                return v
        return ckpt
    return ckpt


def load_model() -> None:
    global model, device, model_load_error

    if model is not None:
        return
    if not ensure_model():
        model_load_error = "Model file not available — running in demo mode."
        return

    import torch

    device = _select_device()
    print(f"🔄 Loading model on device={device} from {MODEL_PATH} …")
    t0 = time.time()
    try:
        ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    except Exception as e:
        model_load_error = f"torch.load failed: {e}"
        print(f"❌ {model_load_error}")
        return

    sd = _extract_state_dict(ckpt)
    try:
        net = _build_arch()
        result = net.load_state_dict(sd, strict=True)
        if result.missing_keys or result.unexpected_keys:
            print(f"⚠️  load_state_dict had missing={len(result.missing_keys)} "
                  f"unexpected={len(result.unexpected_keys)}")
    except Exception as e:
        model_load_error = f"Architecture mismatch loading checkpoint: {e}"
        print(f"❌ {model_load_error}")
        return

    try:
        net = net.to(device)
    except Exception as e:
        print(f"⚠️  Moving model to {device} failed ({e}); using CPU.")
        device = "cpu"
        net = net.to("cpu")

    net.eval()
    model = net
    print(f"✅ Model loaded in {time.time() - t0:.2f}s")


app = FastAPI(title="Dental Tooth Segmentation (local)", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(HERE / "static")), name="static")


@app.on_event("startup")
async def _startup() -> None:
    if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
        load_model()


@app.get("/")
def root():
    return _serve_index()


@app.get("/index.html")
def index():
    return _serve_index()


def _serve_index():
    from fastapi.responses import HTMLResponse
    return HTMLResponse((HERE / "static" / "index.html").read_text())


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": device,
        "model_path_exists": MODEL_PATH.exists(),
        "load_error": model_load_error,
    }


IMAGE_MIMES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
DICOM_MIMES = {"application/dicom", "application/octet-stream"}


def _is_dicom(file: UploadFile, head: bytes) -> bool:
    name = (file.filename or "").lower()
    if name.endswith(".dcm") or name.endswith(".dicom"):
        return True
    return len(head) >= 132 and head[128:132] == b"DICM"


def _dicom_to_pil(data: bytes) -> Image.Image:
    import pydicom
    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array.astype(np.float32)

    if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
        pass
    elif arr.ndim == 3:
        arr = arr[arr.shape[0] // 2]
    elif arr.ndim > 3:
        raise HTTPException(
            415,
            "Multi-dimensional DICOM (CBCT volume) is not supported. "
            "Upload a single 2D slice or a 2D X-ray instead.",
        )

    slope = float(getattr(ds, "RescaleSlope", 1.0) or 1.0)
    intercept = float(getattr(ds, "RescaleIntercept", 0.0) or 0.0)
    arr = arr * slope + intercept

    lo, hi = np.percentile(arr, (1, 99))
    if hi - lo < 1e-3:
        lo, hi = float(arr.min()), float(arr.max() or 1.0)
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = 1.0 - arr

    if arr.ndim == 2:
        arr_u8 = (arr * 255).astype(np.uint8)
        return Image.fromarray(arr_u8, mode="L").convert("RGB")
    arr_u8 = (arr * 255).astype(np.uint8)
    return Image.fromarray(arr_u8).convert("RGB")


@app.post("/segment")
async def segment(file: UploadFile = File(...)):
    contents = await file.read()
    head = contents[:256]

    is_dicom = _is_dicom(file, head)
    is_image = file.content_type in IMAGE_MIMES or (
        (file.filename or "").lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    )

    if not (is_dicom or is_image):
        raise HTTPException(
            415,
            f"Unsupported file (content_type={file.content_type}, name={file.filename}). "
            "Use JPG/PNG/WEBP or a single .dcm file.",
        )

    try:
        if is_dicom:
            img_pil = _dicom_to_pil(contents)
            input_kind = "dicom"
        else:
            img_pil = Image.open(io.BytesIO(contents)).convert("RGB")
            input_kind = "image"
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not decode input: {e}")

    if model is None and model_load_error is None:
        load_model()

    t0 = time.time()
    if model is None:
        detections, annotated = _demo_response(img_pil)
        is_demo = True
    else:
        try:
            detections, annotated = _run_inference(img_pil)
            is_demo = False
        except Exception as e:
            traceback.print_exc()
            raise HTTPException(500, f"Inference failed: {e}")

    summary = {
        "Molars":     sum(1 for d in detections if d["label"] == "Molars"),
        "Premolars":  sum(1 for d in detections if d["label"] == "Premolars"),
        "Canines":    sum(1 for d in detections if d["label"] == "Canines"),
        "Incisors":   sum(1 for d in detections if d["label"] == "Incisors"),
        "Fillings":   sum(1 for d in detections if d["label"] == "Filling"),
    }

    return JSONResponse({
        "annotated_image": _img_to_b64(annotated),
        "detections": detections,
        "summary": summary,
        "inference_ms": round((time.time() - t0) * 1000),
        "device": device if not is_demo else "demo",
        "input_kind": input_kind,
        "is_demo": is_demo,
    })


def _run_inference(img_pil: Image.Image) -> tuple[list[dict], Image.Image]:
    import torch

    w_orig, h_orig = img_pil.size

    img_resized = img_pil.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img_resized).astype(np.float32) / 255.0
    chw = arr.transpose(2, 0, 1)
    chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(chw).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        pred_640 = probs.argmax(dim=1).to(torch.uint8)
        pred_full = torch.nn.functional.interpolate(
            pred_640.unsqueeze(1).float(),
            size=(h_orig, w_orig),
            mode="nearest",
        ).squeeze(1).squeeze(0).to(torch.uint8).cpu().numpy()
        max_probs_full = torch.nn.functional.interpolate(
            probs.amax(dim=1).unsqueeze(1),
            size=(h_orig, w_orig),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1).squeeze(0).cpu().numpy()

    pred_full = np.where(max_probs_full >= MASK_PROB, pred_full, 0).astype(np.uint8)

    annotated = _overlay_mask(img_pil, pred_full)
    detections = _components_to_detections(pred_full, max_probs_full)

    draw = ImageDraw.Draw(annotated)
    font = _load_font(max(12, int(min(w_orig, h_orig) * 0.018)))
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        color = CLASS_COLORS.get(d["label"], DEFAULT_COLOR)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, int(min(w_orig, h_orig) * 0.0035)))
        text = f"{d['label']} {d['confidence']:.0%}"
        tw, th = _text_size(draw, text, font)
        ty = max(0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
        draw.text((x1 + 3, ty + 2), text, fill="white", font=font)

    return detections, annotated


def _overlay_mask(img_pil: Image.Image, pred: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = np.array(img_pil.convert("RGB"), dtype=np.float32)
    color_layer = np.zeros_like(base)
    for cls_id, name in enumerate(TOOTH_CLASSES, start=1):
        color = CLASS_COLORS.get(name, DEFAULT_COLOR)
        mask = pred == cls_id
        if not mask.any():
            continue
        color_layer[mask] = color
    blend = base.copy()
    fg_mask = pred > 0
    if fg_mask.any():
        blend[fg_mask] = (1 - alpha) * base[fg_mask] + alpha * color_layer[fg_mask]
    return Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))


def _components_to_detections(pred: np.ndarray, probs: np.ndarray) -> list[dict]:
    from scipy.ndimage import label as cc_label

    out: list[dict] = []
    h, w = pred.shape
    scale = (h * w) / (IMG_SIZE * IMG_SIZE)
    min_px = max(20, int(MIN_COMPONENT_PX * scale))

    for cls_id, name in enumerate(TOOTH_CLASSES, start=1):
        cls_mask = pred == cls_id
        if not cls_mask.any():
            continue
        labels, n = cc_label(cls_mask)
        if n == 0:
            continue
        for comp_id in range(1, n + 1):
            comp = labels == comp_id
            area = int(comp.sum())
            if area < min_px:
                continue
            ys, xs = np.where(comp)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            mean_prob = float(probs[comp].mean())
            out.append({
                "label": name,
                "confidence": round(mean_prob, 3),
                "bbox": [x1, y1, x2, y2],
                "area_px": area,
            })

    out.sort(key=lambda d: (TOOTH_CLASSES.index(d["label"]), -d["area_px"]))
    return out


def _load_font(size: int):
    candidates: list[str] = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]

    win_dir = os.environ.get("WINDIR") or os.environ.get("SYSTEMROOT")
    if win_dir:
        fonts_dir = os.path.join(win_dir, "Fonts")
        candidates.extend([
            os.path.join(fonts_dir, "segoeui.ttf"),
            os.path.join(fonts_dir, "arial.ttf"),
            os.path.join(fonts_dir, "calibri.ttf"),
            os.path.join(fonts_dir, "tahoma.ttf"),
        ])

    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue

    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue

    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    try:
        l, t, r, b = draw.textbbox((0, 0), text, font=font)
        return r - l, b - t
    except Exception:
        return draw.textsize(text, font=font)  # type: ignore[attr-defined]


def _demo_response(img_pil: Image.Image) -> tuple[list[dict], Image.Image]:
    annotated = img_pil.copy()
    draw = ImageDraw.Draw(annotated)
    w, h = img_pil.size
    font = _load_font(max(12, int(min(w, h) * 0.018)))

    mock = [
        {"label": "Molars",    "confidence": 0.91,
         "bbox": [int(w*0.10), int(h*0.15), int(w*0.25), int(h*0.45)]},
        {"label": "Premolars", "confidence": 0.87,
         "bbox": [int(w*0.30), int(h*0.15), int(w*0.45), int(h*0.45)]},
        {"label": "Incisors",  "confidence": 0.93,
         "bbox": [int(w*0.42), int(h*0.10), int(w*0.58), int(h*0.42)]},
        {"label": "Canines",   "confidence": 0.85,
         "bbox": [int(w*0.60), int(h*0.15), int(w*0.72), int(h*0.45)]},
        {"label": "Filling",   "confidence": 0.78,
         "bbox": [int(w*0.30), int(h*0.55), int(w*0.45), int(h*0.80)]},
    ]
    for d in mock:
        x1, y1, x2, y2 = d["bbox"]
        color = CLASS_COLORS.get(d["label"], DEFAULT_COLOR)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, int(min(w, h) * 0.004)))
        text = f"{d['label']} {d['confidence']:.0%}"
        tw, th = _text_size(draw, text, font)
        ty = max(0, y1 - th - 4)
        draw.rectangle([x1, ty, x1 + tw + 6, ty + th + 4], fill=color)
        draw.text((x1 + 3, ty + 2), text, fill="white", font=font)
    return mock, annotated


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
