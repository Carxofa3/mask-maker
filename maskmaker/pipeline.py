"""Core detection + segmentation pipeline.

YOLO for boxes -> SAM 2 for masks -> cleanup -> cutouts/mattes.
CPU-friendly; works on Windows, macOS (Intel & Apple Silicon), Linux.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Detection:
    label: str
    conf: float
    bbox: tuple  # x1, y1, x2, y2
    mask: np.ndarray | None = None  # bool array, H x W


def _model_path(name: str) -> str:
    """Locate a model file: bundled (PyInstaller), app folder, CWD, or bare name
    (ultralytics then auto-downloads it to the user's home)."""
    import os
    import sys

    candidates = []
    if getattr(sys, "frozen", False):
        # PyInstaller onedir: files sit next to the exe in _internal or root
        candidates.append(os.path.join(os.path.dirname(sys.executable), name))
        candidates.append(os.path.join(os.path.dirname(sys.executable), "_internal", name))
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(os.path.join(meipass, name))
    candidates.append(os.path.join(os.getcwd(), name))
    for p in candidates:
        if os.path.isfile(p):
            return p
    return name  # let ultralytics download it


def _load_models():
    """Lazy-load models so GUI startup stays fast."""
    from ultralytics import YOLO, SAM

    yolo = YOLO(_model_path("yolov8s.pt"))
    sam = SAM(_model_path("sam2.1_b.pt"))
    return yolo, sam


_yolo = None
_sam = None


def _models():
    global _yolo, _sam
    if _yolo is None:
        t0 = time.time()
        _yolo, _sam = _load_models()
        print(f"Models loaded in {time.time() - t0:.1f}s")
    return _yolo, _sam


def clean_mask(mask: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Despeckle + smooth a binary mask with morphological open/close."""
    from scipy import ndimage

    m = mask.astype(bool)
    # remove tiny specks (holes and islands)
    m = ndimage.binary_opening(m, structure=np.ones((kernel, kernel)))
    m = ndimage.binary_closing(m, structure=np.ones((kernel, kernel)))
    # drop components smaller than 0.5% of the largest one
    labels, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, labels, range(1, n + 1))
        keep = np.argmax(sizes) + 1
        m = labels == keep
    return m


def segment(image_path: str | Path, conf: float = 0.25, cleanup: bool = True) -> tuple[Image.Image, list[Detection]]:
    """Run YOLO + SAM 2 on an image. Returns (PIL image, detections with masks)."""
    image_path = Path(image_path)
    img = Image.open(image_path).convert("RGB")
    yolo, sam = _models()

    det = yolo.predict(str(image_path), verbose=False, conf=conf)[0]
    boxes = det.boxes.xyxy.cpu().numpy()
    classes = det.boxes.cls.cpu().numpy().astype(int)
    confs = det.boxes.conf.cpu().numpy()
    names = [det.names[c] for c in classes]

    if len(boxes) == 0:
        return img, []

    out = sam.predict(str(image_path), bboxes=boxes, verbose=False)[0]
    masks = out.masks.data.cpu().numpy()

    detections = []
    for i in range(len(boxes)):
        mask = masks[i] > 0.5
        if cleanup:
            mask = clean_mask(mask)
        detections.append(Detection(
            label=str(names[i]),
            conf=float(confs[i]),
            bbox=tuple(float(v) for v in boxes[i]),
            mask=mask,
        ))
    return img, detections


def make_cutout(img: Image.Image, mask: np.ndarray, feather: float = 1.0) -> Image.Image:
    """RGBA cutout. feather > 0 softens edges a little."""
    from scipy import ndimage

    alpha = mask.astype(np.float32)
    if feather > 0:
        alpha = ndimage.gaussian_filter(alpha, sigma=feather)
        alpha = np.clip((alpha - 0.3) / 0.4, 0, 1)  # re-sharpen the soft edge
    rgba = np.dstack([np.array(img), (alpha * 255).astype(np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def make_matte(mask: np.ndarray) -> Image.Image:
    """White-on-black matte, ready for GIMP/Photoshop selections."""
    return Image.fromarray(((mask.astype(bool)) * 255).astype(np.uint8), "L")


def overlay_preview(img: Image.Image, detections: list[Detection]) -> Image.Image:
    """Semi-transparent colored masks + labeled boxes, for the results window."""
    from PIL import ImageDraw

    colors = [(230, 25, 25), (245, 130, 48), (255, 255, 25), (0, 130, 200),
              (240, 50, 230), (70, 240, 240), (230, 245, 180), (245, 245, 240)]
    base = Image.new("RGBA", img.size, (0, 0, 0, 0))
    for i, d in enumerate(detections):
        if d.mask is None:
            continue
        col = colors[i % len(colors)]
        arr = np.array(base)
        arr[d.mask] = [*col, 110]
        base = Image.fromarray(arr)
    out = Image.alpha_composite(img.convert("RGBA"), base).convert("RGB")
    draw = ImageDraw.Draw(out)
    for i, d in enumerate(detections):
        col = colors[i % len(colors)]
        x1, y1, x2, y2 = d.bbox
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        draw.text((x1 + 4, max(0, y1 - 14)), f"{d.label} {d.conf:.2f}", fill=col)
    return out