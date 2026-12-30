"""Core detection + segmentation pipeline.

YOLO for boxes -> SAM 2 for masks -> cleanup -> cutouts/mattes.
CPU-friendly; works on Windows, macOS (Intel & Apple Silicon), Linux.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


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


def clean_mask(mask: np.ndarray, kernel: int = 5, min_component_frac: float = 0.005) -> np.ndarray:
    """Despeckle + smooth a binary mask with morphological open/close."""
    from scipy import ndimage

    raw = mask.astype(bool)
    if not raw.any():
        return raw
    # remove tiny specks (holes and islands)
    m = ndimage.binary_opening(raw, structure=np.ones((kernel, kernel)))
    m = ndimage.binary_closing(m, structure=np.ones((kernel, kernel)))
    if not m.any():
        return raw  # avoid erasing tiny/thin objects completely
    # drop components smaller than min_component_frac (default 0.5%) of the largest one
    labels, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, labels, range(1, n + 1))
        threshold = float(np.max(sizes)) * min_component_frac
        keep_ids = np.where(sizes >= threshold)[0] + 1
        m = np.isin(labels, keep_ids)
    return m


def _background_kind(img: Image.Image) -> tuple[str | None, np.ndarray]:
    """Heuristic: is this a drawing on a flat background?

    Returns (kind, bg_color) where kind is 'light'/'dark'/None. None means
    a busy photo background -> use the normal YOLO+SAM path.
    """
    small = np.array(img.convert("RGB").resize((256, 256))).astype(np.float32)
    # border strip = outer 8% of each side
    h, w = small.shape[:2]
    b = max(4, int(0.08 * min(h, w)))
    border = np.concatenate([
        small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
        small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3)])
    # flat = most border pixels cluster around one color (robust to scan edges,
    # vignetting, JPEG noise — unlike a plain std test)
    bg = np.median(border, axis=0)
    dist = np.sqrt(((border - bg) ** 2).sum(axis=1))
    if (dist > 40).mean() > 0.25:
        return None, bg
    lum = bg.mean()
    return ("light" if lum > 140 else "dark"), bg


def silhouette_segment(img: Image.Image, min_area_frac: float = 0.01,
                       dist_thresh: float = 45.0,
                       bg_info: tuple[str | None, np.ndarray] | None = None) -> list[Detection]:
    """Segment a drawing/scan by distance from the flat background color.

    No neural nets: connected components of "not background" pixels, holes
    filled, specks dropped. Works for sketches, cartoons, logos, screenshots.
    """
    from scipy import ndimage

    arr = np.array(img.convert("RGB")).astype(np.float32)
    kind, bg = bg_info if bg_info is not None else _background_kind(img)
    if kind is None:  # not flat -> treat everything as foreground-ish
        bg = np.array([255, 255, 255], dtype=np.float32)
    dist = np.sqrt(((arr - bg) ** 2).sum(axis=2))
    fg = dist > dist_thresh
    # merge stroke gaps, then remove noise
    fg = ndimage.binary_closing(fg, structure=np.ones((5, 5)))
    fg = ndimage.binary_opening(fg, structure=np.ones((3, 3)))
    labels, n = ndimage.label(fg)
    if n == 0:
        return []
    sizes = ndimage.sum(fg, labels, range(1, n + 1))
    max_area = float(sizes.max())
    dets = []
    for i in np.argsort(sizes)[::-1]:
        comp = labels == (i + 1)
        area = float(sizes[i])
        if area < max_area * min_area_frac:
            break  # rest are smaller, all below threshold
        comp = ndimage.binary_fill_holes(comp)
        comp = clean_mask(comp)
        if comp.sum() < max_area * min_area_frac:
            continue
        ys, xs = np.where(comp)
        dets.append(Detection(
            label="drawing",
            conf=0.9,
            bbox=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
            mask=comp,
        ))
    return dets


def segment(image_path: str | Path, conf: float = 0.25, cleanup: bool = True,
            mode: str = "auto") -> tuple[Image.Image, list[Detection]]:
    """Run the pipeline on an image. Returns (PIL image, detections with masks).

    mode: 'auto' (default) picks silhouette segmentation for drawings on flat
    backgrounds and YOLO+SAM 2 for photos; 'photo' and 'drawing' force a path.
    """
    image_path = Path(image_path)
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")

    if mode == "drawing":
        return img, silhouette_segment(img)
    if mode == "auto":
        bg_info = _background_kind(img)
        if bg_info[0] is not None:
            dets = silhouette_segment(img, bg_info=bg_info)
            covered = sum(int(d.mask.sum()) for d in dets) if dets else 0
            # a drawing is mostly background; if "foreground" fills the frame
            # this is really a photo with a plain backdrop -> use YOLO+SAM
            if dets and covered < 0.6 * img.width * img.height:
                return img, dets
    yolo, sam = _models()

    det = yolo.predict(img, verbose=False, conf=conf)[0]
    boxes = det.boxes.xyxy.cpu().numpy()
    classes = det.boxes.cls.cpu().numpy().astype(int)
    confs = det.boxes.conf.cpu().numpy()
    names = [det.names[c] for c in classes]

    if len(boxes) == 0:
        return img, []

    out = sam.predict(img, bboxes=boxes, verbose=False)[0]
    if out.masks is None or len(out.masks.data) == 0:
        return img, []
    masks = out.masks.data.cpu().numpy()

    detections = []
    for i in range(min(len(boxes), len(masks))):
        mask = masks[i] > 0.5
        if mask.shape != (img.height, img.width):
            mask_img = Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (img.width, img.height), Image.Resampling.NEAREST
            )
            mask = np.array(mask_img) > 127
        if cleanup:
            mask = clean_mask(mask)
        if not mask.any():
            continue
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
    arr = np.zeros((img.height, img.width, 4), dtype=np.uint8)
    for i, d in enumerate(detections):
        if d.mask is None:
            continue
        col = colors[i % len(colors)]
        arr[d.mask] = [*col, 110]
    base = Image.fromarray(arr, "RGBA")
    out = Image.alpha_composite(img.convert("RGBA"), base).convert("RGB")
    draw = ImageDraw.Draw(out)
    for i, d in enumerate(detections):
        col = colors[i % len(colors)]
        x1, y1, x2, y2 = d.bbox
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
        draw.text((x1 + 4, max(0, y1 - 14)), f"{d.label} {d.conf:.2f}", fill=col)
    return out