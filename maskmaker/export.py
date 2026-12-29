"""Save cutouts, mattes and overlay previews to a folder."""
from __future__ import annotations

from pathlib import Path

from .pipeline import Detection, make_cutout, make_matte, overlay_preview
from PIL import Image


def export_all(image_path: str | Path, img: Image.Image, detections: list[Detection],
               out_dir: str | Path, overlay: bool = True) -> Path:
    """Write cutouts/mattes/overlay next to the source image, in <name>_assets/."""
    image_path = Path(image_path)
    out_dir = Path(out_dir) / f"{image_path.stem}_assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, d in enumerate(detections):
        if d.mask is None:
            continue
        stem = f"{image_path.stem}_{i}_{d.label}"
        make_cutout(img, d.mask).save(out_dir / f"{stem}_cutout.png")
        make_matte(d.mask).save(out_dir / f"{stem}_matte.png")

    if overlay:
        overlay_preview(img, detections).save(out_dir / f"{image_path.stem}_overlay.png")
    return out_dir