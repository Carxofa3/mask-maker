# Mask Maker

Cut objects out of photos automatically: YOLOv8 finds the objects, SAM 2.1 draws
pixel-perfect masks, and you get **transparent cutout PNGs** + **black/white mattes**
(ready for GIMP channels / Photoshop selections).

## For the GUI app (double-click)

```bash
pip install -r requirements.txt
python run_gui.py
```

1. Click **Choose a photo…**
2. Wait a few seconds (first run downloads the two model files, ~500 MB total)
3. Click **Save cutouts…** and pick a folder

Each detected object gets:
- `name_cutout.png` — transparent PNG, drop it on any layer
- `name_matte.png` — white-on-black mask; in GIMP: *Select → Alpha to Selection* on it, or load it as a channel. In Photoshop: Ctrl-click the channel thumbnail.

## Command line

```bash
python -m maskmaker photo.jpg            # outputs to photo_assets/
python -m maskmaker a.jpg b.jpg --conf 0.4 --out ~/Desktop/cutouts
python -m maskmaker sketch.png --mode drawing   # force silhouette mode
python -m maskmaker photo.jpg --json    # machine-readable output
```

### Photos vs. drawings (`--mode`)

- `auto` (default): inspects the image border. If the background is flat and
  uniform (e.g. a white sheet), it uses **silhouette mode**; otherwise the full
  YOLO + SAM 2 pipeline.
- `photo`: always YOLO + SAM 2 (best for real photos).
- `drawing`: always silhouette mode — thresholds the flat background, finds
  contours, and cuts each drawn object out as one piece. Fast (~1 s), no models
  needed, and handles sketches where YOLO gets confused.

## Building a standalone app

PyInstaller must run **on the same OS/arch as the target**:
- Windows PC → run `build_windows.bat` on a Windows machine
- Intel Mac → run `build_mac.sh` on that Intel Mac
- Apple Silicon Mac → run `build_mac.sh` on an Apple Silicon Mac

Then zip `dist/MaskMaker/` (Win) or `dist/MaskMaker.app` (Mac) and copy it over.

### Offline models
The app downloads `yolov8s.pt` and `sam2.1_b.pt` on first run. For a machine
without internet, download both files (from ultralytics' release pages) and place
them in the app folder before first launch, or pre-run the CLI once on that machine.

## Notes / limitations
- Photo mode: only the 80 COCO object classes (person, car, dog, bus, chair…) —
  no "crowd", no abstract stuff. Overlapping objects may get one combined mask.
- Drawing mode: one cutout per connected drawn shape; overlapping strokes in the
  same drawing become a single piece. Works best on flat backgrounds.
- CPU-only is fine: ~11 s per photo, ~1 s per drawing.

## License

Mask Maker's source code is licensed under the [MIT License](LICENSE) — free to use, modify, and redistribute with attribution.

### Third-party components & prebuilt releases
Prebuilt standalone releases bundle third-party libraries and model weights under their respective licenses:
- **Ultralytics / YOLOv8** (`yolov8s.pt`): [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) (redistributed standalone binaries bundling Ultralytics are subject to AGPL-3.0; full source code is available in this repository)
- **Meta SAM 2.1** (`sam2.1_b.pt`): [Apache-2.0](https://github.com/facebookresearch/sam2/blob/main/LICENSE)
- **PyTorch / TorchVision / SciPy**: BSD-3-Clause
- **Pillow**: MIT-CMU
