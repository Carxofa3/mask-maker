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
```

## Building a standalone app (for the uncle's computer)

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
- Only the 80 COCO object classes (person, car, dog, bus, chair…) — no "crowd",
  no abstract stuff.
- Overlapping objects may get one combined mask.
- CPU-only is fine: ~7–9 s per photo.