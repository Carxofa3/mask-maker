"""CLI: python -m maskmaker <image> [more images...] [--out DIR] [--conf 0.25] [--json] [--labels person,car]"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .export import export_all
from .pipeline import segment


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mask-maker", description="Cut objects out of photos with YOLO + SAM 2.")
    ap.add_argument("images", nargs="+", help="image files to process")
    ap.add_argument("--out", default=None, help="output folder (default: next to each image)")
    ap.add_argument("--conf", type=float, default=0.25, help="detection confidence threshold")
    ap.add_argument("--mode", choices=["auto", "photo", "drawing"], default="auto",
                    help="auto: pick by image type (default); drawing: force sketch/silhouette mode")
    ap.add_argument("--no-cleanup", action="store_true", help="skip mask despeckle/cleanup")
    ap.add_argument("--labels", default=None,
                    help="comma-separated whitelist of COCO labels to keep (e.g. person,car)")
    ap.add_argument("--max", type=int, default=0, help="max objects per image (0 = no limit)")
    ap.add_argument("--json", action="store_true", dest="as_json",
                    help="print machine-readable JSON results instead of text")
    args = ap.parse_args(argv)

    keep = {s.strip().lower() for s in args.labels.split(",")} if args.labels else None
    results = []
    for p in args.images:
        if not Path(p).exists():
            print(f"skip (not found): {p}", file=sys.stderr)
            continue
        t0 = time.time()
        img, dets = segment(p, conf=args.conf, cleanup=not args.no_cleanup, mode=args.mode)
        if keep is not None:
            dets = [d for d in dets if d.label.lower() in keep]
        if args.max > 0:
            dets = dets[:args.max]
        out = export_all(p, img, dets, args.out or Path(p).parent)
        names = ", ".join(f"{d.label}({d.conf:.2f})" for d in dets) or "nothing detected"
        dt = time.time() - t0
        if args.as_json:
            results.append({
                "image": str(Path(p).resolve()),
                "assets_dir": str(Path(out).resolve()),
                "seconds": round(dt, 1),
                "detections": [
                    {"label": d.label, "conf": round(d.conf, 3),
                     "bbox": [round(v, 1) for v in d.bbox],
                     "cutout": str(Path(out) / f"{Path(p).stem}_{i}_{d.label}_cutout.png"),
                     "matte": str(Path(out) / f"{Path(p).stem}_{i}_{d.label}_matte.png")}
                    for i, d in enumerate(dets)
                ],
            })
        else:
            print(f"{Path(p).name}: {len(dets)} objects [{names}] -> {out} ({dt:.1f}s)")

    if args.as_json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())