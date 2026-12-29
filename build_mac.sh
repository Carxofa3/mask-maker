#!/usr/bin/env bash
# Build a standalone macOS .app (run on a Mac with Python 3.10-3.12 installed):
#   pip install pyinstaller
#   ./build_mac.sh
# Produces dist/MaskMaker.app — drag to /Applications.
# For an Apple Silicon build, run this ON an Apple Silicon Mac.
# For an Intel Mac, run it ON an Intel Mac (or use --target-arch, not supported by PyInstaller).
set -e
cd "$(dirname "$0")"
pyinstaller --noconfirm --onedir --windowed --name MaskMaker \
  --collect-all ultralytics \
  --collect-all torch \
  --collect-all scipy \
  run_gui.py
echo "Done. Find MaskMaker.app in dist/"