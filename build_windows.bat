@echo off
REM Build a standalone Windows .exe (run on a Windows machine with Python 3.10-3.12):
REM   pip install pyinstaller
REM   build_windows.bat
REM Produces dist/MaskMaker/MaskMaker.exe — copy the whole folder to the target PC.
REM NOTE: run it once with a console to let it download the models, or pre-download
REM yolov8s.pt + sam2.1_b.pt into the folder (see README "Offline models").
pyinstaller --noconfirm --onedir --windowed --name MaskMaker ^
  --collect-all ultralytics ^
  --collect-all torch ^
  --collect-all scipy ^
  --add-data "models\yolov8s.pt;." ^
  --add-data "models\sam2.1_b.pt;." ^
  run_gui.py
echo.
echo Done. Find MaskMaker.exe in dist\MaskMaker\