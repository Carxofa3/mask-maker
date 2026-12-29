@echo off
rem MaskMaker CLI wrapper — uses the project's build-venv Python.
rem Usage: maskmaker.cmd <image> [more images...] [--out DIR] [--json] [--labels person,car] [--conf 0.25] [--max N]
setlocal
set "ROOT=%~dp0"
"%ROOT%build-venv\Scripts\python.exe" -m maskmaker %*
endlocal