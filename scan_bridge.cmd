@echo off
rem Run scan_bridge with the merge venv one folder up (D:\Projects\CrealityScan\.venv), or %SCAN_BRIDGE_PYTHON%.
setlocal
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
if defined SCAN_BRIDGE_PYTHON (set "PY=%SCAN_BRIDGE_PYTHON%") else (set "PY=%~dp0..\.venv\Scripts\python.exe")
"%PY%" -m scan_bridge %*
