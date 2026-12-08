@echo off
title CarePulse AI - Desktop Monitor
cd /d "%~dp0"
echo ==============================================================
echo    CarePulse AI - Desktop Patient Monitor (OpenCV window)
echo    Keys: Q quit / A acknowledge / D webcam-simulation / S snapshot / K skeleton
echo ==============================================================

set "PYCMD="
py -3 --version >nul 2>nul && set "PYCMD=py -3"
if not defined PYCMD python --version >nul 2>nul && set "PYCMD=python"
if not defined PYCMD goto nopython

%PYCMD% run.py desktop
pause
exit /b

:nopython
echo [ERROR] Python was not found.
echo         Install Python 3.10 - 3.12 from https://www.python.org/downloads/
echo         and tick "Add python.exe to PATH" during setup, then run this again.
pause
