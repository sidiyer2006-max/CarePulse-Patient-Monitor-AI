@echo off
title CarePulse AI - Web Dashboard
cd /d "%~dp0"
echo ==============================================================
echo    CarePulse AI - Hospital Patient Monitor (Web Dashboard)
echo ==============================================================

set "PYCMD="
py -3 --version >nul 2>nul && set "PYCMD=py -3"
if not defined PYCMD python --version >nul 2>nul && set "PYCMD=python"
if not defined PYCMD goto nopython

echo [INFO] First run installs the required packages automatically.
echo [INFO] Your browser will open at http://localhost:5000
echo.
%PYCMD% run.py web
pause
exit /b

:nopython
echo [ERROR] Python was not found.
echo         Install Python 3.10 - 3.12 from https://www.python.org/downloads/
echo         and tick "Add python.exe to PATH" during setup, then run this again.
pause
