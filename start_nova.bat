@echo off
setlocal
cd /d "%~dp0"
title NOVA // Local Neural Interface

set "PYTHON=python"
if exist ".venv\Scripts\python.exe" set "PYTHON=.venv\Scripts\python.exe"

"%PYTHON%" nova.py %*
if errorlevel 1 (
  echo.
  echo NOVA could not start. Check that Python is installed and available on PATH.
  pause
)
endlocal
