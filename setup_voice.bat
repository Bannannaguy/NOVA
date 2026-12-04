@echo off
setlocal
cd /d "%~dp0"
title NOVA // Voice Setup

echo.
echo NOVA // LOCAL VOICE SETUP
echo ========================
echo.

where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found on PATH. Install Python 3.10 or newer, then run this again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creating local virtual environment...
  python -m venv .venv
  if errorlevel 1 goto :failed
) else (
  echo [1/4] Local virtual environment already exists.
)

echo [2/4] Updating pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :failed

echo [3/4] Installing faster-whisper and Piper...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo [4/4] Checking Piper voice...
if not exist "voices\en_US-lessac-medium.onnx" (
  if not exist "voices" mkdir "voices"
  ".venv\Scripts\python.exe" -m piper_tts.download_voices --download-dir voices en_US-lessac-medium
  if errorlevel 1 goto :failed
) else (
  echo Voice already present: voices\en_US-lessac-medium.onnx
)

echo.
echo Voice setup complete.
echo Start NOVA with start_nova.bat so it uses the .venv Python.
echo.
pause
exit /b 0

:failed
echo.
echo Voice setup failed. Check the messages above and try again.
echo If you are offline, reconnect first: the Whisper model and Piper voice may need downloading.
echo.
pause
exit /b 1
