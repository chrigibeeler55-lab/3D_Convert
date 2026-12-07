@echo off
rem Videos fuer die Pico G3 auf diese Datei ziehen. Doppelklick ohne Video oeffnet das Fenster.
chcp 65001 >nul
title 3D_Convert Pico G3
set PYTHONUTF8=1
if not exist "%~dp0.venv\Scripts\python.exe" (echo Bitte zuerst "1_Installieren_Windows.bat" starten. & pause & exit /b 1)
"%~dp0.venv\Scripts\python.exe" "%~dp0convert_3d.py" --codec pico %*
if errorlevel 1 (pause & exit /b 1)
if not "%~1"=="" pause
