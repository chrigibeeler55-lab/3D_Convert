@echo off
rem Bilder oder Videos auf diese Datei ziehen: zuerst Tiefe bearbeiten, dann rechnen (Pico G3).
chcp 65001 >nul
title 3D_Convert mit Editor
set PYTHONUTF8=1
if not exist "%~dp0.venv\Scripts\python.exe" (echo Bitte zuerst "1_Installieren_Windows.bat" starten. & pause & exit /b 1)
"%~dp0.venv\Scripts\python.exe" "%~dp0convert_3d.py" --codec pico --bearbeiten %*
if errorlevel 1 (pause & exit /b 1)
if not "%~1"=="" pause
