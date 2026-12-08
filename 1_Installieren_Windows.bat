@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 3D_Convert - Installation

echo [1/4] Python 3.12 pruefen ...
py -3.12 --version >nul 2>&1 || winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
set "PY=py -3.12"
%PY% --version >nul 2>&1 || set PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
%PY% --version || (echo. & echo FEHLER: Python 3.12 fehlt. Bitte von python.org installieren und erneut starten. & pause & exit /b 1)

echo.
echo [2/4] FFmpeg pruefen ...
where ffmpeg >nul 2>&1 || winget install -e --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements

echo.
echo [3/4] PyTorch installieren (mehrere GB, bitte warten) ...
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
".venv\Scripts\python.exe" -m pip install --upgrade pip
rem Aktuelle Karten (ab RTX 20): CUDA 13.2. Falls das nicht laeuft (GTX 10, alter Treiber): CUDA 12.6.
set "GPUTEST=import torch; torch.ones(8, device='cuda').sum().item()"
where nvidia-smi >nul 2>&1 && ".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cu132
where nvidia-smi >nul 2>&1 && (".venv\Scripts\python.exe" -c "%GPUTEST%" 2>nul || ".venv\Scripts\python.exe" -m pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126)

echo.
echo [4/4] Weitere Pakete installieren ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo. & echo FEHLER bei der Installation, siehe Meldung oben. & pause & exit /b 1)

echo.
".venv\Scripts\python.exe" -c "import torch, transformers, numba, cv2; print('NVIDIA-Grafikkarte nutzbar:', 'JA' if torch.cuda.is_available() else 'NEIN')" || (echo FEHLER: Die Pakete lassen sich nicht laden. & pause & exit /b 1)
rem Symbol "3D Convert" auf dem Desktop anlegen
set "APPDIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=$env:APPDIR; $s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\3D Convert.lnk'); $s.TargetPath=$d+'.venv\Scripts\pythonw.exe'; $s.Arguments=[char]34+$d+'app.pyw'+[char]34; $s.WorkingDirectory=$d; $s.IconLocation=$d+'icon.ico'; $s.Save()"
echo.
echo Fertig. Das Programm startet ab jetzt mit dem Symbol "3D Convert" auf dem Desktop.
pause
