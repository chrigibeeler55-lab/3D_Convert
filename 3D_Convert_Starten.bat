@echo off
rem Oeffnet das Programmfenster (gleich wie das Symbol auf dem Desktop).
if not exist "%~dp0.venv\Scripts\pythonw.exe" (echo Bitte zuerst "1_Installieren_Windows.bat" starten. & pause & exit /b 1)
rem Beim ersten Start das Symbol "3D Convert" auf dem Desktop anlegen
if exist "%~dp0.venv\symbol.txt" goto los
set "APPDIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=$env:APPDIR; $s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\3D Convert.lnk'); $s.TargetPath=$d+'.venv\Scripts\pythonw.exe'; $s.Arguments=[char]34+$d+'app.pyw'+[char]34; $s.WorkingDirectory=$d; $s.IconLocation=$d+'icon.ico'; $s.Save()"
echo ok> "%~dp0.venv\symbol.txt"
:los
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0app.pyw"
