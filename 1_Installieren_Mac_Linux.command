#!/bin/bash
cd "$(dirname "$0")" || exit 1
fail() { echo; echo "FEHLER: $1"; read -r -p "Enter zum Schliessen"; exit 1; }

PY=""
for candidate in python3.12 python3.13 python3.11 python3.10 python3; do
  if "$candidate" -c 'import sys, tkinter; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    PY="$candidate"; break
  fi
done
[ -n "$PY" ] || fail "Python ab 3.10 mit tkinter fehlt (Mac: python.org, Linux: sudo apt install python3 python3-venv python3-tk)."

if ! command -v ffmpeg >/dev/null && [ ! -x /opt/homebrew/bin/ffmpeg ]; then
  if command -v brew >/dev/null; then brew install ffmpeg
  else fail "FFmpeg fehlt (Mac: brew.sh installieren, dann 'brew install ffmpeg'; Linux: sudo apt install ffmpeg)."; fi
fi

[ -x .venv/bin/python ] || "$PY" -m venv .venv || fail "Python-Umgebung konnte nicht erstellt werden."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt || fail "Pakete konnten nicht installiert werden."
chmod +x ./*.command
echo
read -r -p "Fertig. Jetzt 3D_Convert_Mac_Linux.command starten. Enter zum Schliessen"
