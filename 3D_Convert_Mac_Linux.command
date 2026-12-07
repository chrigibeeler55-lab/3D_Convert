#!/bin/bash
# Doppelklick oeffnet das Drag-and-Drop-Fenster. Videos als Argumente gehen auch.
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$DIR/.venv/bin/python" ]; then
  read -r -p "Bitte zuerst 1_Installieren_Mac_Linux.command starten. Enter zum Schliessen"
  exit 1
fi
RUN=("$DIR/.venv/bin/python" "$DIR/convert_3d.py" "$@")
command -v caffeinate >/dev/null && RUN=(caffeinate -i "${RUN[@]}")  # Mac wach halten
"${RUN[@]}" || read -r -p "Enter zum Schliessen"
