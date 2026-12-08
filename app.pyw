"""Startet das Programmfenster ohne schwarzes Konsolenfenster. Meldungen stehen in 3D_Convert.log."""
import sys
import traceback
from pathlib import Path

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder))
try:
    sys.stdout = sys.stderr = open(folder / "3D_Convert.log", "w", encoding="utf-8", buffering=1)
    from gui import run_gui

    run_gui()
except Exception:
    traceback.print_exc()
    from tkinter import Tk, messagebox

    Tk().withdraw()
    messagebox.showerror("3D Convert", "Das Programm konnte nicht starten. Bitte \"1_Installieren_Windows.bat\" "
                         "nochmals ausführen.\n\n" + traceback.format_exc()[-600:])
