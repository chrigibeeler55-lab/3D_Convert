"""Kleines Drag-and-Drop-Fenster fuer 3D_Convert."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import convert_3d

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    TkinterDnD = None


def format_time(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d} Std." if hours else f"{minutes}:{sec:02d} Min."


class App:
    def __init__(self, codec: str = convert_3d.CODEC):
        self.drop_works = True
        try:
            self.root = TkinterDnD.Tk()
        except (AttributeError, RuntimeError, tk.TclError):
            self.drop_works = False  # Fenster funktioniert dann per Klick
            self.root = tk.Tk()
        self.root.title("3D_Convert")
        self.root.geometry("760x440")
        self.root.minsize(740, 380)
        self.jobs: queue.Queue = queue.Queue()    # (Datei, Testsekunden, Codec, bearbeiten)
        self.events: queue.Queue = queue.Queue()  # Meldungen des Arbeitsthreads
        self.cancel = threading.Event()
        self.busy, self.editor = False, None

        action = "360°-Videos oder -Bilder hierher ziehen\noder klicken" if self.drop_works else "Klicken und 360°-Videos\noder -Bilder auswählen"
        self.area = tk.Label(self.root, text=action, font=("", 17), bg="#1f3a5f", fg="white",
                             height=5, cursor="hand2")
        self.area.pack(fill="x", padx=14, pady=(14, 8))
        self.area.bind("<Button-1>", lambda _: self.add(filedialog.askopenfilenames(
            title="360°-Videos auswählen",
            filetypes=[("Videos und Bilder", "*.mp4 *.mov *.mkv *.m4v *.webm *.avi *.jpg *.jpeg *.png *.tif *.tiff *.webp"), ("Alle Dateien", "*")])))
        if self.drop_works:
            self.area.drop_target_register(DND_FILES)
            self.area.dnd_bind("<<Drop>>", lambda e: self.add(self.root.tk.splitlist(e.data)))

        row = ttk.Frame(self.root)
        row.pack(fill="x", padx=14)
        self.test = tk.BooleanVar()
        ttk.Checkbutton(row, text="Nur 5 Sekunden testen", variable=self.test).pack(side="left")
        self.edit = tk.BooleanVar()
        ttk.Checkbutton(row, text="Tiefe vorher bearbeiten", variable=self.edit).pack(side="left", padx=(14, 0))
        self.codec = tk.StringVar(value=codec)
        for value, label in (("h264", "H.264"), ("h265", "H.265"), ("pico", "Pico G3")):
            ttk.Radiobutton(row, text=label, value=value, variable=self.codec).pack(side="left", padx=(14, 0))
        self.stop_button = ttk.Button(row, text="Abbrechen", command=self.stop, state="disabled")
        self.stop_button.pack(side="right")

        self.bar = ttk.Progressbar(self.root, maximum=1.0)
        self.bar.pack(fill="x", padx=14, pady=(10, 2))
        self.status = ttk.Label(self.root, text="Bereit")
        self.status.pack(anchor="w", padx=14)
        self.log = tk.Text(self.root, height=7, state="disabled", wrap="word", relief="flat")
        self.log.pack(fill="both", expand=True, padx=14, pady=(8, 14))

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.work, daemon=True).start()
        self.root.after(100, self.poll)

    def add(self, files) -> None:
        seconds = 5 if self.test.get() else None
        for name in files:
            self.write(f"Hinzugefügt: {Path(name).name}")
            self.jobs.put((Path(name), seconds, self.codec.get(), self.edit.get()))

    def work(self) -> None:
        """Arbeitet die Warteschlange ab. Greift nie direkt auf das Fenster zu."""
        model = None
        while True:
            source, seconds, codec, edit = self.jobs.get()
            self.cancel.clear()
            self.events.put(("start", source.name))
            convert_3d.keep_awake(True)
            try:
                convert_3d.check_input(source)
                model = model or convert_3d.load_depth_model()
                target = convert_3d.convert(
                    source, model, codec=codec, test_seconds=seconds, cancel=self.cancel,
                    edit=self.open_editor if edit else None,
                    on_progress=lambda *values: self.events.put(("progress", values)))
                self.events.put(("end", f"Fertig: {target}"))
            except convert_3d.Cancelled:
                self.events.put(("end", f"Abgebrochen: {source.name}"))
            except Exception as error:
                self.events.put(("end", f"FEHLER bei {source.name}: {error}"))
            finally:
                convert_3d.keep_awake(False)

    def open_editor(self, image, near, title, start=None, duration=0.0):
        """Vom Arbeitsthread gerufen: Editor im Fenster oeffnen lassen und auf das Ergebnis warten."""
        answer: queue.Queue = queue.Queue()
        self.events.put(("edit", (image, near, title, start, duration, answer)))
        return answer.get()

    def show_editor(self, image, near, title, start, duration, answer) -> None:
        from editor import DepthEditor

        self.status["text"] = "Tiefe bearbeiten, dann im Editor auf \"3D rechnen\" klicken"

        def done(result, following):
            self.editor = None
            answer.put((result, following))
        try:
            self.editor = DepthEditor(image, near, title, done, self.root, start, duration)
        except Exception as error:
            self.write(f"Der Editor konnte nicht geoeffnet werden: {error}")
            answer.put((None, None))

    def poll(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "start":
                self.busy = True
                self.stop_button["state"] = "normal"
                self.bar["value"] = 0
                self.status["text"] = f"{value}: wird vorbereitet ..."
            elif kind == "edit":
                self.show_editor(*value)
            elif kind == "progress":
                done, total, rest = value
                self.bar["value"] = done / total
                self.status["text"] = (f"Bild {done} von {total} ({done / total:.0%}), "
                                       f"noch ca. {format_time(rest)}")
            else:
                self.busy = False
                self.stop_button["state"] = "disabled"
                self.bar["value"] = 0
                self.status["text"] = "Bereit"
                self.write(value)
        self.root.after(100, self.poll)

    def write(self, text: str) -> None:
        self.log["state"] = "normal"
        self.log.insert("end", text + "\n")
        self.log["state"] = "disabled"
        self.log.see("end")

    def stop(self) -> None:
        """Bricht das laufende Video ab und leert die Warteschlange."""
        while not self.jobs.empty():
            self.jobs.get_nowait()
        self.cancel.set()
        if self.editor:
            self.editor._close(None)
        self.status["text"] = "Wird abgebrochen ..."

    def close(self) -> None:
        if not self.busy:
            self.root.destroy()
        elif messagebox.askyesno("3D_Convert", "Es läuft noch eine Umwandlung. Abbrechen und beenden?"):
            self.stop()
            self.wait_and_close()

    def wait_and_close(self) -> None:
        """Wartet kurz, damit FFmpeg beendet und die Teildatei geloescht wird."""
        if self.busy:
            self.root.after(200, self.wait_and_close)
        else:
            self.root.destroy()


def run_gui(codec: str = convert_3d.CODEC) -> None:
    App(codec).root.mainloop()


if __name__ == "__main__":
    run_gui()
