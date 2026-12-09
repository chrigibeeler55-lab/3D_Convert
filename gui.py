"""Das Programmfenster: Datei hineinziehen, Tiefe bearbeiten, "Berechnen", fertig."""
from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import convert_3d

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    TkinterDnD = None

BACK, DROP, TEXT, SOFT = "#12202f", "#1b3350", "#ffffff", "#a9bdd3"
ICON = Path(__file__).resolve().parent / "icon.png"


def format_time(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{sec:02d} Std." if hours else f"{minutes}:{sec:02d} Min."


def open_path(path: Path, folder: bool = False) -> None:
    """Datei mit dem Standardprogramm oeffnen oder im Ordner zeigen."""
    if sys.platform == "win32":
        if folder:
            subprocess.Popen(f'explorer /select,"{path}"')
        else:
            os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path.parent if folder else path)])


class App:
    def __init__(self, codec: str = "pico"):
        self.drop_works = True
        try:
            self.root = TkinterDnD.Tk()
        except (AttributeError, RuntimeError, tk.TclError):
            self.drop_works = False  # Fenster funktioniert dann per Klick
            self.root = tk.Tk()
        self.root.title("3D Convert")
        width, height = min(1400, self.root.winfo_screenwidth() - 60), min(860, self.root.winfo_screenheight() - 110)
        self.root.geometry(f"{width}x{height}+30+20")
        self.root.minsize(min(1120, width), min(600, height))
        self.root.configure(bg=BACK)
        if ICON.exists():
            self.icon = tk.PhotoImage(file=str(ICON))
            self.root.iconphoto(True, self.icon)
        self.jobs: queue.Queue = queue.Queue()    # (Datei, Testsekunden, Codec, bearbeiten)
        self.events: queue.Queue = queue.Queue()  # Meldungen des Arbeitsthreads
        self.cancel = threading.Event()
        self.busy, self.editor, self.results = False, None, []
        self.codec, self.test = tk.StringVar(value=codec), tk.BooleanVar()
        self.direct = tk.BooleanVar()
        self.page_name, self.page = "", tk.Frame(self.root)
        if self.drop_works:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", lambda e: self.add(self.root.tk.splitlist(e.data)))
        self.show_start()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        threading.Thread(target=self.work, daemon=True).start()
        self.root.after(100, self.poll)

    # --- Seiten --------------------------------------------------------------------

    def new_page(self, name: str) -> tk.Frame:
        self.page.destroy()
        self.page_name, self.page = name, tk.Frame(self.root, bg=BACK)
        self.page.pack(fill="both", expand=True)
        return self.page

    def label(self, parent, text: str, size: int, color: str = TEXT, **options) -> tk.Label:
        return tk.Label(parent, text=text, font=("", size), bg=parent["bg"], fg=color, wraplength=900, **options)

    def button(self, parent, text: str, command, main: bool = False) -> tk.Button:
        colors = ("#1f7a3d", "#2a9a4f") if main else ("#2c4a6b", "#3a6190")
        return tk.Button(parent, text=text, command=command, bg=colors[0], activebackground=colors[1], fg=TEXT,
                         activeforeground=TEXT, relief="flat", padx=18, pady=8, font=("", 12), cursor="hand2")

    def show_start(self, message: str = "") -> None:
        page = self.new_page("start")
        area = tk.Frame(page, bg=DROP, highlightthickness=3, highlightbackground="#4d7fb5", cursor="hand2")
        area.pack(fill="both", expand=True, padx=40, pady=(40, 16))
        middle = tk.Frame(area, bg=DROP)
        middle.place(relx=0.5, rely=0.5, anchor="center")
        parts = [area, middle, self.label(middle, "DROP", 60),
                 self.label(middle, "360°-Bild oder -Video hierher ziehen" if self.drop_works
                            else "Klicken und 360°-Bild oder -Video auswählen", 18),
                 self.label(middle, "oder klicken und auswählen" if self.drop_works else "", 12, SOFT)]
        for part in parts[2:]:
            part.pack(pady=4)
        for part in parts:
            part.bind("<Button-1>", lambda _: self.choose())
        if message:
            self.label(page, message, 12, "#ffb4a8").pack(pady=(0, 10))
        row = tk.Frame(page, bg=BACK)
        row.pack(pady=(0, 26))
        style = dict(bg=BACK, fg=TEXT, selectcolor=DROP, activebackground=BACK, activeforeground=TEXT, font=("", 11))
        self.label(row, "Format:", 11, SOFT).pack(side="left")
        for value, text in (("pico", "Pico G3"), ("h264", "H.264"), ("h265", "H.265")):
            tk.Radiobutton(row, text=text, value=value, variable=self.codec, **style).pack(side="left", padx=6)
        tk.Checkbutton(row, text="Video: nur 5 Sekunden testen", variable=self.test, **style).pack(side="left", padx=(30, 6))
        tk.Checkbutton(row, text="Ohne Bearbeiten direkt berechnen", variable=self.direct, **style).pack(side="left", padx=(20, 6))

    def choose(self) -> None:
        self.add(filedialog.askopenfilenames(title="360°-Bild oder -Video auswählen", filetypes=[
            ("Videos und Bilder", "*.mp4 *.mov *.mkv *.m4v *.webm *.avi *.jpg *.jpeg *.png *.tif *.tiff *.webp"),
            ("Alle Dateien", "*")]))

    def show_progress(self, text: str, share: float | None = None) -> None:
        if self.page_name != "progress":
            middle = tk.Frame(self.new_page("progress"), bg=BACK)
            middle.place(relx=0.5, rely=0.45, anchor="center")
            self.label(middle, self.name, 20).pack(pady=(0, 24))
            self.status = self.label(middle, "", 14, SOFT)
            self.status.pack()
            self.bar = ttk.Progressbar(middle, length=620, maximum=1.0)
            self.bar.pack(pady=18)
            self.moving = False
            self.waiting = self.label(middle, "", 11, SOFT)
            self.waiting.pack()
            self.button(middle, "Abbrechen", self.stop).pack(pady=(18, 0))
        self.status["text"] = "Wird abgebrochen ..." if self.cancel.is_set() else text
        count = self.jobs.qsize()
        self.waiting["text"] = f"Danach noch {count} Datei{'en' if count > 1 else ''}" if count else ""
        if share is None and not self.moving:
            self.bar.configure(mode="indeterminate")
            self.bar.start(15)
        elif share is not None:
            if self.moving:
                self.bar.stop()
            self.bar.configure(mode="determinate", value=share)
        self.moving = share is None

    def show_editor(self, image, near, title, start, duration, save, answer) -> None:
        from editor import DepthEditor

        def done(result, following):
            self.editor = None
            self.show_progress("Wird abgebrochen ..." if result is None else "Wird vorbereitet ...")
            answer.put((result, following))
        try:
            self.editor = DepthEditor(image, near, title, done, self.new_page("editor"), start, duration, embed=True,
                                      save=save)
        except Exception as error:
            traceback.print_exc()
            self.show_start()
            messagebox.showerror("3D Convert", f"Der Editor konnte nicht geöffnet werden: {error}")
            answer.put((None, None))

    def show_done(self) -> None:
        page = self.new_page("done")
        middle = tk.Frame(page, bg=BACK)
        middle.place(relx=0.5, rely=0.45, anchor="center")
        good = [(source, target) for source, target, _ in self.results if target]
        self.label(middle, "Fertig" if good else "Das hat nicht geklappt", 34).pack(pady=(0, 14))
        for source, target, error in self.results[-8:]:
            self.label(middle, target.name if target else f"{source.name}: {error}", 13, SOFT if target else "#ffb4a8").pack(pady=2)
        if good:
            source, target = good[-1]
            self.label(middle, f"Ordner: {target.parent}", 11, SOFT).pack(pady=(8, 0))
        row = tk.Frame(middle, bg=BACK)
        row.pack(pady=28)
        if good:
            self.button(row, "Ordner öffnen", lambda: open_path(target, True)).pack(side="left", padx=6)
            self.button(row, "Datei öffnen", lambda: open_path(target)).pack(side="left", padx=6)
            self.button(row, "Nochmals bearbeiten", lambda: self.add([source], edit=True)).pack(side="left", padx=6)
        self.button(row, "Neue Datei", self.show_start, True).pack(side="left", padx=6)

    # --- Ablauf --------------------------------------------------------------------

    def add(self, files, edit: bool | None = None) -> None:
        for name in files:
            if not self.busy:
                self.busy, self.results = True, []
                self.cancel.clear()
            self.jobs.put((Path(name), 5 if self.test.get() else None, self.codec.get(),
                           not self.direct.get() if edit is None else edit))

    def report(self, text: str, share: float | None = None) -> None:
        """Vom Arbeitsthread gerufen."""
        if self.cancel.is_set():
            raise convert_3d.Cancelled
        self.events.put(("status", (text, share)))

    def work(self) -> None:
        """Arbeitet die Warteschlange ab. Greift nie direkt auf das Fenster zu."""
        model = None
        convert_3d.on_status = self.report
        while True:
            source, seconds, codec, edit = self.jobs.get()
            self.events.put(("start", source.name))
            convert_3d.keep_awake(True)
            target = error = None
            try:
                convert_3d.check_input(source)
                model = model or convert_3d.load_depth_model()
                target = convert_3d.convert(
                    source, model, codec=codec, test_seconds=seconds, cancel=self.cancel,
                    edit=self.open_editor if edit else None,
                    on_progress=lambda done, total, rest: self.report(
                        f"Bild {done} von {total}, noch ca. {format_time(rest)}", done / total))
            except convert_3d.Cancelled:
                pass
            except Exception as problem:
                traceback.print_exc()
                error = str(problem) or type(problem).__name__
            finally:
                convert_3d.keep_awake(False)
            self.events.put(("end", (source, target, error)))

    def open_editor(self, image, near, title, start=None, duration=0.0, save=None):
        """Vom Arbeitsthread gerufen: Editor im Fenster zeigen und auf das Ergebnis warten."""
        if self.cancel.is_set():
            return None, None
        answer: queue.Queue = queue.Queue()
        self.events.put(("edit", (image, near, title, start, duration, save, answer)))
        return answer.get()

    def poll(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "start":
                self.name = value
                self.show_progress("Wird vorbereitet ...")
            elif kind == "status":
                self.show_progress(*value)
            elif kind == "edit":
                if self.cancel.is_set():
                    value[-1].put((None, None))
                else:
                    self.show_editor(*value)
            else:
                self.finished(*value)
        self.root.after(100, self.poll)

    def finished(self, source, target, error) -> None:
        if target or error:
            self.results.append((source, target, error))
        if not self.jobs.empty():
            return
        self.busy = False
        if any(target for _, target, _ in self.results):
            self.show_done()
        else:
            self.show_start("\n".join(f"{source.name}: {error}" for source, _, error in self.results[-4:]))

    def stop(self) -> None:
        """Bricht die laufende Datei ab und leert die Warteschlange."""
        while not self.jobs.empty():
            self.jobs.get_nowait()
        self.cancel.set()
        if self.editor:
            self.editor._close(None)
        elif self.page_name == "progress":
            self.status["text"] = "Wird abgebrochen ..."

    def close(self) -> None:
        if not self.busy:
            self.root.destroy()
        elif messagebox.askyesno("3D Convert", "Die Arbeit ist noch nicht fertig. Abbrechen und beenden?"):
            self.stop()
            self.wait_and_close(50)

    def wait_and_close(self, tries: int) -> None:
        """Wartet kurz, damit FFmpeg beendet und die Teildatei geloescht wird."""
        if self.busy and tries:
            self.root.after(200, self.wait_and_close, tries - 1)
        else:
            self.root.destroy()


def run_gui(codec: str = "pico") -> None:
    if sys.platform == "win32":  # scharfe Schrift und eigenes Symbol in der Taskleiste
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VRLIFE.3DConvert")
        except (AttributeError, OSError):
            pass
    App(codec).root.mainloop()


if __name__ == "__main__":
    run_gui()
