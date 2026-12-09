"""Tiefen-Editor: Tiefenkarte vor dem Rechnen mit Stift und Pipette korrigieren."""
from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import cv2
import numpy as np

from vr3d.paint import DepthPaint, colorize, to_meters

MAX_PEN = 2000
LASSO_HELP = "Reparieren: Fehler mit gedrückter linker Maustaste einkreisen, mit etwas Abstand rundherum.   |   "
HELP = ("Linke Maustaste: grob über einen Gegenstand malen, die Kanten passt das Programm an   |   Rechte Maustaste ziehen: verschieben   |   Mausrad: Zoom   |   "
        "Strg+Mausrad oder + / −: Stiftgrösse   |   Alt+Klick: Pipette   |   Strg+Z: Rückgängig")


def photo(bgr: np.ndarray) -> tk.PhotoImage:
    h, w = bgr.shape[:2]
    return tk.PhotoImage(data=b"P6 %d %d 255\n" % (w, h) + cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes(), format="PPM")


class DepthEditor:
    """Arbeitet in einem vorhandenen Fenster (parent) oder oeffnet ein eigenes.

    done(near, next) wird am Ende genau einmal aufgerufen; near None heisst abgebrochen.
    embed: direkt in parent zeigen statt in einem eigenen Fenster.
    duration: Laenge des Videos. Dann laesst sich eine weitere Stelle (next, in Sekunden) bearbeiten.
    """

    def __init__(self, image: np.ndarray, near: np.ndarray, title: str, done, parent=None, start=None,
                 duration: float = 0.0, embed: bool = False, save=None):
        self.paint, self.done, self.finished = DepthPaint(image, near, start), done, False
        self.save, self.saving = save, None  # save(near): speichert laufend, damit nichts verloren geht
        if embed:
            self.window = ttk.Frame(parent)
            self.window.pack(fill="both", expand=True)
        else:
            self.window = tk.Toplevel(parent) if parent else tk.Tk()
            self.window.title(f"Tiefe bearbeiten: {title}")
            self.window.geometry("1280x800")
            self.window.minsize(900, 560)
            self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.scale, self.center = None, [near.shape[1] / 2, near.shape[0] / 2]  # Bildschirm- je Bildpixel
        self.last = self.grab = self.mouse = self.picture = self.pending = None
        self.wiggle = self.limits = None
        self.lasso, self.working, self.model, self.offer = None, False, None, None
        self.classes = None
        self.target = 0.4
        self.duration = duration
        self._controls()
        self.canvas = tk.Canvas(self.window, bg="#202020", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.item = self.canvas.create_image(0, 0, anchor="nw")
        self.ring = self.canvas.create_oval(0, 0, 0, 0, outline="white", width=2)
        self.loop = self.canvas.create_line(0, 0, 0, 0, fill="#ffffff", width=3, state="hidden")
        self.status = ttk.Label(self.window, text=HELP)
        self.status.pack(fill="x", padx=8, pady=3)
        self._bindings()

    # --- Aufbau --------------------------------------------------------------------

    def _controls(self) -> None:
        bar = ttk.Frame(self.window)
        bar.pack(fill="x", padx=8, pady=(8, 2))
        self.tool = tk.StringVar(value="naeher")
        for value, text in (("reparieren", "Reparieren (einkreisen)"), ("naeher", "+ Näher"), ("weiter", "− Weiter"), ("pipette", "Pipette"),
                            ("farbe", "Mit Pipetten-Tiefe malen"), ("original", "Radierer")):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.tool, style="Toolbutton").pack(side="left", padx=2)
        self.swatch = tk.Label(bar, text="", width=9, relief="solid", bd=1)
        self.swatch.pack(side="left", padx=8)
        tk.Button(bar, text="Berechnen", command=self.finish, bg="#1f7a3d", fg="white", activebackground="#2a9a4f",
                  activeforeground="white", relief="flat", padx=18, pady=5, font=("", 11, "bold"),
                  cursor="hand2").pack(side="right", padx=(8, 2))
        bar = ttk.Frame(self.window)
        bar.pack(fill="x", padx=8, pady=2)
        self.variant = ttk.Button(bar, text="Andere Variante", command=self.next_variant, state="disabled")
        self.variant.pack(side="left", padx=2)
        ttk.Button(bar, text="Rückgängig", command=self.undo).pack(side="left", padx=(14, 2))
        ttk.Button(bar, text="Wiederholen", command=self.redo).pack(side="left", padx=2)
        # Ansicht: Tiefenkarte, Wackelbild oder Farb-3D fuer Brillen
        self.view = tk.StringVar(value="tiefe")
        self.preview = ttk.Menubutton(bar, text="3D-Vorschau ▾")
        menu = tk.Menu(self.preview, tearoff=False)
        for value, text in (("tiefe", "Aus: Tiefenkarte"), ("wackeln", "Wackelbild"),
                            ("rot-cyan", "Rot-Cyan-Brille"), ("gruen-magenta", "Grün-Magenta-Brille")):
            menu.add_radiobutton(label=text, value=value, variable=self.view, command=self.change_view)
        self.preview["menu"] = menu
        self.preview.pack(side="left", padx=(14, 2))
        ttk.Button(bar, text="Ganzes Bild", command=self.fit).pack(side="left", padx=2)
        ttk.Button(bar, text="Abbrechen", command=self.cancel).pack(side="right", padx=2)
        if self.duration:
            ttk.Button(bar, text="Weitere Stelle ...", command=self.another).pack(side="right", padx=2)

        bar = ttk.Frame(self.window)
        bar.pack(fill="x", padx=8, pady=(2, 6))
        self.size, self.strength, self.mix = tk.DoubleVar(value=40), tk.DoubleVar(value=20), tk.DoubleVar(value=60)
        self.tolerance, self.only_color = tk.DoubleVar(value=25), tk.BooleanVar(value=False)
        ttk.Label(bar, text="Stift").pack(side="left")
        # Regler mit feiner Abstufung bei kleinen Stiften, dazu die genaue Zahl
        self.slider = ttk.Scale(bar, from_=0, to=1, length=110, command=lambda v: self.set_size(MAX_PEN ** float(v)))
        self.slider.pack(side="left", padx=4)
        self.pixels = tk.StringVar()
        box = ttk.Spinbox(bar, from_=1, to=MAX_PEN, width=5, textvariable=self.pixels,
                          command=lambda: self.set_size(self.pixels.get()))
        box.pack(side="left")
        box.bind("<Return>", lambda _: (self.set_size(self.pixels.get()), self.canvas.focus_set()))
        box.bind("<FocusOut>", lambda _: self.set_size(self.pixels.get()))
        ttk.Label(bar, text="Pixel").pack(side="left", padx=(2, 10))
        ttk.Label(bar, text="Stärke").pack(side="left")
        ttk.Scale(bar, from_=2, to=100, variable=self.strength, length=90).pack(side="left", padx=(4, 10))
        self.edges = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Kanten automatisch", variable=self.edges).pack(side="left", padx=(0, 10))
        ttk.Checkbutton(bar, text="Nur gleiche Farbe", variable=self.only_color).pack(side="left")
        ttk.Scale(bar, from_=8, to=70, variable=self.tolerance, length=90).pack(side="left", padx=(4, 12))
        ttk.Label(bar, text="Bild").pack(side="left")
        ttk.Scale(bar, from_=0, to=100, variable=self.mix, length=150, command=lambda _: self.draw()).pack(side="left", padx=4)
        ttk.Label(bar, text="Tiefe (rot = nah)").pack(side="left")
        self.stretch = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Farben anpassen", variable=self.stretch,
                        command=self.draw).pack(side="left", padx=8)

    def _bindings(self) -> None:
        canvas = self.canvas
        canvas.bind("<Configure>", lambda _: self.fit() if self.scale is None else self.draw())
        canvas.bind("<Button-1>", self.press)
        canvas.bind("<B1-Motion>", self.drag)
        canvas.bind("<ButtonRelease-1>", self.release)
        for button in (2, 3):
            canvas.bind(f"<Button-{button}>", lambda e: setattr(self, "grab", (e.x, e.y, *self.center)))
            canvas.bind(f"<B{button}-Motion>", self.move)
        canvas.bind("<Motion>", self.hover)
        canvas.bind("<MouseWheel>", lambda e: self.wheel(e, 1 if e.delta > 0 else -1))
        canvas.bind("<Button-4>", lambda e: self.wheel(e, 1))   # Linux
        canvas.bind("<Button-5>", lambda e: self.wheel(e, -1))
        for key in ("<Control-z>", "<Control-Z>"):
            canvas.bind(key, lambda _: self.undo())
        for key in ("<Control-y>", "<Control-Y>"):
            canvas.bind(key, lambda _: self.redo())
        for key, tool in (("1", "naeher"), ("2", "weiter"), ("3", "pipette"), ("4", "farbe"), ("5", "original"), ("r", "reparieren")):
            canvas.bind(key, lambda _, tool=tool: self.tool.set(tool))
        self._show_target()
        self.set_size(40)
        for key, step in (("+", 1), ("-", -1)):
            canvas.bind(key, lambda _, step=step: self.set_size(self.size.get() + step))
        canvas.bind("<Enter>", lambda _: canvas.focus_set())

    # --- Ansicht -------------------------------------------------------------------

    def fit(self) -> None:
        h, w = self.paint.near.shape
        self.scale = max(1, self.canvas.winfo_width()) / w
        self.center = [w / 2, h / 2]
        self.draw()

    def to_image(self, x: float, y: float) -> tuple[float, float]:
        return (self.center[0] + (x - self.canvas.winfo_width() / 2) / self.scale,
                self.center[1] + (y - self.canvas.winfo_height() / 2) / self.scale)

    def visible(self, image: np.ndarray, width: int, height: int) -> np.ndarray:
        """Sichtbarer Ausschnitt; waagrecht laeuft das 360-Grad-Bild endlos weiter."""
        h, w = image.shape[:2]
        x0, y0 = self.to_image(0, 0)
        if self.scale < 1:  # verkleinert: nur benoetigte Pixel abtasten, das bleibt fluessig
            cols = (x0 + (np.arange(width) + 0.5) / self.scale).astype(int) % w
            rows = (y0 + (np.arange(height) + 0.5) / self.scale).astype(int)
            part = image[np.clip(rows, 0, h - 1)][:, cols]
        else:
            left, top = int(np.floor(x0)), int(np.floor(y0))
            cols = np.arange(left, left + int(width / self.scale) + 3) % w
            rows = np.arange(top, top + int(height / self.scale) + 3)
            move = np.array([[self.scale, 0, (left - x0) * self.scale], [0, self.scale, (top - y0) * self.scale]])
            part = cv2.warpAffine(image[np.clip(rows, 0, h - 1)][:, cols], move, (width, height), flags=cv2.INTER_NEAREST)
            rows = (y0 + (np.arange(height) + 0.5) / self.scale).astype(int)
        part = part.copy()
        part[(rows < 0) | (rows >= h)] = 0
        return part

    def draw(self) -> None:
        """Zeichnen auf den naechsten freien Moment legen, damit schnelle Striche nicht stocken."""
        if self.pending is None and self.scale is not None:
            self.pending = self.window.after_idle(self._draw)

    def _draw(self, frame=None) -> None:
        self.pending = None
        if self.finished:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 8 or height < 8:
            return
        if frame is None and self.view.get() in ("rot-cyan", "gruen-magenta") and self.last is None:
            frame = self._glasses(width, height)
        if frame is None:
            mix = self.mix.get() / 100
            near = self.visible(self.paint.near, width, height)
            limits = np.percentile(near[::7, ::7], (1, 99)) if self.stretch.get() and self.last is None else self.limits
            self.limits = limits if self.stretch.get() else None
            frame = cv2.addWeighted(self.visible(self.paint.image, width, height), 1 - mix,
                                    colorize(near, self.limits), mix, 0)
        self.picture = photo(frame)
        self.canvas.itemconfigure(self.item, image=self.picture)
        self._draw_ring()

    def _draw_ring(self) -> None:
        if self.mouse is None:
            return
        radius = self.size.get() / 2 * self.scale if self.tool.get() not in ("pipette", "reparieren") else 4
        radius = max(radius, 2)
        x, y = self.mouse
        self.canvas.coords(self.ring, x - radius, y - radius, x + radius, y + radius)

    def set_size(self, value) -> None:
        """Stiftgroesse in Bildpixeln, ab genau 1."""
        try:
            size = int(np.clip(round(float(str(value).replace(",", "."))), 1, MAX_PEN))
        except (ValueError, OverflowError):
            size = round(self.size.get())
        self.size.set(size)
        self.pixels.set(str(size))
        position = np.log(size) / np.log(MAX_PEN)
        if round(MAX_PEN ** float(self.slider.get())) != size:
            self.slider.set(position)
        if self.scale is not None:
            self._draw_ring()

    # --- Maus ----------------------------------------------------------------------

    def hover(self, event) -> None:
        self.mouse = (event.x, event.y)
        self._draw_ring()
        x, y = self.to_image(event.x, event.y)
        if 0 <= y < self.paint.near.shape[0]:
            if not self.working:
                tip = LASSO_HELP if self.tool.get() == "reparieren" else ""
                self.status["text"] = f"Hier: {self._text(self.paint.pick(x, y))}      {tip}{HELP}"

    @staticmethod
    def _text(near: float) -> str:
        meters = to_meters(near)
        return "sehr weit" if meters > 100 else f"{meters:.1f} m"

    def press(self, event) -> None:
        self.stop_preview()
        if self.working:
            return
        x, y = self.to_image(event.x, event.y)
        if self.tool.get() == "pipette" or event.state & 0x20000:  # Alt-Taste unter Windows
            self.pick(x, y)
            return
        self._forget_variants()
        if self.tool.get() == "reparieren":
            self.lasso = [(x, y)]
            self._draw_lasso()
            return
        self.paint.begin(x, y)
        self.last = (x, y)
        self.dab(x, y)
        self.draw()

    def pick(self, x: float, y: float) -> None:
        self.target = self.paint.pick(x, y)
        self._show_target()
        self.tool.set("farbe")

    def _show_target(self) -> None:
        color = colorize(np.full((1, 1), self.target, np.float32))[0, 0]
        self.swatch.configure(text=self._text(self.target), bg="#%02x%02x%02x" % tuple(int(c) for c in color[::-1]),
                              fg="black" if color.astype(int).sum() > 330 else "white")

    def dab(self, x: float, y: float) -> None:
        tool = self.tool.get()
        strength = self.strength.get() / 100 if tool in ("naeher", "weiter") else 1.0
        self.paint.dab(x, y, self.size.get() / 2, tool, strength, self.target,
                       round(self.tolerance.get()) if self.only_color.get() else 0)

    def drag(self, event) -> None:
        if self.lasso:
            self.lasso.append(self.to_image(event.x, event.y))
            self._draw_lasso()
            return
        if self.last is None:
            return
        self.mouse = (event.x, event.y)
        x, y = self.to_image(event.x, event.y)
        distance = np.hypot(x - self.last[0], y - self.last[1])
        steps = max(1, int(np.ceil(distance / max(1.0, self.size.get() / 6))))
        for n in range(1, steps + 1):
            self.dab(self.last[0] + (x - self.last[0]) * n / steps, self.last[1] + (y - self.last[1]) * n / steps)
        self.last = (x, y)
        self.draw()

    def release(self, _event) -> None:
        if self.lasso:
            outline, self.lasso = self.lasso, None
            self._start_repair(outline)
            return
        if self.last is not None:
            # Grob gemalt: bis zur Kante des Gegenstands auffuellen, Uebermaltes zuruecknehmen
            if self.edges.get() and self.tool.get() != "original":
                self.paint.snap()
            self.paint.end()
            self.last = None
            self.draw()
            self.changed()

    def move(self, event) -> None:
        if self.grab:
            x, y, cx, cy = self.grab
            self.center = [cx - (event.x - x) / self.scale, cy - (event.y - y) / self.scale]
            self._limit()
            self.draw()

    def wheel(self, event, direction: int) -> None:
        if event.state & 0x4:  # Strg: Stiftgroesse
            size = self.size.get()
            self.set_size(size + direction if size < 8 else size * 1.15 ** direction)
            return
        x, y = self.to_image(event.x, event.y)
        smallest = self.canvas.winfo_width() / self.paint.near.shape[1]
        self.scale = float(np.clip(self.scale * 1.25 ** direction, smallest, 40))
        self.center = [x - (event.x - self.canvas.winfo_width() / 2) / self.scale,
                       y - (event.y - self.canvas.winfo_height() / 2) / self.scale]
        self._limit()
        self.draw()

    def _limit(self) -> None:
        h, w = self.paint.near.shape
        self.center = [self.center[0] % w, float(np.clip(self.center[1], 0, h))]

    def undo(self) -> None:
        if self.last is None and not self.working and self.paint.undo():
            self._forget_variants()
            self.draw()
            self.changed()

    def redo(self) -> None:
        if self.last is None and not self.working and self.paint.redo():
            self._forget_variants()
            self.draw()
            self.changed()

    # --- Reparieren: einkreisen, neu berechnen, Variante waehlen ------------------------

    def _draw_lasso(self) -> None:
        width, height = self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2
        points = [((x - self.center[0]) * self.scale + width, (y - self.center[1]) * self.scale + height) for x, y in self.lasso]
        self.canvas.coords(self.loop, *[value for point in points + points[:1] for value in point])
        self.canvas.itemconfigure(self.loop, state="normal")

    def _start_repair(self, outline) -> None:
        """Rechnet in einem eigenen Thread, damit das Fenster bedienbar bleibt."""
        self.working, result, step = True, [], [None]
        self.status["text"] = "Wird repariert ..." if self.model else "Wird repariert (beim ersten Mal werden die KI und die Raum-Erkennung geladen) ..."
        self.canvas.configure(cursor="watch")

        def work():
            try:
                from vr3d.repair import repair

                if self.model is None:
                    try:
                        from vr3d.da3 import FineDepth

                        self.model = FineDepth()
                    except Exception as error:  # z. B. kein Internet beim ersten Mal
                        print(f"Hinweis: Reparieren ohne KI ({error})", flush=True)
                if self.classes is None:
                    self.classes = False
                    try:  # erkennt Stuhl, Storen, Baum ...; schon geladen, wenn der Raum vermessen wurde
                        import torch

                        from vr3d.scene import Segmenter

                        self.classes = Segmenter("cuda" if torch.cuda.is_available() else "cpu").labels
                    except Exception as error:
                        print(f"Hinweis: Reparieren ohne Raum-Erkennung ({error})", flush=True)
                result.append(repair(self.paint.image, self.paint.near, outline, self.model,
                                     lambda done, total: step.__setitem__(0, (done + 1, total)),
                                     self.classes or None))
            except Exception as error:
                result.append(error)

        def wait():
            if self.finished:
                return
            if result:
                self._end_repair(result[0])
            else:
                if step[0]:
                    self.status["text"] = f"Wird repariert: KI schaut genau hin, Ansicht {step[0][0]} von {step[0][1]} ..."

                self.window.after(40, wait)
        threading.Thread(target=work, daemon=True).start()
        wait()

    def _end_repair(self, found) -> None:
        self.working = False
        self.canvas.configure(cursor="crosshair")
        self.canvas.itemconfigure(self.loop, state="hidden")
        if found is None:
            self.status["text"] = "Der Kreis war zu klein. Bitte mit gedrückter Maustaste um den Fehler herumfahren."
        elif isinstance(found, Exception):
            self.status["text"] = f"Reparieren ging nicht: {found}"
        else:
            self.offer, self.choice = found, 0
            self.variant["state"] = "normal"
            self._apply_variant()

    def _apply_variant(self) -> None:
        rows, cols, mask, results = self.offer
        name, value = results[self.choice]
        self.paint.replace(rows, cols, mask, value)
        self.changed()
        self.variant["text"] = f"Andere Variante ({self.choice + 1}/{len(results)})"
        self.status["text"] = f"Repariert: {name}. Passt es nicht, \"Andere Variante\" klicken oder Strg+Z."
        self.draw()

    def next_variant(self) -> None:
        if self.offer and not self.working:
            self.stop_preview()
            self.paint.undo()
            self.choice = (self.choice + 1) % len(self.offer[3])
            self._apply_variant()

    def _forget_variants(self) -> None:
        self.offer = None
        self.variant.configure(text="Andere Variante", state="disabled")

    # --- 3D-Vorschau: linkes und rechtes Auge im Wechsel -------------------------------

    def change_view(self) -> None:
        self.stop_preview()
        view = self.view.get()
        names = {"tiefe": "3D-Vorschau", "wackeln": "Wackelbild", "rot-cyan": "Rot-Cyan", "gruen-magenta": "Grün-Magenta"}
        self.preview["text"] = names[view] + " ▾"
        if view == "wackeln":
            self.toggle_preview()
        else:
            self.draw()

    def _eyes(self, width: int, height: int):
        from vr3d.still import quick_eye

        left = self.visible(self.paint.image, width, height)
        y = self.to_image(0, 0)[1] + (np.arange(height) + 0.5) / self.scale
        return left, quick_eye(left, self.visible(self.paint.near, width, height), y, self.paint.near.shape, self.scale)

    def _glasses(self, width: int, height: int) -> np.ndarray:
        """Bild fuer die Farbbrille, mit der aktuellen Tiefe (also auch mit allen Korrekturen)."""
        from vr3d.still import anaglyph

        return anaglyph(*self._eyes(width, height), self.view.get())

    def toggle_preview(self) -> None:
        if self.wiggle:
            self.stop_preview()
            self.draw()
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.wiggle = list(self._eyes(width, height))
        self._next_eye(0)

    def _next_eye(self, side: int) -> None:
        if self.wiggle and not self.finished:
            self._draw(self.wiggle[side])
            self.timer = self.window.after(280, self._next_eye, 1 - side)

    def stop_preview(self) -> None:
        if self.wiggle:
            self.wiggle = None
            self.window.after_cancel(self.timer)
            if self.view.get() == "wackeln":  # Wackelbild endet bei jeder Bearbeitung
                self.view.set("tiefe")
                self.preview["text"] = "3D-Vorschau ▾"

    # --- Ende ----------------------------------------------------------------------

    def finish(self) -> None:
        if self.finished:
            return
        if self.working:  # laufende Reparatur noch abwarten
            self.window.after(100, self.finish)
            return
        self._close(self.paint.near)

    def another(self) -> None:
        """Video: diese Korrektur behalten und bei einer anderen Sekunde weitermachen."""
        if self.working:
            return
        seconds = simpledialog.askfloat("Weitere Stelle", f"Bei welcher Sekunde? (0 bis {self.duration:.0f})",
                                        parent=self.window, minvalue=0, maxvalue=max(0.0, self.duration - 0.1))
        if seconds is not None:
            self._close(self.paint.near, round(seconds, 2))

    def cancel(self) -> None:
        if not self.paint.touched or messagebox.askyesno(
                "Tiefe bearbeiten", "Änderungen verwerfen und abbrechen?", parent=self.window):
            self._close(None)

    def changed(self) -> None:
        """Nach jeder Aenderung kurz warten und dann im Hintergrund speichern."""
        if self.save is None or self.finished:
            return
        if self.saving is not None:
            self.window.after_cancel(self.saving)
        self.saving = self.window.after(1200, self._save_now)

    def _save_now(self) -> None:
        self.saving = None
        if self.finished or self.last is not None:  # mitten im Strich: spaeter
            if not self.finished:
                self.changed()
            return
        near, save = self.paint.near.copy(), self.save

        def work():
            try:
                save(near)
            except Exception as error:
                print(f"Speichern der Korrektur fehlgeschlagen: {error}", flush=True)
        threading.Thread(target=work, daemon=True).start()

    def _close(self, result, following=None) -> None:
        if self.finished:
            return
        if self.saving is not None:
            self.window.after_cancel(self.saving)
            self.saving = None
        if result is None and self.save is not None and self.paint.touched:
            self.save(self.paint.near)  # auch beim Abbrechen bleibt die Arbeit erhalten
        self.stop_preview()
        self.finished, self.model, self.offer, self.classes = True, None, None, None
        self.window.destroy()
        self.done(result, following)


def edit(image, near, title, start=None, duration=0.0, save=None):
    """Oeffnet den Editor und wartet. Liefert (neue Karte oder None bei Abbruch, naechste Sekunde oder None)."""
    result = []
    DepthEditor(image, near, title, lambda *values: result.append(values), start=start, duration=duration,
                save=save).window.mainloop()
    return result[0] if result else (None, None)
