"""Mal-Werkzeuge fuer die Tiefenkarte. Ohne Fenster, damit alles testbar bleibt.

Die Karte enthaelt "Naehe" = Augenhoehe / waagrechte Entfernung: 0 = unendlich weit.
"""
from __future__ import annotations

import cv2
import numpy as np

EYE_HEIGHT_M = 1.6
TOOLS = ("naeher", "weiter", "farbe", "original")


def to_meters(near: float) -> float:
    return EYE_HEIGHT_M / max(float(near), 1e-3)


class DepthPaint:
    UNDO_STEPS = 40

    def __init__(self, image: np.ndarray, near: np.ndarray, start: np.ndarray | None = None):
        if image.dtype == np.uint16:
            image = (image >> 8).astype(np.uint8)
        self.image = image
        self.original = near.astype(np.float32)
        self.near = (self.original if start is None else np.maximum(start, 0)).astype(np.float32).copy()
        self.undo_steps, self.redo_steps = [], []
        self.stroke = None
        self.touched = False

    # --- Striche -----------------------------------------------------------------

    def begin(self, x: float, y: float) -> None:
        """Strich beginnen. Die Farbe am Startpunkt bestimmt, was "gleiche Farbe" heisst."""
        h, w = self.near.shape
        cx, cy = int(x) % w, int(np.clip(y, 0, h - 1))
        rows = np.clip(np.arange(cy - 1, cy + 2), 0, h - 1)
        patch = self.image[rows][:, np.arange(cx - 1, cx + 2) % w]
        self.color = np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3), axis=0).astype(np.float32)
        self.stroke = {}  # Kachel -> (Zustand vor dem Strich, staerkste Deckkraft des Strichs)
        self.extent, self.settings = None, None

    def dab(self, x: float, y: float, radius: float, tool: str, strength: float = 0.3, target: float = 0.0,
            same_color: int = 0) -> tuple[int, int, int, int]:
        """Ein Tupfer. Mehrfaches Ueberfahren im selben Strich verstaerkt nicht.

        strength: 0..1, bei naeher/weiter der Anteil der Entfernung, sonst die Deckkraft.
        same_color: 0 = alles uebermalen, sonst erlaubter Farbunterschied (z. B. 25).
        Liefert den geaenderten Bereich (x, y, Breite, Hoehe); x kann ueber den Bildrand ragen.
        """
        h, w = self.near.shape
        radius = max(0.5, radius)
        fine = radius < 4  # kleine Stifte pixelgenau: Groesse 1 = genau ein Pixel
        if fine:
            size = max(1, round(2 * radius))
            radius = size / 2
            x, y = (np.floor(v) + 0.5 if size % 2 else np.round(v) for v in (x, y))
        x0, x1 = int(np.floor(x - radius)) - 1, int(np.ceil(x + radius)) + 2
        y0, y1 = max(0, int(np.floor(y - radius)) - 1), min(h, int(np.ceil(y + radius)) + 2)
        if y1 <= y0 or x1 - x0 > w:
            return x0, y0, 0, 0
        cols, rows = np.arange(x0, x1), np.arange(y0, y1)
        distance = np.hypot(cols[None] + 0.5 - x, rows[:, None] + 0.5 - y)
        amount = np.clip((radius + 0.5 - distance) / max(1.0, 0.2 * radius), 0, 1).astype(np.float32)
        if fine:
            amount = (distance <= radius - 0.25 + 1e-6 if radius > 1 else np.maximum(
                np.abs(cols[None] + 0.5 - x), np.abs(rows[:, None] + 0.5 - y)) < radius).astype(np.float32)
        grid = np.ix_(rows, cols % w)
        if same_color:
            lab = cv2.cvtColor(self.image[grid], cv2.COLOR_BGR2LAB).astype(np.float32)
            difference = np.sqrt((((lab - self.color) * (0.7, 1.5, 1.5)) ** 2).sum(axis=2))
            amount = amount * np.clip((1.25 * same_color - difference) / (0.5 * same_color), 0, 1).astype(np.float32)
        before, cover = self._stroke_state(rows, cols % w, grid)
        self.settings = (tool, strength, target, radius, bool(same_color) or fine)
        box = (x0, x1, y0, y1)
        self.extent = box if self.extent is None else (min(self.extent[0], x0), max(self.extent[1], x1),
                                                       min(self.extent[2], y0), max(self.extent[3], y1))
        cover = np.maximum(cover, amount)
        self._store_cover(rows, cols % w, cover)
        goal = self._goal(before, grid, tool, strength, target)
        self.near[grid] = np.clip(before + (goal - before) * cover, 0, 4)
        return x0, y0, x1 - x0, y1 - y0

    def _goal(self, before, grid, tool, strength, target):
        if tool == "naeher":
            return before * (1 + strength) + 0.01 * strength
        if tool == "weiter":
            return before / (1 + strength)
        if tool == "farbe":
            return before + (target - before) * strength
        if tool == "original":
            return before + (self.original[grid] - before) * strength
        raise ValueError(tool)

    WORK = 700  # Rechengroesse fuer die Kantensuche

    def snap(self) -> tuple[int, int, int, int] | None:
        """Strich an die Kanten des Gegenstands anpassen: bis zur Kante auffuellen, Uebermaltes zuruecknehmen.

        Aus dem Strich lernt GrabCut die Farben des Gegenstands (auch mehrfarbig), aus der Umgebung die des
        Hintergrunds, und schneidet entlang der Bildkanten. Liefert den geaenderten Bereich.
        """
        if not self.stroke or self.settings is None or self.settings[4]:
            return None
        tool, strength, target, radius, _ = self.settings
        h, w = self.near.shape
        reach = max(12.0, 3.0 * radius)  # so weit wird hoechstens nachgefuellt
        x0, x1 = int(self.extent[0] - reach), int(self.extent[1] + reach)
        y0, y1 = max(0, int(self.extent[2] - reach)), min(h, int(self.extent[3] + reach))
        if x1 - x0 > w:
            return None
        rows, cols = np.arange(y0, y1), np.arange(x0, x1) % w
        grid = np.ix_(rows, cols)
        before, cover = self._stroke_state(rows, cols, grid)
        color = self.image[grid]
        factor = max(1.0, max(cover.shape) / self.WORK)
        size = (max(8, round(len(cols) / factor)), max(8, round(len(rows) / factor)))
        small_color = cv2.resize(color, size, interpolation=cv2.INTER_AREA) if factor > 1 else color
        small_cover = cv2.resize(cover, size, interpolation=cv2.INTER_AREA) if factor > 1 else cover
        painted = small_cover > 0.3
        if painted.sum() < 20:
            return None
        outside = cv2.distanceTransform((~painted).astype(np.uint8), cv2.DIST_L2, 3)
        core = max(1, round(0.6 * radius / factor))
        sure = cv2.erode((small_cover > 0.9).astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * core + 1, 2 * core + 1))) > 0
        mask = np.full(painted.shape, cv2.GC_PR_BGD, np.uint8)
        mask[painted] = cv2.GC_PR_FGD
        mask[outside > reach / factor] = cv2.GC_BGD
        # sicher nur, was auch farblich zum Startpunkt passt (die Pinselmitte kann ueber die Kante geraten)
        lab = cv2.cvtColor(small_color, cv2.COLOR_BGR2LAB).astype(np.float32)
        like_start = np.sqrt((((lab - self.color) * (0.7, 1.5, 1.5)) ** 2).sum(axis=2)) < 30
        mask[sure & like_start] = cv2.GC_FGD
        mask[[0, -1], :] = np.where(mask[[0, -1], :] == cv2.GC_FGD, cv2.GC_FGD, cv2.GC_BGD)
        mask[:, [0, -1]] = np.where(mask[:, [0, -1]] == cv2.GC_FGD, cv2.GC_FGD, cv2.GC_BGD)
        if not (mask == cv2.GC_BGD).any() or not ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).any():
            return None
        try:
            cv2.grabCut(small_color, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            return None
        inside = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.float32)
        if factor > 1:  # in voller Groesse an die Farbkanten legen
            from .repair import _enlarge

            lab = cv2.cvtColor(color.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            small_lab = cv2.cvtColor(small_color.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
            inside = (_enlarge(inside, small_lab, lab) > 0.5).astype(np.float32)
        amount = cv2.GaussianBlur(inside, (0, 0), 0.6)  # Kante einen halben Pixel weich wie im Bild
        goal = self._goal(before, grid, tool, strength, target)
        self.near[grid] = np.clip(before + (goal - before) * amount, 0, 4)
        self._store_cover(rows, cols, amount)
        return x0, y0, x1 - x0, y1 - y0

    TILE = 256

    def _stroke_state(self, rows, cols, grid):
        """Zustand vor dem Strich und bisherige Deckkraft, kachelweise gemerkt (spart Speicher)."""
        before, cover = np.empty((len(rows), len(cols)), np.float32), np.empty((len(rows), len(cols)), np.float32)
        for tile, inner, outer in self._tiles(rows, cols):
            if tile not in self.stroke:
                ty, tx = tile[0] * self.TILE, tile[1] * self.TILE
                part = self.near[ty:ty + self.TILE, tx:tx + self.TILE]
                self.stroke[tile] = (part.copy(), np.zeros(part.shape, np.float32))
            before[outer], cover[outer] = self.stroke[tile][0][inner], self.stroke[tile][1][inner]
        return before, cover

    def _store_cover(self, rows, cols, cover) -> None:
        for tile, inner, outer in self._tiles(rows, cols):
            self.stroke[tile][1][inner] = cover[outer]

    def _tiles(self, rows, cols):
        for ty in np.unique(rows // self.TILE):
            r = np.flatnonzero(rows // self.TILE == ty)
            for tx in np.unique(cols // self.TILE):
                c = np.flatnonzero(cols // self.TILE == tx)
                yield ((int(ty), int(tx)), np.ix_(rows[r] % self.TILE, cols[c] % self.TILE), np.ix_(r, c))

    def end(self) -> None:
        if self.stroke:
            self.touched = True
            self.undo_steps.append({tile: before for tile, (before, _) in self.stroke.items()})
            del self.undo_steps[:-self.UNDO_STEPS]
            self.redo_steps.clear()
        self.stroke = None

    def replace(self, rows, cols, mask, value) -> None:
        """Ersetzt die Tiefe unter der Maske in einem Schritt (Werkzeug Reparieren)."""
        self.stroke = {}
        grid = np.ix_(rows, cols)
        before, _ = self._stroke_state(rows, cols, grid)
        self.near[grid] = np.where(mask, value, before)
        self.end()

    # --- Rueckgaengig, Pipette, Ergebnis --------------------------------------------

    def _swap(self, source: list, other: list) -> bool:
        if not source:
            return False
        step, current = source.pop(), {}
        for (ty, tx), part in step.items():
            area = (slice(ty * self.TILE, ty * self.TILE + part.shape[0]),
                    slice(tx * self.TILE, tx * self.TILE + part.shape[1]))
            current[ty, tx] = self.near[area].copy()
            self.near[area] = part
        other.append(current)
        return True

    def undo(self) -> bool:
        return self._swap(self.undo_steps, self.redo_steps)

    def redo(self) -> bool:
        return self._swap(self.redo_steps, self.undo_steps)

    def pick(self, x: float, y: float) -> float:
        """Pipette: Tiefe genau an dieser Stelle."""
        h, w = self.near.shape
        return float(self.near[int(np.clip(y, 0, h - 1)), int(x) % w])

    @property
    def changed(self) -> bool:
        return not np.array_equal(self.near, self.original)

    def delta(self) -> np.ndarray:
        return self.near - self.original


def colorize(near: np.ndarray, limits=None) -> np.ndarray:
    """Tiefe als Farbe: rot = nah, blau = weit. Wurzel, damit auch Fernes unterscheidbar ist.

    limits: (weit, nah) verteilt alle Farben auf diesen Bereich.
    """
    value = np.sqrt(np.clip(near / 1.8, 0, 1))
    if limits is not None:
        low, high = (np.sqrt(np.clip(limit / 1.8, 0, 1)) for limit in limits)
        value = np.clip((value - low) / max(high - low, 0.02), 0, 1)
    return cv2.applyColorMap((value * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def save_edit(path, delta: np.ndarray, seconds: float = 0.0) -> None:
    """Korrektur platzsparend ablegen (halbe Genauigkeit, gepackt)."""
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as file:
        np.savez_compressed(file, delta=delta.astype(np.float16), seconds=seconds)
    partial.replace(path)


def load_edit(path) -> tuple[np.ndarray, float]:
    with np.load(path) as data:
        return data["delta"].astype(np.float32), float(data["seconds"])
