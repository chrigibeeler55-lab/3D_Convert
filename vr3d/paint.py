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
        cover = np.maximum(cover, amount)
        self._store_cover(rows, cols % w, cover)
        if tool == "naeher":
            goal = before * (1 + strength) + 0.01 * strength
        elif tool == "weiter":
            goal = before / (1 + strength)
        elif tool == "farbe":
            goal = before + (target - before) * strength
        elif tool == "original":
            goal = before + (self.original[grid] - before) * strength
        else:
            raise ValueError(tool)
        self.near[grid] = np.clip(before + (goal - before) * cover, 0, 4)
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
