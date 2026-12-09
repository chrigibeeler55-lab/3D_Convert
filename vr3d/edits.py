"""Korrekturen aus dem Tiefen-Editor speichern, finden und im Video mitfuehren."""
from __future__ import annotations

import re
import threading
from pathlib import Path

import cv2
import numpy as np

from .paint import load_edit, save_edit


def edit_path(source: Path, seconds: float = 0.0) -> Path:
    return source.with_name(f"{source.name}_tiefe_{seconds:g}s.npz" if seconds else f"{source.name}_tiefe.npz")


def find_edits(source: Path) -> list[tuple[float, np.ndarray]]:
    """Alle gespeicherten Korrekturen zu dieser Datei, nach Zeit sortiert."""
    pattern = re.compile(re.escape(source.name) + r"_tiefe(_[\d.]+s)?\.npz")
    found = []
    for path in source.parent.iterdir():
        if pattern.fullmatch(path.name):
            delta, seconds = load_edit(path)
            found.append((seconds, delta))
    return sorted(found, key=lambda item: item[0])


_WRITING = threading.Lock()  # der Editor speichert laufend im Hintergrund


def store_edit(source: Path, delta: np.ndarray, seconds: float = 0.0) -> None:
    with _WRITING:
        _store(source, delta, seconds)


def _store(source: Path, delta: np.ndarray, seconds: float) -> None:
    path = edit_path(source, seconds)
    if seconds or np.any(delta):
        save_edit(path, delta, seconds)
    else:  # alles zurueckgenommen
        path.unlink(missing_ok=True)


def apply_delta(depth, delta: np.ndarray, people_delta: np.ndarray | None = None, width: int = 0) -> None:
    """Addiert die Korrektur auf Hintergrund, Personen und freigestellte Teile.

    width: Breite des Originalbilds, in dem die freigestellten Teile liegen.
    """
    h, w = depth.near.shape
    fit = cv2.resize(delta, (w, h), interpolation=cv2.INTER_AREA)
    depth.near = np.maximum(depth.near + fit, 0).astype(np.float32)
    front = depth.front
    if front is None:
        return
    if front.near is not None:
        extra = fit if people_delta is None else people_delta
        front.near = np.maximum(front.near + extra, 0).astype(np.float32)
    for patch in front.patches if width else ():
        tall, wide = patch.alpha.shape
        scale_x, scale_y = delta.shape[1] / width, delta.shape[0] / (width / 2)
        rows = np.clip(((patch.y + np.arange(tall)) * scale_y).astype(int), 0, delta.shape[0] - 1)
        cols = (((patch.x + np.arange(wide)) % width) * scale_x).astype(int)
        patch.near = np.round(np.maximum(patch.near + delta[np.ix_(rows, cols)], 0), 2).astype(np.float32)


class MovingEdits:
    """Fuehrt Korrekturen im Video mit der Bewegung mit, bis zur naechsten Korrektur oder zum Schnitt."""

    def __init__(self, edits, fps: float):
        self.waiting = [(round(seconds * fps), delta) for seconds, delta in edits]
        self.frame = 0
        self.scene = self.people = None  # Korrektur an der Umgebung / an Personen

    def cut(self) -> None:
        self.scene = self.people = None

    def __call__(self, depth) -> None:
        h, w = depth.near.shape
        cover = depth.front.cover if depth.front is not None else None
        if self.scene is not None and depth.motion is not None and depth.motion.any():
            motion = depth.motion
            calm = motion
            if depth.people is not None:  # vorbeigehende Personen duerfen die Umgebung nicht mitziehen
                camera = np.median(motion[::8, ::8].reshape(-1, 2), axis=0)
                calm = np.where((depth.people > 0.02)[..., None], camera, motion).astype(np.float32)
            self.scene = _warp(self.scene, calm)
            if self.people is not None:
                self.people = _warp(self.people, cv2.blur(motion, (9, 9)))
        while self.waiting and self.waiting[0][0] <= self.frame:
            delta = cv2.resize(self.waiting.pop(0)[1], (w, h), interpolation=cv2.INTER_AREA)
            on_person = cover > 0.5 if cover is not None else np.zeros((h, w), bool)
            self.scene = np.where(on_person, 0, delta).astype(np.float32)
            self.people = np.where(on_person, delta, 0).astype(np.float32) if on_person.any() else None
        self.frame += 1
        if self.scene is not None:
            apply_delta(depth, self.scene, self.people if self.people is not None else np.zeros((h, w), np.float32))


def _warp(img, motion):
    h, w = img.shape
    pad = w // 20
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    return cv2.remap(cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_WRAP), xs + motion[..., 0] + pad,
                     ys + motion[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
