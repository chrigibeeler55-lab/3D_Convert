"""Personen finden und ihre Tiefe inklusive Kopf und Haaren sauber nachrechnen.

Im ganzen Panorama ist ein Kopf nur wenige Pixel gross, und die Tiefen-KI verliert ihn
leicht. Darum wird jede Person gesucht, verfolgt und einzeln herangezoomt berechnet.
Personensuche: YOLOX-s (Apache-2.0), laeuft ueber OpenCV auf dem Prozessor.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
MODEL_HASH = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "yolox_s.onnx"

TILE = 640               # Eingabegroesse von YOLOX
CROP = (336, 420)        # Groesse einer herangezoomten Person fuer die Tiefen-KI
MAX_PEOPLE = 16
MIN_HEIGHT, MAX_HEIGHT = 2.5, 85.0  # Groesse im Bild in Grad


def load_detector():
    """Laedt die Personensuche; beim ersten Mal mit Download (36 MB) und Pruefsumme."""
    if not MODEL_FILE.exists():
        print("Lade Personen-Erkennung (einmalig, 36 MB) ...", flush=True)
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != MODEL_HASH:
            raise RuntimeError("Der Download der Personen-Erkennung ist beschaedigt.")
        MODEL_FILE.parent.mkdir(exist_ok=True)
        partial = MODEL_FILE.with_suffix(".part")
        partial.write_bytes(data)
        partial.replace(MODEL_FILE)
    net = cv2.dnn.readNetFromONNX(np.fromfile(MODEL_FILE, np.uint8))
    return Detector(net)


class Detector:
    """Sucht Personen rund um den Horizont. Rahmen: x, y, Breite, Hoehe in Grad."""

    def __init__(self, net):
        self.net = net
        cells, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.mgrid[0:TILE // stride, 0:TILE // stride]
            cells.append(np.stack([x.ravel(), y.ravel()], axis=1))
            strides.append(np.full((x.size, 1), stride))
        self.cells, self.strides = np.concatenate(cells), np.concatenate(strides)

    def __call__(self, frame: np.ndarray) -> list[tuple[np.ndarray, float]]:
        boxes, scores = [], []
        # Kleine Kacheln fuer entfernte, grosse fuer nahe Personen: (Groesse, Schritt, oben) in Grad
        for size, step, top in ((60, 45, 68), (120, 90, 45)):
            pixels = TILE / size
            pano = cv2.resize(frame, (round(360 * pixels), round(180 * pixels)), interpolation=cv2.INTER_AREA)
            pano = np.hstack([pano, pano[:, :TILE]])
            for left in range(0, 360, step):
                y, x = round(top * pixels), round(left * pixels)
                for box, score in self._detect(pano[y:y + TILE, x:x + TILE]):
                    # Am Kachelrand angeschnittene Personen liefert die Nachbarkachel vollstaendig.
                    if box[0] > 3 and box[0] + box[2] < TILE - 3:
                        boxes.append(box / pixels + (left, top, 0, 0))
                        scores.append(score)
        result = []
        for i in np.argsort(scores)[::-1]:
            if all(overlap(boxes[i], other) < 0.6 for other, _ in result):
                result.append((boxes[i], float(scores[i])))
        return result

    def _detect(self, tile: np.ndarray):
        self.net.setInput(tile.transpose(2, 0, 1)[None].astype(np.float32))
        out = self.net.forward()[0]
        score = out[:, 4] * out[:, 5]  # Klasse 0 = Person
        keep = score > 0.15
        center = (out[keep, :2] + self.cells[keep]) * self.strides[keep]
        size = np.exp(out[keep, 2:4]) * self.strides[keep]
        boxes, score = np.hstack([center - size / 2, size]), score[keep]
        if len(boxes):
            for i in np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), 0.15, 0.5)).ravel():
                yield boxes[int(i)], score[int(i)]


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Gemeinsame Flaeche, bezogen auf den kleineren Rahmen; rechnet ueber die Bildnaht hinweg."""
    shift = (a[0] + a[2] / 2 - b[0] - b[2] / 2 + 180) % 360 - 180
    w = (a[2] + b[2]) / 2 - abs(shift)
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if min(w, a[2], b[2]) <= 0 or h <= 0:
        return 0.0
    return min(w, a[2], b[2]) * h / min(a[2] * a[3], b[2] * b[3])


@dataclass(eq=False)
class Person:
    box: np.ndarray
    hits: int = 1
    missing: int = 0
    near: float | None = None
    strength: float = 0.0  # weiches Ein- und Ausblenden statt eines Sprungs


class People:
    """Verfolgt Personen und traegt sie als zusammenhaengende Koerper in die Tiefe ein."""

    def __init__(self, detector, model):
        self.detector, self.model = detector, model
        self.reset()

    def reset(self) -> None:
        self.persons: list[Person] = []
        self.count = 0

    def __call__(self, frame: np.ndarray, near: np.ndarray):
        """Liefert die verbesserte Tiefe und eine Karte, wo sicher Personen sind (oder None)."""
        if frame.dtype == np.uint16:
            frame = (frame >> 8).astype(np.uint8)
        if self.count % 2 == 0:
            self._track(self.detector(frame))
        self.count += 1
        active = [p for p in self.persons if p.hits > 1 and MIN_HEIGHT < p.box[3] < MAX_HEIGHT]
        active = sorted(active, key=lambda p: -p.box[3])[:MAX_PEOPLE]
        if not active:
            return near, None
        result, solid = near.copy(), np.zeros_like(near)
        for person in active:
            step = 0.15 if person.missing < 3 else -0.25
            person.strength = float(np.clip(person.strength + step, 0, 1))
        for person in reversed(active):  # kleine (ferne) zuerst, nahe liegen darueber
            self._draw(person, frame, near, result, solid)
        return result, solid

    def _track(self, found) -> None:
        first = self.count == 0
        free = list(self.persons)
        for box, score in found:
            match = max(free, key=lambda p: overlap(p.box, box), default=None)
            if match is not None and overlap(match.box, box) > 0.5 and 0.6 < box[3] / match.box[3] < 1.6:
                free.remove(match)
                match.box, match.hits, match.missing = box, match.hits + 1, 0
            elif score > 0.4:
                self.persons.append(Person(box, hits=2 if first else 1, strength=float(first)))
        for person in free:  # kurz nicht erkannt: Person trotzdem noch behalten
            person.missing += 1
        self.persons = [p for p in self.persons if p.missing <= 5]

    def _draw(self, person: Person, frame: np.ndarray, near: np.ndarray, result: np.ndarray, solid: np.ndarray) -> None:
        x, y, w, h = person.box
        # Ausschnitt mit Umgebung, passend zum Seitenverhaeltnis der KI-Eingabe
        crop_h = max(h * 1.35, w * 1.5 * CROP[1] / CROP[0])
        crop_w = crop_h * CROP[0] / CROP[1]
        left, top = x + w / 2 - crop_w / 2, y + h / 2 - crop_h / 2
        region = (left, top, crop_w, crop_h)
        depth = np.asarray(self.model(_cut(frame, region, CROP)), np.float32)
        here = _cut(near, region, CROP)

        # Rahmen der Person im Ausschnitt
        sx, sy = CROP[0] / crop_w, CROP[1] / crop_h
        x0, x1 = (x - left) * sx, (x + w - left) * sx
        y0, y1 = (y - top) * sy, (y + h - top) * sy
        rows, cols = np.arange(CROP[1])[:, None], np.arange(CROP[0])[None]
        torso = ((rows > y0 + 0.22 * (y1 - y0)) & (rows < y0 + 0.5 * (y1 - y0))
                 & (cols > x0 + 0.35 * (x1 - x0)) & (cols < x0 + 0.65 * (x1 - x0)))
        outside = ((cols < x0) | (cols > x1)).ravel()
        if torso.sum() < 20 or outside.sum() < 20:
            return
        body = float(np.median(depth[torso]))
        # Hintergrund je Zeile, denn der Boden wird nach unten hin immer naeher
        behind = cv2.blur(np.percentile(depth[:, outside], 25, axis=1).astype(np.float32)[:, None], (1, 9))
        contrast = body - float(behind[:CROP[1] // 2].min())
        value = float(np.median(here[torso]))
        here_behind = np.percentile(here[:, outside], 25, axis=1)[:, None]
        if contrast <= 1e-3 or value < 1.1 * float(np.median(here_behind[int(y0):int((y0 + y1) / 2)])):
            return  # hebt sich nicht ab, z. B. ein Plakat an der Wand
        person.near = value if person.near is None else 0.8 * person.near + 0.2 * value

        # Person = deutlich vor dem Hintergrund, aber nicht viel naeher als der Koerper.
        # Der Kern braucht fast Koerpertiefe, sonst verschmilzt er mit jemandem dahinter.
        # Am Kopf gilt weniger, und rund um den Kern zaehlt auch der weiche Rand dazu.
        gap = body - behind
        frame_zone = ((cols > x0 - 0.12 * (x1 - x0)) & (cols < x1 + 0.12 * (x1 - x0)) & (rows > y0 - 0.06 * (y1 - y0))
                      & (gap > 0.15 * contrast) & (depth < body + 0.5 * contrast))
        head = (rows < y0 + 0.22 * (y1 - y0)) & (np.abs(cols - (x0 + x1) / 2) < 0.3 * (x1 - x0))
        core = frame_zone & (depth > behind + np.where(head, 0.62, 0.74) * gap)
        rim = cv2.dilate(core.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        mask = core | (rim & frame_zone & (depth > behind + 0.5 * gap))
        _, labels = cv2.connectedComponents(mask.astype(np.uint8))
        inside = labels[torso & mask]
        if not len(inside):
            return
        # Minimal erweitern, damit feine Haare dazugehoeren
        mask = cv2.dilate((labels == np.bincount(inside).argmax()).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        # Ferne Personen sind praktisch flach, nahe behalten ihr Relief
        relief = 0.15 * float(np.clip((h - 12) / 30, 0, 1))
        shape = person.near * np.clip(1 + (depth - body) / max(body, 1e-3), 1 - relief, 1 + relief)
        # Neben der Person darf kein Rest der alten, ungenauen Silhouette stehen bleiben
        zone = ((cols > x0 - 0.35 * (x1 - x0)) & (cols < x1 + 0.35 * (x1 - x0))
                & (rows > y0 - 0.12 * (y1 - y0)) & (gap > 0.15 * contrast))
        halo = zone & ~mask & (depth < behind + 0.3 * gap) & (here > here_behind + 0.1 * (person.near - here_behind))
        _paste(result, region, np.where(mask, shape, here_behind), (mask | halo) * person.strength)
        _paste(solid, region, np.ones_like(depth), mask * person.strength)


def _cut(img: np.ndarray, region, size) -> np.ndarray:
    """Schneidet einen Bereich (in Grad) aus dem Panorama, auch ueber die Naht hinweg."""
    height, width = img.shape[:2]
    left, top, w, h = region
    x0, x1 = int(np.floor(left / 360 * width)) - 2, int(np.ceil((left + w) / 360 * width)) + 2
    y0, y1 = int(np.floor(top / 180 * height)) - 2, int(np.ceil((top + h) / 180 * height)) + 2
    part = img[np.clip(np.arange(y0, y1), 0, height - 1)][:, np.arange(x0, x1) % width]
    scale_x, scale_y = w / 360 * width / size[0], h / 180 * height / size[1]
    if scale_y > 1.5:  # nahe Person: vor dem Verkleinern glaetten
        part = cv2.blur(part, (max(1, round(scale_x)), max(1, round(scale_y))))
    move = np.array([[scale_x, 0, left / 360 * width - x0 + scale_x / 2 - 0.5],
                     [0, scale_y, top / 180 * height - y0 + scale_y / 2 - 0.5]])
    return cv2.warpAffine(part, move, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _paste(target: np.ndarray, region, value: np.ndarray, mask: np.ndarray) -> None:
    """Blendet die Werte entsprechend der Maske (0..1) in das Panorama ein."""
    height, width = target.shape
    left, top, w, h = region
    xs = np.arange(int(np.ceil(left / 360 * width)), int((left + w) / 360 * width))
    ys = np.arange(max(0, int(np.ceil(top / 180 * height))), min(height, int((top + h) / 180 * height)))
    if not len(xs) or not len(ys):
        return
    sx, sy = value.shape[1] / (w / 360 * width), value.shape[0] / (h / 180 * height)
    map_x = np.broadcast_to((xs + 0.5 - left / 360 * width) * sx - 0.5, (len(ys), len(xs))).astype(np.float32)
    map_y = np.broadcast_to(((ys + 0.5 - top / 180 * height) * sy - 0.5)[:, None], map_x.shape).astype(np.float32)

    def sample(img):
        return cv2.remap(img.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    amount = sample(mask)
    grid = np.ix_(ys, xs % width)
    target[grid] = target[grid] * (1 - amount) + sample(value) * amount
