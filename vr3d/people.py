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
            # In einer Menge verdecken sich Leute stark: nur echte Doppelfunde verwerfen.
            if all(similarity(boxes[i], other) < 0.55 for other, _ in result):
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


def _unwrap(box: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Gleicher Rahmen, aber ohne 360-Grad-Sprung gegenueber der Referenz."""
    return box + (round((reference[0] - box[0]) / 360) * 360, 0, 0, 0)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Gemeinsame Flaeche / Gesamtflaeche; rechnet ueber die Bildnaht hinweg."""
    shift = (a[0] + a[2] / 2 - b[0] - b[2] / 2 + 180) % 360 - 180
    w = (a[2] + b[2]) / 2 - abs(shift)
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if min(w, a[2], b[2]) <= 0 or h <= 0:
        return 0.0
    common = min(w, a[2], b[2]) * h
    return common / (a[2] * a[3] + b[2] * b[3] - common)


@dataclass(eq=False)
class Person:
    box: np.ndarray
    hits: int = 1
    missing: int = 0
    near: float | None = None
    strength: float = 0.0  # weiches Ein- und Ausblenden statt eines Sprungs


@dataclass(eq=False)
class Job:
    """Ergebnis fuer eine Person, bereit zum Eintragen ins Panorama."""
    near: float
    strength: float
    region: tuple
    shape: np.ndarray   # Tiefe des Koerpers
    mask: np.ndarray    # Umriss
    halo: np.ndarray    # Bereich, in dem der Hintergrund bereinigt wird
    behind: np.ndarray  # Tiefe dieses Hintergrunds


class People:
    """Verfolgt Personen und traegt sie als zusammenhaengende Koerper in die Tiefe ein."""

    def __init__(self, detector, model):
        self.detector, self.model = detector, model
        self.reset()

    def reset(self) -> None:
        self.persons: list[Person] = []
        self.count = 0
        self.last = None  # (Personenkarte, Tiefe) des letzten Bilds

    def __call__(self, frame: np.ndarray, near: np.ndarray, motion=None, trust=None):
        """Liefert die verbesserte Tiefe und eine Karte der Personen samt Umgebung (oder None).

        motion/trust: Bewegung zum letzten Bild, damit Umrisse ueber die Zeit ruhig bleiben.
        """
        if frame.dtype == np.uint16:
            frame = (frame >> 8).astype(np.uint8)
        if self.count % 2 == 0:
            self._track(self.detector(frame))
        self.count += 1
        active = [p for p in self.persons if p.hits > 1 and MIN_HEIGHT < p.box[3] < MAX_HEIGHT]
        for person in active:
            step = 0.15 if person.missing < 3 else -0.25
            person.strength = float(np.clip(person.strength + step, 0, 1))
        if not active and self.last is None:
            return near, None

        regions = [_region(p.box) for p in active]
        depths = _run(self.model, [_cut(frame, region, CROP) for region in regions])
        jobs = [self._shape(p, region, depth, near) for p, region, depth in zip(active, regions, depths)]
        jobs = sorted((job for job in jobs if job is not None), key=lambda job: job.near)
        clean, value = near.copy(), near.copy()
        solid, power = np.zeros_like(near), np.zeros_like(near)
        for job in jobs:
            _paste(clean, job.region, job.behind, job.halo * job.strength)
        for job in jobs:  # ferne zuerst, nahe liegen darueber
            _paste(value, job.region, job.shape, job.mask)
            _paste(power, job.region, np.full_like(job.shape, job.strength), job.mask)
            _paste(solid, job.region, np.ones_like(job.shape), job.mask)
        # Koerpertiefe etwas ueber den Umriss hinaus fortsetzen
        sure, sigma = (solid > 0.7).astype(np.float32), near.shape[1] / 500
        spread = cv2.GaussianBlur(sure, (0, 0), sigma)
        edge = (sure == 0) & (spread > 1e-3)
        value, power = (np.where(edge, cv2.GaussianBlur(img * sure, (0, 0), sigma) / np.maximum(spread, 1e-4), img)
                        .astype(np.float32) for img in (value, power))
        solid, value, power = self._steady(solid, value, power, motion, trust)
        return _soft_edges(clean, value, power, cv2.GaussianBlur(solid, (0, 0), near.shape[1] / 2000))

    def _track(self, found) -> None:
        first = self.count == 0
        pairs = sorted(((similarity(p.box, box), i, k) for i, p in enumerate(self.persons)
                        for k, (box, _) in enumerate(found)), reverse=True)
        used, taken = set(), set()
        for score, i, k in pairs:  # beste Uebereinstimmung zuerst, wichtig im Gedraenge
            if score < 0.3:
                break
            if i in used or k in taken:
                continue
            used.add(i)
            taken.add(k)
            person = self.persons[i]
            person.box = 0.4 * person.box + 0.6 * _unwrap(found[k][0], person.box)
            person.hits, person.missing = person.hits + 1, 0
        for i, person in enumerate(self.persons):  # kurz nicht erkannt: trotzdem noch behalten
            if i not in used:
                person.missing += 1
        self.persons = [p for p in self.persons if p.missing <= 5]
        self.persons += [Person(box, hits=2 if first else 1, strength=float(first))
                         for k, (box, score) in enumerate(found) if k not in taken and score > 0.3]

    def _shape(self, person: Person, region, depth: np.ndarray, near: np.ndarray):
        """Trennt die Person in ihrem Ausschnitt vom Hintergrund."""
        x, y, w, h = person.box
        left, top, crop_w, crop_h = region
        here = _cut(near, region, CROP)
        sx, sy = CROP[0] / crop_w, CROP[1] / crop_h
        x0, x1 = (x - left) * sx, (x + w - left) * sx
        y0, y1 = (y - top) * sy, (y + h - top) * sy
        rows, cols = np.arange(CROP[1])[:, None], np.arange(CROP[0])[None]
        torso = ((rows > y0 + 0.22 * (y1 - y0)) & (rows < y0 + 0.5 * (y1 - y0))
                 & (cols > x0 + 0.35 * (x1 - x0)) & (cols < x0 + 0.65 * (x1 - x0)))
        outside = ((cols < x0) | (cols > x1)).ravel()
        if torso.sum() < 20 or outside.sum() < 20:
            return None
        body = float(np.median(depth[torso]))
        # Hintergrund je Zeile, denn der Boden wird nach unten hin immer naeher. Der niedrige
        # Anteil findet ihn auch zwischen dicht stehenden Personen.
        behind = cv2.blur(np.percentile(depth[:, outside], 15, axis=1).astype(np.float32)[:, None], (1, 9))
        contrast = body - float(behind[:CROP[1] // 2].min())
        value = float(np.median(here[torso]))
        here_behind = np.percentile(here[:, outside], 15, axis=1)[:, None]
        if contrast <= 1e-3 or value < 1.1 * float(np.median(here_behind[int(y0):int((y0 + y1) / 2)])):
            return None  # hebt sich nicht ab, z. B. ein Plakat an der Wand
        person.near = value if person.near is None else 0.85 * person.near + 0.15 * value

        # Person = deutlich vor dem Hintergrund, aber nicht viel naeher als der Koerper.
        # Der Kern braucht fast Koerpertiefe, sonst verschmilzt er mit jemandem dahinter.
        # Am Kopf gilt weniger, und rund um den Kern zaehlt auch der weiche Rand dazu.
        gap = body - behind
        zone = ((cols > x0 - 0.12 * (x1 - x0)) & (cols < x1 + 0.12 * (x1 - x0)) & (rows > y0 - 0.06 * (y1 - y0))
                & (gap > 0.15 * contrast) & (depth < body + 0.5 * contrast))
        head = (rows < y0 + 0.22 * (y1 - y0)) & (np.abs(cols - (x0 + x1) / 2) < 0.3 * (x1 - x0))
        core = zone & (depth > behind + np.where(head, 0.62, 0.74) * gap)
        rim = cv2.dilate(core.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        mask = core | (rim & zone & (depth > behind + 0.5 * gap))
        _, labels = cv2.connectedComponents(mask.astype(np.uint8))
        inside = labels[torso & mask]
        if not len(inside):
            return None
        # Minimal erweitern, damit feine Haare dazugehoeren
        mask = cv2.dilate((labels == np.bincount(inside).argmax()).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

        # Ferne Personen sind praktisch flach, nahe behalten ihr Relief
        relief = 0.15 * float(np.clip((h - 12) / 30, 0, 1))
        shape = person.near * np.clip(1 + (depth - body) / max(body, 1e-3), 1 - relief, 1 + relief)
        # Neben der Person darf kein Rest der alten, ungenauen Silhouette stehen bleiben
        around = ((cols > x0 - 0.35 * (x1 - x0)) & (cols < x1 + 0.35 * (x1 - x0))
                  & (rows > y0 - 0.12 * (y1 - y0)) & (gap > 0.35 * contrast))
        halo = around & (mask | ((depth < behind + 0.3 * gap)
                                 & (here > here_behind + 0.3 * (person.near - here_behind))))
        return Job(person.near, person.strength, region, shape.astype(np.float32), mask.astype(np.float32),
                   cv2.blur(halo.astype(np.float32), (9, 9)), np.broadcast_to(here_behind, depth.shape))

    def _steady(self, solid, value, power, motion, trust):
        """Mittelt Umriss und Tiefe mit dem letzten Bild, der Bewegung nachgefuehrt."""
        if self.last is not None and motion is not None:
            h, w = solid.shape
            pad = w // 20
            motion = cv2.blur(motion, (9, 9))  # ein Koerper bewegt sich gleichmaessig
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            old_solid, old_value, old_power = (
                cv2.remap(cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_WRAP), xs + motion[..., 0] + pad,
                          ys + motion[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                for img in self.last)
            # Wo die Person nur noch im alten Bild ist, gilt deren alte Tiefe.
            gone = (power < 0.02) & (old_solid > 0.05)
            value, power = np.where(gone, old_value, value), np.where(gone, old_power, power)
            keep = (0.55 * np.clip(2 * trust, 0, 1)).astype(np.float32)
            solid = solid * (1 - keep) + old_solid * keep
        self.last = (solid, value, power) if solid.max() > 0.02 else None
        return solid, value, power


def _region(box) -> tuple:
    """Ausschnitt mit Umgebung, passend zum Seitenverhaeltnis der KI-Eingabe."""
    x, y, w, h = box
    crop_h = max(h * 1.35, w * 1.5 * CROP[1] / CROP[0])
    crop_w = crop_h * CROP[0] / CROP[1]
    return x + w / 2 - crop_w / 2, y + h / 2 - crop_h / 2, crop_w, crop_h


def _run(model, crops) -> list[np.ndarray]:
    """Rechnet viele Personen stapelweise, wenn das Modell es kann (Grafikkarte)."""
    if hasattr(model, "batch"):
        return model.batch(crops)
    return [np.asarray(model(crop), np.float32) for crop in crops]


def _soft_edges(near, value, power, solid):
    """Setzt Personen vor den Hintergrund und laesst die Tiefe daneben weich auslaufen.

    Ein harter Sprung reisst das Bild an der Kante auf; bei Bewegung flimmert das. Mit
    einem weichen Auslauf wird der Hintergrund neben der Person nur minimal gedehnt.
    """
    inside = (solid > 0.5).astype(np.uint8)
    if not inside.any():
        return near, None
    pad = near.shape[1] // 40

    def wrap(img):
        return cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_WRAP)

    distance, labels = cv2.distanceTransformWithLabels(
        1 - wrap(inside), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    distance, hit = distance[:, pad:-pad], wrap(inside) > 0

    def from_nearest_person(img):
        lookup = np.zeros(labels.max() + 1, np.float32)
        lookup[labels[hit]] = wrap(img)[hit]
        return cv2.blur(lookup[labels], (9, 9))[:, pad:-pad]

    jump = np.maximum(from_nearest_person(value) - near, 0)
    power = np.where(inside > 0, power, from_nearest_person(power))
    # Breite des Auslaufs waechst mit dem Tiefensprung (1.0 entspricht rund 1.2 Grad je Auge)
    reach = np.clip(near.shape[1] / 360 * (1 + 3 * 1.2 * jump), 4, pad)
    t = np.clip(1 - distance / reach, 0, 1)
    amount = np.clip((solid - 0.2) / 0.6, 0, 1)
    result = np.maximum(near + (np.maximum(value, near * 0.9) - near) * amount, near + jump * t * t * (3 - 2 * t))
    result = near + (result - near) * power

    # Umgebung, in der nichts mehr nachgeschaerft oder nachjustiert wird (mindestens rund 1 Grad)
    zone = np.clip((1.4 * reach - distance) / (0.4 * reach), 0, 1) * (distance < pad) * power
    zone = zone.astype(np.float32)
    return np.where(zone > 0, cv2.GaussianBlur(result.astype(np.float32), (3, 3), 0), result).astype(np.float32), zone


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
