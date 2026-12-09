"""KI-Tiefenschaetzung aus unverzerrten Ansichten und zeitliche Glaettung.

Nur hier wird verkleinert, und zwar ausschliesslich eine temporaere Kopie.
Ergebnis: relative Naehe je Pixel, 0.0 = weit weg, 1.0 = ganz nah.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import room, scene
from .details import add_thin_objects
from .layers import Front

PATCH = 14  # Depth Anything arbeitet in 14x14-Pixel-Kacheln


def wrap_pad(img: np.ndarray, pad: int) -> np.ndarray:
    """Haengt den linken Bildrand rechts an und umgekehrt."""
    return cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_WRAP)


class PanoramaViews:
    """Zerlegt das 360-Grad-Bild in normale Blickrichtungen und setzt die Tiefe zusammen.

    Tiefen-KIs kennen nur normale Fotos. Im verzerrten 360-Grad-Bild schaetzen sie
    z. B. eine Saeule oben anders ein als unten. Darum sieht die KI sechs waagrechte
    Ansichten (90 Grad breit, je 30 Grad Ueberlappung).

    Gespeichert wird 1 / waagrechte Entfernung. Dieser Wert ist an senkrechten
    Objekten von oben bis unten gleich, genau wie die Parallaxe beim echten Sehen.
    Die Ansichten bilden einen Ring, es gibt also keine Naht auf der Rueckseite.
    """
    COUNT, FOV = 6, math.radians(90)

    def __init__(self, view_width: int):
        self.vw = max(8, round(view_width / PATCH)) * PATCH
        self.vh = round(self.vw * 1.43 / PATCH) * PATCH  # rund +-55 Grad hoch
        focal = self.vw / 2 / math.tan(self.FOV / 2)
        self.width = round(focal * 2 * math.pi * 1.25 / 40) * 40
        self.height = self.width // 2
        self.centers = [(k + 0.5) * 2 * math.pi / self.COUNT - math.pi for k in range(self.COUNT)]

        # Richtung jedes Pixels einer Ansicht
        self.side = np.arctan((np.arange(self.vw) + 0.5 - self.vw / 2) / focal)
        down = (np.arange(self.vh) + 0.5 - self.vh / 2) / focal
        self.latitude = -np.arctan(down[:, None] * np.cos(self.side)[None])

        # Rueckweg: Wo liegt jedes Panorama-Pixel in den Ansichten?
        lon = (np.arange(self.width) + 0.5) / self.width * 2 * math.pi - math.pi
        lat = math.pi / 2 - (np.arange(self.height) + 0.5) / self.height * math.pi
        tan_lat = np.tan(np.clip(lat, -1.45, 1.45))[:, None]
        self.maps, self.cosines, self.below, weights = [], [], [], []
        for center in self.centers:
            delta = (lon - center + math.pi) % (2 * math.pi) - math.pi
            inside = np.abs(delta) < self.FOV / 2
            delta = np.where(inside, delta, 0)
            x = np.tan(delta) * focal + self.vw / 2 - 0.5
            y = -tan_lat / np.cos(delta)[None] * focal + self.vh / 2 - 0.5
            self.maps.append((np.broadcast_to(x, y.shape).astype(np.float32),
                              np.clip(y, 0, self.vh - 1).astype(np.float32)))
            # Unterhalb des Bildrands: Boden als Ebene fortsetzen
            self.below.append(np.maximum((y + 0.5 - self.vh / 2) / (self.vh / 2), 1).astype(np.float32))
            self.cosines.append(np.cos(delta))
            t = np.clip((self.FOV / 2 - np.abs(delta)) / (self.FOV - 2 * math.pi / self.COUNT), 0, 1)
            weights.append(t * t * (3 - 2 * t) * inside)
        self.weights = np.array(weights) / np.sum(weights, axis=0)

    def split(self, pano: np.ndarray) -> list[np.ndarray]:
        pad = self.width // 4
        padded = wrap_pad(pano, pad)
        y = ((0.5 - self.latitude / math.pi) * self.height - 0.5).astype(np.float32)
        views = []
        for center in self.centers:
            x = (center + self.side + math.pi) / (2 * math.pi) * self.width - 0.5 + pad
            views.append(cv2.remap(padded, np.broadcast_to(x, y.shape).astype(np.float32), y,
                                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        return views

    def layers(self, depths) -> list[np.ndarray]:
        return [cv2.remap(depth * np.cos(self.side).astype(np.float32), *maps, cv2.INTER_LINEAR)
                for depth, maps in zip(depths, self.maps)]

    def merge(self, depths: list[np.ndarray]) -> np.ndarray:
        """Gleicht die Ansichten aneinander an und blendet sie ineinander."""
        layers = self.layers(depths)
        gain, offset = self._match(layers)
        return sum(np.maximum(layer * g + o * cos, 0) * below * w for layer, g, o, cos, below, w
                   in zip(layers, gain, offset, self.cosines, self.below, self.weights)).astype(np.float32)

    def _match(self, layers):
        """Die KI liefert je Ansicht einen eigenen Massstab. Gesucht sind Faktor und
        Versatz, bei denen benachbarte Ansichten in der Ueberlappung uebereinstimmen."""
        n, rows = self.COUNT, slice(self.height // 4, self.height * 3 // 4, 6)
        unit = float(np.median([layer[rows].mean() for layer in layers])) + 1e-6
        equations = []
        for k in range(n):
            j = (k + 1) % n
            cols = np.flatnonzero((self.weights[k] > 0.1) & (self.weights[j] > 0.1))[::6]
            a, b = layers[k][rows][:, cols], layers[j][rows][:, cols]
            block = np.zeros((a.size, 2 * n))
            block[:, k], block[:, j] = a.ravel(), -b.ravel()
            block[:, n + k] = np.broadcast_to(self.cosines[k][cols] * unit, a.shape).ravel()
            block[:, n + j] = -np.broadcast_to(self.cosines[j][cols] * unit, a.shape).ravel()
            equations.append(block / (np.maximum(a, b).ravel() + 0.1 * unit)[:, None])
        equations = np.vstack(equations)
        # Nebenbedingungen: mittlerer Faktor 1, Faktoren nahe 1, Versatz nahe 0
        strength = math.sqrt(len(equations))
        prior = np.diag([0.1 * strength] * n + [strength] * n)
        mean = np.array([[strength] * n + [0.0] * n])
        target = np.r_[np.zeros(len(equations)), [0.1 * strength] * n, np.zeros(n), strength * n]
        solution = np.r_[np.ones(n), np.zeros(n)]
        for _ in range(5):  # Ausreisser (z. B. Objektkanten) schrittweise weniger gewichten
            weight = np.sqrt(0.03 / np.maximum(np.abs(equations @ solution), 0.03))
            system = np.vstack([equations * weight[:, None], prior, mean])
            solution = np.linalg.lstsq(system, target, rcond=None)[0]
        return np.maximum(solution[:n], 0.1), solution[n:] * unit


class DepthModel:
    """Depth Anything V2 ueber HuggingFace transformers."""

    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForDepthEstimation.from_pretrained(name)
        self.model = model.to(self.device, self.dtype).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        return self.batch([bgr])[0]

    def batch(self, images: list[np.ndarray], size: int = 8) -> list[np.ndarray]:
        """Mehrere gleich grosse Bilder gemeinsam rechnen (viel schneller auf der Grafikkarte)."""
        torch, result = self.torch, []
        for start in range(0, len(images), size):
            rgb = np.ascontiguousarray(np.stack(images[start:start + size])[..., ::-1])
            x = torch.from_numpy(rgb).to(self.device).permute(0, 3, 1, 2).float() / 255
            x = ((x - self.mean) / self.std).to(self.dtype)
            with torch.inference_mode():
                depth = self.model(pixel_values=x).predicted_depth
            result.extend(depth.float().cpu().numpy())
        return result


@dataclass
class Depth:
    """Kleine Tiefenkarte plus Bewegung zum vorherigen Bild (fuer ruhige Kanten)."""
    near: np.ndarray                   # Augenhoehe / Entfernung: 0 = unendlich, 1 = eine Augenhoehe weit
    motion: np.ndarray | None = None   # Verschiebung zum vorherigen Bild in Pixeln
    trust: np.ndarray | None = None    # 0..1: Wie sicher ist diese Verschiebung?
    people: np.ndarray | None = None   # 0..1: Person samt Umgebung (nicht nachschaerfen)
    front: Front | None = None         # freigestellte Personen und Lampen
    room: bool = False                 # Innenraum: Tiefe ist geeicht, natuerliche Parallaxe


class DepthEstimator:
    """Frame rein, stabile und nahtlose (kleine) Tiefenkarte raus."""

    def __init__(self, model, view_width: int, smoothing: float, people=None, details: bool = False,
                 rooms: bool = True, segment=None):
        self.model, self.people, self.details = model, people, details
        self.inpaint, self.fixes = None, ()  # nur fuer Bilder: Bild-Ergaenzung und Benutzer-Hinweise
        self.edits = None  # MovingEdits: Korrekturen aus dem Editor (Video)
        self.segment = segment  # erkennt Fenster, Pflanzen und Moebel (nur fuer Bilder)
        self.rooms, self.views = rooms, PanoramaViews(view_width)
        self.pad = self.views.width // 20
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.reset()

    def reset(self) -> None:
        self.range = self.prev_depth = self.prev_gray = None
        self.room = None if self.rooms else False  # None = noch nicht entschieden
        self.fit = self.ceiling = self.seen = None
        if self.people:
            self.people.reset()
        if self.edits:
            self.edits.cut()

    def __call__(self, frame: np.ndarray) -> Depth:
        size = (self.views.width, self.views.height)
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        if small.dtype == np.uint16:
            small = (small >> 8).astype(np.uint8)

        depths = [np.asarray(self.model(view), np.float32) for view in self.views.split(small)]
        if not all(np.isfinite(depth).all() for depth in depths):
            raise RuntimeError("Das Tiefenmodell lieferte ungueltige Werte (NaN).")
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None and self._is_cut(gray):
            self.reset()
        depth, lamps = self._room(frame, small, depths), []
        if depth is None:
            depth = self._normalize(self.views.merge(depths))
        if self.details:
            # In Raeumen steckt ein Versatz in der Tiefe; ohne ihn heben sich Stangen deutlich ab
            extra = 0.75 * float(np.mean(self.fit[self.views.COUNT:])) if self.room else 0.0
            before = np.maximum(depth - extra, 0.01) if extra else depth
            after, lamps = add_thin_objects(self.model, frame, before, self.seen["leaves"] if self.seen else None)
            changed = after != before
            if self.room and self.ceiling:  # Schienen und Spots an der Decke nicht anheben
                lat = room.latitudes(depth.shape[0])
                changed &= ~((lat > 0.3) & (np.abs(depth / (np.tan(np.clip(lat, 0.1, 1.5)) * self.ceiling) - 1) < 0.06))
            depth = np.where(changed, after + extra, depth).astype(np.float32)
            for lamp in lamps:
                lamp.near = lamp.near + np.float32(extra)
            if self.room and self.seen:
                color = (frame >> 8).astype(np.uint8) if frame.dtype == np.uint16 else frame
                depth, plants = scene.refine(self.model, self.seen, color, depth, self.ceiling,
                                              self.inpaint() if self.inpaint else None, self.fixes)
                lamps = plants + lamps
        motion = trust = None
        if self.smoothing > 0 and self.prev_depth is not None:
            depth, motion, trust = self._smooth(depth, gray)
        self.prev_depth, self.prev_gray = depth, gray
        zone = cover = value = fade = None
        if self.people:
            depth, value, cover, zone, fade = self.people(frame, depth, motion, trust)
        result = Depth(depth, motion, trust, zone, Front(cover, value, fade, lamps), bool(self.room))
        if self.edits:
            self.edits(result)
        return result

    def _understand(self, frame) -> bool:
        """Fenster, Pflanzen und Moebel erkennen. Geht das nicht (kein Internet), dann eben ohne."""
        if self.segment and self.seen is None:
            color = (frame >> 8).astype(np.uint8) if frame.dtype == np.uint16 else frame
            try:
                self.seen = scene.understand(self.segment, color)
            except Exception as error:
                print(f"Hinweis: Raum-Erkennung nicht verfuegbar ({error})", flush=True)
                self.segment = None
        return self.seen is not None

    def _outdoors(self, frame) -> bool:
        """Keine Decke, oben Himmel und Baeume: draussen, auch wenn die Tiefe nach Raum aussieht."""
        if not self._understand(frame):
            return False
        h = self.seen["ceiling"].shape[0]
        up = (0.5 - (np.arange(h) + 0.5) / h) * 180 > 15
        ceiling, sky = float(self.seen["ceiling"][up].mean()), float(self.seen["window"][up].mean())
        return ceiling < 0.03 and sky > 0.08

    def _room(self, frame, small, depths):
        """Geeichte Tiefe fuer Innenraeume, None im Freien. Entschieden wird je Szene nur einmal."""
        if self.room is False:
            return None
        views, n = self.views, self.views.COUNT
        layers = views.layers(depths)
        match = views._match(layers)
        fit = room.calibrate(views, layers, *match)
        if fit is None and self._understand(frame):  # wenig freier Boden: erkannten Boden und Decke nutzen
            fit = room.calibrate_seen(views, layers, *match, self.seen["floor"], self.seen["ceiling"])
        if self.room is None:
            # Im Freien ist das Fernste der Himmel, es gibt also keinen Versatz
            self.room = fit is not None and float(np.mean(fit[n:])) > 0.06 and not self._outdoors(frame)
            if not self.room:
                return None
        self._understand(frame)
        if fit is not None:
            self.fit = fit if self.fit is None else 0.8 * self.fit + 0.2 * fit
        gain, offset = self.fit[:n], self.fit[n:]
        raw = sum(layer * g * w for layer, g, w in zip(layers, gain, views.weights)).astype(np.float32)
        shift = sum(o * cos * w for o, cos, w in zip(offset, views.cosines, views.weights))[None].astype(np.float32)
        near = np.maximum(raw + shift * (1 - 0.85 * room.outside(small, raw, shift)), 0.02)
        ceiling = room.find_ceiling(near)
        if ceiling and self.ceiling:
            ceiling = 0.8 * self.ceiling + 0.2 * ceiling
        self.ceiling = ceiling or self.ceiling
        near = room.flatten(near, self.ceiling)
        if not self.details:
            return room.extend_down(near)
        if frame.dtype == np.uint16:
            frame = (frame >> 8).astype(np.uint8)
        near = room.flatten(room.look_through_glass(self.model, frame, near, self.seen), self.ceiling)
        return room.look_down(self.model, frame, near)

    def _is_cut(self, gray: np.ndarray) -> bool:
        """Szenenschnitt? Dann darf nicht mit dem alten Bild gemischt werden."""
        a = cv2.calcHist([gray], [0], None, [64], [0, 256])
        b = cv2.calcHist([self.prev_gray], [0], None, [64], [0, 256])
        return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA) > 0.35

    def _normalize(self, depth: np.ndarray) -> np.ndarray:
        """Relative KI-Tiefe -> Augenhoehe / waagrechte Entfernung (0 = unendlich).

        Ein ebener Boden hat beim Blickwinkel w nach unten genau den Wert tan(w).
        Damit wird die KI-Tiefe geeicht: Der Boden ist dann wirklich eben und liegt
        in der richtigen Hoehe. Ohne erkennbaren Boden zaehlt die Werteverteilung.
        """
        now = self._fit_ground(depth)
        if now is None:
            band = depth[self.views.height // 4:self.views.height * 3 // 4]
            low, high = np.percentile(band, (2, 99))
            now = np.array([max(high - low, 1e-6), max(low, 0)])
        self.range = now if self.range is None else 0.7 * self.range + 0.3 * now
        scale, offset = self.range
        # Versatz sanft abziehen: Nahes verliert ihn ganz, Himmel bleibt 0, und ferne
        # Gebaeude fallen nicht auf "unendlich" zurueck.
        depth = np.maximum(depth, 0)
        return np.clip(depth * depth / (depth + offset + 1e-6) / scale, 0, 2.5).astype(np.float32)

    def _fit_ground(self, depth: np.ndarray):
        """Sucht robust die Ebene: depth = scale * tan(w) + offset, fuer w = 8 bis 45 Grad."""
        angles = np.radians(np.arange(8, 45.5, 1.5))
        rows = ((0.5 + angles / math.pi) * self.views.height).astype(int)
        values = depth[rows][:, ::12].astype(np.float64)
        slope = np.repeat(np.tan(angles)[:, None], values.shape[1], axis=1).ravel()
        values = values.ravel()
        scale, offset = np.median(values / slope), 0.0
        if scale <= 1e-6:
            return None
        for tolerance in (0.3, 0.2, 0.12, 0.08, 0.06, 0.06, 0.06):
            expected = scale * slope + offset
            error = (values - expected) / np.maximum(expected, 1e-6)
            weight = 1 / (1 + (error / tolerance) ** 2) / np.maximum(expected, 1e-6)
            system = np.stack([slope, np.ones_like(slope)], axis=1) * weight[:, None]
            scale, offset = np.linalg.lstsq(system, values * weight, rcond=None)[0]
            if scale <= 1e-6:
                return None
            offset = float(np.clip(offset, 0, 0.1 * scale))  # Himmel muss bei 0 bleiben
        if np.mean(np.abs(error) < 0.1) < 0.35:
            return None
        return np.array([scale, offset])

    def _smooth(self, depth: np.ndarray, gray: np.ndarray):
        """Mischt mit der vorherigen Tiefe, die vorher per Optical Flow
        an die neue Position der Objekte verschoben wird (kein Nachziehen)."""
        h, w = gray.shape
        pad = self.pad
        now, before = wrap_pad(gray, pad), wrap_pad(self.prev_gray, pad)
        flow = self.flow.calc(now, before, None)
        flow[np.abs(flow).max(axis=2) < 0.3] = 0  # Rauschen ist keine Bewegung
        ys, xs = np.mgrid[0:h, 0:w + 2 * pad].astype(np.float32)
        map_x, map_y = xs + flow[..., 0], ys + flow[..., 1]

        def warp(img):
            out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return out[:, pad:-pad]

        old_depth = warp(wrap_pad(self.prev_depth, pad))
        error = cv2.blur(cv2.absdiff(warp(before), gray).astype(np.float32), (5, 5))
        # Wo der Flow nicht passt (Fehler > ~15 Graustufen), zaehlt nur das neue Bild.
        trust = np.clip(1.0 - error / 15.0, 0, 1)
        # Bewegtes nur kurz mitteln, sonst ziehen schnelle Personen einen Rand nach.
        moving = cv2.blur((np.abs(flow[:, pad:-pad]).max(axis=2) > 0).astype(np.float32), (9, 9))
        weight = self.smoothing * trust * (1 - 0.5 * moving)
        return depth * (1 - weight) + old_depth * weight, flow[:, pad:-pad], trust * (1 - 0.6 * moving)
