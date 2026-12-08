"""Tiefenkarte auf 8K verfeinern und daraus linkes/rechtes Auge berechnen (DIBR).

Das Originalbild wird hier nie skaliert. Pixel werden nur waagrecht verschoben;
Bereiche ohne Parallaxe (Pole, weit entfernte Objekte) bleiben (bei SHARPNESS = 0) bitgenau erhalten.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

from .depth import Depth, wrap_pad
from .inpaint import behind_edges
from .layers import Backdrop, cut_out, draw_layer, pure_colors


def shift_px(width: int, ipd_mm: float, distance_m: float) -> float:
    """Verschiebung pro Auge in Pixeln fuer ein Objekt in dieser Entfernung."""
    angle = math.atan(ipd_mm / 2000.0 / distance_m)
    return angle / (2 * math.pi) * width


def pole_fade(height: int, start_deg: float, end_deg: float) -> np.ndarray:
    """1.0 am Horizont, weich auf exakt 0.0 Richtung Zenit und Nadir."""
    latitude = np.abs(90.0 - (np.arange(height) + 0.5) * 180.0 / height)
    t = np.clip((end_deg - latitude) / max(end_deg - start_deg, 1e-3), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)[:, None]


def natural_fade(height: int) -> np.ndarray:
    """Verlauf zu den Polen wie beim stereoskopischen 360-Grad-Rendern aus einem 3D-Modell."""
    latitude = (0.5 - (np.arange(height) + 0.5) / height) * math.pi
    return np.sqrt(1 - np.sin(latitude) ** 8).astype(np.float32)[:, None]


ROOM_EYE_HEIGHT, ROOM_MAX_DEGREES = 1.6, 6.0  # gemessen an einem echten 3D-Rendering

TAPS, PHASES = 8, 1024


def _lanczos_table() -> np.ndarray:
    """Filtergewichte fuer 1/1024-Pixel-Schritte."""
    distance = np.arange(TAPS)[None] - (TAPS // 2 - 1) - np.arange(PHASES + 1)[:, None] / PHASES
    table = np.sinc(distance) * np.sinc(distance / (TAPS // 2))
    table[np.abs(table) < 1e-12] = 0
    return (table / table.sum(axis=1, keepdims=True)).astype(np.float64)


_LANCZOS = _lanczos_table()


def _moving(depth: Depth, shape) -> np.ndarray | None:
    """0..1: Wo bewegt sich etwas? (in Bildgroesse)"""
    if depth.motion is None:
        return None
    moving = (np.abs(depth.motion).max(axis=2) > 0).astype(np.float32)
    if depth.people is not None:
        moving = np.maximum(moving, depth.people)
    return cv2.resize(cv2.blur(cv2.dilate(moving, np.ones((9, 9), np.uint8)), (9, 9)), (shape[1], shape[0]))


def calm_motion(frame: np.ndarray, depth: Depth) -> np.ndarray:
    """Entfernt Kompressionsrauschen rund um bewegte Personen; Kanten bleiben erhalten."""
    if depth.people is None or depth.motion is None or frame.dtype != np.uint8:
        return frame
    rows = np.flatnonzero(depth.people.max(axis=1) > 0)
    if not len(rows):
        return frame
    scale = frame.shape[0] / depth.people.shape[0]
    top, bottom = int(rows[0] * scale), min(frame.shape[0], int((rows[-1] + 1) * scale) + 1)
    part = frame[top:bottom]
    weight = cv2.resize(depth.people, (frame.shape[1], frame.shape[0]))[top:bottom, :, None]
    y, cr, cb = cv2.split(cv2.cvtColor(part, cv2.COLOR_BGR2YCrCb))
    smooth = cv2.merge([cv2.bilateralFilter(y, 5, 14, 2), cv2.medianBlur(cr, 5), cv2.medianBlur(cb, 5)])
    smooth = cv2.cvtColor(smooth, cv2.COLOR_YCrCb2BGR)
    frame = frame.copy()
    frame[top:bottom] = np.rint(part + (smooth.astype(np.float32) - part) * weight).astype(np.uint8)
    return frame


def sharpen(frame: np.ndarray, amount: float, moving: np.ndarray | None = None) -> np.ndarray:
    """Hebt feine Details an (Unscharf-Maske), auch ueber die 360-Grad-Naht hinweg."""
    if amount <= 0:
        return frame
    top = float(np.iinfo(frame.dtype).max)
    gray = wrap_pad(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 8).astype(np.float32)
    detail = (gray - cv2.GaussianBlur(gray, (0, 0), 1.0))[:, 8:-8]
    # Nur Helligkeit, und erst oberhalb des Kompressionsrauschens: sonst flimmert es.
    noise = 2.5 / 255 * top
    detail = amount * np.sign(detail) * np.maximum(np.abs(detail) - noise, 0)
    if moving is not None:  # Schaerfung auf Bewegtem wuerde flimmern
        detail = detail * (1 - moving)
    depth = cv2.CV_8U if frame.dtype == np.uint8 else cv2.CV_16U
    return cv2.add(frame, cv2.merge([detail.astype(np.float32)] * 3), dtype=depth)


class StereoRenderer:
    def __init__(self, width, height, *, ipd_mm, eye_height, factor, fade_start, fade_end,
                 sharpness=0.0, max_degrees=90.0):
        self.width, self.height = width, height
        self.unit = factor * shift_px(width, ipd_mm, eye_height)
        self.room_unit = factor * shift_px(width, ipd_mm, ROOM_EYE_HEIGHT)
        self.room = False
        self.inpaint = None  # fuer Einzelbilder: ergaenzt Verdecktes glaubwuerdig
        self.state = self.trust_off = self.alpha = None
        self.backdrop = Backdrop()
        self.fade = pole_fade(height, fade_start, fade_end)
        self.sharpness = sharpness
        self.max_shift = max_degrees / 2 / 360 * width
        self.room_limit = ROOM_MAX_DEGREES / 2 / 360 * width
        self.room_fade = natural_fade(height)

    def _parallax(self, near: np.ndarray) -> np.ndarray:
        """Naehe -> Verschiebung in Pixeln.

        Bewusst linear: Nur so bleiben ebene Flaechen eben. Eine Kurve, die Entferntes
        staerker anhebt, laesst den Boden rundum ansteigen.
        """
        latitude = (0.5 - (np.arange(near.shape[0]) + 0.5) / near.shape[0]) * math.pi
        cos = np.maximum(np.cos(latitude), 0.05)[:, None]
        unit, limit = (self.room_unit, self.room_limit) if self.room else (self.unit, self.max_shift)
        visible = near * unit * cos  # so gross sieht das Auge die Verschiebung
        knee = 0.7 * limit       # erst darueber weich begrenzen (Augenkomfort)
        rest = limit - knee
        limited = knee + rest * np.tanh((visible - knee) / rest)
        return (np.where(visible > knee, limited, visible) / cos).astype(np.float32)

    def _previous_shift(self, depth: Depth, pad: int):
        """Verschiebungen des letzten Bilds, der Bewegung im Bild nachgefuehrt."""
        if self.state is None or depth.motion is None:
            return np.zeros_like(self.trust_off), self.trust_off
        small_pad, size = depth.near.shape[1] // 20, (self.width + 2 * pad, self.height)
        trust = cv2.resize(wrap_pad(depth.trust.astype(np.float32), small_pad), size)
        if not depth.motion.any():
            return self.state, trust
        motion = cv2.resize(wrap_pad(depth.motion, small_pad), size)
        x = motion[..., 0] * (self.width / depth.near.shape[1]) + np.arange(size[0], dtype=np.float32)
        y = motion[..., 1] * (self.height / depth.near.shape[0]) + np.arange(size[1], dtype=np.float32)[:, None]
        return cv2.remap(self.state, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE), trust

    def _steady(self, alpha: np.ndarray, depth: Depth) -> np.ndarray:
        """Beruhigt die Kanten freigestellter Personen, der Bewegung nachgefuehrt."""
        if self.alpha is not None and depth.motion is not None:
            rows = np.flatnonzero(np.maximum(alpha, self.alpha).max(axis=1) > 0)
            if len(rows):
                part = slice(rows[0], rows[-1] + 1)
                size, (h, w) = (self.width, self.height), depth.near.shape
                motion = cv2.resize(cv2.blur(depth.motion, (9, 9)), size)[part]
                trust = cv2.resize(depth.trust.astype(np.float32), size)[part]
                x = np.arange(self.width, dtype=np.float32) + motion[..., 0] * (self.width / w)
                y = np.arange(part.start, part.stop, dtype=np.float32)[:, None] + motion[..., 1] * (self.height / h)
                old = cv2.remap(self.alpha, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_WRAP)
                keep = 0.5 * np.clip(2 * trust, 0, 1)
                alpha[part] = alpha[part] * (1 - keep) + old * keep
        self.alpha = alpha.copy()
        return alpha

    def _thin_details(self, frame: np.ndarray) -> np.ndarray:
        """Schmale Strukturen im Bild, z. B. Dachspitzen, Antennen und Masten."""
        size = max(5, round(17 * self.width / 3840))
        rows = self.height * 11 // 20  # nur oberhalb und knapp unter dem Horizont
        part = frame[:rows] if frame.dtype == np.uint8 else (frame[:rows] >> 8).astype(np.uint8)
        kernel = np.ones((1, size), np.uint8)
        bright = cv2.morphologyEx(part, cv2.MORPH_TOPHAT, kernel)
        dark = cv2.morphologyEx(part, cv2.MORPH_BLACKHAT, kernel)
        return cv2.max(bright, dark).max(axis=2) > 22

    def refine(self, depth: Depth, frame: np.ndarray) -> np.ndarray:
        """Tiefe hochskalieren und an den Kanten des Originalbilds ausrichten."""
        # Auch hier mit Ueberlappung rechnen, damit die Naht hinten sauber bleibt.
        small_width = depth.near.shape[1]
        small_pad, pad = small_width // 20, self.width // 20
        if self.trust_off is None:
            self.trust_off = np.zeros((self.height, self.width + 2 * pad), np.float32)
        shift = cv2.resize(wrap_pad(self._parallax(depth.near), small_pad),
                           (self.width + 2 * pad, self.height), interpolation=cv2.INTER_LINEAR)

        shift = _attach_spires(shift, self._thin_details(wrap_pad(frame, pad)), self.unit * 0.006)

        # Unschaerfe der hochskalierten Tiefe in Pixeln bestimmt die Breite der Kantenzone.
        reach = max(1, round(1.75 * self.width / small_width))
        kernel = np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)
        near, far = cv2.dilate(shift, kernel), cv2.erode(shift, kernel)
        threshold = max(0.5, 0.5 * self.width / 3840)
        brightness = 255.0 / np.iinfo(frame.dtype).max
        old, trust = self._previous_shift(depth, pad)
        self.state = _snap_edges(wrap_pad(frame, pad), shift, near, far, old, trust,
                                 threshold, 2 * reach, brightness)
        self.state = cv2.medianBlur(self.state, 3)  # einzelne Ausreisser-Pixel entfernen
        # Vordergrund minimal erweitern: Mischfarben am Rand wandern mit dem Objekt.
        shift = cv2.dilate(self.state, np.ones((5, 5), np.uint8))
        return shift[:, pad:-pad] * (self.room_fade if self.room else self.fade)

    def render(self, frame: np.ndarray, depth: Depth) -> np.ndarray:
        """Liefert das fertige Top-Bottom-Bild: linkes Auge oben, rechtes unten."""
        self.room = depth.room
        shift = np.ascontiguousarray(self.refine(depth, frame), dtype=np.float32)
        frame = calm_motion(frame, depth)
        frame = sharpen(frame, self.sharpness, _moving(depth, frame.shape))
        out = np.empty((self.height * 2, self.width, 3), frame.dtype)
        limit = float(np.iinfo(frame.dtype).max)
        eyes = ((out[:self.height], False), (out[self.height:], True))
        front = depth.front
        layered = front is not None and (front.cover is not None or front.patches)
        inpaint = self.inpaint if depth.room else None
        background = frame
        if layered:
            alpha, front_shift, gap = cut_out(front, frame, self._parallax, lambda new: self._steady(new, depth))
            front_shift *= self.room_fade if self.room else self.fade
            objects = pure_colors(frame, alpha)
            background = inpaint.fill(frame, gap > 0.5) if inpaint else self.backdrop(frame, gap, depth.motion)
        ahead = np.empty(shift.shape, np.float32)  # Fensterrahmen usw. verdecken auch Freigestelltes
        for eye, mirrored in eyes:
            _render_eye(background, shift, eye, mirrored, limit, ahead, not inpaint)
            if inpaint:
                eye[:] = inpaint.fill(eye, *behind_edges(ahead))
            if layered:
                draw_layer(objects, alpha, front_shift, eye, mirrored, limit, _LANCZOS,
                           np.where(ahead < 0, -1 - ahead, ahead).astype(np.float32))
        return out


@njit(nogil=True, cache=True)
def _attach_spires(shift, thin, sky):
    """Feine Spitzen, die die KI fuer Himmel haelt, bekommen die Tiefe des Gebaeudes darunter."""
    width = shift.shape[1]
    for y in range(thin.shape[0] - 1, -1, -1):
        for x in range(width):
            if thin[y, x] and shift[y, x] < sky:
                below = shift[y + 1, x]
                if below < sky and x > 0:
                    below = max(below, shift[y + 1, x - 1])
                if below < sky and x + 1 < width:
                    below = max(below, shift[y + 1, x + 1])
                if below > shift[y, x]:
                    shift[y, x] = below
    return shift


@njit(nogil=True, cache=True)
def _settle(value, old, trust, same_surface):
    if abs(value - old) > same_surface:
        return value
    return value + 0.85 * trust * (old - value)


@njit(parallel=True, nogil=True, cache=True)
def _snap_edges(img, shift, near, far, old, trust, threshold, window, brightness):
    """Macht aus weichen Tiefenkanten exakte Objektkonturen.

    Jedes Pixel der Kantenzone wird entweder ganz dem Objekt (near) oder ganz dem
    Hintergrund (far) zugeordnet, je nachdem, welcher Seite seine Farbe im
    Originalbild aehnlicher ist. So bleibt ein Pfosten ueberall gleich tief und
    bekommt keinen Hof.

    Gegen Flackern zaehlt auch die Entscheidung des letzten Bilds (old), und kleine
    Aenderungen derselben Flaeche werden nur langsam uebernommen.
    """
    height, width = shift.shape
    out = shift.copy()
    stride = max(1, window // 4)
    for y in prange(height):
        for x in range(width):
            span = near[y, x] - far[y, x]
            if span <= threshold:
                out[y, x] = _settle(shift[y, x], old[y, x], trust[y, x], threshold)
                continue
            sums = np.zeros((2, 3))
            counts = np.zeros(2)
            for yy in range(max(0, y - window), min(height, y + window + 1), stride):
                for xx in range(max(0, x - window), min(width, x + window + 1), stride):
                    level = (shift[yy, xx] - far[y, x]) / span
                    side = 0 if level > 0.8 else 1
                    if 0.2 <= level <= 0.8 or level < -0.5 or level > 1.5:
                        continue
                    counts[side] += 1
                    for c in range(3):
                        sums[side, c] += img[yy, xx, c]
            vote = 1.2 * ((shift[y, x] - far[y, x]) / span - 0.5)
            if counts[0] > 0 and counts[1] > 0:
                to_near = to_far = 0.0
                for c in range(3):
                    to_near += (img[y, x, c] - sums[0, c] / counts[0]) ** 2
                    to_far += (img[y, x, c] - sums[1, c] / counts[1]) ** 2
                to_near, to_far = math.sqrt(to_near) * brightness, math.sqrt(to_far) * brightness
                vote += (to_far - to_near) / (to_far + to_near + 20.0)
            if trust[y, x] > 0:
                level = (old[y, x] - far[y, x]) / span - 0.5
                vote += 1.6 * trust[y, x] * min(max(level, -0.5), 0.5)
            value = near[y, x] if vote > 0 else far[y, x]
            out[y, x] = _settle(value, old[y, x], trust[y, x], max(threshold, 0.4 * span))
    return out


def _render_eye(img, shift, out, mirrored, limit, depth=None, stretch=True):
    """Berechnet ein Auge; depth nimmt auf Wunsch die sichtbare Naehe jedes Pixels auf."""
    _render_rows(img, shift, out, mirrored, limit, np.zeros((0, 0), np.float32) if depth is None else depth,
                 stretch)


@njit(parallel=True, nogil=True, cache=True)
def _render_rows(img, shift, out, mirrored, limit, depth, stretching):
    """Verschiebt nahe Pixel (linkes Auge: nach rechts, rechtes: nach links).

    Jede Zeile ist ein geschlossener Ring, die 360-Grad-Naht ist also kein
    Sonderfall. Das rechte Auge nutzt denselben Code mit gespiegeltem x.

      1. Vorwaerts projizieren; bei Ueberlappung gewinnt das naehere Objekt.
      2. Aufgedeckte Luecken durch Dehnen des HINTERGRUNDS fuellen.
      3. Farben aus dem Original holen (Lanczos mit 8 Pixeln, erhaelt feine Details).
    """
    height, width = shift.shape
    tear = 1.0  # Tiefensprung in Pixeln, ab dem eine Flaeche als getrennt gilt
    for y in prange(height):
        s = np.empty(width, np.float32)
        biggest = 0.0
        for x in range(width):
            s[x] = shift[y, width - 1 - x] if mirrored else shift[y, x]
            biggest = max(biggest, s[x])
        if biggest < 0.01:  # Pole: unveraendert uebernehmen
            for x in range(width):
                for c in range(3):
                    out[y, x, c] = img[y, x, c]
                if depth.size:
                    depth[y, x] = 0.0
            continue

        best = np.full(width, -1.0, np.float32)  # Naehe des sichtbaren Pixels
        source = np.zeros(width, np.float64)     # Herkunft im Originalbild

        # 1. Vorwaertsprojektion mit Tiefentest
        for x in range(width):
            s0 = s[x]
            s1 = s[x + 1] if x + 1 < width else s[0]
            p0 = x + s0
            p1 = x + 1 + s1
            if abs(s1 - s0) < tear:  # zusammenhaengende Flaeche
                t = math.ceil(p0)
                while t < p1:
                    f = (t - p0) / (p1 - p0)
                    near = s0 + f * (s1 - s0)
                    i = t % width
                    if near > best[i]:
                        best[i] = near
                        source[i] = x + f
                    t += 1
            else:  # Objektkante: jede Seite deckt nur ihren halben Pixel ab
                t = math.ceil(p0)
                if t <= p0 + 0.5 and s0 > best[t % width]:
                    best[t % width] = s0
                    source[t % width] = x + (t - p0)
                t = math.ceil(p1 - 0.5)
                if t < p1 and s1 > best[t % width]:
                    best[t % width] = s1
                    source[t % width] = x + 1 - (p1 - t)

        # 2. Luecken fuellen: links der Luecke liegt immer der Hintergrund
        start = 0
        while start < width and best[start] < 0:
            start += 1
        stretch = np.empty(128, np.float64)
        filled = np.zeros(width, np.uint8)
        k = 1
        while k < width:
            if best[(start + k) % width] >= 0:
                k += 1
                continue
            edge = (start + k - 1) % width
            hole = 1
            while k + hole < width and best[(start + k + hole) % width] < 0:
                hole += 1
            # Den Hintergrund neben der Luecke leicht dehnen, bis er sie bedeckt. Das bleibt
            # (anders als kopierte Textur) auch bei bewegten Objekten ruhig.
            wide = not stretching and hole >= 5  # breite Luecken ergaenzt danach das Bild-Modell
            wanted = 1 if wide else min(2 * hole + 4, 128)
            usable = 1
            while usable < wanted:
                j = (edge - usable) % width
                if best[j] < 0 or best[j] - best[edge] > 1.0:  # naeheres Objekt
                    break
                usable += 1
            for n in range(usable):
                stretch[n] = source[(edge - usable + 1 + n) % width]
            total = usable + hole
            for n in range(total):
                q = n * (usable - 1) / (total - 1)
                a = int(q)
                b = min(a + 1, usable - 1)
                i = (edge - usable + 1 + n) % width
                if abs(stretch[b] - stretch[a]) < 2.5:
                    source[i] = stretch[a] + (q - a) * (stretch[b] - stretch[a])
                else:  # Bildnaht oder Tiefensprung: nicht dazwischen abtasten
                    source[i] = stretch[a] if q - a < 0.5 else stretch[b]
                if n >= usable:
                    best[i] = best[edge]
                    filled[i] = 1 if stretching or wide else 0
            k += hole

        # 3. Farben abtasten (ganzzahlige Positionen bleiben exakt)
        columns = np.empty(TAPS, np.int64)
        for i in range(width):
            u = source[i]
            base = math.floor(u)
            phase = int((u - base) * PHASES + 0.5)
            for k in range(TAPS):
                x = (base + k - TAPS // 2 + 1) % width
                columns[k] = width - 1 - x if mirrored else x
            target = width - 1 - i if mirrored else i
            if depth.size:
                depth[y, target] = -1.0 - best[i] if filled[i] else best[i]  # negativ = aufgedeckt
            for c in range(3):
                v = 0.5
                for k in range(TAPS):
                    v += _LANCZOS[phase, k] * img[y, columns[k], c]
                out[y, target, c] = int(min(max(v, 0.0), limit))
