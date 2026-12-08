"""Eingekreiste Stelle der Tiefenkarte neu berechnen. Alles ausserhalb des Kreises gilt als richtig.

Drei Loesungen zur Auswahl:
- "KI": Das feine Modell schaut sich nur diesen Ausschnitt an. Sein Ergebnis wird an die Umgebung angepasst.
- "Umgebung": Die Tiefe waechst von aussen nach innen und haelt an den Kanten im Bild an.
- "Glatt": ohne Kanten, fuer Flecken mitten auf Wand, Decke oder Boden.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

from .da3 import HEIGHT, WIDTH
from .fine import _nearest, fit_depth
from .room import _sample, _tile
from .still import crisp_edges

WORK = 900          # Rechengroesse: groessere Kreise werden verkleinert geloest, Kanten danach in voller Groesse gesucht
MAX_VIEW = 100.0    # groesste Ansicht fuer die KI in Grad


@njit(parallel=True, nogil=True, cache=True)
def _relax(value, hole, right, down, rounds, omega, pull):
    h, w = value.shape
    for n in range(2 * rounds):
        for y in prange(h):
            for x in range((y + n) % 2, w, 2):
                if not hole[y, x]:
                    continue
                total, weight = 0.0, pull  # pull zieht sanft gegen 0
                if x > 0:
                    total += right[y, x - 1] * value[y, x - 1]
                    weight += right[y, x - 1]
                if x < w - 1:
                    total += right[y, x] * value[y, x + 1]
                    weight += right[y, x]
                if y > 0:
                    total += down[y - 1, x] * value[y - 1, x]
                    weight += down[y - 1, x]
                if y < h - 1:
                    total += down[y, x] * value[y + 1, x]
                    weight += down[y, x]
                value[y, x] += omega * (total / weight - value[y, x])


def spread(value: np.ndarray, hole: np.ndarray, color: np.ndarray | None, leak: float = 1e-3,
           pull: float = 0.0) -> np.ndarray:
    """Fuellt hole vom Rand her. Mit color (z. B. Lab) bremsen Kanten die Ausbreitung.

    leak: was durch starke Kanten doch noch durchkommt. pull: zieht sanft gegen 0, wo vom Rand nichts ankommt.
    """
    h, w = value.shape
    start = value.astype(np.float32).copy()
    if max(h, w) > 48:
        size = (max(2, w // 2), max(2, h // 2))
        small_hole = cv2.resize(hole.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
        small = spread(cv2.resize(start, size, interpolation=cv2.INTER_NEAREST), small_hole,
                       None if color is None else cv2.resize(color, size, interpolation=cv2.INTER_AREA), leak, 4 * pull)
        start[hole] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST if color is not None else cv2.INTER_LINEAR)[hole]
        rounds, omega = 70, 1.8
    else:
        start[hole] = float(np.median(value[~hole])) if (~hole).any() and not pull else 0.0
        rounds, omega = 400, 1.8
    right, down = np.ones((h, w), np.float32), np.ones((h, w), np.float32)
    if color is not None:
        for weight, axis in ((right[:, :-1], 1), (down[:-1], 0)):
            difference = np.abs(np.diff(color, axis=axis))
            difference = difference if color.ndim == 2 else np.sqrt((difference ** 2).sum(axis=2))
            weight[:] = 1 / (1 + (difference / 2.5) ** 4) + leak
    _relax(start, hole, right, down, rounds, omega, pull)
    return start


def _enlarge(small: np.ndarray, small_color: np.ndarray, color: np.ndarray) -> np.ndarray:
    """Vergroessert die Tiefe; jedes Pixel folgt dem farblich aehnlichsten Nachbarn."""
    h, w = color.shape[:2]
    total, power = np.zeros((h, w), np.float32), np.full((h, w), 1e-9, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            move = np.float32([[1, 0, dx], [0, 1, dy]])
            size = small.shape[::-1]
            near = cv2.resize(cv2.warpAffine(small, move, size, borderMode=cv2.BORDER_REPLICATE), (w, h), interpolation=cv2.INTER_LINEAR)
            lab = cv2.resize(cv2.warpAffine(small_color, move, size, borderMode=cv2.BORDER_REPLICATE), (w, h), interpolation=cv2.INTER_LINEAR)
            weight = np.exp(-((lab - color) ** 2).sum(axis=2) / 60 - 0.3 * (dx * dx + dy * dy)) + 1e-6
            total += weight * near
            power += weight
    return total / power


def _look(model, image, near, mask_full, box):
    """Tiefe des Modells fuer den Ausschnitt, an die Umgebung angepasst. None, wenn das nicht gelingt."""
    h, w = near.shape
    x0, y0, x1, y1 = box
    up = (0.5 - (y0 + y1) / 2 / h) * 180
    center = ((x0 + x1) / 2 / w - 0.5) * 360
    closest = min(abs(0.5 - y0 / h), abs(0.5 - y1 / h)) * math.pi if (y0 - h / 2) * (y1 - h / 2) > 0 else 0.0
    wide = (x1 - x0) / w * 360 * math.cos(closest)
    tall = (y1 - y0) / h * 180
    # etwas mehr als der Kreis, damit genug richtige Umgebung zu sehen ist
    fov = max(24.0, 1.9 * wide, 1.9 * 1.5 * tall)
    if fov > MAX_VIEW:
        fov = max(1.25 * wide, 1.25 * 1.5 * tall)
        if fov > MAX_VIEW + 15:
            return None
    lon, lat, flat = _tile(center, up, fov, WIDTH, HEIGHT)
    size = min(w, round(WIDTH / fov * 360 * 1.2 / 2) * 2)
    picture = image if size >= w else cv2.resize(image, (size, round(size * h / w)), interpolation=cv2.INTER_AREA)
    depth = model(_sample(picture, lon, lat))
    around = _nearest(near, lon, lat)
    inside = cv2.dilate(_nearest(mask_full, lon, lat).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    known = ~inside & (around > 0.06)
    found = fit_depth(depth, flat, np.where(known, around, np.nan), np.ones_like(depth))
    if found:
        scale, offset = found[0]
    elif known.sum() > 500:  # rundherum alles gleich weit weg: nur der Massstab ist bestimmbar
        scale, offset = float(np.median(1 / (around[known] * flat[known]) / depth[known])), 0.0
    else:
        return None
    return (1 / (np.maximum(scale * depth + offset, 0.05) * flat)).astype(np.float32), center, up, fov


def _project(view, center, up, fov, cols, rows, shape):
    h, w = shape
    lon = (cols + 0.5) / w * 2 * math.pi - math.pi - math.radians(center)
    tan = np.tan((0.5 - (rows + 0.5) / h) * math.pi)[:, None]
    cos, sin = math.cos(math.radians(up)), math.sin(math.radians(up))
    z = np.maximum(np.cos(lon)[None] * cos + tan * sin, 1e-3)
    focal = WIDTH / 2 / math.tan(math.radians(fov) / 2)
    x = np.sin(lon)[None] / z * focal + WIDTH / 2 - 0.5
    y = -(tan * cos - np.cos(lon)[None] * sin) / z * focal + HEIGHT / 2 - 0.5
    return cv2.remap(view, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def repair(image: np.ndarray, near: np.ndarray, outline, model=None):
    """outline: eingekreiste Linie als (x, y) in Bildpixeln; x darf ueber den Bildrand hinausgehen.

    Liefert (Zeilen, Spalten, Maske, [(Name, neue Tiefe des Ausschnitts), ...]) oder None bei zu kleinem Kreis.
    """
    h, w = near.shape
    points = np.array(outline, np.float64)
    if len(points) < 3:
        return None
    points[:, 1] = np.clip(points[:, 1], 0, h - 1)
    (x0, y0), (x1, y1) = np.floor(points.min(axis=0)).astype(int), np.ceil(points.max(axis=0)).astype(int) + 1
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    if x1 - x0 > 0.8 * w:
        raise ValueError("Der Kreis ist zu gross. Bitte höchstens drei Viertel des Bildes einkreisen.")
    margin = int(np.clip(0.15 * max(x1 - x0, y1 - y0), 12, w // 20))
    cols, rows = np.arange(x0 - margin, x1 + margin), np.arange(max(0, y0 - margin), min(h, y1 + margin))
    mask = np.zeros((len(rows), len(cols)), np.uint8)
    cv2.fillPoly(mask, [np.round(points - (cols[0], rows[0])).astype(np.int32)], 1)
    grid = np.ix_(rows, cols % w)
    part, hole = near[grid], mask > 0
    if hole.sum() < 12:
        return None
    color = image[grid]
    lab = cv2.cvtColor(color.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    factor = max(1.0, max(hole.shape) / WORK)
    size = (round(len(cols) / factor), round(len(rows) / factor))
    if factor > 1:
        small_lab = cv2.resize(lab, size, interpolation=cv2.INTER_AREA)
        small_hole = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
        small_part = cv2.resize(part, size, interpolation=cv2.INTER_NEAREST)
    else:
        small_lab, small_hole, small_part = lab, hole, part
    pixels = np.float32(w * 0.064 / 1.6 / (2 * math.pi))  # Naehe -> Versatz der Augen in Pixeln
    calm = cv2.GaussianBlur(small_lab, (0, 0), 0.8)

    def large(value):
        return value if factor == 1 else cv2.resize(value, (len(cols), len(rows)), interpolation=cv2.INTER_LINEAR)

    def finish(value):
        """Randpixel gehoeren ganz zum Objekt oder ganz zum Hintergrund."""
        shift = np.where(hole, np.clip(value, 0, 4), part).astype(np.float32) * pixels
        for _ in range(2):
            shift = crisp_edges(shift, color, 2, 8.0 * max(1.0, w / 8000))
        return np.where(hole, shift / pixels, part).astype(np.float32)

    results = []
    if model is not None:
        everything = np.zeros((h, w), np.uint8)
        everything[grid] = mask
        seen = _look(model, image, near, everything, (x0, y0, x1, y1))
        if seen:
            view, center, up, fov = seen
            fresh = np.maximum(_project(view, center, up, fov, cols, rows, (h, w)), 0.01)
            small = fresh if factor == 1 else cv2.resize(fresh, size, interpolation=cv2.INTER_AREA)
            # Restlichen Unterschied zur Umgebung weich nach innen verteilen: kein Absatz am Kreisrand
            ratio = np.log(np.maximum(small_part, 0.01) / small).astype(np.float32)
            ratio = cv2.medianBlur(ratio, 5)
            shape = 30 * np.log(small)
            view_out = ~small_hole & (ratio < -0.6)  # Durchblick: Die KI sieht nur die Scheibe, nicht die Ferne
            unknown = small_hole | view_out
            if (~unknown).any():
                ratio = np.clip(ratio, -0.6, 1.5)
                ratio = spread(ratio, unknown, shape, 1e-5, 1e-6)
            fresh = fresh * np.exp(large(ratio))
            if view_out.sum() > 0.02 * (~small_hole).sum():
                # Was gehoert zum Durchblick? Von den bekannten Stellen am Rand aus, bis zur naechsten Bildkante
                guide = np.dstack([calm, 0.5 * shape])
                label = spread(view_out.astype(np.float32), small_hole, guide, 1e-5, 1e-6)
                outside = cv2.medianBlur((label > 0.5).astype(np.uint8), 5)
                far = spread(small_part, small_hole | ~view_out, None)
                fresh = np.where(_enlarge(outside.astype(np.float32), small_lab, lab) > 0.5, np.minimum(large(far), fresh), fresh)
            results.append(("KI", finish(fresh)))
    around = spread(small_part, small_hole, calm)
    around = around if factor == 1 else _enlarge(around, small_lab, lab)
    results.append(("Umgebung", finish(around)))
    smooth = large(spread(small_part, small_hole, None))
    results.append(("Glatt", np.where(hole, smooth, part).astype(np.float32)))
    return rows, cols % w, hole, results
