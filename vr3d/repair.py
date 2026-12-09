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
ZOOMS = (1.2, 2.2)  # Ansicht im Verhaeltnis zum Kreis
MIN_RING, MIN_AGREE = 0.55, 0.4  # darunter wird eine Ansicht verworfen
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


def _look(model, image, near, mask, box, progress=None) -> list:
    """Ganze Ansichten und Nahansichten des Kreises, an die Umgebung angepasst: (Note, Naehe, Mitte, Hoehe, Winkel).

    Der Ausschnitt entscheidet viel: Aus der Naehe und ohne Rahmen im Bild sieht die KI durch eine Glastuer,
    sonst oft nur die Scheibe. Die Note sagt, wie gut eine Ansicht zu dem passt, was schon stimmt.
    """
    h, w = near.shape
    x0, y0, x1, y1 = box
    middle_up = (0.5 - (y0 + y1) / 2 / h) * 180
    middle = ((x0 + x1) / 2 / w - 0.5) * 360
    closest = min(abs(0.5 - y0 / h), abs(0.5 - y1 / h)) * math.pi if (y0 - h / 2) * (y1 - h / 2) > 0 else 0.0
    wide, tall = (x1 - x0) / w * 360 * math.cos(closest), (y1 - y0) / h * 180
    need = max(wide, 1.5 * tall)
    if 1.15 * need > MAX_VIEW + 15:
        return []
    views = []
    for zoom in ZOOMS:
        fov = max(round(float(np.clip(zoom * need, 18 * zoom, MAX_VIEW))), math.ceil(1.15 * need))
        if (middle, middle_up, fov) not in views:
            views.append((middle, middle_up, fov))
    for side in (-0.27, 0.27) if need > 12 and 1.2 * need < 60 else ():
        views.append((middle + side * views[0][2], middle_up, views[0][2]))
    tile = round(float(np.clip(0.75 * need, 20, 38)))
    if need > 12:
        across, along = (max(1 if size < 0.6 * view else 2, min(4, math.ceil(size / (0.7 * view))))
                         for size, view in ((wide, tile), (tall, tile / 1.5)))
        across, along = min(across, 4), min(along, 3)
        for row in range(along):
            for col in range(across):
                up = middle_up + ((row + 0.5) / along - 0.5) * tall
                center = middle + ((col + 0.5) / across - 0.5) * (x1 - x0) / w * 360
                views.append((center, up, tile))
    found = []
    for number, (center, up, fov) in enumerate(views):
        if progress:
            progress(number, len(views))
        lon, lat, flat = _tile(center, up, fov, WIDTH, HEIGHT)
        inside = _nearest(mask, lon, lat) > 0
        if not inside.any():
            continue
        size = min(w, round(WIDTH / fov * 360 * 1.2 / 2) * 2)
        picture = image if size >= w else cv2.resize(image, (size, round(size * h / w)), interpolation=cv2.INTER_AREA)
        depth = model(_sample(picture, lon, lat))
        around = _nearest(near, lon, lat)
        inside = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        # Auch im Kreis ist das meiste richtig: zaehlt weniger, Ausreisser werden ignoriert
        known = around > 0.06
        trust = np.where(inside, 0.25, 1.0).astype(np.float32)
        fit = fit_depth(depth, flat, np.where(known, around, np.nan), trust)
        if fit:
            scale, offset = fit[0]
        elif known.sum() > 500:  # alles gleich weit weg: nur der Massstab ist bestimmbar
            scale, offset = float(np.median(1 / (around[known] * flat[known]) / depth[known])), 0.0
        else:
            continue
        view = (1 / (np.maximum(scale * depth + offset, 0.05) * flat)).astype(np.float32)
        # Sieht die Ansicht Gegenstaende, oder nur eine glatte Scheibe?
        log = cv2.GaussianBlur(np.log(np.maximum(view, 0.02)), (0, 0), 1)
        rise = cv2.morphologyEx(log, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
        detail = float((rise > 0.07)[inside].mean())
        agree = (np.abs(view / np.maximum(around, 0.01) - 1) < 0.12) | ((around < 0.12) & (view < 0.22))
        # Ringsherum muss es passen, sonst hat die KI etwas falsch verstanden (z. B. Scheibe statt Durchblick)
        ring = (cv2.dilate(inside.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0) & ~inside & known & (around > 0.15)  # ferne Aussicht wird spaeter eigens behandelt
        ring_agree = float(agree[ring].mean()) if ring.sum() > 200 else float(agree[known & ~inside].mean() if (known & ~inside).any() else 0)
        found.append((float((agree * trust).sum() / trust.sum()), view, center, up, fov, detail, ring_agree))
    most = max([item[5] for item in found], default=0.0)
    return [(0.6 * item[0] + 0.4 * min(1.0, item[5] / max(0.7 * most, 0.01)), *item[1:5]) for item in found
            if item[6] >= MIN_RING and item[0] >= MIN_AGREE]


def _combine(views, cols, rows, shape):
    """Setzt Ansichten zusammen. Glaubwuerdige zaehlen viel mehr, die Raender laufen weich aus.

    Liefert dazu, wo mindestens eine glaubwuerdige Ansicht hinschaut.
    """
    sure = np.zeros((len(rows), len(cols)), bool)
    total, power = np.zeros((len(rows), len(cols)), np.float32), np.full((len(rows), len(cols)), 1e-12, np.float32)
    yy, xx = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    border = np.minimum(np.minimum(xx, WIDTH - 1 - xx) / WIDTH, np.minimum(yy, HEIGHT - 1 - yy) / HEIGHT)
    best = max(score for score, *_ in views)
    for score, view, center, up, fov in views:
        soft = _project(np.clip(border / 0.2, 0, 1), center, up, fov, cols, rows, shape, 0.0)
        weight = soft * math.exp(-14 * (best - score)) + 1e-9 * (soft > 0)
        sure |= (soft > 0.05) & (score > best - 0.3)
        total += weight * np.log(np.maximum(_project(view, center, up, fov, cols, rows, shape), 0.01))
        power += weight
    return np.exp(total / power), sure


def _project(view, center, up, fov, cols, rows, shape, beyond=None):
    h, w = shape
    lon = (cols + 0.5) / w * 2 * math.pi - math.pi - math.radians(center)
    tan = np.tan((0.5 - (rows + 0.5) / h) * math.pi)[:, None]
    cos, sin = math.cos(math.radians(up)), math.sin(math.radians(up))
    z = np.cos(lon)[None] * cos + tan * sin
    behind, z = z < 1e-3, np.maximum(z, 1e-3)
    focal = WIDTH / 2 / math.tan(math.radians(fov) / 2)
    x = np.sin(lon)[None] / z * focal + WIDTH / 2 - 0.5
    y = -(tan * cos - np.cos(lon)[None] * sin) / z * focal + HEIGHT / 2 - 0.5
    x, y = np.where(behind, -1e4, x).astype(np.float32), y.astype(np.float32)
    if beyond is None:
        return cv2.remap(view, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(view, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=beyond)


def repair(image: np.ndarray, near: np.ndarray, outline, model=None, progress=None):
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
        views = _look(model, image, near, everything, (x0, y0, x1, y1), progress)
        whole = sorted((view for view in views if view[4] >= 1.1 * (x1 - x0) / w * 360 or view is views[0]), key=lambda view: -view[0])[:1]
        sets = [views, whole] if len(views) > 1 else [views] if views else []
        for number, chosen in enumerate(sets):
            fresh, sure = _combine(chosen, cols, rows, (h, w))
            whole_hole, small_whole = hole, small_hole
            # Wo nur unglaubwuerdige Ansichten hinschauen, bleibt die bisherige Tiefe
            hole = hole & sure
            small_hole = small_hole & (cv2.resize(sure.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
            small = fresh if factor == 1 else cv2.resize(fresh, size, interpolation=cv2.INTER_AREA)
            # Restlichen Unterschied zur Umgebung weich nach innen verteilen: kein Absatz am Kreisrand
            ratio = cv2.medianBlur(np.log(np.maximum(small_part, 0.01) / small).astype(np.float32), 5)
            shape = 30 * np.log(small)
            far_ring = ~small_hole & (small_part < 0.12)
            through = far_ring.any() and float(np.median(small[far_ring])) < 0.22  # KI sieht durch die Scheibe
            view_out = far_ring if through else ~small_hole & (ratio < -0.6)
            unknown = small_hole | view_out
            if (~unknown).any():
                ratio = spread(np.clip(ratio, -0.6, 1.5), unknown, shape, 1e-5, 1e-6)
            fresh = fresh * np.exp(large(ratio))
            if view_out.sum() > 0.02 * (~small_hole).sum():
                if through:
                    limit = float(np.clip(1.25 * np.median(small[far_ring]), 0.08, 0.17))
                    outside = (small < limit).astype(np.uint8)
                else:  # Was gehoert zum Durchblick? Von den bekannten Stellen am Rand aus bis zur naechsten Bildkante
                    label = spread(view_out.astype(np.float32), small_hole, np.dstack([calm, 0.5 * shape]), 1e-5, 1e-6)
                    outside = cv2.medianBlur((label > 0.5).astype(np.uint8), 5)
                far = spread(small_part, small_hole | ~view_out, None)
                fresh = np.where(_enlarge(outside.astype(np.float32), small_lab, lab) > 0.5, np.minimum(large(far), fresh), fresh)
            results.append((f"KI {number + 1}", finish(fresh)))
            hole, small_hole = whole_hole, small_whole
    around = spread(small_part, small_hole, calm)
    around = around if factor == 1 else _enlarge(around, small_lab, lab)
    results.append(("Umgebung", finish(around)))
    smooth = large(spread(small_part, small_hole, None))
    results.append(("Glatt", np.where(hole, smooth, part).astype(np.float32)))
    return rows, cols % w, hole, results
