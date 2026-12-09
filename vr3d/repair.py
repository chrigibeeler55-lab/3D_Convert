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
CHANGE = 0.1  # ab diesem Unterschied (rund 10 %) gilt eine Flaeche als falsch
SAME_COLOR = 6.0
DEBUG: list = []  # nur fuer Tests: warum welche Flaeche geaendert wurde
LOOK_ALIKE = 9.0  # groesster Farbabstand fuer "sieht gleich aus"  # Lab-Abstand, ab dem zwei Flaechen verschiedene Dinge sind
MIN_RING, MIN_AGREE = 0.55, 0.4  # darunter wird eine Ansicht verworfen
SQUARE = 640  # Bildgroesse fuer die Raum-Erkennung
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


def _project(view, center, up, fov, cols, rows, shape, beyond=None, nearest=False):
    view_h, view_w = view.shape[:2]
    h, w = shape
    lon = (cols + 0.5) / w * 2 * math.pi - math.pi - math.radians(center)
    tan = np.tan((0.5 - (rows + 0.5) / h) * math.pi)[:, None]
    cos, sin = math.cos(math.radians(up)), math.sin(math.radians(up))
    z = np.cos(lon)[None] * cos + tan * sin
    behind, z = z < 1e-3, np.maximum(z, 1e-3)
    focal = view_w / 2 / math.tan(math.radians(fov) / 2)
    x = np.sin(lon)[None] / z * focal + view_w / 2 - 0.5
    y = -(tan * cos - np.cos(lon)[None] * sin) / z * focal + view_h / 2 - 0.5
    x, y = np.where(behind, -1e4, x).astype(np.float32), y.astype(np.float32)
    if nearest:
        return cv2.remap(view, x, y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
    if beyond is None:
        return cv2.remap(view, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.remap(view, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=beyond)


def _areas(color: np.ndarray) -> np.ndarray:
    """Zerlegt den Ausschnitt in Flaechen, die an Farbkanten enden (Stuhl, Storen, Wand ...)."""
    h, w = color.shape[:2]
    cut = cv2.ximgproc.segmentation.createGraphSegmentation(sigma=0.4, k=80, min_size=max(10, h * w // 8000))
    return cut.processImage(color)


def _neighbours(areas: np.ndarray):
    """Paare benachbarter Flaechen mit der Laenge ihrer gemeinsamen Grenze."""
    pairs = []
    for a, b in ((areas[:, :-1], areas[:, 1:]), (areas[:-1], areas[1:])):
        cut = a != b
        pairs.append(np.stack([a[cut], b[cut]], axis=1))
    pairs = np.concatenate(pairs)
    pairs = np.sort(pairs, axis=1)
    unique, length = np.unique(pairs, axis=0, return_counts=True)
    return unique, length


def _groups(areas, hole, lab):
    """Welche Flaechen reichen ueber den Kreis hinaus (dort ist ihre Tiefe richtig)?

    Kleine Flaechen gleicher Farbe (Blaetter, Holzmaserung) zaehlen zu ihrer Nachbarflaeche.
    Liefert je Flaeche die Gruppe und ob die Gruppe ausserhalb des Kreises verankert ist.
    """
    count = areas.max() + 1
    inside = np.bincount(areas[hole], minlength=count)
    outside = np.bincount(areas[~hole], minlength=count)
    anchored = outside >= np.maximum(25, 0.15 * (inside + outside))
    colors = np.stack([np.bincount(areas.ravel(), weights=lab[..., c].ravel(), minlength=count)
                       for c in range(3)], axis=1) / np.maximum(inside + outside, 1)[:, None]
    group = np.arange(count)
    pairs, length = _neighbours(areas)
    size = inside + outside
    close = np.linalg.norm(colors[pairs[:, 0]] - colors[pairs[:, 1]], axis=1) < SAME_COLOR
    for _ in range(3):  # sehr aehnliche, kleine Nachbarn eines verankerten Teils gehoeren dazu (Holzmaserung)
        for (a, b), n in zip(pairs[close], length[close]):
            for one, two in ((a, b), (b, a)):
                if anchored[group[one]] and not anchored[group[two]] and size[two] < 4 * n:
                    group[group == group[two]] = group[one]
    return group, anchored[group]


FAR_KINDS = {1, 2, 4, 9, 16, 21, 25, 26, 29, 46, 48, 60, 68, 72, 94}  # Aussicht: Haus, Himmel, Baum, Berg ...
GLASS = 8
SURFACE_KINDS = {0, 3, 5, 6, 8, 11, 13, 28, 52}  # Wand, Boden, Decke, Scheibe: keine Gegenstaende


def _kind_groups(areas, kinds, hole):
    """Verbindet benachbarte Farbflaechen derselben Klasse zu einem Ding. Liefert Gruppe und Klasse je Flaeche."""
    count = areas.max() + 1
    valid = (kinds >= 0) & (kinds != GLASS)  # hinter einer Scheibe kann alles sein
    vote = np.zeros((count, 151), np.int32)
    np.add.at(vote, (areas[valid], kinds[valid]), 1)
    # Nur eindeutige Flaechen bekommen eine Klasse (die Erkennung ist an Raendern grob)
    kind = np.where(vote.max(1) > 0.6 * np.maximum(vote.sum(1), 1), vote.argmax(1), -1)
    kind = np.where(vote.sum(1) > 0, kind, -1)
    parent = np.arange(count)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    pairs, _ = _neighbours(areas)
    for a, b in pairs:
        if kind[a] == kind[b] and kind[a] >= 0:
            parent[root(a)] = root(b)
    group = np.array([root(i) for i in range(count)])
    inside = np.bincount(group[areas][hole], minlength=count)
    outside = np.bincount(group[areas][~hole], minlength=count)
    anchored = outside >= np.maximum(25, 0.15 * (inside + outside))
    return group, anchored[group], kind


def _features(lab: np.ndarray) -> np.ndarray:
    grain = cv2.morphologyEx(lab[..., 0], cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return np.dstack([lab, 0.6 * grain])


def _like_source(areas, region, feature, source_look, far_look, sure=None) -> np.ndarray:
    """Teile von region, deren Farbflaechen dem Vorbild aehnlicher sehen als jeder bekannten Aussicht."""
    if far_look is None or not len(far_look):
        return region
    keep = np.zeros_like(region)
    for a in np.unique(areas[region]):
        part = region & (areas == a)
        if sure is not None and sure[part].mean() > 0.85:  # die Erkennung ist sich hier sicher
            keep |= part
            continue
        look = feature[part].mean(axis=0)
        if np.linalg.norm(look - source_look) <= np.linalg.norm(far_look - look, axis=1).min() + 1.0:
            keep |= part
    return keep


def _look_alike(labels, loose, hole, lab, near, kind=None):
    """Tiefe der aehnlichsten richtigen Flaeche fuer jede lose Flaeche (0: keine passt sicher genug)."""
    count = labels.max() + 1
    feature = _features(lab)
    size = np.bincount(labels.ravel(), minlength=count)
    mean = np.stack([np.bincount(labels.ravel(), weights=feature[..., c].ravel(), minlength=count)
                     for c in range(feature.shape[2])], axis=1) / np.maximum(size, 1)[:, None]
    outside = np.bincount(labels[~hole], minlength=count)
    known = (outside > 0.5 * size) | ((kind is not None) & (outside >= 30))
    loose_ids = np.unique(labels[loose])
    ref_ids = np.flatnonzero(known & (outside >= 30))
    result, choices = np.zeros(count, np.float32), {}
    source = np.full(count, -1)
    if not len(ref_ids):
        return result, choices, (mean, source, ref_ids, np.zeros(0))
    ref_depth = np.array([np.median(near[(labels == i) & ~hole]) for i in ref_ids], np.float32)
    ys, xs = np.indices(labels.shape)
    middle = np.stack([np.bincount(labels.ravel(), weights=v.ravel(), minlength=count) for v in (ys, xs)], axis=1) \
        / np.maximum(size, 1)[:, None]
    diagonal = math.hypot(*labels.shape)
    for g in loose_ids:
        if kind is not None and kind[g] >= 0 and kind[g] not in SURFACE_KINDS:
            if kind[g] in FAR_KINDS:
                continue  # Aussicht bleibt Aussicht
            same = kind[ref_ids] == kind[g]
            if same.any():  # das naechste richtige Ding derselben Art (der andere Stuhl)
                space = np.linalg.norm(mean[ref_ids] - mean[g], axis=1) \
                    + 10 * np.linalg.norm(middle[ref_ids] - middle[g], axis=1) / diagonal
                space[~same | (ref_ids == g)] = np.inf
                if np.isfinite(space.min()):
                    result[g] = ref_depth[int(np.argmin(space))]
                    source[g] = ref_ids[int(np.argmin(space))]
                    continue
        # Aussehen zaehlt am meisten, raeumliche Naehe entscheidet zwischen gleich aussehenden Flaechen
        score = np.linalg.norm(mean[ref_ids] - mean[g], axis=1) \
            + 10 * np.linalg.norm(middle[ref_ids] - middle[g], axis=1) / diagonal
        score[ref_ids == g] = np.inf  # nicht mit sich selbst vergleichen
        best = int(np.argmin(score))
        if score[best] > LOOK_ALIKE:
            continue
        other = np.abs(np.log(ref_depth / ref_depth[best])) > 0.25
        if other.any() and score[other].min() < score[best] + 2.0:  # zwei Moeglichkeiten
            second = np.flatnonzero(other)[np.argmin(score[other])]
            choices[g] = (float(ref_depth[best]), float(ref_depth[second]))
            continue
        result[g] = ref_depth[best]
        source[g] = ref_ids[best]
    return result, choices, (mean, source, ref_ids, ref_depth)


def _classify(classes, image, box, cols, rows, shape) -> np.ndarray:
    """Klasse je Pixel des Ausschnitts aus einer Ansicht, die den Kreis gut zeigt."""
    h, w = shape
    x0, y0, x1, y1 = box
    up = (0.5 - (y0 + y1) / 2 / h) * 180
    center = ((x0 + x1) / 2 / w - 0.5) * 360
    closest = min(abs(0.5 - y0 / h), abs(0.5 - y1 / h)) * math.pi if (y0 - h / 2) * (y1 - h / 2) > 0 else 0.0
    need = max((x1 - x0) / w * 360 * math.cos(closest), 1.5 * (y1 - y0) / h * 180)
    fov = float(np.clip(2.0 * need, 25, MAX_VIEW))
    lon, lat, _ = _tile(center, up, fov, SQUARE, SQUARE)
    size = min(w, round(SQUARE / fov * 360 * 1.2 / 2) * 2)
    picture = image if size >= w else cv2.resize(image, (size, round(size * h / w)), interpolation=cv2.INTER_AREA)
    found = classes(_sample(picture, lon, lat)).astype(np.float32)
    return _project(found, center, up, fov, cols, rows, shape, nearest=True).astype(np.int16)


def repair(image: np.ndarray, near: np.ndarray, outline, model=None, progress=None, classes=None):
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
    small_color = color if factor == 1 else cv2.resize(color, size, interpolation=cv2.INTER_AREA)
    areas = _areas(small_color)
    kind = kinds = None
    if classes is not None:
        try:
            kinds = _classify(classes, image, (x0, y0, x1, y1), cols, rows, (h, w))
            kinds = cv2.resize(kinds, size, interpolation=cv2.INTER_NEAREST) if factor > 1 else kinds
            group, anchored, kind_of = _kind_groups(areas, kinds, small_hole)
            kind = np.full(group.max() + 1, -1)
            kind[group] = kind_of
        except Exception as error:  # Erkennung nicht verfuegbar: nur nach Farbe
            kind = kinds = None
            print(f"Hinweis: Reparieren ohne Raum-Erkennung ({error})", flush=True)
    if kind is None:
        group, anchored = _groups(areas, small_hole, small_lab)
    feature = _features(small_lab)
    # 1. Flaechen, die ueber den Kreis hinausgehen: innen so fortsetzen, wie sie aussen richtig sind
    member = group[areas].astype(np.float32)
    separate = np.dstack([calm, member * 1000])  # zwischen Gruppen fliesst nichts
    carried = spread(small_part, small_hole, separate, 1e-7)
    tied = anchored[areas] & small_hole
    loose_base = ~anchored[areas] & small_hole

    def settle(base, loose_value=None, smooth_value=None):
        """Neue Tiefe des Ausschnitts, Flaeche fuer Flaeche.

        Ueber den Kreis hinausreichende Flaechen, die im Kreis gebrochen sind, werden fortgesetzt. Lose Flaechen
        bekommen der Reihe nach: KI-Tiefe (loose_value), die Tiefe eines gleichen Dings in der Naehe oder die Tiefe
        dessen, worauf sie stehen. smooth_value ersetzt das alles (Variante "Glatt").
        """
        why = np.zeros(areas.shape, np.uint8)
        far_seen = None
        ring_top = float(np.percentile(small_part[~small_hole], 95)) if (~small_hole).any() else 0.0
        far_ring = ~small_hole & (small_part < 0.15)
        if far_ring.sum() > 30 and loose_value is not None:
            far_seen = float(np.median(loose_value[far_ring]))
        new = base.copy()
        unsure = np.zeros(areas.shape, bool)
        off = np.abs(np.log(np.maximum(carried, 0.01) / np.maximum(base, 0.01))) > CHANGE
        log_base = np.log(np.maximum(base, 0.01)).astype(np.float32)
        jumps = cv2.morphologyEx(log_base, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0.2
        for g in np.unique(group[areas][tied]):
            part_of = tied & (group[areas] == g)
            outer = (group[areas] == g) & ~small_hole
            if jumps[outer].mean() > 0.02:  # aussen selbst mit Spruengen: kein verlaesslicher Anker
                continue
            share = off[part_of].mean()
            if 0.1 < share < 0.9:  # im Kreis gebrochen: ein Teil stimmt schon, der Rest wird fortgesetzt
                fix = part_of & off
                new[fix] = carried[fix]
                why[fix] = 1
            elif share >= 0.9:  # ganz anders als aussen: wie eine lose Flaeche pruefen
                unsure[part_of] = True
        heights, labels = np.indices(areas.shape)[0], group[areas]
        far_look = None
        loose = loose_base | unsure
        match_depth, choices, (look, source, ref_ids, ref_depth) = _look_alike(labels, loose, small_hole, small_lab, base, kind)
        far_refs = ref_ids[ref_depth < 0.15] if len(ref_depth) else ref_ids[:0]
        far_look = look[far_refs] if len(far_refs) else None
        order = sorted(np.unique(labels[loose]), key=lambda g: -heights[labels == g].max())
        done = np.zeros(areas.shape, bool)
        for g in order:
            region = loose & (labels == g)
            done |= region
            if smooth_value is not None:
                if np.median(np.abs(np.log(np.maximum(smooth_value[region], 0.01) / np.maximum(base[region], 0.01)))) > CHANGE:
                    new[region] = smooth_value[region]
                continue
            have = float(np.median(new[region]))
            # Ein fehlendes Ding wirkt fast immer zu weit weg (es verschmilzt mit dem Hintergrund).
            # KI: wenn sie die Flaeche deutlich naeher sieht
            if loose_value is not None:
                seen = float(np.median(loose_value[region]))
                # Sieht die KI die Flaeche gleich wie die bekannte Aussicht, kann sie sie nicht unterscheiden
                like_far = far_seen is not None and abs(math.log(seen / far_seen)) < 2 * CHANGE
                # Nach hinten nur, wenn die Flaeche naeher ist als fast alles rundherum (eine Beule)
                backwards_ok = have > ring_top
                if abs(math.log(seen / max(have, 0.01))) > 2 * CHANGE and not like_far \
                        and (seen > have or backwards_ok):
                    new[region] = loose_value[region]
                    why[region] = 2
                    continue
            # Gleiches Aussehen wie eine richtige Flaeche in der Naehe (der zweite Stuhl, der Rest des Storens)
            blind = loose_value is not None and far_seen is not None and \
                abs(math.log(float(np.median(loose_value[region])) / far_seen)) < 2 * CHANGE
            if g in choices and loose_value is not None and not (blind and kind is not None):
                # Zwei gleich aussehende Flaechen mit verschiedener Tiefe: die KI entscheidet, welche passt
                seen = float(np.median(loose_value[region]))
                pick = min(choices[g], key=lambda depth: abs(math.log(seen / depth)))
                if abs(math.log(pick / max(have, 0.01))) > 1.5 * CHANGE:
                    new[region] = pick
                    why[region] = 3
                continue
            if match_depth[g] > 0 and not (g in choices):
                if abs(math.log(match_depth[g] / max(have, 0.01))) > 1.5 * CHANGE:
                    # Jede Farbflaeche einzeln: sieht sie dem Vorbild aehnlicher als der Aussicht?
                    region = region & _like_source(areas, region, feature, look[source[g]], far_look,
                                                       None if kinds is None or kind is None else kinds == kind[g])
                    why[region] = 3
                continue
            # Unterkante: das Pixel direkt darunter, das nicht zur Flaeche gehoert
            whole = labels == g
            below = np.zeros_like(whole)
            below[1:] = whole[:-1] & ~whole[1:]
            under = new[below & (~loose | (done & ~region))]
            if under.size >= 3:
                support = float(np.median(under))
                if np.median(new[region]) < 0.85 * support:  # steht weiter weg als sein Boden: unmoeglich
                    new[region] = support
                    why[region] = 4
                    continue
            if unsure[region].any():  # nichts anderes passt: so fortsetzen, wie die Flaeche aussen ist
                new[region] = carried[region]
                why[region] = 1
        DEBUG[:] = (DEBUG + [why])[-8:]
        return new

    def keep_right(small_new, full_new):
        """Nur geaenderte Flaechen bekommen die neue Tiefe, genau bis zur Farbkante."""
        take = np.abs(np.log(np.maximum(small_new, 0.01) / np.maximum(small_part, 0.01))) > 1e-4
        take = take if factor == 1 else _enlarge(take.astype(np.float32), small_lab, lab) > 0.5
        return np.where(take & hole, full_new, part).astype(np.float32)

    def large_sharp(value):
        return value if factor == 1 else _enlarge(value, small_lab, lab)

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
            small_fresh = fresh if factor == 1 else cv2.resize(fresh, size, interpolation=cv2.INTER_AREA)
            chosen_small = settle(small_part, small_fresh)
            results.append((f"KI {number + 1}", keep_right(chosen_small, finish(large_sharp(chosen_small)))))
    # Ohne KI: verankerte Flaechen fortsetzen, lose Flaechen auf ihren Boden stellen
    chosen_small = settle(small_part)
    results.append(("Umgebung", keep_right(chosen_small, finish(large_sharp(chosen_small)))))
    # Glatt: alles Falsche weich aus der Umgebung (Flecken mitten auf einer Flaeche)
    guess = spread(small_part, small_hole, None)
    smooth = settle(small_part, smooth_value=guess)
    results.append(("Glatt", keep_right(smooth, large(smooth))))
    return rows, cols % w, hole, results
