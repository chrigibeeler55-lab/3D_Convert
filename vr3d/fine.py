"""Feine Tiefenkarte fuer Innenraum-Bilder in voller Aufloesung.

1. Raum ausmessen: Boden, Decke und die Wandlinien unter der Decke haben bekannte Entfernungen.
2. Weite Ansichten des feinen Modells daran ausrichten, das ergibt den ganzen Raum.
3. Nahansichten liefern die Details und werden oertlich an den Raum angepasst.
4. Wo das der bisherigen Berechnung grossflaechig widerspricht (z. B. Glastueren), gilt die bisherige.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .da3 import HEIGHT, WIDTH
from .room import _sample, _step, _tile, latitudes
from .scene import ROOM_EYE_HEIGHT, _corners, _to_panorama, _twigs, window_mask

W, H = 4000, 2000       # Arbeitsgroesse fuer den Raum
WIDE, CLOSE = 66, 30    # Breite der Ansichten in Grad


def measure_room(frame: np.ndarray, seen: dict):
    """Bekannte Naehe (sonst NaN) mit Gewicht, dazu Deckenhoehe relativ zum Boden. None ohne Decke."""
    floor, ceiling, lat = seen["floor"], seen["ceiling"], latitudes(H)
    gray = cv2.cvtColor(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    change = np.abs(cv2.Sobel(cv2.GaussianBlur(gray, (0, 0), 1), cv2.CV_32F, 0, 1, ksize=3))

    def border(mask, up):
        rows = np.arange(H // 2 - 8, H // 2 - 330, -1) if up else np.arange(H // 2 + 8, H // 2 + 330)
        result, near_edge = np.full(W, np.nan), 1 - np.abs(np.arange(-10, 11)) / 14
        for x in range(W):
            hits = np.flatnonzero(mask[rows, x] > 0.5)
            if not len(hits):
                continue
            y = rows[hits[0]]
            if (mask[y - 40:y, x] if up else mask[y:y + 40, x]).mean() < 0.8:
                continue
            strength = change[y - 10:y + 11, x] * near_edge
            best = int(strength.argmax())
            result[x] = y - 10 + best if strength[best] > 6 else y
        return result

    top, bottom = border(ceiling, True), border(floor, False)
    tan_top = np.tan((0.5 - (top + 0.5) / H) * math.pi)
    tan_bottom = np.tan(((bottom + 0.5) / H - 0.5) * math.pi)
    both = np.isfinite(tan_top) & np.isfinite(tan_bottom)
    ratio = tan_bottom[both] / tan_top[both]
    counts, steps = np.histogram(ratio, np.arange(0.4, 4, 0.04))
    if counts.max(initial=0) < W * 0.02:
        return None
    guess = steps[counts.argmax()] + 0.02
    level = float(np.median(ratio[np.abs(ratio / guess - 1) < 0.04]))
    known, weight = np.full((H, W), np.nan, np.float32), np.zeros((H, W), np.float32)
    kernel, tan = np.ones((13, 13), np.uint8), np.broadcast_to(np.tan(np.clip(lat, -1.5, 1.5)), (H, W))
    sure = (cv2.erode(floor, kernel) > 0.7) & (lat < -0.13)
    known[sure], weight[sure] = -tan[sure], 1.0
    sure = (cv2.erode(ceiling, kernel) > 0.7) & (lat > 0.13)
    known[sure], weight[sure] = tan[sure] * level, 0.7
    for x in np.flatnonzero(np.isfinite(top)):  # Wandstreifen direkt unter der Decke
        rows = slice(int(top[x]) + 12, int(top[x]) + 38)
        known[rows, x], weight[rows, x] = level * tan_top[x], 1.5
    return known, weight, level


def _nearest(img, lon, lat):
    h, w = img.shape
    return img[np.clip(((0.5 - lat / math.pi) * h).astype(int), 0, h - 1), (((lon / (2 * math.pi) + 0.5) % 1) * w).astype(int) % w]


def fit_depth(depth, flat, known, weight):
    """Faktor und Versatz der Modelltiefe, passend zu bekannten Stellen. Dazu der passende Anteil."""
    use = np.flatnonzero((np.isfinite(known) & (weight > 0)).ravel())[::5]
    if len(use) < 160:
        return None
    target, x, power = 1 / (known.ravel()[use] * flat.ravel()[use]), depth.ravel()[use], weight.ravel()[use]
    random, best, fit = np.random.default_rng(0), -1.0, None
    smallest = 0.05 * float(np.median(x))
    for _ in range(300):
        a, b = random.integers(0, len(use), 2)
        if abs(x[a] - x[b]) < smallest:
            continue
        scale = (target[a] - target[b]) / (x[a] - x[b])
        if scale <= 0:
            continue
        offset = target[a] - scale * x[a]
        score = float((power * (np.abs(scale * x + offset - target) < 0.05 * target)).sum())
        if score > best:
            best, fit = score, np.array([scale, offset])
    if fit is None:
        return None
    system, importance = np.stack([x, np.ones_like(x)], axis=1), power / target
    for _ in range(20):
        error = (system @ fit - target) / target
        trust = importance / (1 + (error / 0.04) ** 2)
        fit = np.linalg.lstsq(system * trust[:, None], target * trust, rcond=None)[0]
    if fit[0] <= 0:
        return None
    return fit, float(np.mean(np.abs(system @ fit - target) < 0.06 * target))


def _paste(near, center, up, fov, value, total, power, feather) -> None:
    grid, x, y, _ = _to_panorama(center, up, fov, WIDTH, value.shape[1])
    y = y - (WIDTH - HEIGHT) / 2
    edge = np.minimum(np.minimum(x, WIDTH - 1 - x) / (WIDTH / 2), np.minimum(y, HEIGHT - 1 - y) / (HEIGHT / 2))
    weight = (_step(edge, 0, feather) * power + (edge > 0) * 1e-4).astype(np.float32)
    value[grid] += weight * cv2.remap(near.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    total[grid] += weight


def _guided(shape, target, weight, radius):
    """Passt die feine Form oertlich an den Raum an, ohne ihre Kanten zu verwischen."""
    def mean(img):
        return cv2.blur(img, (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT)
    norm = mean(weight) + 1e-6
    s, t = mean(shape * weight) / norm, mean(target * weight) / norm
    spread, common = mean(shape * shape * weight) / norm - s * s, mean(shape * target * weight) / norm - s * t
    gain = np.clip((common + 0.01) / (spread + 0.01), 0.3, 3)
    return mean(gain) * shape + mean(t - gain * s)


def _opening(near, degrees):
    """Grossflaechige Form ohne alles, was schmaler als so viele Grad ist."""
    small = cv2.resize(near, (1000, 500), interpolation=cv2.INTER_AREA)
    size = round(degrees * 1000 / 360) | 1
    small = cv2.copyMakeBorder(small, 0, 0, size, size, cv2.BORDER_WRAP)
    small = cv2.morphologyEx(small, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return cv2.GaussianBlur(small, (0, 0), 3)[:, size:-size]


def fine_depth(model, frame: np.ndarray, seen: dict, usual: np.ndarray, fixes=(), progress=None,
               patches=()) -> np.ndarray | None:
    """usual: bisherige Tiefe in Bildgroesse. None, wenn sich der Raum nicht ausmessen laesst."""
    room = measure_room(frame, seen)
    if room is None:
        return None
    known, weight, level = room
    h, w = usual.shape
    pictures = {}

    def look(center, up, fov):
        size = min(w, round(WIDTH / fov * 360 * 1.2 / 2) * 2)
        if size not in pictures:
            pictures[size] = frame if size == w else cv2.resize(frame, (size, size // 2), interpolation=cv2.INTER_AREA)
        lon, lat, flat = _tile(center, up, fov, WIDTH, HEIGHT)
        return model(_sample(pictures[size], lon, lat)), lon, lat, flat

    want = cv2.dilate(np.maximum(np.maximum(seen["things"], seen["leaves"]), seen["lamp"]), np.ones((23, 23), np.uint8))
    want, close = (want > 0.3).astype(np.float32), []
    for up in (-41, -28, -15, -2, 11):
        for center in np.arange(-180, 180, 20 if up > -35 else 24):
            lon, lat, _ = _tile(center, up, CLOSE, WIDTH, HEIGHT)
            if _nearest(want, lon, lat)[70:-70, 100:-100].mean() > 0.03:
                close.append((float(center), up))
    wide, done = [(center, up) for up in (-25, 8) for center in range(-180, 180, 40)], 0
    total_steps = len(wide) + len(close)

    def tick():
        nonlocal done
        done += 1
        if progress:
            progress(done, total_steps)

    value, total = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for center, up in wide:
        depth, lon, lat, flat = look(center, up, WIDE)
        tick()
        result = fit_depth(depth, flat, _nearest(known, lon, lat), _nearest(weight, lon, lat))
        if result and result[1] >= 0.5:
            near = 1 / (np.maximum(result[0][0] * depth + result[0][1], 0.05) * flat)
            _paste(near, center, up, WIDE, value, total, result[1] ** 2, 0.5)
    if (total[round(H * 0.42):round(H * 0.6)] > 1e-3).mean() < 0.6:
        return None
    base = value / np.maximum(total, 1e-6)
    covered = cv2.resize((total > 1e-3).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    value, total = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for center, up in close:
        depth, lon, lat, flat = look(center, up, CLOSE)
        tick()
        target = cv2.GaussianBlur(_nearest(base, lon, lat).astype(np.float32), (0, 0), 2)
        result = fit_depth(depth, flat, np.where(target > 0.03, target, np.nan), np.ones_like(target))
        if result is None:
            continue
        near = (1 / (np.maximum(result[0][0] * depth + result[0][1], 0.05) * flat)).astype(np.float32)
        trust = (1 / (1 + ((near / np.maximum(target, 0.02) - 1) / 0.25) ** 2)).astype(np.float32)
        middle = float(np.median(target))
        _paste(_guided(near / middle, target / middle, trust, 125) * middle, center, up, CLOSE, value, total, 1, 0.5)
    blend = _step(total, 0, 0.08)
    near = cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR) * (1 - blend) + value / np.maximum(total, 1e-6) * blend
    return _compose(frame, seen, near.astype(np.float32), usual, covered, level, fixes, patches)


def _compose(frame, seen, near, usual, covered, level, fixes, patches) -> np.ndarray:
    h, w = near.shape
    lat = latitudes(h)

    def big(name):
        return cv2.resize(seen[name], (w, h), interpolation=cv2.INTER_LINEAR)

    # Blick ins Freie: Was nicht vor der Scheibe steht, ist weit weg
    things = np.maximum(np.maximum(big("things"), big("leaves")), big("lamp"))
    pane = cv2.resize(_opening(near, 9.7), (w, h), interpolation=cv2.INTER_LINEAR)
    objects = ((near > 1.06 * pane) & ((things > 0.1) | (big("window") * (big("picture") < 0.3) < 0.5))) | (things > 0.75)
    objects = cv2.morphologyEx(objects.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    glass = window_mask(frame, seen, objects & (near > 1.03 * pane))
    ground = np.tan(np.clip(-lat, 0, 1.5)).astype(np.float32)
    glass &= ~((lat < -0.12) & (np.abs(near - ground) < 0.1 * ground))
    result = np.where(glass, np.maximum(0.05, 0.5 * ground), near).astype(np.float32)
    for name, plane in (("floor", ground), ("ceiling", np.tan(np.clip(lat, 0, 1.5)) * level)):
        plane = np.maximum(plane, 1e-3)
        sure = _step(big(name), 0.6, 0.85) * (1 - _step(np.abs(near / plane - 1), 0.06, 0.14))
        result = (result * (1 - sure) + plane * sure).astype(np.float32)

    # Grosse Widersprueche (Glastueren, Spiegelungen): dort der bisherigen Berechnung glauben
    a, b = (cv2.resize(_opening(img, 2.5), (W, H), interpolation=cv2.INTER_LINEAR) for img in (result, usual))
    differ = (np.maximum(a, b) > 1.35 * np.minimum(a, b) + 0.03).astype(np.uint8)
    differ = cv2.morphologyEx(differ, cv2.MORPH_OPEN, np.ones((33, 33), np.uint8))
    # ganze Fensterbreiten aus einer Quelle nehmen, sonst entstehen Flicken
    share = differ[round(H * 0.36):round(H * 0.66)].mean(axis=0)[None]
    columns = np.tile((share > 0.12).astype(np.uint8), (1, 3))
    columns = cv2.morphologyEx(columns, cv2.MORPH_CLOSE, np.ones((1, 12 * W // 360), np.uint8))
    columns = cv2.dilate(columns, np.ones((1, 4 * W // 360), np.uint8))[:, W:2 * W]
    differ = np.maximum(cv2.dilate(differ, np.ones((45, 45), np.uint8)), columns)
    old = cv2.resize(differ, (w, h), interpolation=cv2.INTER_NEAREST) > 0
    doors = cv2.resize(columns, (w, 1), interpolation=cv2.INTER_NEAREST)[0] > 0
    old |= (~covered & (lat < math.radians(25))) | (lat < -math.radians(44)) | (result <= 0.03)
    result = np.where(old, usual, result).astype(np.float32)
    result = _build_top(frame, result, doors, level, big("leaves"))

    for patch in patches:  # Kabel und Haengelampen sind schon exakt freigestellt
        if patch.kind == "lampe" and _real_cord(frame, patch):
            tall, wide = patch.alpha.shape
            solid = cv2.copyMakeBorder((patch.alpha > 0.3).astype(np.uint8), 0, 0, 2, 2, cv2.BORDER_CONSTANT)
            value = cv2.copyMakeBorder(patch.near.astype(np.float32), 0, 0, 2, 2, cv2.BORDER_REPLICATE)
            solid = cv2.dilate(solid, np.ones((1, 3), np.uint8)) > 0
            grid = np.ix_(np.arange(patch.y, patch.y + tall), np.arange(patch.x - 2, patch.x + wide + 2) % w)
            result[grid] = np.where(solid & (value > result[grid]), value, result[grid])
    result = heal(frame, result)
    for fix in fixes:  # Hinweise aus der Korrekturdatei
        value = ROOM_EYE_HEIGHT / fix["meter"]
        if fix["art"] == "pflanze":
            area = cv2.fillPoly(np.zeros((h, w), np.uint8), [_corners(fix, w, h)], 1) > 0
            result = np.where(area, np.minimum(result, value), result).astype(np.float32)
        else:
            patch = _twigs(frame, fix)
            part = result[patch.y:patch.y + patch.alpha.shape[0], patch.x:patch.x + patch.alpha.shape[1]]
            part[patch.alpha > 0.5] = value
    return result


def _real_cord(frame, patch) -> bool:
    """Ein Kabel ist auf ganzer Laenge als Linie sichtbar. Sonst ist es z. B. ein verlaengerter Baumstamm."""
    tall, wide = patch.alpha.shape
    inside = patch.alpha > 0.5
    thin = inside.any(axis=1) & (inside.sum(axis=1) < max(6, frame.shape[1] / 360))
    rows = np.flatnonzero(thin)
    if len(rows) < 0.3 * tall or len(rows) < 2 * np.median(inside[rows].sum(axis=1)) + 8:
        return True
    w, sides = frame.shape[1], []
    for y in rows[::max(1, len(rows) // 120)]:
        cols = np.flatnonzero(inside[y])
        line = frame[patch.y + y, (patch.x + cols) % w].astype(np.float32).mean(axis=0)
        sides.append(min(float(np.abs(frame[patch.y + y, (patch.x + x) % w].astype(np.float32) - line).max())
                         for x in (cols[0] - 4, cols[-1] + 4)))
    upper = sides[:max(1, len(sides) // 2)]
    return bool(np.mean(np.array(upper) > 5) > 0.5)


def _build_top(frame, near, doors, level, leaves) -> np.ndarray:
    """Oben ist alles einfache Geometrie: senkrechte Waende und Pfosten, darueber die ebene Decke.

    Ausgerechnet statt geschaetzt gibt es dort keine Stufen. doors: Spalten mit Glastueren; hinter
    der Scheibe laeuft die Decke (z. B. eines Balkons) als Ebene weiter.
    """
    h, w = near.shape
    lat = latitudes(h)
    plane = (np.tan(np.clip(lat, 0, 1.5)) * level).astype(np.float32)

    def row(degrees):
        return int((90 - degrees) / 180 * h)

    wall = np.median(near[row(25):row(21):4], axis=0)
    wall = np.where(wall > 1.04 * level * math.tan(math.radians(23)), wall, 0)
    # Die Oeffnung reicht bis zur echten Kante (Vorhang, Rahmen): Unter einer Wand geht es nicht ins Freie
    open_below = np.min(near[row(12):row(-2):4], axis=0) < 0.5 * np.maximum(wall, 0.2)
    reach = 2 * round(6 * w / 360) + 1
    close = cv2.dilate(np.tile(doors.astype(np.uint8)[None], (1, 3)), np.ones((1, reach), np.uint8))[0, w:2 * w] > 0
    doors = doors | (close & open_below)
    top = np.maximum(wall[None], plane)
    weight = _step(lat, math.radians(21), math.radians(25))
    # Glastueren: nur Pfosten sind ueber die ganze Hoehe gleich nah
    band = near[row(8):row(-12):4]
    middle = np.median(band, axis=0)
    post = (np.mean(np.abs(band / np.maximum(middle, 1e-3) - 1) < 0.06, axis=0) > 0.65) & (middle > 0.3)
    top_door = np.maximum(np.where(post, middle, 0)[None], plane)
    weight_door = _step(lat, math.radians(3), math.radians(11)) * ((near > 0.12) | (lat > math.radians(27))) * (leaves < 0.1)
    top, weight = np.where(doors[None], top_door, top), np.where(doors[None], weight_door, weight)
    result = (near * (1 - weight) + top * weight).astype(np.float32)
    # Ein Pfosten ist durchgehend gleich nah, auch wo sich etwas in der Scheibe daneben spiegelt
    # (unten geht er von selbst in den Boden ueber, der dort noch naeher ist)
    part = result[row(11):]
    part[:] = np.where(post & doors, np.maximum(part, middle), part)
    foot = np.maximum(middle, np.tan(np.clip(-lat, 0, 1.5)))
    result = np.where(post & doors & (lat < -math.radians(12)) & (result < 1.3 * foot) & (middle >= foot), foot, result).astype(np.float32)
    # Schwelle: Ein schmaler, unscharfer Wulst quer vor der Scheibe knickt sonst die Bodenfugen
    ground = np.tan(np.clip(-lat, 0.01, 1.5)).astype(np.float32)
    ratio = result / ground
    ridge = ((ratio > 1.02) & (ratio < 1.35) & doors & ~post & (lat < -math.radians(28)) & (lat > -math.radians(60))).astype(np.uint8)
    body = cv2.morphologyEx(ridge, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (round(w / 80) | 1,) * 2))
    ridge[cv2.dilate(body, np.ones((round(w / 130) | 1,) * 2, np.uint8)) > 0] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ridge)
    flat = (stats[:, 2] > 2.5 * stats[:, 3]) & (stats[:, 2] > w / 35)
    flat[0] = False
    result = np.where(flat[labels], np.broadcast_to(ground, result.shape), result).astype(np.float32)
    return _snap_borders(frame, result, doors)


def _snap_borders(frame, near, doors) -> np.ndarray:
    """Rand einer Glastuer (Vorhang, Wand) genau auf die Kante im Bild legen.

    Bleiben dort ein paar Pixel Vorhang beim Hintergrund, entsteht daneben ein Geisterstreifen.
    """
    h, w = near.shape
    back, reach, beyond = round(w / 2000), round(w / 530), round(w / 570)
    top, bottom = round(h * 0.3), round(h * 0.72)
    result = near.copy()
    for border in np.flatnonzero(doors != np.roll(doors, 1)):
        side = 1 if doors[border] else -1  # Richtung in die Oeffnung hinein
        first = border if side > 0 else border - 1
        cols = (first + side * np.arange(-back - 1, reach + beyond + 2)) % w
        view = cv2.GaussianBlur(frame[top:bottom][:, cols].astype(np.float32), (1, 41), 0.01, sigmaY=9)
        change = np.abs(np.diff(view, axis=1)).max(axis=2)[:, :back + reach + 1]
        edge = np.argmax(change, axis=1)
        sure = change.max(axis=1) > np.maximum(3.0, 2.5 * np.median(change, axis=1))
        if sure.mean() < 0.5:
            continue
        rows = np.arange(bottom - top)
        edge = np.interp(rows, rows[sure], edge[sure]).astype(np.float32)
        edge = np.rint(cv2.medianBlur(np.rint(edge).astype(np.uint8)[:, None], 61)[:, 0]).astype(int)
        strip = near[top:bottom][:, cols]
        wall, outside = strip[:, :1], strip[rows, edge + beyond][:, None]
        jump = wall > 1.25 * outside
        place = np.arange(len(cols))[None]
        new = np.where(jump & (place <= edge[:, None]), wall, strip)
        high = (rows + top < h // 2)[:, None]
        new = np.where(jump & high & (place > edge[:, None]) & (place < edge[:, None] + beyond), np.minimum(strip, outside), new)
        result[np.ix_(np.arange(top, bottom), cols)] = new
    return result


def find_shifts(frame, near):
    """Tiefenspruenge, wo im Bild gar keine Kante ist: Dort wuerde sich die Flaeche sichtbar verschieben.

    Liefert (fehlerhafte Pixel, echte Objektkanten).
    """
    h, w = near.shape
    lab = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB), (0, 0), 1.2)
    near_by = np.ones((round(w / 890) | 1,) * 2, np.uint8)
    contrast = cv2.subtract(cv2.dilate(lab, near_by), cv2.erode(lab, near_by)).max(axis=2)
    lat = latitudes(h)
    shift = near * np.cos(lat) * (w / 8000) * 50.9
    cross = np.ones((5, 5), np.uint8)
    size = cv2.dilate(shift, cross) - cv2.erode(shift, cross)
    jump = (size > 1.6) & (np.abs(lat) < math.radians(75))
    # Grosse Spruenge sind echte Kanten, auch ohne Kontrast (weisser Pfosten vor weissem Himmel)
    real = cv2.dilate((size > 10).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    faults = cv2.morphologyEx((jump & (contrast < 9) & ~real).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(faults)
    keep = np.maximum(stats[:, 2], stats[:, 3]) > w / 360
    keep[0] = False
    return keep[labels], (jump & (contrast >= 14)) | real


def heal(frame, near) -> np.ndarray:
    """Glaettet Stufen mitten in Flaechen. Echte Objektkanten bleiben unberuehrt."""
    h, w = near.shape
    degree = w / 360
    for width in (0.5, 0.9, 1.5):
        faults, edges = find_shifts(frame, near)
        if not faults.any():
            break
        size = round(2 * width * degree) | 1
        zone = cv2.dilate(faults.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        zone[cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 0
        # nie ueber eine echte Kante hinweg mitteln: Vordergrund und Hintergrund bleiben getrennt
        around = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        zone[cv2.dilate(near, around) - cv2.erode(near, around) > 0.2] = 0
        weight = np.minimum(cv2.GaussianBlur(zone.astype(np.float32), (0, 0), 0.25 * width * degree) * 1.3, 1) * zone
        near = (near * (1 - weight) + cv2.GaussianBlur(near, (0, 0), 0.45 * width * degree) * weight).astype(np.float32)
    return near


def flatten(depth, width: int, height: int) -> np.ndarray:
    """Hintergrund und alle freigestellten Teile (Personen, Pflanzen, Lampen) als eine Karte."""
    near = cv2.resize(depth.near, (width, height), interpolation=cv2.INTER_LINEAR).copy()
    front = depth.front
    if front is not None and front.cover is not None:
        cover, value = (cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR) for img in (front.cover, front.near))
        near = np.where(cover > 0.5, value, near)
    for patch in front.patches if front is not None else ():
        tall, wide = patch.alpha.shape
        grid = np.ix_(np.arange(patch.y, patch.y + tall), np.arange(patch.x, patch.x + wide) % width)
        near[grid] = np.where(patch.alpha > 0.5, patch.near, near[grid])
    return near.astype(np.float32)


def fill_gaps(near: np.ndarray) -> np.ndarray:
    """Ungueltige Werte (NaN, unendlich) aus der Umgebung auffuellen, damit Editor und 3D nie leer bleiben."""
    bad = ~np.isfinite(near)
    if not bad.any():
        return near
    near = np.where(bad, 0, near).astype(np.float32)
    weight = (~bad).astype(np.float32)
    size = 3
    while bad.any() and size < max(near.shape):
        total = cv2.blur(near * weight, (size, size))
        count = cv2.blur(weight, (size, size))
        found = bad & (count > 1e-3)
        near[found] = total[found] / count[found]
        weight[found] = 1
        bad &= ~found
        size *= 2
    near[bad] = float(np.median(near[~bad])) if (~bad).any() else 0.5
    return near

