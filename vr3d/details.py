"""Duenne Gegenstaende (Lampenstangen, Kabel, Stuhlbeine) in die Tiefe eintragen.

Im ganzen Panorama sind solche Dinge zu fein fuer die Tiefen-KI. Sie kleben dann an
Decke und Wand dahinter und wirken in VR verbogen. Darum wird das Bild zusaetzlich in
vergroesserten Ausschnitten berechnet; uebernommen wird nur, was duenn ist und vorne liegt.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SIZE = 700                          # Ausschnitt in Pixeln (Vielfaches von 14)
FOV = math.radians(36)
PITCHES = (-36, -12, 12, 36)        # Blickhoehen in Grad
THIN = 1.2                          # groesste Dicke in Grad


def _tiles():
    for pitch in PITCHES:
        count = math.ceil(360 * math.cos(math.radians(abs(pitch) - 12)) / 27)
        for k in range(count):
            yield 2 * math.pi * k / count, math.radians(pitch)


def _rays(yaw: float, pitch: float):
    """Laenge, Breite und Umrechnung (Bildtiefe -> waagrechte Entfernung) je Ausschnittpixel."""
    t = (np.arange(SIZE) + 0.5 - SIZE / 2) / (SIZE / 2) * math.tan(FOV / 2)
    right, up = np.meshgrid(t, -t)
    forward = math.cos(pitch) - up * math.sin(pitch)
    height = math.sin(pitch) + up * math.cos(pitch)
    flat = np.hypot(forward, right)
    return yaw + np.arctan2(right, forward), np.arctan2(height, flat), 1 / flat


def _sample(img: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = (lon / (2 * math.pi) + 0.5) % 1 * w - 0.5
    y = (0.5 - lat / math.pi) * h - 0.5
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _fit(x: np.ndarray, y: np.ndarray):
    """Robuste Gerade y = a * x + b; None, wenn beide Tiefen nicht zusammenpassen."""
    x, y = x[::9, ::9].ravel().astype(np.float64), y[::9, ::9].ravel().astype(np.float64)
    weight = np.ones_like(x)
    for _ in range(8):
        mx, my = np.average(x, weights=weight), np.average(y, weights=weight)
        a = np.average((x - mx) * (y - my), weights=weight) / (np.average((x - mx) ** 2, weights=weight) + 1e-12)
        b = my - a * mx
        error = np.abs(y - a * x - b)
        weight = 1 / (1 + (error / (np.median(error) * 1.5 + 1e-6)) ** 2)
    spread = np.percentile(y, 90) - np.percentile(y, 10)
    return (a, b) if a > 0 and np.median(error) < 0.2 * spread + 0.003 else None


def add_thin_objects(model, frame: np.ndarray, near: np.ndarray):
    """Ergaenzt die Tiefenkarte near (Augenhoehe / Entfernung) um duenne Gegenstaende.

    Liefert die Tiefe und eine Karte (0..1) der fertig berechneten Lampenteile.
    """
    if frame.dtype == np.uint16:
        frame = (frame >> 8).astype(np.uint8)
    width = round(SIZE / math.degrees(FOV) * 360)
    source = cv2.resize(frame, (width, width // 2), interpolation=cv2.INTER_AREA) if frame.shape[1] > width else frame
    h, w = near.shape
    total, value = np.full((h, w), 1e-6, np.float32), np.zeros((h, w), np.float32)
    found = np.zeros((h, w), np.float32)
    kernel = np.ones((round(THIN * SIZE / math.degrees(FOV)),) * 2, np.uint8)
    tiles = list(_tiles())
    for start in range(0, len(tiles), 4):
        group = [(yaw, pitch, *_rays(yaw, pitch)) for yaw, pitch in tiles[start:start + 4]]
        crops = [_sample(source, lon, lat) for _, _, lon, lat, _ in group]
        depths = model.batch(crops, 4) if hasattr(model, "batch") else [model(crop) for crop in crops]
        for (yaw, pitch, lon, lat, scale), depth in zip(group, depths):
            here = _sample(near, lon, lat)
            depth = (np.asarray(depth, np.float32) * scale).astype(np.float32)
            line = _fit(depth, here)
            if line is None:
                continue
            depth = np.maximum(line[0] * depth + line[1], 0)
            extra = depth - cv2.morphologyEx(depth, cv2.MORPH_OPEN, kernel)
            behind = cv2.morphologyEx(here, cv2.MORPH_OPEN, kernel)
            # Nie naeher, als der Ausschnitt selbst misst, und nur bei deutlichem Unterschied
            target = np.minimum(behind + extra, depth)
            thin = ((extra > 0.3 * behind + 0.008) & (target > 1.25 * behind)).astype(np.float32)
            _collect(yaw, pitch, target, thin, total, value, found)
    value = value / np.maximum(found, 1e-6)
    mask = _plausible(found / total > 0.4, near, value)
    result = np.where(mask, np.maximum(near, value), near).astype(np.float32)
    ceiling = _ceiling(near)
    result, rods = _straighten(result, near, mask, cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA))
    return _hanging_bars(result, near, mask, frame, ceiling, rods)


def _ceiling(near: np.ndarray) -> np.ndarray:
    """Eine Decke erkennt man daran, dass sie nach oben hin gleichmaessig naeher kommt."""
    h = near.shape[0]
    degree = h / 180
    smooth = cv2.blur(near, (round(3 * degree),) * 2)
    step = round(2 * degree)
    rise = np.roll(smooth, step, axis=0) - np.roll(smooth, -step, axis=0)
    ceiling = rise > 0.08 * smooth + 1e-4
    ceiling[h // 2:] = False
    ceiling[:round(52 * degree)] = True  # steil oben ist die Tiefe nur fortgesetzt
    return ceiling


def _plausible(mask: np.ndarray, near: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Verwirft Bruchstuecke und alles, was flach an der Decke montiert ist (Schienen, Leisten).

    Dort stimmt die Tiefe schon, ein stellenweises Anheben wuerde nur Knicke erzeugen.
    Auch was in der normalen Tiefe schon zu erkennen ist, bleibt unveraendert.
    """
    h, w = near.shape
    degree = h / 180
    ceiling = _ceiling(near)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    size = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    on_ceiling = np.bincount(labels.ravel(), ceiling.ravel(), len(stats)) / stats[:, cv2.CC_STAT_AREA]
    upright = stats[:, cv2.CC_STAT_HEIGHT] > 4 * stats[:, cv2.CC_STAT_WIDTH]
    behind = cv2.morphologyEx(near, cv2.MORPH_OPEN, np.ones((round(THIN * degree),) * 2, np.uint8))
    known = (near - behind) > 0.35 * (value - behind)
    known = np.bincount(labels.ravel(), known.ravel(), len(stats)) / stats[:, cv2.CC_STAT_AREA]
    keep = (known < 0.3) & (size > 1.5 * degree) & ((on_ceiling < 0.5) | upright)
    keep[0] = False
    return keep[labels]


def _collect(yaw, pitch, depth, thin, total, value, found) -> None:
    """Traegt einen Ausschnitt gewichtet in die Panorama-Summen ein."""
    h, w = total.shape
    lat = (0.5 - (np.arange(h) + 0.5) / h) * math.pi
    rows = np.flatnonzero(np.abs(lat - pitch) < FOV * 0.75)
    reach = min(math.pi, FOV * 0.75 / math.cos(min(abs(pitch) + FOV / 2, 1.4)))
    center = (yaw / (2 * math.pi) + 0.5) * w
    cols = np.arange(int(center - reach / (2 * math.pi) * w), int(center + reach / (2 * math.pi) * w))
    delta = (cols + 0.5 - center) / w * 2 * math.pi
    lat = lat[rows][:, None]
    flat, height = np.cos(lat) * np.cos(delta)[None], np.sin(lat)
    along = flat * math.cos(pitch) + height * math.sin(pitch)
    along = np.where(along > 0.1, along, np.nan)
    u = np.cos(lat) * np.sin(delta)[None] / along / math.tan(FOV / 2)
    v = (height * math.cos(pitch) - flat * math.sin(pitch)) / along / math.tan(FOV / 2)
    edge = np.nan_to_num(1 - np.maximum(np.abs(u), np.abs(v)), nan=-1)
    weight = np.clip(edge / 0.25, 0, 1).astype(np.float32)
    x = np.nan_to_num((u + 1) * SIZE / 2 - 0.5, nan=-9).astype(np.float32)
    y = np.nan_to_num((1 - v) * SIZE / 2 - 0.5, nan=-9).astype(np.float32)
    part = cv2.remap(thin, x, y, cv2.INTER_LINEAR) * weight
    grid = np.ix_(rows, cols % w)
    total[grid] += weight
    found[grid] += part
    value[grid] += part * cv2.remap(depth.astype(np.float32), x, y, cv2.INTER_LINEAR)


def _straighten(result, near, mask, image):
    """Gibt senkrechten Stangen von oben bis unten dieselbe Tiefe.

    Senkrechte Linien stehen im 360-Grad-Bild exakt senkrecht, also genuegt eine Suche je
    Spalte. Jede Stange wird anhand ihrer Farbe bis zum Befestigungspunkt verfolgt (meist
    Decke oder Boden). Dessen Tiefe ist gut bekannt und gilt dann fuer die ganze Stange.
    """
    h, w = near.shape
    degree = h / 180
    gap = max(2, round(0.4 * degree))
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2 * gap + 1, 1), np.uint8))
    long_runs = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((round(3 * degree), 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(long_runs)
    image = image.astype(np.float32)
    out, rods = result.copy(), []
    for k in range(1, count):
        left, top, wide, tall = stats[k][:4]
        if wide > 1.5 * THIN * degree:
            continue
        part = labels[top:top + tall, left:left + wide] == k
        depth = float(np.median(result[top:top + tall, left:left + wide][part]))
        middle = left + int(np.argmax(part.sum(axis=0)))
        color = np.median(image[top:top + tall, middle], axis=0)
        ends = [_follow(image, color, middle, y, step, round(12 * degree), round(0.5 * degree) + wide)
                for y, step in ((top - 1, -1), (top + tall, 1))]
        attached = [(y, float(near[y, middle])) for y in ends if 0.95 * depth < near[y, middle] < 1.6 * depth]
        if attached:
            depth = min((value for _, value in attached), key=lambda value: abs(value - depth))
        rods.append((middle, min([top, *(y for y, _ in attached)]),
                     max([top + tall, *(y + 1 for y, _ in attached)]), wide, depth))
        for y, _ in attached:
            rows = slice(y, top) if y < top else slice(top + tall, y + 1)
            out[rows, left:left + wide] = np.maximum(out[rows, left:left + wide], depth)
        area = out[top:top + tall, left:left + wide]
        area[part] = np.maximum(near[top:top + tall, left:left + wide][part], depth)
    return out, rods


def _follow(image, color, x, y, step, limit, side) -> int:
    """Verfolgt eine duenne Linie gleicher Farbe und gibt ihre letzte Zeile zurueck."""
    h, w = image.shape[:2]
    start = y
    while 0 < y < h - 1 and abs(y - start) < limit:
        same = np.abs(image[y, x] - color).max() < 45
        lone = min(np.abs(image[y, (x + d) % w] - color).max() for d in (-side, side)) > 30
        if not (same and lone):
            break
        y += step
    return y - step


def _hanging_bars(result, near, mask, frame, ceiling, rods):
    """Berechnet haengende Balkenleuchten als Ganzes: Balken, Stangen und feine Seile.

    Der Balken ist eine Gerade im Raum. Fuer sie gilt 1/Entfernung = A*cos(w) + B*sin(w)
    (w = Blickrichtung), festgelegt durch die Deckenpunkte seiner Aufhaengungen.
    """
    h, w = near.shape
    degree = h / 180
    solid = np.zeros_like(near)
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for k in range(1, count):
        left, top, wide, tall = stats[k][:4]
        part = labels[top:top + tall, left:left + wide] == k
        # Balken: lang und flach; haengende Stangen im selben Stueck zaehlen nicht zur Hoehe
        center = _bar_rows(part)
        if wide < 4 * degree or center is None:
            continue
        spans = _trace_bar(small, left, top, wide, center, round(THIN * degree))
        if len(spans) < 4 * degree:
            continue
        first, last = min(spans), max(spans)
        # Nur Stangen, die vom Balken bis zu einer Decke reichen
        holding = [rod for rod in rods if rod[0] in spans and abs(rod[2] - spans[rod[0]][0]) < degree
                   and ceiling[rod[1], rod[0]]]
        supports = [(x, depth) for x, _, _, _, depth in holding]
        wires = _find_wires(frame, near, ceiling, spans, [x for x, _ in supports])
        supports += [(x, depth) for x, _, depth in wires]
        if not supports:
            continue  # haengt an nichts Erkennbarem: lieber unveraendert lassen

        angle = lambda x: (np.asarray(x) - (first + last) / 2) / w * 2 * math.pi
        own = [(x, float(result[sum(spans[x]) // 2, x % w])) for x in range(left, left + wide) if x in spans]
        typical = np.median([depth for _, depth in own])
        supports = [(x, depth) for x, depth in supports if 0.6 * typical < depth < 1.7 * typical]
        if not supports:
            continue
        wide_apart = max(x for x, _ in supports) - min(x for x, _ in supports) > 0.3 * (last - first)
        if wide_apart:
            xs, ys = np.array([x for x, _ in supports]), np.array([depth for _, depth in supports])
            system = np.stack([np.cos(angle(xs)), np.sin(angle(xs))], axis=1)
            a, b = np.linalg.lstsq(system, ys, rcond=None)[0]
        else:  # nur eine Aufhaengung: Balken quer zur Blickrichtung auf ihrer Tiefe
            a, b = supports[0][1] / math.cos(angle(supports[0][0])), 0.0
        margin = max(1, round(0.1 * degree))
        for x, (y0, y1) in spans.items():
            depth = float(a * np.cos(angle(x)) + b * np.sin(angle(x)))
            _fill(result, near, solid, x, x + 1, y0 - 2 * margin, y1 + margin, depth)
        for x, rod_top, _, rod_wide, depth in holding:
            half = rod_wide // 2 + margin
            _fill(result, near, solid, x - half, x + half + 1, rod_top, spans[x][0], depth)
        for x, wire_top, depth in wires:
            _fill(result, near, solid, x - margin, x + margin + 1, wire_top, spans[x][0], depth)
    return result, cv2.GaussianBlur(solid, (3, 3), 0)


def _fill(result, near, solid, x0, x1, y0, y1, depth) -> None:
    cols = np.arange(x0, x1) % near.shape[1]
    y0, y1 = max(0, int(y0)), int(y1)
    result[y0:y1, cols] = np.maximum(near[y0:y1, cols], depth)
    solid[y0:y1, cols] = 1


def _bar_rows(part: np.ndarray):
    """Mittlere Zeile des Balkens je Spalte (als Gerade) oder None, wenn es keiner ist."""
    columns = np.flatnonzero(part.any(axis=0))
    if len(columns) < 8:
        return None
    heights = part.sum(axis=0)[columns]
    usual = heights <= 2 * np.median(heights)
    columns = columns[usual]
    rows = np.array([np.median(np.flatnonzero(part[:, x])) for x in columns])
    if np.median(heights) * 4 > part.shape[1]:
        return None
    slope, start = np.polyfit(columns, rows, 1)
    if abs(slope) > 0.35 or np.median(np.abs(rows - slope * columns - start)) > 2 + 0.01 * part.shape[1]:
        return None
    return lambda x: slope * x + start


def _trace_bar(image, left, top, wide, center, thick) -> dict:
    """Verfolgt den Balken anhand seiner Farbe bis zu beiden Enden: Spalte -> (oben, unten)."""
    h, w = image.shape[:2]
    columns = range(left + wide // 4, left + wide * 3 // 4)
    color = np.median([image[min(h - 1, round(top + center(x - left))), x % w] for x in columns], axis=0)

    def span(x, guess):
        same = np.abs(image[max(0, guess - 2 * thick):guess + 2 * thick + 1, x % w] - color).max(axis=1) < 40
        offset = guess - max(0, guess - 2 * thick)
        near_guess = [i for i in np.flatnonzero(same) if abs(i - offset) <= max(3, thick // 4)]
        if not near_guess:
            return None
        i = j = min(near_guess, key=lambda i: abs(i - offset))
        while i > 0 and same[i - 1]:
            i -= 1
        while j < len(same) - 1 and same[j + 1]:
            j += 1
        if j - i + 1 > thick:
            return None
        return guess - offset + i, guess - offset + j + 1

    spans = {}
    begin = left + wide // 2
    for step in (1, -1):
        x, guess, missing = begin, round(top + center(begin - left)), 0
        while missing < 3 and len(spans) < w // 3:
            found = span(x, guess)
            if found is None:
                missing += 1
            else:
                missing, spans[x] = 0, found
                guess = sum(found) // 2
            x += step
    return spans


def _find_wires(frame, near, ceiling, spans, known) -> list:
    """Sucht haarfeine senkrechte Seile vom Balken hinauf zur Decke, im vollen Originalbild.

    Entscheidend ist der Abschnitt vor der Decke: Dort ist der Hintergrund ruhig, und
    Fugen oder Muster der Wand koennen nicht mit einem Seil verwechselt werden.
    """
    h, w = near.shape
    scale = frame.shape[1] / w
    degree = h / 180
    first, last = min(spans), max(spans)
    cols = np.arange(int(first * scale), int(last * scale))
    bottom = min(y for y, _ in spans.values())
    top = max(0, int(bottom - 25 * degree))
    strip = frame[int(top * scale):int(bottom * scale)][:, np.arange(cols[0] - 12, cols[-1] + 13) % frame.shape[1]]
    peak = np.iinfo(frame.dtype).max
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float32) * (255 / peak)
    sides = np.minimum(np.roll(gray, 5, 1), np.roll(gray, -5, 1)), np.maximum(np.roll(gray, 5, 1), np.roll(gray, -5, 1))
    # dunkler bzw. heller als BEIDE Seiten; senkrecht gemittelt gegen Rauschen
    lines = [cv2.blur(np.clip(diff, -12, 12), (1, 9)) for diff in (sides[0] - gray, gray - sides[1])]
    wires = []
    for line in lines:
        line = line[:, 12:-12]
        strong = np.zeros(line.shape[1])
        ends = np.zeros(line.shape[1], int)
        for i in range(line.shape[1]):
            x = int(cols[i] / scale)
            rows = np.flatnonzero(ceiling[top:bottom, x % w])
            if not len(rows):
                continue
            edge = int((rows[-1] + 1) * scale)          # unterer Rand der Decke
            hits = line[:min(edge, len(line)), i] > 3
            last_hit = np.flatnonzero(hits)
            if not len(last_hit) or len(hits) - last_hit[-1] > 4 * degree * scale:
                continue
            hits = hits[:last_hit[-1] + 1]              # Schattenkante Decke/Wand ueberspringen
            y, misses, allowed = len(hits) - 1, 0, int(0.8 * degree * scale)
            while y >= 0 and misses <= allowed:         # nach oben bis zur Befestigung
                misses = 0 if hits[y] else misses + 1
                y -= 1
            ends[i] = y + misses + 1
            length = len(hits) - ends[i]
            if length > 1.2 * degree * scale and ends[i] > 2 and hits[ends[i]:].mean() > 0.75:
                wall = line[edge:, i]
                strong[i] = hits[ends[i]:].mean() + (np.mean(wall) if len(wall) else 0)
        while strong.max(initial=0) > 0:
            i = int(np.argmax(strong))
            x = int(round(cols[i] / scale))
            wall_ok = strong[i] > 0.75
            strong[max(0, i - int(degree * scale)):i + int(degree * scale)] = 0
            if wall_ok and x in spans and all(abs(x - other) > degree for other in known):
                wire_top = top + int(ends[i] / scale)
                wires.append((x, wire_top, float(near[wire_top, x % w])))
                known = [*known, x]
    return wires
