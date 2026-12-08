"""Raumgeometrie: KI-Tiefe am Boden eichen, Boden und Decke ebnen, durch Glas schauen.

Alle Werte sind "Naehe" = Augenhoehe / waagrechte Entfernung. Ein ebener Boden hat beim
Blickwinkel w nach unten genau tan(w), eine Decke ein festes Vielfaches davon.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

GLASS_UP = -2  # Blickhoehe der Glas-Ansichten in Grad


def _step(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def latitudes(height: int) -> np.ndarray:
    return ((0.5 - (np.arange(height) + 0.5) / height) * math.pi).astype(np.float32)[:, None]


def calibrate(views, layers, gain, offset):
    """Faktor und Versatz je Blickrichtung, sodass der Boden eben liegt. None ohne Boden.

    Die KI setzt das Fernste im Bild auf 0. In Raeumen ist das die hinterste Wand; ohne
    diesen Versatz wirkt ein Zimmer viel zu tief und zu flach.
    """
    n, h = views.COUNT, views.height
    angles = np.radians(np.arange(10, 51.5, 1.5))
    rows = ((0.5 + angles / math.pi) * h).astype(int)
    tan = np.tan(angles)[:, None]
    merged = sum((l[rows] * g + o * c) * w for l, g, o, c, w
                 in zip(layers, gain, offset, views.cosines, views.weights))[:, ::10]
    middle = float(np.median(merged / tan))
    if middle <= 1e-6:
        return None
    best = (-1.0, 0.0, 0.0)
    for shift in np.arange(-0.15, 0.46, 0.03):
        for scale in np.geomspace(0.3, 3, 60) / middle:
            error = (scale * merged + shift - tan) / (tan + 0.05)
            # Gegenstaende stehen vor dem Boden, fast nichts liegt darunter
            score = np.mean(np.abs(error) < 0.06) - 0.5 * np.mean(error < -0.12)
            best = max(best, (float(score), float(scale), float(shift)))
    if best[0] < 0.12:
        return None
    start = np.r_[gain * best[1], offset * best[1] + best[2]]

    band = slice(h // 4, h * 3 // 4, 6)
    pairs, floor, target = [], [], []
    for k in range(n):
        j = (k + 1) % n
        cols = np.flatnonzero((views.weights[k] > 0.1) & (views.weights[j] > 0.1))[::6]
        a, b = layers[k][band][:, cols], layers[j][band][:, cols]
        block = np.zeros((a.size, 2 * n))
        block[:, k], block[:, j] = a.ravel(), -b.ravel()
        block[:, n + k] = np.broadcast_to(views.cosines[k][cols], a.shape).ravel()
        block[:, n + j] = -np.broadcast_to(views.cosines[j][cols], a.shape).ravel()
        pairs.append(block)
        cols = np.flatnonzero(views.weights[k] > 0.3)[::8]
        a = layers[k][rows][:, cols]
        block = np.zeros((a.size, 2 * n))
        block[:, k] = a.ravel()
        block[:, n + k] = np.broadcast_to(views.cosines[k][cols], a.shape).ravel()
        floor.append(block)
        target.append(np.broadcast_to(tan, a.shape).ravel())
    pairs, floor, target = np.vstack(pairs), np.vstack(floor), np.concatenate(target)
    strength = 0.15 * math.sqrt(len(pairs))
    prior = np.diag([strength / start[:n].mean()] * n + [strength] * n)
    balance, x = 2 * math.sqrt(len(pairs) / len(floor)), start.copy()
    for tolerance in (0.25, 0.2, 0.15, 0.12, 0.1, 0.08, 0.07, 0.06, 0.06, 0.06):
        size = np.abs(pairs[:, :n]) @ np.abs(x[:n]) / 2 + 0.1
        weight = 1 / size / np.sqrt(1 + (pairs @ x / size / 0.04) ** 2)
        error = (floor @ x - target) / (target + 0.05)
        ground = balance / (target + 0.05) / (1 + (error / tolerance) ** 2)
        x = np.linalg.lstsq(np.vstack([pairs * weight[:, None], floor * ground[:, None], prior]),
                            np.r_[np.zeros(len(pairs)), target * ground, prior @ start], rcond=None)[0]
    if np.mean(np.abs(error) < 0.08) < 0.2 or x[:n].min() <= 0.2 * x[:n].mean():
        return None
    return x


def calibrate_seen(views, layers, gain, offset, floor, ceiling):
    """Wie calibrate, aber mit erkanntem Boden und erkannter Decke (Karten 0..1 in Panoramagroesse)."""
    n, h = views.COUNT, views.height
    lat = latitudes(h)
    rows = np.flatnonzero(np.abs(np.degrees(lat[:, 0])) < 34)[::6]
    size = (views.width, h)
    floor, ceiling = (cv2.erode(cv2.resize(m, size), np.ones((15, 15), np.uint8)) > 0.6 for m in (floor, ceiling))
    merged = sum((l * g + o * c) * w for l, g, o, c, w in zip(layers, gain, offset, views.cosines, views.weights))
    tan = np.abs(np.tan(lat))
    low = floor & (lat < -math.radians(7)) & (lat > -math.radians(34))
    high = ceiling & (lat > math.radians(9)) & (lat < math.radians(34))
    if low[rows].mean() < 0.02 or high[rows].mean() < 0.02:
        return None
    start = np.r_[gain, offset] * float(np.median((np.broadcast_to(tan, merged.shape) / np.maximum(merged, 1e-6))[low]))
    blocks, targets, kinds = [], [], []
    for k in range(n):
        j = (k + 1) % n
        both = np.flatnonzero((views.weights[k] > 0.1) & (views.weights[j] > 0.1))[::8]
        a, b = layers[k][rows][:, both], layers[j][rows][:, both]
        block = np.zeros((a.size, 2 * n + 1))
        block[:, k], block[:, j] = a.ravel(), -b.ravel()
        block[:, n + k] = np.broadcast_to(views.cosines[k][both], a.shape).ravel()
        block[:, n + j] = -np.broadcast_to(views.cosines[j][both], a.shape).ravel()
        blocks.append(block)
        targets.append(np.zeros(a.size))
        kinds.append(np.zeros(a.size))
        cols = np.flatnonzero(views.weights[k] > 0.2)[::8]
        for kind, mask in ((1, low), (2, high)):
            y, x = np.nonzero(mask[rows][:, cols])
            block = np.zeros((len(y), 2 * n + 1))
            block[:, k], block[:, n + k] = layers[k][rows[y], cols[x]], views.cosines[k][cols[x]]
            t = tan[rows[y], 0]
            if kind == 2:
                block[:, 2 * n] = -t
            blocks.append(block)
            targets.append(t if kind == 1 else np.zeros(len(t)))
            kinds.append(np.full(len(t), kind))
    system, target, kinds = np.vstack(blocks), np.concatenate(targets), np.concatenate(kinds)
    share = np.array([math.sqrt(len(kinds) / max(1, np.sum(kinds == kind))) for kind in range(3)])[kinds.astype(int)]
    strength = 0.05 * math.sqrt(len(system))
    prior = np.diag([strength / start[:n].mean()] * n + [strength] * n + [0.0])
    x = np.r_[start, 1.3]
    for tolerance in (0.4, 0.3, 0.2, 0.15, 0.1, 0.08, 0.06, 0.05, 0.05, 0.05, 0.05):
        size = np.where(kinds == 0, np.abs(system[:, :n]) @ np.abs(x[:n]) / 2 + 0.1,
                        np.where(kinds == 1, target, np.abs(system[:, 2 * n]) * x[2 * n]) + 0.05)
        weight = share / size / np.sqrt(1 + ((system @ x - target) / size / tolerance) ** 2)
        x = np.linalg.lstsq(np.vstack([system * weight[:, None], prior]),
                            np.r_[target * weight, prior @ np.r_[start, 1.3]], rcond=None)[0]
    error = np.abs(system @ x - target) / size
    good = np.mean(error[kinds == 1] < 0.12)
    if good < 0.4 or x[:n].min() <= 0.15 * x[:n].mean() or not 0.2 < x[2 * n] < 5:
        return None
    return x[:2 * n]


def outside(frame: np.ndarray, raw: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """0..1: Blick ins Freie. Dort ist "das Fernste" wirklich fern und keine Zimmerwand.

    Draussen ist es ueberstrahlt, gruen oder blau, und die KI sieht dort fast nichts Nahes.
    """
    b, g, r = cv2.split(frame.astype(np.int16))
    open_air = (np.minimum(np.minimum(b, g), r) > 225) | (g > np.maximum(r, b) + 3) | (b > r + 6)
    ratio = raw / np.maximum(shift, 0.05)
    lat = latitudes(raw.shape[0])
    far = ((ratio < 0.42) & (np.abs(lat) < math.radians(35))).astype(np.uint8)
    count, labels = cv2.connectedComponents(far)
    size = np.maximum(np.bincount(labels.ravel(), minlength=count), 1)
    share = np.bincount(labels.ravel(), open_air.ravel(), count) / size
    good = (share > 0.15) & (size > (raw.shape[1] / 360 * 2) ** 2)
    good[0] = False
    region = cv2.dilate(good[labels].astype(np.uint8), np.ones((5, 5), np.uint8))
    return (region * (1 - _step(ratio, 0.25, 0.45))).astype(np.float32)


def extend_down(near: np.ndarray) -> np.ndarray:
    """Unter dem Bildrand der Ansichten laeuft der Boden als Ebene weiter (fuer Videos)."""
    lat = latitudes(near.shape[0])
    rows = np.flatnonzero(lat[:, 0] < -math.radians(50))
    tan = np.tan(np.minimum(-lat[rows], 1.55))
    ratio = np.clip(near[rows[0]] / tan[0], 1, 3)
    near = near.copy()
    near[rows] = tan * (1 + (ratio - 1) * (1 - _step(-lat[rows], math.radians(54), math.radians(66))))
    return near


def find_ceiling(near: np.ndarray) -> float | None:
    """Wie viel naeher als der Boden ist die Decke? None ohne durchgehende Decke."""
    lat = latitudes(near.shape[0])
    rows = np.flatnonzero((lat[:, 0] > math.radians(35)) & (lat[:, 0] < math.radians(53)))
    ratio = near[rows][:, ::8] / np.tan(lat[rows])
    levels = np.geomspace(0.25, 4, 80)
    hits = [np.mean(np.abs(ratio / level - 1) < 0.1) for level in levels]
    best = int(np.argmax(hits))
    if hits[best] < 0.45:
        return None
    return float(np.median(ratio[np.abs(ratio / levels[best] - 1) < 0.12]))


def flatten(near: np.ndarray, ceiling: float | None) -> np.ndarray:
    """Was fast auf Boden oder Decke liegt, kommt genau dorthin (keine Wellen)."""
    lat = latitudes(near.shape[0])
    if ceiling is not None:  # ueber Augenhoehe ist nichts naeher als die Wand darunter oder die Decke
        h = near.shape[0]
        wall = np.percentile(near[int(h * 0.3):int(h * 0.62)], 80, axis=0)[None]
        roof = np.tan(np.clip(lat, 0, 1.5)) * ceiling
        near = np.where(lat > math.radians(45), np.minimum(near, np.maximum(1.15 * wall, roof)), near).astype(np.float32)
    for side, level in ((lat < -math.radians(8), 1.0), (lat > math.radians(8), ceiling)):
        if level is None:
            continue
        plane = np.where(side, np.abs(np.tan(np.clip(lat, -1.5, 1.5))) * level, 1e3).astype(np.float32)
        weight = (1 - _step(np.abs(near / plane - 1), 0.08, 0.2)).astype(np.float32)
        if level is ceiling:
            weight = np.maximum(weight, _step(lat, math.radians(50), math.radians(56))).astype(np.float32)
        weight = cv2.blur(weight, (5, 5)) * side
        near = np.where(side, near * (1 - weight) + plane * weight, near).astype(np.float32)
    return near


def _tile(center, up, fov, width, height):
    """Laenge, Breite und Streckung jedes Pixels einer herangezoomten Ansicht (in Grad angegeben)."""
    focal = width / 2 / math.tan(math.radians(fov) / 2)
    x, y = np.meshgrid((np.arange(width) + 0.5 - width / 2) / focal, (np.arange(height) + 0.5 - height / 2) / focal)
    cos, sin = math.cos(math.radians(up)), math.sin(math.radians(up))
    forward, high = cos + y * sin, sin - y * cos
    flat = np.hypot(x, forward)
    return np.arctan2(x, forward) + math.radians(center), np.arctan2(high, flat), flat.astype(np.float32)


def _sample(img, lon, lat):
    h, w = img.shape[:2]
    x = ((lon / (2 * math.pi) + 0.5) % 1) * w - 0.5
    y = (0.5 - lat / math.pi) * h - 0.5
    return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _run(model, tiles):
    if hasattr(model, "batch"):
        return model.batch(tiles)
    return [np.asarray(model(tile), np.float32) for tile in tiles]


def look_down(model, frame: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Eigene Ansicht senkrecht nach unten: Tische und Hocker direkt beim Betrachter."""
    size = 770
    focal = size / 2 / math.tan(math.radians(110) / 2)
    x, y = np.meshgrid(np.arange(size) + 0.5 - size / 2, np.arange(size) + 0.5 - size / 2)
    away = np.hypot(x, y) / focal  # tan(Winkel zur Senkrechten)
    lon, lat = np.arctan2(x, -y), np.arctan(away) - math.pi / 2
    small = cv2.resize(frame, (4096, 2048), interpolation=cv2.INTER_AREA)
    depth = _run(model, [_sample(small, lon, lat)])[0]
    ring = (lat > -math.radians(52)) & (lat < -math.radians(38))
    known, raw = (_sample(near, lon, lat) * away)[ring][::5], depth[ring][::5]
    system, weight = np.stack([raw, np.ones_like(raw)], axis=1), np.ones(len(raw))
    for _ in range(12):
        fit = np.linalg.lstsq(system * weight[:, None], known * weight, rcond=None)[0]
        weight = 1 / np.sqrt(1 + ((system @ fit - known) / 0.05) ** 2)
    h, w = near.shape
    lat_out = latitudes(h)
    rows = np.flatnonzero(lat_out[:, 0] < -math.radians(43))
    tan = np.tan(np.minimum(-lat_out[rows], 1.55))
    height = np.ones((len(rows), w), np.float32)  # 1 = Boden, groesser = darueber
    if fit[0] > 0:
        lon_out = (np.arange(w) + 0.5) / w * 2 * math.pi - math.pi
        px = np.sin(lon_out)[None] / tan * focal + size / 2 - 0.5
        py = -np.cos(lon_out)[None] / tan * focal + size / 2 - 0.5
        height = cv2.remap((depth * fit[0] + fit[1]).astype(np.float32), px.astype(np.float32),
                           py.astype(np.float32), cv2.INTER_LINEAR)
        height = np.clip(1 + (height - 1) * _step(height, 1.06, 1.16), 1, 4)
    blend = _step(-lat_out[rows], math.radians(44), math.radians(51))
    near = near.copy()
    near[rows] = near[rows] * (1 - blend) + height * tan * blend
    return near


def _fit_floor(raw, flat, lat):
    """Eicht eine Zoom-Ansicht am Boden, der in ihr zu sehen ist. None, wenn keiner passt."""
    part = lat < -math.radians(9)
    stretch, tan = flat[part][::7], np.tan(-lat[part][::7])
    system = np.stack([raw[part][::7] / stretch, 1 / stretch], axis=1)
    random, best, fit = np.random.default_rng(0), -1.0, None
    for _ in range(300):
        pick = random.integers(0, len(tan), 2)
        matrix = system[pick]
        det = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
        if abs(det) < 1e-9:
            continue
        trial = np.linalg.solve(matrix, tan[pick])
        if trial[0] <= 0 or not -0.3 < trial[1] < 0.6:
            continue
        error = (system @ trial - tan) / tan
        score = np.mean(np.abs(error) < 0.05) - np.mean(error < -0.1)
        if score > best:
            best, fit = score, trial
    if fit is None:
        return None
    for _ in range(6):
        weight = (np.abs((system @ fit - tan) / tan) < 0.06) / tan
        fit = np.linalg.lstsq(system * weight[:, None], tan * weight, rcond=None)[0]
    error = (system @ fit - tan) / tan
    lift = fit[0] * (np.percentile(raw, 90) - np.percentile(raw, 10))
    if np.mean(np.abs(error) < 0.06) < 0.3 or np.mean(error < -0.1) > 0.1 or lift < 0.2:
        return None
    return fit


def _straight_panes(frame, mask, inside, near) -> np.ndarray:
    """Senkrechte Fensterrahmen sind im 360-Grad-Bild gerade Spalten: Scheibenraender dorthin legen."""
    h, w = near.shape
    result, degree = near.copy(), w / 360
    gray = cv2.cvtColor(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    change = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    count, labels = cv2.connectedComponents(mask)
    for k in range(1, count):
        part = labels == k
        rows = np.flatnonzero(part.any(axis=1))
        band = rows[(rows > h * 0.4) & (rows < h * 0.64)]
        if part.sum() < (2 * degree) ** 2 or len(band) < 5 * degree:
            continue
        left = np.array([np.flatnonzero(part[y])[0] for y in band])
        right = np.array([np.flatnonzero(part[y])[-1] + 1 for y in band])
        sides = []
        for side in (left, right):
            guess, reach = int(np.median(side)), round(1.2 * degree)
            cols = np.arange(guess - reach, guess + reach + 1)
            # Eine Rahmenkante geht ueber die ganze Hoehe, Blaetter und Moebel nicht
            strength = np.minimum(change[band][:, cols % w], 40)
            score = np.percentile(strength, 35, axis=0) * (1 - 0.5 * np.abs(cols - guess) / reach)
            best = int(np.argmax(score))
            sides.append(int(cols[best]) if score[best] > 4 else guess)
        for y in rows:
            xs = np.flatnonzero(part[y])
            a = sides[0] if abs(xs[0] - sides[0]) < 2.5 * degree else xs[0]
            b = sides[1] if abs(xs[-1] + 1 - sides[1]) < 2.5 * degree else xs[-1] + 1
            if b > a:
                span = np.arange(max(a, 0), min(b, w))
                result[y, span] = np.interp(span, xs, inside[y, xs])
    return result.astype(np.float32)


def look_through_glass(model, frame: np.ndarray, near: np.ndarray, seen: dict | None = None) -> np.ndarray:
    """Glastueren: Im ganzen Bild haelt die KI die Scheibe fuer eine Wand.

    Herangezoomt sieht sie, was dahinter ist. Als Glas gilt eine "Wand" nur, wenn der
    Boden hinter ihr sichtbar und genau in der richtigen Hoehe weiterlaeuft.
    """
    h, w = near.shape
    def row(deg):
        return int((90 - deg) / 180 * h)
    above, below = np.median(near[row(14):row(2)], axis=0), np.median(near[row(-10):row(-16)], axis=0)
    wall = (above > 0.85 * below) & (above > 0.45)
    small = cv2.resize(frame, (4096, 2048), interpolation=cv2.INTER_AREA)
    total, solid, value, votes = (np.zeros_like(near) for _ in range(4))
    for fov, tw, th, step in ((36, 504, 840, 4), (22, 392, 952, 4), (13, 280, 980, 3)):
        places = []
        for center in np.arange(-180, 180, step):
            cols = np.arange(int((center - fov / 4 + 180) / 360 * w), int((center + fov / 4 + 180) / 360 * w)) % w
            if wall[cols].mean() > 0.4:
                places.append(center)
        tiles = [_tile(center, GLASS_UP, fov, tw, th) for center in places]
        for (lon, lat, flat), center, raw in zip(
                tiles, places, _run(model, [_sample(small, lon, lat) for lon, lat, _ in tiles])):
            fit = _fit_floor(raw, flat, lat)
            if fit is None:
                continue
            here, tan = (raw * fit[0] + fit[1]) / flat, np.tan(np.maximum(-lat, 0))
            before = _sample(near, lon, lat)
            behind = (lat < -math.radians(6)) & (np.abs(here - tan) < 0.08 * tan + 0.01) & (before > 1.25 * tan)
            if behind.mean() < 0.03:
                continue
            # zurueck ins Panorama
            half = math.radians(fov / 2)
            lon0 = math.radians(center)
            cols = np.arange(int((lon0 - half + math.pi) / (2 * math.pi) * w) + 1,
                             int((lon0 + half + math.pi) / (2 * math.pi) * w))
            rows = np.arange(row(62), row(-62))
            delta = (cols + 0.5) / w * 2 * math.pi - math.pi - lon0
            lat_out = latitudes(h)[rows]
            focal = tw / 2 / math.tan(half)
            cos, sin = math.cos(math.radians(GLASS_UP)), math.sin(math.radians(GLASS_UP))
            dx, dy, dz = np.sin(delta)[None], np.tan(lat_out), np.cos(delta)[None]
            z = dz * cos + dy * sin
            px = (dx / z * focal + tw / 2 - 0.5)
            py = (-(dy * cos - dz * sin) / z * focal + th / 2 - 0.5)
            edge = np.minimum(np.minimum(px, tw - 1 - px) / (0.25 * tw), np.minimum(py, th - 1 - py) / (0.08 * th))
            weight = np.clip(edge, 0, 1).astype(np.float32) * (z > 0)
            got = cv2.remap(here.astype(np.float32), px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
            grid = np.ix_(rows, cols % w)
            through = got < 0.8 * near[grid]
            total[grid] += weight * through
            value[grid] += weight * through * got
            solid[grid] += weight * ~through
            votes[grid] += through & (weight > 0)
    share = total / np.maximum(total + solid, 1e-3)
    mask = ((share > 0.5) & (total > 0.05) & wall[None]).astype(np.uint8)
    # Ein einzelner Treffer kann ein Wandbild sein, echtes Glas bestaetigen mehrere Ansichten
    count, labels = cv2.connectedComponents(mask)
    for k in range(1, count):
        if np.percentile(votes[labels == k], 75) < 3:
            mask[labels == k] = 0
    if seen:  # Spiegelnde Fernseher, Bilder und Waende sind kein Glas
        glass = cv2.resize(seen["window"] - 2 * seen["picture"], (w, h))
        count, labels = cv2.connectedComponents(mask)
        for k in range(1, count):
            inside = glass[(labels == k) & (np.abs(latitudes(h)) < math.radians(12))]
            if not inside.size or inside.mean() < 0.3:
                mask[labels == k] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    result = _straight_panes(frame, mask, np.where(mask > 0, value / np.maximum(total, 1e-3), near), near)
    mask = (result != near).astype(np.uint8)
    # Unterhalb der Zoom-Ansichten laeuft der Boden hinter dem Glas weiter bis zum Rahmen
    lat = latitudes(h)
    pane = np.median(near[row(5):row(-20)], axis=0)
    start = row(-12)
    open_ = mask[start].astype(bool) | (mask[start:row(-25)].mean(axis=0) > 0.6)
    for y in range(start, row(-60)):
        angle = -float(lat[y, 0])
        open_ &= (angle < np.arctan(pane) - math.radians(4)) & (np.abs(near[y] / pane - 1) < 0.2)
        rest = open_ & (mask[y] == 0) & (angle > math.radians(22))
        result[y, rest] = math.tan(angle)
    return result
