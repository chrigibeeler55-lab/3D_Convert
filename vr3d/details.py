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


def add_thin_objects(model, frame: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Ergaenzt die Tiefenkarte near (Augenhoehe / Entfernung) um duenne Gegenstaende."""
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
    return _straighten(result, near, mask, cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA))


def _plausible(mask: np.ndarray, near: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Verwirft Bruchstuecke und alles, was flach an der Decke montiert ist (Schienen, Leisten).

    Auch was in der normalen Tiefe schon zu erkennen ist, bleibt unveraendert.

    Dort stimmt die Tiefe schon, ein stellenweises Anheben wuerde nur Knicke erzeugen.
    Eine Decke erkennt man daran, dass sie nach oben hin gleichmaessig naeher kommt.
    """
    h, w = near.shape
    degree = h / 180
    smooth = cv2.blur(near, (round(3 * degree),) * 2)
    step = round(2 * degree)
    rise = np.roll(smooth, step, axis=0) - np.roll(smooth, -step, axis=0)
    ceiling = rise > 0.08 * smooth + 1e-4
    ceiling[h // 2:] = False
    ceiling[:round(52 * degree)] = True  # steil oben ist die Tiefe nur fortgesetzt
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


def _straighten(result, near, mask, image) -> np.ndarray:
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
    out = result.copy()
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
        for y, _ in attached:
            rows = slice(y, top) if y < top else slice(top + tall, y + 1)
            out[rows, left:left + wide] = np.maximum(out[rows, left:left + wide], depth)
        area = out[top:top + tall, left:left + wide]
        area[part] = np.maximum(near[top:top + tall, left:left + wide][part], depth)
    return out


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
