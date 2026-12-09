"""Innenraum-Bilder: Fenster, Moebel und Pflanzen erkennen und einzeln sauber berechnen.

Erkennung: DPT-Large, trainiert auf ADE20K (Intel/dpt-large-ade, Apache-2.0).
"""
from __future__ import annotations

import json
import math
import unicodedata

import cv2
import numpy as np

from .layers import Patch
from .room import _run, _sample, _step, _tile, latitudes

SEGMENTER = "Intel/dpt-large-ade"
SIZE = 640
ROOM_EYE_HEIGHT = 1.6  # Meter, wie in stereo.py
GROUPS = {  # Klassennummern von ADE20K
    "window": [8, 2, 4, 16, 1, 9, 21], "leaves": [17, 66], "floor": [3, 28, 29, 6, 11, 13, 52], "ceiling": [5],
    "picture": [22, 27, 89, 141, 130, 143],
    "lamp": [36, 85],
    "things": [15, 19, 23, 30, 31, 33, 64, 39, 36, 85, 110, 7, 57, 125, 135, 69, 75, 70],
}


class Segmenter:
    def __init__(self, device: str):
        import torch
        from transformers import DPTForSemanticSegmentation

        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = DPTForSemanticSegmentation.from_pretrained(SEGMENTER).to(device, self.dtype).eval()

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """Wahrscheinlichkeit je Gruppe (Gruppen, Hoehe, Breite)."""
        torch = self.torch
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).to(self.device).permute(2, 0, 1)[None]
        with torch.inference_mode():
            p = self.model((x.float() / 127.5 - 1).to(self.dtype)).logits.float().softmax(1)[0]
            return torch.stack([p[ids].sum(0) for ids in GROUPS.values()]).cpu().numpy()

    def labels(self, bgr: np.ndarray) -> np.ndarray:
        """Klasse (ADE20K-Nummer) je Pixel, z. B. 19 Stuhl, 86 Storen, 4 Baum."""
        torch = self.torch
        x = torch.from_numpy(bgr[:, :, ::-1].copy()).to(self.device).permute(2, 0, 1)[None]
        with torch.inference_mode():
            logits = self.model((x.float() / 127.5 - 1).to(self.dtype)).logits.float()
            logits = torch.nn.functional.interpolate(logits, size=bgr.shape[:2], mode="bilinear", align_corners=False)
            return logits.argmax(1)[0].to(torch.int16).cpu().numpy()


def _to_panorama(center, up, fov, size, w):
    """Zeilen, Spalten und Kachelposition jedes Panorama-Pixels, das eine Kachel trifft."""
    h, half = w // 2, math.radians(fov / 2)
    lon0, lat0, reach = math.radians(center), math.radians(up), half * 1.2
    side = min(math.pi, reach / math.cos(min(abs(lat0) + half, 1.3)))
    cols = np.arange(int((lon0 - side + math.pi) / (2 * math.pi) * w), int((lon0 + side + math.pi) / (2 * math.pi) * w))
    lat = latitudes(h)[:, 0]
    rows = np.flatnonzero(np.abs(lat - lat0) < reach)
    delta = ((cols + 0.5) / w * 2 * math.pi - math.pi - lon0)[None]
    tan, cos, sin = np.tan(lat[rows])[:, None], math.cos(lat0), math.sin(lat0)
    z = np.cos(delta) * cos + tan * sin
    z = np.where(z > 0.05, z, np.nan)
    focal = size / 2 / math.tan(half)
    x = np.nan_to_num(np.sin(delta) / z * focal + size / 2 - 0.5, nan=-99).astype(np.float32)
    y = np.nan_to_num(-(tan * cos - np.cos(delta) * sin) / z * focal + size / 2 - 0.5, nan=-99).astype(np.float32)
    edge = np.minimum(np.minimum(x, size - 1 - x), np.minimum(y, size - 1 - y)) / (size / 2)
    return np.ix_(rows, cols % w), x, y, np.clip(edge, 0, 1).astype(np.float32)


def understand(segment, frame: np.ndarray, width: int = 4000) -> dict[str, np.ndarray]:
    """Was ist wo? Ergebnis rund um den Horizont, je Gruppe 0..1."""
    small = cv2.resize(frame, (4096, 2048), interpolation=cv2.INTER_AREA)
    total = np.full((width // 2, width), 1e-3, np.float32)
    sums = np.zeros((len(GROUPS), width // 2, width), np.float32)
    for fov, step, up, power in ((70, 30, 0, 1.0), (40, 20, -4, 1.5)):
        for center in np.arange(-180, 180, step):
            lon, lat, _ = _tile(center, up, fov, SIZE, SIZE)
            found = segment(_sample(small, lon, lat))
            grid, x, y, edge = _to_panorama(center, up, fov, SIZE, width)
            weight = np.clip(edge / 0.35, 0, 1) * power
            total[grid] += weight
            for k in range(len(GROUPS)):
                sums[k][grid] += weight * cv2.remap(found[k], x, y, cv2.INTER_LINEAR)
    return {name: sums[k] / total for k, name in enumerate(GROUPS)}


def zoom_in(model, frame: np.ndarray, near: np.ndarray, want: np.ndarray, width: int):
    """Rechnet alle Stellen mit Moebeln und Pflanzen herangezoomt nach. Liefert (Tiefe, Gewicht)."""
    source = cv2.resize(frame, (width, width // 2), interpolation=cv2.INTER_AREA)
    value, total = np.zeros((width // 2, width), np.float32), np.zeros((width // 2, width), np.float32)
    places = []
    for up in (-32, -20, -8, 4):
        for center in np.arange(-180, 180, 12):
            lon, lat, flat = _tile(center, up, 24, 700, 700)
            if _sample(want, lon, lat)[100:-100, 100:-100].mean() > 0.02:
                places.append((center, up))
    for start in range(0, len(places), 4):
        group = [(*place, *_tile(*place, 24, 700, 700)) for place in places[start:start + 4]]
        raws = _run(model, [_sample(source, lon, lat) for _, _, lon, lat, _ in group])
        for (center, up, lon, lat, flat), raw in zip(group, raws):
            known = _sample(near, lon, lat)
            part = (slice(None, None, 5),) * 2
            system = np.stack([(raw / flat)[part].ravel(), (1 / flat)[part].ravel()], axis=1)
            target, weight = known[part].ravel(), np.ones(system.shape[0])
            for _ in range(15):
                fit = np.linalg.lstsq(system * weight[:, None], target * weight, rcond=None)[0]
                error = np.abs(system @ fit - target) / (target + 0.05)
                weight = 1 / np.sqrt(1 + (error / 0.05) ** 2) / (target + 0.05)
            if fit[0] <= 0 or np.median(error) > 0.12:
                continue  # passt nicht zum Raum, z. B. nur eine flache Wand im Ausschnitt
            here = ((raw * fit[0] + fit[1]) / flat).astype(np.float32)
            grid, x, y, edge = _to_panorama(center, up, 24, 700, width)
            power = np.clip(edge / 0.5, 0, 1) ** 3 * max(0.05, 1 - float(np.median(error)) / 0.12)
            value[grid] += power * cv2.remap(here, x, y, cv2.INTER_LINEAR)
            total[grid] += power
    return value / np.maximum(total, 1e-6), total


def _guided(gray, value, radius, eps):
    def mean(img):
        return cv2.blur(img, (2 * radius + 1,) * 2, borderType=cv2.BORDER_REFLECT)
    g, p = mean(gray), mean(value)
    a = (mean(gray * value) - g * p) / (mean(gray * gray) - g * g + eps)
    return mean(a) * gray + mean(p - a * g)


def _pieces(mask: np.ndarray, pad: int, smallest: int):
    """Rechtecke (x, y, b, h) um zusammenhaengende Bereiche, auch ueber die Bildnaht hinweg."""
    h, w = mask.shape
    twice = np.hstack([mask, mask]).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(twice)
    for x, y, wide, tall, area in stats[1:]:
        if area < smallest or x >= w or (x == 0 and mask[y:y + tall, -1].any() and wide < w):
            continue
        wide = min(wide, w)
        top, bottom = max(0, y - pad), min(h, y + tall + pad)
        yield x - pad, top, min(wide + 2 * pad, w), bottom - top


def _cut(img, box):
    x, y, wide, tall = box
    return img[y:y + tall][:, np.arange(x, x + wide) % img.shape[1]]


def window_mask(frame: np.ndarray, seen: dict, objects: np.ndarray) -> np.ndarray:
    """Glasflaechen mit Blick ins Freie, genau am Rahmen abgeschnitten. Rahmen gehoeren nicht dazu."""
    h, w = objects.shape
    degree = w / 360
    glass = cv2.resize(seen["window"] * (seen["picture"] < 0.3), (w, h))
    result = np.zeros((h, w), bool)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for box in _pieces(glass > 0.5, round(1.5 * degree), int((3 * degree) ** 2)):
        part, color, thing = _cut(glass, box), np.ascontiguousarray(_cut(frame, box)), _cut(objects, box)
        # Farbgrenze suchen (halbe Aufloesung genuegt, der Rand wird danach verfeinert)
        size = (max(8, part.shape[1] // 4), max(8, part.shape[0] // 4))
        low, pic = cv2.resize(part, size, interpolation=cv2.INTER_AREA), cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        reach = max(3, round(1.2 * degree / 4)) | 1
        sure = cv2.erode(low, np.ones((reach, reach), np.uint8)) > 0.75
        maybe = cv2.dilate(low, np.ones((reach, reach), np.uint8)) > 0.3
        cut = np.where(sure, cv2.GC_FGD, np.where(low > 0.5, cv2.GC_PR_FGD, np.where(maybe, cv2.GC_PR_BGD, cv2.GC_BGD)))
        cut = cut.astype(np.uint8)
        if sure.sum() > 50 and (cut == cv2.GC_BGD).sum() > 50:
            cv2.grabCut(pic, cut, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        mask = cv2.resize(((cut == 1) | (cut == 3)).astype(np.float32), (part.shape[1], part.shape[0]))
        light = np.ascontiguousarray(_cut(gray, box)).astype(np.float32) / 255
        mask = _guided(light, mask, max(2, round(0.2 * degree)), 1e-4) > 0.5
        # Rahmen und Sprossen: ueber die ganze Fensterhoehe senkrecht glatte, schmale Streifen
        change = np.minimum(np.abs(cv2.Sobel(light * 255, cv2.CV_32F, 0, 1, ksize=3)) / 8, 20)
        smooth = cv2.blur(change, (1, round(1.2 * degree))) < 1.1
        inside = (part > 0.35) & ~thing
        count = inside.sum(axis=0)
        bars = ((smooth & inside).sum(axis=0) > 0.8 * count) & (count > 0.35 * np.percentile(count, 90))
        ends = np.flatnonzero(np.diff(np.r_[0, bars.astype(int), 0]))
        for a, b in zip(ends[::2], ends[1::2]):
            if 0.12 * degree < b - a < 5 * degree:
                mask[:, a:b] = False
        x, y, wide, tall = box
        result[np.ix_(np.arange(y, y + tall), np.arange(x, x + wide) % w)] |= mask
    return _real_windows(_straight_sides(gray, result, objects, degree) & ~objects, degree)


def _straight_sides(gray, mask, objects, degree):
    """Fensterscheiben haben senkrechte Seiten; Wellen der Erkennung auf die Bildkante ziehen."""
    h, w = mask.shape
    change = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for k in range(1, len(stats)):
        x, y, wide, tall, area = stats[k]
        if tall < 7 * degree or wide < 1.5 * degree or wide > 0.9 * w:
            continue
        part = labels[y:y + tall, x:x + wide] == k
        rows = np.flatnonzero(part.any(axis=1))
        middle = (rows > 0.12 * tall) & (rows < 0.88 * tall)
        for right in (False, True):
            view = part[:, ::-1] if right else part
            side = np.argmax(view[rows], axis=1)
            side = x + wide - side if right else x + side
            if 0 < x and x + wide < w or (right and x + wide < w) or (not right and x > 0):
                guess = int(np.median(side[middle]))
                if np.mean(np.abs(side[middle] - guess) < 1.8 * degree) < 0.75:
                    continue  # dort steht etwas davor, keine freie Kante
                reach = round(1.0 * degree)
                cols = np.clip(np.arange(guess - reach, guess + reach + 1), 0, w - 1)
                strength = np.percentile(np.minimum(change[y + rows[middle]][:, cols], 60), 35, axis=0)
                strength = strength * (1 - 0.6 * np.abs(cols - guess) / reach)
                column = int(cols[int(np.argmax(strength))]) if strength.max() > 4 else guess
                far = round(2.2 * degree)
                for n, row in enumerate(y + rows):
                    if abs(int(side[n]) - column) > far:
                        continue
                    a, b = min(column, int(side[n])), max(column, int(side[n]))
                    mask[row, a:b] = (int(side[n]) < column) if right else (int(side[n]) > column)
    return mask


def _real_windows(mask, degree):
    """Verwirft Splitter sowie alles, was nicht auf Augenhoehe beginnt (Decke, Spiegelungen am Boden)."""
    h, w = mask.shape
    count, labels = cv2.connectedComponents(mask.astype(np.uint8))
    size = round(2.2 * degree) | 1
    core = cv2.erode(mask.astype(np.uint8), np.ones((size, size), np.uint8)) > 0
    core[:int(h * 0.42)] = core[int(h * 0.56):] = False
    keep = np.bincount(labels[core], minlength=count) > 0
    keep[0] = False
    return keep[labels]


def cut_leaves(color: np.ndarray, chance: np.ndarray, degree: float) -> np.ndarray:
    """Pflanze Blatt fuer Blatt vom Hintergrund trennen, Ergebnis 0..1."""
    reach = round(1.0 * degree) | 1
    around = cv2.dilate(chance, np.ones((reach, reach), np.uint8))
    cut = np.full(chance.shape, cv2.GC_BGD, np.uint8)
    cut[around > 0.25] = cv2.GC_PR_BGD
    cut[chance > 0.4] = cv2.GC_PR_FGD
    if (cut == cv2.GC_PR_FGD).sum() < 100 or (cut == cv2.GC_BGD).sum() < 100:
        return np.zeros(chance.shape, np.float32)
    big, cut2 = cv2.resize(color, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), cv2.resize(
        cut, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.grabCut(big, cut2, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    alpha = cv2.resize(((cut2 == 1) | (cut2 == 3)).astype(np.float32), chance.shape[::-1], interpolation=cv2.INTER_AREA)
    # Zwischen den Zweigen eingeschlossener Hintergrund hat die Farbe der Umgebung
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    free, sigma = (around < 0.25).astype(np.float32) + 1e-4, 2.5 * degree
    weight = cv2.GaussianBlur(free, (0, 0), sigma)
    behind = cv2.GaussianBlur(lab * free[..., None], (0, 0), sigma) / weight[..., None]
    spread = cv2.GaussianBlur(((lab - behind) ** 2).sum(axis=2) * free, (0, 0), sigma) / weight
    same = np.sqrt(((lab - behind) ** 2).sum(axis=2))
    return alpha * np.where(spread < 12 ** 2, _step(same, 7, 14), 1).astype(np.float32)


def refine(model, seen: dict, frame: np.ndarray, near: np.ndarray, ceiling: float | None,
           inpaint=None, fixes=()):
    """Feine Tiefe in Bildgroesse und freigestellte Pflanzen.

    fixes: Hinweise des Benutzers, siehe read_fixes.
    """
    w = frame.shape[1]
    h, degree = frame.shape[0], w / 360
    things = (np.maximum(seen["things"], seen["leaves"]) * (seen["picture"] < 0.25)).astype(np.float32)
    grown = cv2.dilate(things, np.ones((round(seen["things"].shape[1] / 360 * 2),) * 2, np.uint8))
    fine, power = zoom_in(model, frame, near, (grown > 0.3).astype(np.float32), min(w, 6000))
    base = cv2.resize(near, (w, h), interpolation=cv2.INTER_LINEAR)
    fine, power = cv2.resize(fine, (w, h)), cv2.resize(power, (w, h))
    blend = _step(cv2.GaussianBlur(cv2.resize(grown, (w, h)), (0, 0), 0.5 * degree), 0.15, 0.45) * _step(power, 0.0, 0.05)
    result = (base * (1 - blend) + fine * blend).astype(np.float32)

    # Boden und Decke bleiben auch nach dem Zoom exakt eben
    for name, level, sign in (("floor", 1.0, -1), ("ceiling", ceiling, 1)):
        if level:
            plane = np.maximum(np.tan(np.clip(sign * latitudes(h), 0, 1.5)) * level, 1e-3)
            sure = _step(cv2.resize(seen[name], (w, h)), 0.6, 0.85) * (1 - _step(np.abs(result / plane - 1), 0.2, 0.35))
            if sign > 0:  # Schienen und Spots an der Decke gehoeren zur Decke
                sure = np.maximum(sure, _step(latitudes(h), math.radians(18), math.radians(22)) * (np.abs(base / plane - 1) < 0.15))
            result = (result * (1 - sure) + plane * sure).astype(np.float32)
            if sign > 0:  # kleine Beulen mitten in der Decke (Spots, Schienen) glattziehen
                flat = ((result / plane < 1.06) & (result / plane > 0.9) & (latitudes(h) > math.radians(18))).astype(np.uint8)
                small = cv2.resize(flat, (w // 8, h // 8), interpolation=cv2.INTER_NEAREST)
                _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - small)
                bump = (stats[:, 2] < degree) & (stats[:, 3] < 0.6 * degree)  # hoechstens 8 x 5 Grad
                bump[0] = False
                bump = cv2.dilate(bump[labels].astype(np.uint8), np.ones((3, 3), np.uint8))
                bump = cv2.resize(bump, (w, h), interpolation=cv2.INTER_NEAREST) > 0
                sure = np.maximum(sure, bump & (result / plane < 1.5) & (latitudes(h) > math.radians(18)))
            result = (result * (1 - sure) + plane * sure).astype(np.float32)
    picture = frame
    # Was sich herangezoomt vom Hintergrund abhebt, ist ein Gegenstand und kein Fensterblick
    small = cv2.resize(fine, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    behind = cv2.resize(cv2.GaussianBlur(cv2.morphologyEx(small, cv2.MORPH_OPEN, np.ones((round(1.5 * degree),) * 2, np.uint8)),
                                         (0, 0), 0.3 * degree), (w, h))
    likely = cv2.resize(things, (w, h))
    # Ferne Moebel draussen sind zu klein zum Freistellen: als Ganzes behandeln
    distant = cv2.dilate(((likely > 0.3) & (fine < 0.33)).astype(np.uint8), np.ones((round(0.35 * degree) | 1,) * 2, np.uint8)) > 0
    objects = distant | ((blend > 0.5) & (fine > behind * 1.12)
                          & ((likely > 0.08) | ((latitudes(h) < -math.radians(5)) & (likely > 0.015)))) | (likely > 0.6)
    leaves = cv2.resize(seen["leaves"], (w, h))
    glass = window_mask(picture, seen, objects & (leaves < 0.3))
    lat = latitudes(h)
    floor = np.tan(np.maximum(-lat, 0))
    glass &= ~((lat < -math.radians(7)) & (np.abs(base - floor) < 0.12 * floor))  # Boden ist kein Fenster
    # Rollos und Rahmen, die schon die normale Tiefe deutlich vor der Scheibe sieht, bleiben dort
    inside = cv2.resize(glass.astype(np.float32), (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    usual = cv2.GaussianBlur(cv2.resize(base, (w // 8, h // 8)) * inside, (0, 0), 0.9 * degree) / np.maximum(
        cv2.GaussianBlur(inside, (0, 0), 0.9 * degree), 1e-3)
    glass &= base < 1.6 * cv2.resize(usual, (w, h)) + 0.05
    glass = _real_windows(_trust_depth(glass, base, degree), degree)
    far = np.maximum(0.05, 0.5 * np.tan(np.maximum(-lat, 0))).astype(np.float32)
    result = straighten_posts(picture, np.where(glass, far, straighten_posts(picture, result, ceiling)).astype(np.float32), ceiling)
    # Haarrisse in der Tiefe (schmaler als jede echte Luecke) schliessen
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, np.ones((1, round(0.3 * degree) | 1), np.uint8))
    plain = np.where(glass, base * (1 - blend) + fine * blend, result)

    lamp = cv2.resize(seen["lamp"], (w, h))
    result, plain = _upright_lamps(lamp, result), _upright_lamps(lamp, plain)
    patches, scales = _cords(picture, lamp, plain, ceiling)
    for (x, y, wide, tall), value, scale in scales:  # Lampe haengt genau unter ihrem Deckenanschluss
        pad, side = round(0.5 * degree), round(0.3 * wide)
        grid = np.ix_(np.arange(y - pad, y + tall + pad), np.arange(x - side, x + wide + side) % w)
        for depth in (result, plain):
            body = np.abs(depth[grid] / value - 1) < 0.15
            depth[grid] = np.where(body, depth[grid] * scale, depth[grid])
    known = np.zeros((h, w), np.float32)
    for fix in fixes:
        if fix["art"] == "pflanze":
            cv2.fillPoly(known, [_corners(fix, w, h)], ROOM_EYE_HEIGHT / fix["meter"])
    plate, clear = None, np.zeros((h, w), bool)
    open_air = cv2.resize(cv2.GaussianBlur(seen["window"], (0, 0), 1.5 * seen["window"].shape[1] / 360), (w, h))
    if inpaint:  # Bild ohne Pflanzen: was davon abweicht, ist Pflanze
        size = round(1.6 * degree) | 1
        hole = cv2.dilate((leaves > 0.12).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
        plate = inpaint.fill(picture, hole)
        # Tiefe hinter den Pflanzen: aus dem Bild ohne Pflanzen, nicht daran vorbei geraten
        behind, power = zoom_in(model, plate, near, cv2.resize(hole.astype(np.float32), (w // 2, h // 2)), min(w, 6000))
        behind, power = cv2.resize(behind, (w, h)), cv2.resize(power, (w, h))
        behind = np.where((lat < -math.radians(5)) & (np.abs(behind - floor) < 0.15 * floor), floor, behind)
        at_lamp = cv2.dilate(lamp, np.ones((round(0.8 * degree),) * 2, np.uint8)) > 0.15
        clear = hole & (power > 0.05) & (open_air < 0.45) & ~glass & ~at_lamp
        amount = np.minimum(cv2.GaussianBlur(clear.astype(np.float32), (0, 0), 0.2 * degree) * 2, 1) * clear
        result = straighten_posts(plate, (result * (1 - amount) + behind * amount).astype(np.float32), ceiling)
    wrong = (known > 0) & (result > 0.97 * known)  # dort hielt die KI die Pflanze fuer naeher
    result = np.where(wrong, 0.97 * known, result).astype(np.float32)
    for box in _pieces(leaves > (0.2 if plate is not None else 0.45), round(1.6 * degree), int((1.2 * degree) ** 2)):
        color, chance = np.ascontiguousarray(_cut(picture, box)), np.ascontiguousarray(_cut(leaves, box))
        alpha = cut_leaves(color, chance, degree)
        if plate is not None:
            alpha = compare(color, np.ascontiguousarray(_cut(plate, box)), alpha)
            dark = 55 - cv2.cvtColor(color.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)[..., 0]
            alpha = np.where(_cut(known, box) > 0, np.maximum(alpha, _step(dark, 0, 12)), alpha)
            alpha = (alpha * (_cut(lamp, box) < 0.3) 
                     * _only_own(leaves, box, round(1.6 * degree), int((1.2 * degree) ** 2))).astype(np.float32)
        solid = (alpha > 0.9) & (chance > 0.5)
        if solid.sum() < 200:
            continue
        depth = _cut(plain, box)
        middle = float(np.median(depth[solid]))
        good = (solid & (np.abs(depth / middle - 1) < 0.35)).astype(np.float32)
        sigma = 1.2 * degree
        spread = cv2.GaussianBlur(good, (0, 0), sigma)
        own = (cv2.GaussianBlur(depth * good, (0, 0), sigma) + 0.02 * middle) / (spread + 0.02)
        x, y, wide, tall = box
        grid = np.ix_(np.arange(y, y + tall), np.arange(x, x + wide) % w)
        if wide < 16 * degree:  # kleine Pflanze: so weit weg wie ihr Topf, auch wo Zweige ueber eine Wand hinausragen
            rows = np.flatnonzero(((alpha > 0.5) & (chance > 0.2)).sum(axis=1) > 2)
            foot = slice(y + rows[-1] + round(0.3 * degree), y + rows[-1] + round(2 * degree))
            stem = x + int(np.median(np.flatnonzero((alpha[rows[-1] - round(0.6 * degree):rows[-1] + 1] > 0.5).any(axis=0))))
            pot = plain[foot][:, np.arange(stem - round(0.5 * degree), stem + round(0.5 * degree)) % w]
            pot = float(np.median(pot))
            own = np.full_like(own, pot if 0.85 < pot / middle < 1.25 else middle)
        own = np.where(known[grid] > 0, known[grid], own)
        # Hintergrund hinter den Blaettern: Tiefe der naechsten freien Stelle
        hide = cv2.dilate((alpha > 0.1).astype(np.uint8), np.ones((5, 5), np.uint8))
        # Nur rund um die Blaetter; was davor steht (Rahmen, Vorhang), bleibt unveraendert
        here = result[grid]
        near_leaves = (cv2.dilate(chance, np.ones((round(0.5 * degree) | 1,) * 2, np.uint8)) > 0.3) | (hide > 0)
        ahead = cv2.dilate((here > 1.3 * own).astype(np.uint8), np.ones((1, 9), np.uint8)) > 0
        if plate is not None:
            ahead &= alpha < 0.5  # die Blaetter selbst sind sicher erkannt
        soft = near_leaves & ~ahead & (here > 0.8 * own) & (chance > 0.1) & (open_air[grid] > 0.45)  # unscharfe Reste der Pflanze
        result[grid] = np.where(ahead | clear[grid], here, _fill(here, ((hide > 0) | soft | ahead).astype(np.uint8)))
        alpha = np.where(ahead, 0, alpha).astype(np.float32)
        patches.append(Patch(x, y, alpha, np.round(own * 100) / 100, "pflanze"))
    for fix in fixes:
        if fix["art"] == "aeste":
            patches.append(_twigs(picture, fix))
    return result.astype(np.float32), patches


def _trust_depth(glass, base, degree):
    """Wo die normale Tiefe Scheibe und Rahmen schon klar trennt, gelten deren Grenzen.

    So bleiben Rollos, Sprossen und Oberlichter ein zusammenhaengendes Gitter.
    """
    h, w = glass.shape
    size = round(3 * degree)
    small = cv2.resize(base, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(glass.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((round(1.5 * degree),) * 2, np.uint8)))
    for k in range(1, len(stats)):
        x, y, wide, tall, _ = stats[k]
        box = (slice(y, y + tall), slice(x, x + wide))
        here = (labels[box] == k) & glass[box]
        inside = float(np.median(base[box][here])) if here.any() else 0.0
        around = small[max(0, (y - size) // 4):(y + tall + size) // 4, max(0, (x - size) // 4):(x + wide + size) // 4]
        band = base[max(0, y - size):max(1, y)][:, x:x + wide]
        frame = float(np.median(band)) if band.size else float(np.median(around))
        if inside <= 0 or frame < 1.8 * inside:
            continue
        own = (here & (base[box] < 1.35 * inside + 0.03)).astype(np.uint8)
        own = cv2.morphologyEx(own, cv2.MORPH_OPEN, np.ones((round(5 * degree), round(1.2 * degree)), np.uint8))
        glass[box] = np.where(labels[box] == k, own > 0, glass[box])
    return glass


def straighten_posts(frame: np.ndarray, depth: np.ndarray, ceiling: float | None = None) -> np.ndarray:
    """Senkrechte Kanten (Fensterrahmen, Mauerecken, Pfosten) exakt gerade auf die Bildkante legen."""
    h, w = depth.shape
    degree, result = w / 360, depth.copy()
    rows = np.arange(round(h / 2 - 14 * degree), round(h / 2 + 20 * degree), max(1, round(degree / 4)))
    band = depth[rows]
    level = np.median(band, axis=0)
    steady = np.mean(np.abs(band / np.maximum(level, 1e-3) - 1) < 0.08, axis=0) > 0.65
    gap = round(1.2 * degree)
    change = np.abs(cv2.Sobel(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0, ksize=3))
    tan = np.tan(np.clip(latitudes(h), -1.5, 1.5))
    border = np.where(tan < 0, -tan, tan * (ceiling or 0))  # Pfosten enden an Boden und Decke
    for sign in (1, -1):  # 1: rechts der Kante ist es weiter weg, -1: links davon
        inner, outer = np.roll(level, sign * gap // 2), np.roll(band, -sign * gap // 2, axis=1)
        solid = np.roll(steady, sign * gap // 2)
        edge = solid & (np.mean(outer < 0.8 * inner[None], axis=0) > 0.75) & (inner > 0.25)
        found = np.flatnonzero(np.diff(np.r_[0, edge.astype(int), 0]))
        for a, b in zip(found[::2], found[1::2]):
            middle, reach = (a + b) // 2, round(0.7 * degree)
            cols = np.arange(middle - reach, middle + reach + 1)
            strength = np.percentile(np.minimum(change[rows][:, cols % w], 60), 30, axis=0)
            strength = strength * (1 - 0.6 * np.abs(cols - middle) / reach)
            column = int(cols[int(np.argmax(strength))]) if strength.max() > 2 else middle
            value = float(level[(column - sign * (gap * 2 // 3)) % w])
            inside = (column - sign * np.arange(1 if sign > 0 else 0, gap)) % w
            outside = (column + sign * np.arange(0 if sign > 0 else 1, round(1.6 * degree))) % w
            # so weit nach oben und unten, wie der Pfosten reicht
            post = np.abs(depth[:, (column - sign * (gap * 2 // 3)) % w] / value - 1) < 0.1
            # kurze Stoerungen (ein Blatt vor dem Pfosten) ueberbruecken, dann das laengste Stueck nehmen
            post = cv2.morphologyEx(post.astype(np.uint8)[:, None], cv2.MORPH_CLOSE, np.ones((round(14 * degree), 1), np.uint8))
            ends = np.flatnonzero(np.diff(np.r_[0, post[:, 0].astype(int), 0]))
            if not len(ends):
                continue
            longest = int(np.argmax(ends[1::2] - ends[::2]))
            top, bottom = int(ends[2 * longest]), int(ends[2 * longest + 1])
            if bottom - top < 18 * degree:
                continue
            span = np.arange(top, bottom)
            grid = np.ix_(span, inside)
            result[grid] = np.where(result[grid] < 1.15 * value, np.maximum(value, border[span]), result[grid])
            grid = np.ix_(span, outside)
            part = result[grid]
            free = np.median(part[:, -max(3, round(0.3 * degree)):], axis=1)[:, None]
            limit = np.minimum(0.5 * (value + free), 0.85 * value)
            wrong = (part > limit) & (free < 0.8 * value)
            wrong = cv2.dilate(wrong.astype(np.uint8), np.ones((1, 5), np.uint8))
            wrong[:, :max(3, round(0.3 * degree))] |= (free < 0.8 * value).astype(np.uint8)  # unscharfer Saum
            wrong[:, -3:] = 0
            result[grid] = np.where(wrong > 0, _fill(part, wrong), part)
    return result


def read_fixes(image_path) -> list[dict]:
    """Hinweise zu einem Bild aus <Bildname>_korrektur.json neben dem Bild.

    Manches verraet ein einzelnes Foto nicht, z. B. ob eine Pflanze in der Vase steht oder
    weit dahinter. Ein Eintrag: {"art": "pflanze" oder "aeste" (braune Zweige),
    "meter": Entfernung, "ecken": [[x, y], ...] in Prozent der Bildbreite und Bildhoehe}
    """
    wanted = unicodedata.normalize("NFC", f"{image_path.stem}_korrektur.json")  # Umlaute gibt es in zwei Schreibweisen
    path = next((file for file in image_path.parent.glob("*_korrektur.json")
                 if unicodedata.normalize("NFC", file.name) == wanted), None)
    if path is None:
        return []
    fixes = json.loads(path.read_text(encoding="utf-8"))
    for fix in fixes:
        if fix["art"] not in ("pflanze", "aeste") or fix["meter"] <= 0 or len(fix["ecken"]) < 3:
            raise ValueError(f"Eintrag in {path.name} ist ungueltig: {fix}")
    print(f"Korrekturen aus {path.name}: {len(fixes)}", flush=True)
    return fixes


def _corners(fix, w, h) -> np.ndarray:
    return np.rint(np.array(fix["ecken"], float) / 100 * (w, h)).astype(np.int32)


def _twigs(frame, fix) -> Patch:
    """Braune Zweige im angegebenen Bereich anhand ihrer roetlichen Farbe freistellen."""
    corners = _corners(fix, frame.shape[1], frame.shape[0])
    (x, y), (right, bottom) = corners.min(axis=0), corners.max(axis=0)
    part = frame[y:bottom, x:right]
    area = cv2.fillPoly(np.zeros(part.shape[:2], np.uint8), [corners - (x, y)], 1)
    lab = cv2.GaussianBlur(cv2.cvtColor(part.astype(np.float32) / 255, cv2.COLOR_BGR2LAB), (0, 0), 0.7)
    red = lab[..., 1]
    extra = red - cv2.erode(cv2.GaussianBlur(red, (0, 0), 1), np.ones((15, 15), np.uint8))
    alpha = _step(red, 4, 8) * _step(extra, 3, 6) * _step(lab[..., 0], 22, 32) * area
    return Patch(int(x), int(y), alpha.astype(np.float32),
                 np.full(alpha.shape, round(ROOM_EYE_HEIGHT / fix["meter"], 3), np.float32), "pflanze")


def _only_own(leaves, box, pad, smallest) -> np.ndarray:
    """Gehoert ein Pixel zur Pflanze dieses Ausschnitts oder naeher zu einer Nachbarpflanze?"""
    x, y, wide, tall = box
    top, bottom = min(pad, y), min(pad, leaves.shape[0] - y - tall)
    area = _cut(leaves, (x - pad, y - top, wide + 2 * pad, tall + top + bottom)) > 0.2
    _, labels, stats, _ = cv2.connectedComponentsWithStats(area.astype(np.uint8))
    left, up, w, h, size = stats.T
    inside = (left >= pad) & (up >= top) & (left + w <= pad + wide) & (up + h <= top + tall)
    inside[0] = False
    if not inside.any():
        return np.ones((tall, wide), bool)
    main = int(np.argmax(size * inside))
    own = inside & ((size < smallest) | (np.arange(len(size)) == main))
    other = ~own
    other[0] = False
    if not other.any():
        return np.ones((tall, wide), bool)
    to_own, to_other = (cv2.distanceTransform((~pick[labels]).astype(np.uint8), cv2.DIST_L2, 5) for pick in (own, other))
    return (to_own <= to_other)[top:top + tall, pad:pad + wide]


def compare(color, plate, rough) -> np.ndarray:
    """Pflanze = Unterschied zum Bild ohne Pflanze. Vor unruhigem Hintergrund hilft die grobe Maske."""
    new, old = (cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2LAB) for img in (color, plate))
    change = np.sqrt((((new - old) * (0.6, 1.6, 1.6)) ** 2).sum(axis=2)).astype(np.float32)
    light = old[..., 0]
    busy = cv2.GaussianBlur(np.abs(light - cv2.GaussianBlur(light, (0, 0), 3)), (0, 0), 8)
    strength = change / (1 + 0.4 * busy)
    fine = _step(strength, 6, 12)
    # duenne Stiele sind schwach zu sehen, haengen aber an deutlich erkannten Blaettern
    beside = cv2.dilate((fine > 0.8).astype(np.uint8), np.ones((9, 9), np.uint8))
    fine = np.maximum(fine, _step(strength, 3, 6.5) * beside)
    wild = _step(busy, 2.5, 4.5)
    return (fine * (1 - wild) + rough * _step(change, 3, 7) * wild).astype(np.float32)


def _upright_lamps(lamps, depth) -> np.ndarray:
    """Eine Stehlampe ist oben gleich weit weg wie unten."""
    h, w = lamps.shape
    degree, result = w / 360, depth.copy()
    for box in _pieces(lamps > 0.5, 0, int((2 * degree) ** 2)):
        x, y, wide, tall = box
        if tall < 1.5 * wide or y + tall < h / 2:
            continue
        pad = round(0.6 * degree)
        x, wide, top, bottom = x - pad, wide + 2 * pad, max(0, y - pad), y + tall
        core = _cut(lamps, (x, top, wide, bottom - top)) > 0.6
        grid = np.ix_(np.arange(top, bottom), np.arange(x, x + wide) % w)
        part = result[grid]
        rows = np.array([np.median(line[mask]) if mask.sum() > 4 else np.nan for line, mask in zip(part, core)])
        good = np.flatnonzero(np.isfinite(rows))
        if len(good) < degree:
            continue
        rows = np.interp(np.arange(len(rows)), good, rows[good])
        foot = float(np.median(rows[int(0.65 * len(rows)):]))
        rows = cv2.blur(rows.astype(np.float32)[:, None], (1, pad | 1))
        body = (np.abs(part / rows - 1) < 0.18) & (np.abs(rows / foot - 1) < 0.4)
        result[grid] = np.where(body, part * foot / rows, part)
    return result


def _cords(frame, lamps, depth, ceiling):
    """Kabel ueber Haengelampen: gerade Linie in der Tiefe der Lampe, von der Lampe bis zur Decke."""
    h, w = lamps.shape
    degree, patches, scales = w / 360, [], []
    for box in _pieces((lamps > 0.5) & (latitudes(h) > 0), 0, int((0.8 * degree) ** 2)):
        x, y, wide, tall = box
        if wide < 0.6 * tall or wide > 25 * degree:  # Stehlampen und Schienen haengen nicht
            continue
        inside = _cut(lamps, box) > 0.6
        near = float(np.median(_cut(depth, box)[inside])) if inside.any() else 0.0
        reach = round(14 * degree)
        top, side = max(0, y - reach), max(8, round(0.15 * wide))
        region = (x + wide // 2 - side, top, 2 * side, y + round(0.4 * tall) - top)
        light = cv2.cvtColor(np.ascontiguousarray(_cut(frame, region)), cv2.COLOR_BGR2LAB).astype(np.float32)
        span = max(5, round(0.25 * degree)) | 1
        line = np.abs(light - cv2.blur(light, (2 * span + 1, 1))).sum(axis=2)
        line = cv2.blur(line, (1, round(0.5 * degree)))  # nur was senkrecht weiterlaeuft
        above = line[:y - top]
        if len(above) < degree or near <= 0:
            continue
        near_lamp = above[-round(3 * degree):, span:-span]
        column = int(np.argmax(np.median(near_lamp, axis=0))) + span
        here = above[:, max(0, column - 1):column + 2].max(axis=1)
        others = np.median(above[:, span:-span], axis=1)
        visible = here > np.maximum(3.0, 2.5 * others)
        if visible[-round(3 * degree):].mean() < 0.6:
            continue
        start, missing = len(visible) - 1, 0
        while start > 0 and missing < 0.8 * degree:  # kleine Unterbrechungen vor hellem Himmel zulassen
            start -= 1
            missing = 0 if visible[start] else missing + 1
        start += missing
        if len(visible) - start < 1.5 * degree:
            continue
        rows = line.shape[0] - start
        width = 2 + max(1, round(0.06 * degree))
        alpha = np.zeros((rows, 2 * width + 1), np.float32)
        core = line[start:, max(0, column - width):column + width + 1].mean(axis=0)
        alpha[:, :len(core)] = np.clip((core / core.max() - 0.35) / 0.3, 0, 1)[None]
        hook = math.tan(float(latitudes(h)[top + start, 0])) * (ceiling or 0)
        if 0.7 < hook / near < 1.4:
            scales.append((box, near, hook / near))
            near = hook
        patches.append(Patch(region[0] + column - width, top + start, alpha, np.full(alpha.shape, round(near, 3), np.float32)))
    return patches, scales


def _fill(values: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    _, labels = cv2.distanceTransformWithLabels(hidden, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    free = hidden == 0
    if not free.any():
        return values
    table = np.zeros(labels.max() + 1, np.float32)
    table[labels[free]] = values[free]
    return table[labels]
