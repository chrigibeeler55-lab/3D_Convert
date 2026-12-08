"""Personen und Lampen pixelgenau freistellen und als eigene Ebene verschieben.

Verschiebt man alles als eine Flaeche, wandert an jeder Objektkante ein Streifen Umgebung
mit. Darum drei Schritte wie beim Freistellen in der Bildbearbeitung:
  1. Deckkraft (Alpha) je Originalpixel bestimmen, scharf an der Objektkante.
  2. Den Hintergrund hinter dem Objekt ergaenzen; er behaelt seine eigene Tiefe.
  3. Das Objekt allein verschieben und darueberlegen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from numba import njit, prange


@dataclass
class Patch:
    """Exakt freigestelltes Teil in Originalaufloesung, z. B. eine Lampenstange."""
    x: int
    y: int
    alpha: np.ndarray
    near: np.ndarray
    kind: str = "lampe"  # oder "pflanze"


@dataclass
class Front:
    """Alles, was vor dem Hintergrund schwebt."""
    cover: np.ndarray | None = None   # grober Personenumriss 0..1 (Groesse der Tiefenkarte)
    near: np.ndarray | None = None    # Tiefe der Personen, ueber den Umriss hinaus fortgesetzt
    fade: np.ndarray | None = None    # 1 = eigene Ebene, 0 = Fuesse, die am Boden haften
    patches: list[Patch] = field(default_factory=list)


def cut_out(front: Front, frame: np.ndarray, parallax, steady=None):
    """Liefert Deckkraft und Verschiebung des Vordergrunds sowie die Luecke im Hintergrund.

    steady(alpha) darf die Deckkraft ueber die Zeit beruhigen.
    """
    h, w = frame.shape[:2]
    alpha, shift, gap = (np.zeros((h, w), np.float32) for _ in range(3))
    if front.cover is not None and front.cover.max() > 0.5:
        pad = front.cover.shape[1] // 40
        wide = round(pad * w / front.cover.shape[1])
        rows = np.flatnonzero(front.cover.max(axis=1) > 0.05)
        top = max(0, int((rows[0] - 8) * h / front.cover.shape[0]))
        bottom = min(h, int((rows[-1] + 9) * h / front.cover.shape[0]))

        def enlarge(img):
            img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_WRAP)
            return cv2.resize(img, (w + 2 * wide, h), interpolation=cv2.INTER_LINEAR)[top:bottom]

        image = cv2.copyMakeBorder(frame[top:bottom], 0, 0, wide, wide, cv2.BORDER_WRAP)
        reach = max(2, round(2.2 * w / front.cover.shape[1]))
        alpha[top:bottom] = _matte(image, enlarge(front.cover), reach)[:, wide:w + wide]
        if steady is not None:
            alpha = steady(alpha)
        fade = enlarge(front.fade)[:, wide:w + wide]
        around = cv2.dilate((alpha[top:bottom] > 0.05).astype(np.float32), np.ones((3, 3), np.uint8))
        gap[top:bottom] = around * fade
        alpha[top:bottom] *= fade
        alpha[:top] = alpha[bottom:] = 0
        shift[top:bottom] = enlarge(parallax(front.near))[:, wide:w + wide]
    for patch in front.patches:
        ph, pw = patch.alpha.shape
        cols = np.arange(patch.x, patch.x + pw) % w
        grid = np.ix_(np.arange(patch.y, patch.y + ph), cols)
        full = np.zeros((h, 1), np.float32)
        for value in np.unique(patch.near):  # wenige verschiedene Werte je Teil
            full[:] = value
            rows = parallax(full)[patch.y:patch.y + ph]
            here = patch.near == value
            shift[grid] = np.where(here & (patch.alpha >= alpha[grid]), rows, shift[grid])
        alpha[grid] = np.maximum(alpha[grid], patch.alpha)
        gap[grid] = np.maximum(gap[grid], cv2.dilate((patch.alpha > 0.02).astype(np.float32), np.ones((5, 5), np.uint8)))
    return alpha, shift, gap


def _matte(image: np.ndarray, cover: np.ndarray, reach: int) -> np.ndarray:
    """Verfeinert den groben Umriss anhand der Farben auf die echte Objektkante."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    inside = (cover > 0.5).astype(np.uint8)
    sure_front, sure_back = cv2.erode(inside, kernel), 1 - cv2.dilate(inside, kernel)
    alpha = _matte_pixels(image, cover.astype(np.float32), sure_front, sure_back, 3 * reach,
                          255.0 / np.iinfo(image.dtype).max)
    # Kontur glaetten (keine "Perlen"), danach wieder auf volle Kantenschaerfe bringen
    smooth = cv2.GaussianBlur(alpha, (0, 0), 0.35 * reach)
    return np.clip((smooth - 0.45) * 2.2 + 0.5, 0, 1)


@njit(parallel=True, nogil=True, cache=True)
def _matte_pixels(img, cover, front, back, window, brightness):
    height, width = cover.shape
    out = np.zeros((height, width), np.float32)
    stride = max(1, window // 6)
    for y in prange(height):
        for x in range(width):
            if front[y, x]:
                out[y, x] = 1.0
                continue
            if back[y, x]:
                continue
            sums = np.zeros((2, 3))
            counts = np.zeros(2)
            for yy in range(max(0, y - window), min(height, y + window + 1), stride):
                for xx in range(max(0, x - window), min(width, x + window + 1), stride):
                    side = 0 if front[yy, xx] else 1 if back[yy, xx] else 2
                    if side == 2:
                        continue
                    # Nahe Vergleichspixel zaehlen mehr: Haare neben Haaren, Hemd neben Hemd
                    weight = 1.0 / (4.0 + (yy - y) ** 2 + (xx - x) ** 2)
                    counts[side] += weight
                    for c in range(3):
                        sums[side, c] += weight * img[yy, xx, c]
            soft = min(max((cover[y, x] - 0.15) / 0.4, 0.0), 1.0)
            if counts[0] == 0 or counts[1] == 0:
                out[y, x] = soft
                continue
            along = length = 0.0
            for c in range(3):
                a, b = sums[0, c] / counts[0], sums[1, c] / counts[1]
                along += (img[y, x, c] - b) * (a - b)
                length += (a - b) ** 2
            length_255 = length * brightness * brightness
            trust = length_255 / (length_255 + 2000.0)   # aehnliche Farben: lieber dem Umriss folgen
            value = min(max((along / max(length, 1e-6) - 0.1) / 0.5, 0.0), 1.0)
            out[y, x] = trust * value + (1 - trust) * soft
    return out


def still_background(frames: list[np.ndarray]):
    """Leerer Hintergrund aus mehreren Zeitpunkten (Median) und wo er verlaesslich ist.

    Liefert None, wenn sich die Kamera bewegt.
    """
    if len(frames) < 5:
        return None
    height = len(frames[0])
    plate, sure = np.empty_like(frames[0]), np.empty(frames[0].shape[:2], bool)
    tolerance = np.iinfo(plate.dtype).max * 14 // 255
    for top in range(0, height, 128):  # streifenweise, das spart Speicher
        stack = np.stack([frame[top:top + 128] for frame in frames])
        middle = np.median(stack, axis=0).astype(plate.dtype)
        same = np.abs(stack.astype(np.int32) - middle).max(axis=3) < tolerance
        plate[top:top + 128], sure[top:top + 128] = middle, same.mean(axis=0) > 0.5
    return (plate, sure) if sure[height // 4:height * 3 // 4].mean() > 0.7 else None


class Backdrop:
    """Ergaenzt den Hintergrund hinter freigestellten Objekten.

    Steht die Kamera still, wird eingesetzt, was dort frueher oder spaeter wirklich zu
    sehen war. Sonst wird der Hintergrund aus der Umgebung ergaenzt.
    """

    def __init__(self):
        self.plate = self.seen = self.prior = None

    def __call__(self, frame: np.ndarray, gap: np.ndarray, motion) -> np.ndarray:
        if motion is None:
            self.plate = self.seen = None
            prior, self.prior = self.prior, None  # gilt nur bis zum ersten Schnitt
            if prior is not None:
                self.plate, self.seen = prior
        elif np.mean(np.abs(motion[::8, ::8]).max(axis=2) > 0) > 0.35:  # Kamera bewegt sich
            self.plate = self.seen = None
        busy = cv2.dilate((gap > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
        if motion is not None:  # auch noch nicht erkannte Personen nie fuer Hintergrund halten
            moving = (np.abs(motion).max(axis=2) > 0).astype(np.uint8)
            moving = cv2.dilate(moving, np.ones((motion.shape[1] // 240 | 1,) * 2, np.uint8))
            busy = np.maximum(busy, cv2.resize(moving, gap.shape[::-1], interpolation=cv2.INTER_NEAREST))
        free = busy == 0
        if motion is None:
            free[:] = False  # erstes Bild: noch unbekannt, was sich bewegt
        if self.plate is None:
            self.plate, self.seen = frame.copy(), free.copy()
        else:
            cv2.copyTo(frame, free.astype(np.uint8), self.plate)
            self.seen |= free
        rows = np.flatnonzero((gap > 0).any(axis=1))
        if not len(rows):
            return frame
        part = slice(max(0, rows[0] - 80), min(len(gap), rows[-1] + 81))
        hole = (gap[part] > 0).astype(np.uint8)
        fill = _fill_holes(frame[part], hole)
        if motion is not None:  # tief im Loch weich, am Rand mit der echten Struktur
            fill = cv2.blur(fill, (1, 5))
        fill = np.where(self.seen[part][..., None], self.plate[part], fill)
        out = frame.copy()
        amount = gap[part][..., None]
        out[part] = np.rint(frame[part] + (fill.astype(np.float32) - frame[part]) * amount).astype(frame.dtype)
        return out


@njit(parallel=True, nogil=True, cache=True)
def _fill_holes(img, hole):
    """Der Inhalt direkt am Rand wird gespiegelt, so bleibt die Struktur ohne Kante erhalten.

    Sichtbar ist spaeter nur ein schmaler Streifen neben dem Objekt. Lange, flache Teile
    (Lampenbalken) werden senkrecht ergaenzt, alles andere waagrecht.
    """
    height, width = hole.shape
    up, down = np.zeros((height, width), np.int32), np.zeros((height, width), np.int32)
    for x in prange(width):
        run = 0
        for y in range(height):
            run = run + 1 if hole[y, x] else 0
            up[y, x] = run
        run = 0
        for y in range(height - 1, -1, -1):
            run = run + 1 if hole[y, x] else 0
            down[y, x] = run
    out = img.copy()
    for row in prange(height):
        y = np.int64(row)
        start = 0
        while start < width and hole[y, start]:
            start += 1
        if start == width:
            continue
        k = 1
        while k < width:
            if not hole[y, (start + k) % width]:
                k += 1
                continue
            size = 1
            while k + size < width and hole[y, (start + k + size) % width]:
                size += 1
            for n in range(size):
                x = (start + k + n) % width
                a, b = n + 1, size - n       # Abstand zum linken / rechten Rand
                u, d = up[y, x], down[y, x]
                vertical = u + d < a + b and y - u >= 0 and y + d < height
                total = np.zeros(3)
                weights = 0.0
                for side in range(2):
                    distance = (u, d)[side] if vertical else (a, b)[side]
                    sign = 1 if side == 0 else -1
                    mirror = distance - 1
                    while True:
                        if vertical:
                            yy, xx = y - sign * (distance + mirror), x
                            good = 0 <= yy < height and not hole[yy, xx]
                        else:
                            yy, xx = y, (x - sign * (distance + mirror)) % width
                            good = not hole[yy, xx]
                        if good or mirror == 0:
                            break
                        mirror //= 2
                    weight = 1.0 / (distance * distance)
                    weights += weight
                    for c in range(3):
                        total[c] += weight * img[yy, xx, c]
                for c in range(3):
                    out[y, x, c] = int(total[c] / weights + 0.5)
            k += size
    return out


def pure_colors(frame: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Randpixel enthalten etwas Hintergrundfarbe; dort gilt die Farbe des Objekts daneben."""
    rows = np.flatnonzero((alpha > 0.02).any(axis=1))
    if not len(rows):
        return frame
    top, bottom = max(0, rows[0] - 4), rows[-1] + 5
    part, a = frame[top:bottom], alpha[top:bottom]
    solid = (a > 0.93).astype(np.float32)
    amount = cv2.blur(solid, (3, 3))
    color = cv2.blur(part.astype(np.float32) * solid[..., None], (3, 3)) / np.maximum(amount, 1e-3)[..., None]
    use = (a <= 0.85) & (a > 0.0) & (amount > 0.01)
    out = frame.copy()
    out[top:bottom][use] = np.rint(color[use]).astype(frame.dtype)
    return out


@njit(parallel=True, nogil=True, cache=True)
def draw_layer(img, alpha, shift, out, mirrored, limit, table, ahead):
    """Verschiebt nur den Vordergrund und legt ihn mit seiner Deckkraft ueber out."""
    height, width = alpha.shape
    taps, phases = table.shape[1], table.shape[0] - 1
    for y in prange(height):
        if alpha[y].max() <= 0.004:
            continue
        best = np.full(width, -1.0, np.float32)
        source = np.zeros(width, np.float64)
        for x in range(width):
            x2 = (x + 1) % width
            p, q = (width - 1 - x, width - 1 - x2) if mirrored else (x, x2)
            if alpha[y, p] <= 0.004 and alpha[y, q] <= 0.004:
                continue
            s0, s1 = shift[y, p], shift[y, q]
            # Randpixel ohne eigene Deckkraft uebernehmen die Verschiebung des Objekts.
            if alpha[y, p] <= 0.004:
                s0 = s1
            elif alpha[y, q] <= 0.004:
                s1 = s0
            p0, p1 = x + s0, x + 1 + s1
            if abs(s1 - s0) >= 1.0:
                for base, s, offset in ((p0, s0, 0), (p1, s1, 1)):
                    t = math.ceil(base - 0.5)
                    if t <= base + 0.5 and s > best[t % width]:
                        best[t % width] = s
                        source[t % width] = x + offset + (t - base)
                continue
            t = math.ceil(p0)
            while t < p1:
                f = (t - p0) / (p1 - p0)
                near = s0 + f * (s1 - s0)
                if near > best[t % width]:
                    best[t % width] = near
                    source[t % width] = x + f
                t += 1
        for i in range(width):
            if best[i] < 0:
                continue
            base = math.floor(source[i])
            f = source[i] - base
            x1, x2 = base % width, (base + 1) % width
            if mirrored:
                x1, x2 = width - 1 - x1, width - 1 - x2
            a = alpha[y, x1] * (1 - f) + alpha[y, x2] * f
            if a <= 0.004:
                continue
            target = width - 1 - i if mirrored else i
            if ahead[y, target] > 1.05 * best[i] + 1.0:  # etwas steht davor
                continue
            sharp = alpha[y, x1] > 0.98 and alpha[y, x2] > 0.98
            phase = int(f * phases + 0.5)
            w1 = alpha[y, x1] * (1 - f)
            w2 = alpha[y, x2] * f
            for c in range(3):
                if sharp:
                    v = 0.0
                    for k in range(taps):
                        x = (base + k - taps // 2 + 1) % width
                        v += table[phase, k] * img[y, width - 1 - x if mirrored else x, c]
                else:  # am Rand nur Objektfarben mischen
                    v = (w1 * img[y, x1, c] + w2 * img[y, x2, c]) / (w1 + w2)
                v = a * v + (1 - a) * out[y, target, c]
                out[y, target, c] = int(min(max(v + 0.5, 0.0), limit))
