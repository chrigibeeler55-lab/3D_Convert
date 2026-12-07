"""Tiefenkarte auf 8K verfeinern und daraus linkes/rechtes Auge berechnen (DIBR).

Das Originalbild wird hier nie skaliert. Pixel werden nur waagrecht verschoben;
Bereiche ohne Parallaxe (Pole, weit entfernte Objekte) bleiben (bei SHARPNESS = 0) bitgenau erhalten.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

from .depth import wrap_pad


def max_shift_px(width: int, ipd_mm: float, near_m: float, factor: float) -> float:
    """Groesste Verschiebung pro Auge in Pixeln (fuer das naechste Objekt)."""
    angle = math.atan(ipd_mm / 2000.0 / near_m)
    return factor * angle / (2 * math.pi) * width


def pole_fade(height: int, start_deg: float, end_deg: float) -> np.ndarray:
    """1.0 am Horizont, weich auf exakt 0.0 Richtung Zenit und Nadir."""
    latitude = np.abs(90.0 - (np.arange(height) + 0.5) * 180.0 / height)
    t = np.clip((end_deg - latitude) / max(end_deg - start_deg, 1e-3), 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)[:, None]


TAPS, PHASES = 8, 1024


def _lanczos_table() -> np.ndarray:
    """Filtergewichte fuer 1/1024-Pixel-Schritte."""
    distance = np.arange(TAPS)[None] - (TAPS // 2 - 1) - np.arange(PHASES + 1)[:, None] / PHASES
    table = np.sinc(distance) * np.sinc(distance / (TAPS // 2))
    table[np.abs(table) < 1e-12] = 0
    return (table / table.sum(axis=1, keepdims=True)).astype(np.float64)


_LANCZOS = _lanczos_table()


def sharpen(frame: np.ndarray, amount: float) -> np.ndarray:
    """Hebt feine Details an (Unscharf-Maske), auch ueber die 360-Grad-Naht hinweg."""
    if amount <= 0:
        return frame
    padded = wrap_pad(frame, 8)
    blurred = cv2.GaussianBlur(padded, (0, 0), 1.0)
    return np.ascontiguousarray(cv2.addWeighted(padded, 1 + amount, blurred, -amount, 0)[:, 8:-8])


class StereoRenderer:
    def __init__(self, width, height, *, ipd_mm, near_m, factor, fade_start, fade_end,
                 guide_radius, guide_eps, guide_color, sharpness=0.0):
        self.width, self.height = width, height
        self.shift = max_shift_px(width, ipd_mm, near_m, factor)
        self.fade = pole_fade(height, fade_start, fade_end)
        self.radius = max(1, round(guide_radius * width / 7680))
        self.eps = guide_eps * 255.0 ** 2
        self.guide_color = guide_color
        self.sharpness = sharpness

    def refine(self, depth: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """Tiefe hochskalieren und an den Kanten des 8K-Originals ausrichten."""
        # Auch hier mit Ueberlappung rechnen, damit die Naht hinten sauber bleibt.
        small_pad, pad = depth.shape[1] // 20, self.width // 20
        big = cv2.resize(wrap_pad(depth, small_pad), (self.width + 2 * pad, self.height),
                         interpolation=cv2.INTER_LINEAR)
        guide = frame if frame.dtype == np.uint8 else cv2.convertScaleAbs(frame, alpha=1 / 257)
        if not self.guide_color:
            guide = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY)
        fine = cv2.ximgproc.guidedFilter(wrap_pad(guide, pad), big, self.radius, self.eps)

        shift = np.clip(fine, 0, 1) * self.shift
        # Weiche Tiefenrampen an Objektkanten zu klaren Stufen machen, sonst
        # entstehen "fliegende" Pixel zwischen Vorder- und Hintergrund.
        kernel = np.ones((9, 9), np.uint8)
        near, far = cv2.dilate(shift, kernel), cv2.erode(shift, kernel)
        snapped = np.where(near - shift < shift - far, near, far)
        shift = np.where(near - far > 2.0, snapped, shift)
        # Vordergrund minimal erweitern: Mischfarben am Rand wandern mit dem Objekt.
        shift = cv2.dilate(shift, np.ones((3, 3), np.uint8))
        return shift[:, pad:-pad] * self.fade

    def render(self, frame: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Liefert das fertige Top-Bottom-Bild: linkes Auge oben, rechtes unten."""
        shift = np.ascontiguousarray(self.refine(depth, frame), dtype=np.float32)
        frame = sharpen(frame, self.sharpness)  # erst nach der Tiefe, einmal fuer beide Augen
        out = np.empty((self.height * 2, self.width, 3), frame.dtype)
        limit = float(np.iinfo(frame.dtype).max)
        _render_eye(frame, shift, out[:self.height], False, limit)
        _render_eye(frame, shift, out[self.height:], True, limit)
        return out


@njit(parallel=True, nogil=True, cache=True)
def _render_eye(img, shift, out, mirrored, limit):
    """Verschiebt nahe Pixel (linkes Auge: nach rechts, rechtes: nach links).

    Jede Zeile ist ein geschlossener Ring, die 360-Grad-Naht ist also kein
    Sonderfall. Das rechte Auge nutzt denselben Code mit gespiegeltem x.

      1. Vorwaerts projizieren; bei Ueberlappung gewinnt das naehere Objekt.
      2. Aufgedeckte Luecken mit gespiegelter HINTERGRUND-Textur fuellen.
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
        edge, hole, usable = start, 0, 1
        for k in range(1, width):
            i = (start + k) % width
            if best[i] >= 0:
                edge, hole = i, 0
                continue
            if hole == 0:  # Wie viele Hintergrundpixel stehen zur Verfuegung?
                usable = 1
                while usable < 128:
                    j = (edge - usable) % width
                    if best[j] < 0 or best[j] - best[edge] > 3.0:  # naeheres Objekt
                        break
                    usable += 1
            # Textur hin und her spiegeln: 0 1 2 .. n-1 n-1 .. 2 1 0 0 1 ..
            j = hole % (2 * usable)
            if j >= usable:
                j = 2 * usable - 1 - j
            source[i] = source[(edge - j) % width]
            best[i] = best[edge]  # darf spaeteren Luecken als Hintergrund dienen
            hole += 1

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
            for c in range(3):
                v = 0.5
                for k in range(TAPS):
                    v += _LANCZOS[phase, k] * img[y, columns[k], c]
                out[y, target, c] = int(min(max(v, 0.0), limit))
