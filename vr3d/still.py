"""Einzelbilder: linkes Auge bleibt das Original, nur das rechte wird berechnet.

So rechnet auch 3D-Software. Ein Auge ist dadurch immer voellig fehlerfrei und scharf.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange

EYE_HEIGHT, MAX_DEGREES = 1.6, 6.0


def disparity(near: np.ndarray, width: int, latitude: np.ndarray, ipd_mm: float = 64.0, factor: float = 1.0) -> np.ndarray:
    """Naehe -> Versatz zwischen den Augen in Pixeln eines Panoramas dieser Breite."""
    cos = np.maximum(np.cos(latitude), 0.05)[:, None]
    unit = factor * 2 * math.atan(ipd_mm / 2000 / EYE_HEIGHT) / (2 * math.pi) * width
    limit = MAX_DEGREES / 360 * width
    visible, knee = near * unit * cos, 0.7 * limit
    visible = np.where(visible > knee, knee + (limit - knee) * np.tanh((visible - knee) / (limit - knee)), visible)
    fade = np.sqrt(1 - np.sin(latitude) ** 8)[:, None]
    return (visible / cos * fade).astype(np.float32)


@njit(parallel=True, nogil=True, cache=True)
def crisp_edges(shift, img, reach, threshold):
    """Randpixel gehoeren ganz zum Objekt oder ganz zum Hintergrund. Tiefe und Farbe entscheiden."""
    height, width = shift.shape
    out = shift.copy()
    for y in prange(height):
        for x in range(width):
            high, low = -1.0, 1e9
            for j in range(max(0, y - reach), min(height, y + reach + 1)):
                for i in range(x - reach, x + reach + 1):
                    value = shift[j, i % width]
                    high, low = max(high, value), min(low, value)
            if high - low < threshold:
                continue
            count = np.zeros(2)
            color = np.zeros((2, 3))
            for j in range(max(0, y - reach), min(height, y + reach + 1)):
                for i in range(x - reach, x + reach + 1):
                    level = (shift[j, i % width] - low) / (high - low)
                    if 0.25 <= level <= 0.75:
                        continue
                    side = 0 if level > 0.5 else 1
                    count[side] += 1
                    for c in range(3):
                        color[side, c] += img[j, i % width, c]
            vote = 2.2 * ((shift[y, x] - low) / (high - low) - 0.45)
            if count[0] > 0 and count[1] > 0:
                to_near = to_far = 0.0
                for c in range(3):
                    to_near += (img[y, x, c] - color[0, c] / count[0]) ** 2
                    to_far += (img[y, x, c] - color[1, c] / count[1]) ** 2
                to_near, to_far = math.sqrt(to_near), math.sqrt(to_far)
                vote += 0.9 * (to_far - to_near) / (to_far + to_near + 25.0)
            out[y, x] = high if vote > 0 else low
    return out


def _latitudes(height: int) -> np.ndarray:
    return (0.5 - (np.arange(height) + 0.5) / height) * math.pi


def render_pair(image: np.ndarray, near: np.ndarray, inpaint=None, ipd_mm: float = 64.0, factor: float = 1.0,
                tear: float = 8.0, painted: np.ndarray | None = None, progress=None) -> np.ndarray:
    """Fertiges Top-Bottom-Bild: oben das unveraenderte Original, unten das rechte Auge.

    painted: im Editor bemalte Pixel. Sie behalten exakt ihre Tiefe, auch einzelne.
    """
    from .stereo import _render_eye

    h, w = image.shape[:2]
    color = image if image.dtype == np.uint8 else (image >> 8).astype(np.uint8)
    if near.shape != (h, w):
        near = cv2.resize(near, (w, h), interpolation=cv2.INTER_LINEAR)
    shift = disparity(near, w, _latitudes(h), ipd_mm, factor)
    step = tear * max(1.0, w / 8000)
    wanted = shift
    for _ in range(2):
        shift = crisp_edges(shift, color, 2, step)
    shift = cv2.dilate(cv2.medianBlur(shift, 3), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    if painted is not None:
        shift = np.where(painted, wanted, shift).astype(np.float32)
    eye, depth = np.empty_like(image), np.empty((h, w), np.float32)
    _render_eye(image, shift, eye, True, float(np.iinfo(image.dtype).max), depth, inpaint is None, step)
    level = np.where(depth < 0, -1 - depth, depth).astype(np.float32)
    if inpaint is not None:
        hole = cv2.morphologyEx((depth < 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 2), np.uint8))
        size = np.ones((5, round(w / 50) | 1), np.uint8)
        behind = cv2.erode(np.where(hole > 0, level, 1e6).astype(np.float32), size)
        ahead = level > behind + 2
        seam = cv2.dilate(hole, np.ones((1, 2 * max(1, w // 4000) + 1), np.uint8)) > 0
        fill = (seam & ~ahead) | (hole > 0)
        eye = inpaint.fill(eye, fill, (cv2.dilate(hole, size) > 0) & ahead & ~fill, progress)
    # Treppchen an Tiefenkanten ganz leicht glaetten
    cross = np.ones((3, 3), np.uint8)
    edge = (cv2.dilate(level, cross) - cv2.erode(level, cross) > step).astype(np.float32)
    weight = cv2.GaussianBlur(edge, (3, 3), 0.6)[..., None] * 0.8
    soft = cv2.GaussianBlur(eye, (3, 3), 0.75).astype(np.float32)
    return np.vstack([image, np.rint(eye * (1 - weight) + soft * weight).astype(image.dtype)])


def quick_eye(view: np.ndarray, near: np.ndarray, rows: np.ndarray, full_shape, scale: float) -> np.ndarray:
    """Schnelle Vorschau des rechten Auges fuer einen Bildschirm-Ausschnitt des Editors."""
    from .stereo import _render_eye

    h, w = full_shape
    latitude = (0.5 - np.clip(rows, 0, h) / h) * math.pi
    shift = disparity(near, w, latitude) * scale
    out = np.empty_like(view)
    # gleichmaessige Grundverschiebung abziehen, damit das Wackeln ruhig bleibt
    shift = np.maximum(shift - float(np.percentile(shift, 20)), 0).astype(np.float32)
    _render_eye(np.ascontiguousarray(view), np.ascontiguousarray(shift), out, True, 255.0)
    return out


def anaglyph(left: np.ndarray, right: np.ndarray, glasses: str) -> np.ndarray:
    """Farb-3D-Bild fuer Brillen: "rot-cyan" (rot links) oder "gruen-magenta" (gruen links). BGR rein und raus.

    Halbfarben: Das linke Auge bekommt die Helligkeit, das rechte die Farbe. Das flimmert weniger als volle Farbe.
    """
    luma = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    out = right.copy()
    if glasses == "rot-cyan":
        out[..., 2] = luma
    elif glasses == "gruen-magenta":
        out[..., 1] = luma
    else:
        raise ValueError(glasses)
    return out
