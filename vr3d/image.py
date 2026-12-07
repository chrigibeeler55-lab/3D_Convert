"""Einzelbilder lesen und schreiben (auch mit Umlauten im Windows-Pfad)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .video import ConvertError

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def read_image(path: Path) -> np.ndarray:
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imdecode(np.fromfile(path, np.uint8), flags)
    if image is None or image.dtype not in (np.uint8, np.uint16):
        raise ConvertError("Das Bild ist nicht lesbar.")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    options = []
    if path.suffix == ".jpg":
        options = [cv2.IMWRITE_JPEG_QUALITY, 97,
                   cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, data = cv2.imencode(path.suffix, image, options)
    if not ok:
        raise ConvertError("Das Bild konnte nicht gespeichert werden.")
    data.tofile(path)
