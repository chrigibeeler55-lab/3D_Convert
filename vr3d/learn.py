"""Lern-Ordner: sammelt Bilder mit deinen Korrekturen, damit die Tiefen-KI spaeter daraus lernen kann."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

WIDTH = 2048        # gespeicherte Breite, reicht zum Nachtrainieren
LEAST = 0.005       # erst ab 0.5 % geaenderter Bildflaeche lohnt sich ein Beispiel


def collect(folder: Path, source: Path, image: np.ndarray, auto: np.ndarray, corrected: np.ndarray) -> bool:
    """Speichert Bild, automatische und korrigierte Tiefe. False, wenn kaum etwas korrigiert wurde."""
    changed = np.abs(corrected - auto) > 0.01
    if changed.mean() < LEAST:
        return False
    folder.mkdir(exist_ok=True)
    name = f"{source.stem}_{hashlib.sha1(str(source).encode()).hexdigest()[:8]}"
    size = (WIDTH, WIDTH // 2)
    color = (image >> 8).astype(np.uint8) if image.dtype == np.uint16 else image
    cv2.imwrite(str(folder / f"{name}.jpg"), cv2.resize(color, size, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 93])
    small = [cv2.resize(x.astype(np.float32), size, interpolation=cv2.INTER_AREA) for x in (auto, corrected)]
    np.savez_compressed(folder / f"{name}.npz", auto=small[0].astype(np.float16),
                        corrected=small[1].astype(np.float16),
                        changed=cv2.resize(changed.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
    (folder / f"{name}.json").write_text(json.dumps({"quelle": str(source), "geaendert": float(changed.mean())}))
    return True


def count(folder: Path) -> int:
    return len(list(folder.glob("*.npz"))) if folder.exists() else 0
