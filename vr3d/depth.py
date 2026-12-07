"""KI-Tiefenschaetzung, nahtloser 360-Grad-Uebergang und zeitliche Glaettung.

Nur hier wird verkleinert, und zwar ausschliesslich eine temporaere Kopie.
Ergebnis: relative Naehe je Pixel, 0.0 = weit weg, 1.0 = ganz nah.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

PATCH = 14  # Depth Anything arbeitet in 14x14-Pixel-Kacheln


def wrap_pad(img: np.ndarray, pad: int) -> np.ndarray:
    """Haengt den linken Bildrand rechts an und umgekehrt."""
    return cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_WRAP)


def unwrap_blend(padded: np.ndarray, pad: int) -> np.ndarray:
    """Schneidet das Padding weg und blendet die Ueberlappung dabei ein.

    Reines Wegschneiden reicht nicht: Die KI bewertet denselben Bildinhalt am
    linken und rechten Rand leicht verschieden, es bliebe eine Stufe. Deshalb
    werden beide Schaetzungen zur Naht hin zu je 50 % gemischt.
    """
    core = padded[:, pad:-pad].copy()
    left_copy = padded[:, :pad]     # gleicher Inhalt wie der rechte Rand
    right_copy = padded[:, -pad:]   # gleicher Inhalt wie der linke Rand
    w = np.linspace(0.5, 1.0, pad, dtype=np.float32)[None, :]
    core[:, :pad] = core[:, :pad] * w + right_copy * (1 - w)
    w = w[:, ::-1]
    core[:, -pad:] = core[:, -pad:] * w + left_copy * (1 - w)
    return core


class DepthModel:
    """Depth Anything V2 ueber HuggingFace transformers."""

    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = AutoModelForDepthEstimation.from_pretrained(name)
        self.model = model.to(self.device, self.dtype).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255
        x = ((x - self.mean) / self.std)[None].to(self.dtype)
        with torch.inference_mode():
            depth = self.model(pixel_values=x).predicted_depth[0]
        return depth.float().cpu().numpy()


class DepthEstimator:
    """Frame rein, stabile und nahtlose (kleine) Tiefenkarte raus."""

    def __init__(self, model, width: int, pad_fraction: float, smoothing: float):
        self.model = model
        self.width = max(PATCH * 8, round(width / PATCH) * PATCH)
        self.height = max(PATCH * 4, round(width / 2 / PATCH) * PATCH)
        self.pad = max(1, math.ceil(self.width * pad_fraction / PATCH)) * PATCH
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.reset()

    def reset(self) -> None:
        self.range = self.prev_depth = self.prev_gray = None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if small.dtype == np.uint16:
            small = (small >> 8).astype(np.uint8)

        raw = np.asarray(self.model(wrap_pad(small, self.pad)), np.float32)
        if not np.isfinite(raw).all():
            raise RuntimeError("Das Tiefenmodell lieferte ungueltige Werte (NaN).")
        depth = unwrap_blend(raw, self.pad)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None and self._is_cut(gray):
            self.reset()
        depth = self._normalize(depth)
        if self.smoothing > 0 and self.prev_depth is not None:
            depth = self._smooth(depth, gray)
        self.prev_depth, self.prev_gray = depth, gray
        return depth

    def _is_cut(self, gray: np.ndarray) -> bool:
        """Szenenschnitt? Dann darf nicht mit dem alten Bild gemischt werden."""
        a = cv2.calcHist([gray], [0], None, [64], [0, 256])
        b = cv2.calcHist([self.prev_gray], [0], None, [64], [0, 256])
        return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA) > 0.35

    def _normalize(self, depth: np.ndarray) -> np.ndarray:
        """Bringt die relative KI-Tiefe auf 0..1, ohne Spruenge zwischen Frames."""
        now = np.percentile(depth, (2, 99))
        self.range = now if self.range is None else 0.5 * self.range + 0.5 * now
        low, high = self.range
        if high - low < 1e-6:
            return np.zeros_like(depth)
        return np.clip((depth - low) / (high - low), 0, 1).astype(np.float32)

    def _smooth(self, depth: np.ndarray, gray: np.ndarray) -> np.ndarray:
        """Mischt mit der vorherigen Tiefe, die vorher per Optical Flow
        an die neue Position der Objekte verschoben wird (kein Nachziehen)."""
        h, w = gray.shape
        pad = self.pad
        now, before = wrap_pad(gray, pad), wrap_pad(self.prev_gray, pad)
        flow = self.flow.calc(now, before, None)
        ys, xs = np.mgrid[0:h, 0:w + 2 * pad].astype(np.float32)
        map_x, map_y = xs + flow[..., 0], ys + flow[..., 1]

        def warp(img):
            out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return out[:, pad:-pad]

        old_depth = warp(wrap_pad(self.prev_depth, pad))
        error = cv2.blur(cv2.absdiff(warp(before), gray).astype(np.float32), (5, 5))
        # Wo der Flow nicht passt (Fehler > ~20 Graustufen), zaehlt nur das neue Bild.
        trust = self.smoothing * np.clip(1.0 - error / 20.0, 0, 1)
        return depth * (1 - trust) + old_depth * trust
