"""Verdeckte Stellen in Einzelbildern glaubwuerdig ergaenzen (LaMa, Apache-2.0)."""
from __future__ import annotations

import hashlib
import urllib.request
import warnings
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt"
MODEL_HASH = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"
MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "big-lama.pt"
TILE, STEP = 768, 512


class Inpainter:
    def __init__(self, device: str):
        import torch

        if not MODEL_FILE.exists():
            print("Lade Bild-Ergaenzung (einmalig, 200 MB) ...", flush=True)
            MODEL_FILE.parent.mkdir(exist_ok=True)
            partial = MODEL_FILE.with_suffix(".part")
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response, open(partial, "wb") as file:
                while block := response.read(1 << 20):
                    file.write(block)
            partial.replace(MODEL_FILE)
        if hashlib.sha256(MODEL_FILE.read_bytes()).hexdigest() != MODEL_HASH:
            MODEL_FILE.unlink()
            raise RuntimeError("Der Download der Bild-Ergaenzung ist beschaedigt, bitte nochmals starten.")
        self.torch = torch
        self.device = "cuda" if device == "cuda" else "cpu"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = torch.jit.load(str(MODEL_FILE), map_location=self.device).eval()

    def _run(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        try:
            return self._forward(rgb, mask)
        except self.torch.cuda.OutOfMemoryError:  # kleine Grafikkarte: langsamer auf dem Prozessor weiter
            print("Hinweis: Grafikspeicher knapp, die Bild-Ergaenzung laeuft auf dem Prozessor.", flush=True)
            self.device, self.model = "cpu", self.model.to("cpu")
            self.torch.cuda.empty_cache()
            return self._forward(rgb, mask)

    def _forward(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(rgb.copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        m = torch.from_numpy(mask.astype(np.float32)).to(self.device)[None, None]
        with torch.inference_mode():
            y = self.model(x, m)[0].permute(1, 2, 0).float().cpu().numpy()
        return np.clip(y * 255, 0, 255)

    def fill(self, img: np.ndarray, hole: np.ndarray, hide: np.ndarray | None = None,
             progress=None) -> np.ndarray:
        """Ergaenzt hole. hide: Vordergrund, der dafuer nicht als Vorlage dienen darf."""
        h, w = hole.shape
        top = float(np.iinfo(img.dtype).max)
        mask = hole if hide is None else hole | hide
        out, total = np.zeros((h, w, 3), np.float32), np.full((h, w), 1e-6, np.float32)
        ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).clip(0, 128) / 128
        weight = np.outer(ramp, ramp).astype(np.float32) ** 2
        for y in range(0, max(1, h - STEP // 2), STEP):
            if progress:
                progress(y, h)
            rows = np.arange(y, y + TILE) - (TILE - STEP) // 2
            inside = (rows >= 0) & (rows < h)
            rows = np.clip(rows, 0, h - 1)
            for x in range(0, w, STEP):
                cols = (np.arange(x, x + TILE) - (TILE - STEP) // 2) % w
                if not hole[rows[inside]][:, cols].any():
                    continue
                part = np.ascontiguousarray(img[rows][:, cols][..., ::-1]).astype(np.float32) / top * 255
                new = self._run(part, mask[rows][:, cols])[..., ::-1]
                grid = np.ix_(rows[inside], cols)
                out[grid] += new[inside] * weight[inside][..., None]
                total[grid] += weight[inside]
        result = img.copy()
        result[hole] = np.rint(out[hole] / total[hole][:, None] / 255 * top).astype(img.dtype)
        return result


def behind_edges(depth: np.ndarray):
    """Aus der Tiefe eines Auges: aufgedeckte Luecken und der Vordergrund direkt daneben."""
    gap = (depth < 0).astype(np.uint8)
    hole = cv2.morphologyEx(gap, cv2.MORPH_OPEN, np.ones((1, 3), np.uint8))
    level = np.where(gap > 0, -1 - depth, depth).astype(np.float32)
    reach = max(9, depth.shape[1] // 20) | 1
    around = cv2.dilate(hole, np.ones((5, reach), np.uint8))
    behind = cv2.erode(np.where(hole > 0, level, 1e6).astype(np.float32), np.ones((5, reach), np.uint8))
    # Am Rand der Luecke kleben oft ein paar Pixel des Vordergrunds: mit ersetzen
    seam = cv2.dilate(hole, np.ones((1, 2 * max(1, depth.shape[1] // 4000) + 1), np.uint8)) > 0
    ahead = level > behind + 1.0
    hole = (hole > 0) | (seam & ~ahead)
    return hole, (around > 0) & ~hole & ahead
