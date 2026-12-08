"""Depth Anything 3 Mono-Large (ByteDance, Apache-2.0) ueber ONNX Runtime.

Liefert direkt die Tiefe, aber ohne festen Massstab. Sehr feine Kanten: einzelne Blaetter, Kabel, Stuhlbeine.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = "https://github.com/Orion-jada/RapidRAW/releases/download/depth3-v1/da3_mono_large_756x504.onnx"
MODEL_HASH = "eebb44105382fcc2118de9e03ab22fcdbfee549cdf332d56231d2c3160ddcdab"
MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "da3_mono_large_756x504.onnx"
WIDTH, HEIGHT = 756, 504


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


class FineDepth:
    def __init__(self):
        import onnxruntime

        if not MODEL_FILE.exists():
            print("Lade feines Tiefenmodell (einmalig, 670 MB) ...", flush=True)
            MODEL_FILE.parent.mkdir(exist_ok=True)
            partial = MODEL_FILE.with_suffix(".part")
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response, open(partial, "wb") as file:
                while block := response.read(1 << 20):
                    file.write(block)
            if file_hash(partial) != MODEL_HASH:
                partial.unlink()
                raise RuntimeError("Der Download des Tiefenmodells ist beschaedigt, bitte nochmals starten.")
            partial.replace(MODEL_FILE)
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        usable = onnxruntime.get_available_providers()
        wanted = [name for name in ("CUDAExecutionProvider", "DmlExecutionProvider") if name in usable]
        if "DmlExecutionProvider" in wanted:  # Vorgabe von DirectML
            options.enable_mem_pattern = False
            options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        self.session = None
        if wanted:
            try:
                session = onnxruntime.InferenceSession(str(MODEL_FILE), options, providers=wanted + ["CPUExecutionProvider"])
                self.session, probe = session, np.zeros((1, 3, HEIGHT, WIDTH), np.float32)
                if not np.isfinite(session.run(["depth"], {"image": probe})[0]).all():
                    raise RuntimeError("ungueltige Werte")
            except Exception as error:
                print(f"Hinweis: Das feine Tiefenmodell laeuft auf dem Prozessor ({error})", flush=True)
                self.session = None
        if self.session is None:
            self.session = onnxruntime.InferenceSession(str(MODEL_FILE), providers=["CPUExecutionProvider"])

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        x = (bgr[..., ::-1] / np.float32(255) - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        depth = self.session.run(["depth"], {"image": x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        if not np.isfinite(depth).all():
            raise RuntimeError("Das feine Tiefenmodell lieferte ungueltige Werte.")
        return depth
