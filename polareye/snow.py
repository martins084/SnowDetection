"""Snow / slush / obstruction detection from the ordinary (I0 + I90) image.

`SnowDetector` loads the team's trained model (ONNX, exported from the ML
pipeline) through OpenCV DNN when a model path is given. Without a model it
falls back to a transparent colour heuristic so the rest of the system runs.

Model contract (adjust LABELS / input size to match the exported model):
    input  : 1x3xHxW float32, RGB, 0..1
    output : 1xN class scores in LABELS order
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

LABELS = ["clear", "snow", "slush", "snowbank", "obstruction"]


class SnowDetector:
    def __init__(self, model_path: str | None = None, input_size=(224, 224), labels=LABELS):
        self.labels = labels
        self.input_size = input_size
        self.net = None
        if model_path and Path(model_path).exists():
            self.net = cv2.dnn.readNetFromONNX(model_path)

    def predict(self, bgr: np.ndarray, gloss: float | None = None) -> tuple[str, float]:
        if self.net is not None:
            blob = cv2.dnn.blobFromImage(bgr, 1 / 255.0, self.input_size, swapRB=True)
            self.net.setInput(blob)
            s = self.net.forward().ravel()
            p = np.exp(s - s.max())
            p /= p.sum()
            i = int(p.argmax())
            return self.labels[i], float(p[i])
        return heuristic(bgr, gloss)


def heuristic(bgr: np.ndarray, gloss: float | None = None) -> tuple[str, float]:
    """Snow is bright and unsaturated; slush is mid-bright, unsaturated and wet-glossy."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32) / 255
    s = hsv[..., 1].astype(np.float32) / 255
    white = ((v > 0.8) & (s < 0.15)).mean()
    # pavement (even light concrete) stays below ~0.6; slush is lighter grey
    grey_bright = ((v > 0.6) & (v <= 0.8) & (s < 0.2)).mean()
    if white > 0.5:
        return "snow", float(min(1.0, white))
    if grey_bright > 0.4 and (gloss or 0) > 0.15:
        return "slush", float(min(1.0, grey_bright))
    return "clear", float(1 - max(white, grey_bright))
