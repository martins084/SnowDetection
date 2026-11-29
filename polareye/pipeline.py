"""One frame in -> one GPS-tagged reading out. Used on the vehicle and in simulation."""
from __future__ import annotations

import json
import math
import time
import urllib.request

import cv2
import numpy as np

from . import polarisation as P
from .classify import Decision, Surface, Thresholds, classify_frame
from .snow import SnowDetector


class Pipeline:
    def __init__(self, cal: P.Calibration | None = None, th: Thresholds | None = None,
                 snow: SnowDetector | None = None, grid=(3, 4), roi=None):
        self.cal, self.th = cal or P.Calibration(), th or Thresholds()
        self.snow = snow or SnowDetector()
        self.grid, self.roi = grid, roi

    def process(self, i0: np.ndarray, i90: np.ndarray, surface_temp: float | None,
                dew_point: float | None = None) -> tuple[Decision, str, float, P.GlossMap]:
        gm = P.analyse(i0, i90, self.cal, self.grid, self.roi)
        dec = classify_frame(gm.patches, surface_temp, self.th, dew_point)
        # ordinary image for the snow/obstruction model = sum of both polarisation channels
        a = P.to_gray_float(i0)
        b = P.align(P.to_gray_float(i90), self.cal.homography, a.shape) * self.cal.gain_ratio
        normal = np.clip((a + b) * 255, 0, 255).astype(np.uint8)
        normal_bgr = i0 if i0.ndim == 3 else cv2.cvtColor(normal, cv2.COLOR_GRAY2BGR)
        scene, scene_conf = self.snow.predict(normal_bgr, dec.gloss)
        # snow / slush override "dry"/"wet" (polarisation is meaningless under a snow layer)
        if scene in ("snow", "slush") and dec.surface not in (Surface.BLACK_ICE,):
            dec = Decision(Surface(scene), scene_conf, dec.gloss, surface_temp, dec.glossy_fraction, dec.texture)
        return dec, scene, scene_conf, gm

    def reading(self, dec: Decision, scene: str, lat: float, lon: float, vehicle: str,
                speed_kmh: float = 0.0, heading: float = 0.0) -> dict:
        tex = None if math.isnan(dec.texture) else round(dec.texture, 4)
        return {
            "t": time.time(),
            "vehicle": vehicle,
            "lat": lat,
            "lon": lon,
            "speed_kmh": round(speed_kmh, 1),
            "heading": round(heading, 1),
            "surface": dec.surface.value,
            "confidence": round(dec.confidence, 3),
            "gloss": round(dec.gloss, 3) if dec.gloss == dec.gloss else None,
            "texture": tex,
            "surface_temp": round(dec.surface_temp, 2) if dec.surface_temp is not None else None,
            "scene": scene,
            "extra": {"glossy_fraction": round(dec.glossy_fraction, 3), "texture": tex},
        }


def post_readings(server: str, readings: list[dict], timeout: float = 5) -> bool:
    req = urllib.request.Request(server.rstrip("/") + "/api/readings", data=json.dumps(readings).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except OSError:
        return False


def annotate(normal_u8: np.ndarray, boxes, labels: list[tuple[str, float, float]]) -> np.ndarray:
    """Draw crisp tile boxes with high-contrast header pills, label, gloss, temperature."""
    img = cv2.cvtColor(normal_u8, cv2.COLOR_GRAY2BGR) if normal_u8.ndim == 2 else normal_u8.copy()
    colours = {
        "black_ice": (40, 40, 217),   # #D92828 crimson
        "ice_likely": (25, 145, 230), # #E69119 amber
        "wet": (180, 110, 25),        # #196EB4 fjord blue
        "dry": (75, 130, 22),         # #16824B green
        "snow": (180, 155, 125),
        "slush": (185, 115, 140),
    }
    for (x, y, w, h), (lab, gloss, temp) in zip(boxes, labels):
        col = colours.get(lab, (160, 160, 160))
        thick = 3 if lab == "black_ice" else 2
        cv2.rectangle(img, (x, y), (x + w, y + h), col, thick)
        # dark header bar inside top of tile for >=7:1 text legibility
        bar_h = min(46, h)
        overlay = img[y:y + bar_h, x:x + w].copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 25, 34), -1)
        cv2.addWeighted(overlay, 0.78, img[y:y + bar_h, x:x + w], 0.22, 0, img[y:y + bar_h, x:x + w])
        cv2.rectangle(img, (x, y), (x + w, y + 4), col, -1)
        title = lab.upper().replace("_", " ")
        cv2.putText(img, title, (x + 8, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 2, cv2.LINE_AA)
        cv2.putText(img, f"g={gloss:.2f}  {temp:+.1f}C", (x + 8, y + 39),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 206, 220), 1, cv2.LINE_AA)
    return img


def annotate_comparison(normal_u8: np.ndarray, gloss_f32: np.ndarray, boxes,
                        labels: list[tuple[str, float, float]]) -> np.ndarray:
    """Stack normal camera view above false-colour polarisation gloss map for Demo Day."""
    top = annotate(normal_u8, boxes, labels)
    bot = P.render_gloss_colormap(gloss_f32)
    for (x, y, w, h), (lab, gloss, temp) in zip(boxes, labels):
        cv2.rectangle(bot, (x, y), (x + w, y + h), (235, 242, 248), 1)
    for pane, caption in ((top, "NORMAL CAMERA (I0 + I90)"), (bot, "POLARISATION GLOSS MAP (I0 - k*I90)/(I0 + k*I90)")):
        cv2.rectangle(pane, (8, 6), (8 + len(caption) * 7 + 16, 26), (17, 25, 34), -1)
        cv2.putText(pane, caption, (16, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (238, 243, 248), 1, cv2.LINE_AA)
    gap = np.full((6, top.shape[1], 3), (24, 33, 44), dtype=np.uint8)
    return np.vstack([top, gap, bot])
