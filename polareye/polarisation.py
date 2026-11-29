"""Polarisation gloss analysis.

Physics: the sensor has two cameras behind linear polarisers at 0 deg (co-polar,
parallel to the polarised LED / dominant specular plane) and 90 deg (cross-polar).

* Rough, dry pavement scatters light many times and depolarises it, so the
  co-polar and cross-polar images are almost equally bright.
* A smooth film of water or ice reflects specularly and keeps the polarisation,
  so the co-polar image is much brighter than the cross-polar one.

Per patch we compute a degree-of-linear-polarisation style index

    gloss = (I0 - k * I90) / (I0 + k * I90)

where k is the gain ratio between the two cameras found by calibrating on a dry,
matte surface (gloss should then be ~0). A second cue is texture: a film fills
the pavement micro-texture, so the cross-polar (diffuse) image gets smoother.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

EPS = 1e-6


@dataclass
class Calibration:
    """Camera-pair calibration, saved to JSON between runs."""

    gain_ratio: float = 1.0  # k: multiply I90 by this so dry matte gives gloss ~ 0
    homography: list | None = None  # 3x3 warping the 90 deg image onto the 0 deg one
    dark_level: float = 0.0  # sensor black level, subtracted from both
    residual_gloss: float = 0.0  # median residual gloss on dry calibration target
    shift_px: float = 0.0  # estimated optical misalignment (pixels)

    def to_dict(self) -> dict:
        return {
            "gain_ratio": self.gain_ratio,
            "homography": self.homography,
            "dark_level": self.dark_level,
            "residual_gloss": self.residual_gloss,
            "shift_px": self.shift_px,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls(
            d.get("gain_ratio", 1.0),
            d.get("homography"),
            d.get("dark_level", 0.0),
            d.get("residual_gloss", 0.0),
            d.get("shift_px", 0.0),
        )


@dataclass
class PatchResult:
    row: int
    col: int
    box: tuple[int, int, int, int]  # x, y, w, h in pixels
    gloss: float  # polarisation gloss index, ~0 matte, -> 1 mirror-like
    texture: float  # normalised local contrast of the cross-polar image
    brightness: float  # mean of I0 + I90 (what a normal camera would see)
    valid: bool  # False if under/over exposed


@dataclass
class GlossMap:
    patches: list[PatchResult] = field(default_factory=list)
    grid: tuple[int, int] = (0, 0)
    gloss_image: np.ndarray | None = None  # per-pixel gloss, float32

    def as_array(self) -> np.ndarray:
        rows, cols = self.grid
        a = np.full((rows, cols), np.nan, np.float32)
        for p in self.patches:
            if p.valid:
                a[p.row, p.col] = p.gloss
        return a


def to_gray_float(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float32)
    if img.max() > 1.5:  # 8/16 bit input
        img /= 65535.0 if img.max() > 255 else 255.0
    return img


def estimate_homography(i0: np.ndarray, i90: np.ndarray, iterations: int = 200) -> np.ndarray:
    """Align the 90 deg camera onto the 0 deg camera with ECC (intensity-based,
    robust to the brightness difference between the two polarisation channels)."""
    a = cv2.GaussianBlur(to_gray_float(i0), (5, 5), 0)
    b = cv2.GaussianBlur(to_gray_float(i90), (5, 5), 0)
    warp = np.eye(3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-5)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
    except cv2.error:
        warp = np.eye(3, dtype=np.float32)
    return warp


def align(i90: np.ndarray, homography: np.ndarray | list | None, shape: tuple[int, int]) -> np.ndarray:
    if homography is None:
        return i90
    h = np.asarray(homography, np.float32)
    return cv2.warpPerspective(i90, h, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def calibrate(dry_pairs: list[tuple[np.ndarray, np.ndarray]], estimate_alignment: bool = True) -> Calibration:
    """Calibrate on image pairs of a dry, matte surface (e.g. dry paving tile)."""
    if not dry_pairs:
        raise ValueError("need at least one dry image pair")
    h_mat = estimate_homography(*dry_pairs[0]) if estimate_alignment else None
    h = h_mat.tolist() if h_mat is not None else None
    shift_px = float(np.hypot(h_mat[0, 2], h_mat[1, 2])) if h_mat is not None else 0.0
    ratios = []
    for i0, i90 in dry_pairs:
        a = to_gray_float(i0)
        b = align(to_gray_float(i90), h, a.shape)
        m = (a > 0.02) & (a < 0.98) & (b > 0.02) & (b < 0.98)
        if m.sum() > 100:
            ratios.append(float(np.median(a[m]) / max(np.median(b[m]), EPS)))
    if not ratios:
        raise ValueError("dry calibration images are under/over exposed")
    k = float(np.median(ratios))
    residuals = []
    for i0, i90 in dry_pairs:
        a = to_gray_float(i0)
        b = align(to_gray_float(i90), h, a.shape) * k
        m = (a > 0.02) & (a < 0.98) & (b > 0.02) & (b < 0.98)
        if m.sum() > 100:
            g = (a - b) / (a + b + EPS)
            residuals.append(float(np.median(g[m])))
    res_gloss = float(np.median(residuals)) if residuals else 0.0
    return Calibration(gain_ratio=k, homography=h, residual_gloss=round(res_gloss, 4), shift_px=round(shift_px, 2))


def gloss_image(i0: np.ndarray, i90: np.ndarray, cal: Calibration | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gloss per pixel, aligned/gain-corrected I0, I90)."""
    cal = cal or Calibration()
    a = np.clip(to_gray_float(i0) - cal.dark_level, 0, None)
    b = align(to_gray_float(i90), cal.homography, a.shape)
    b = np.clip(b - cal.dark_level, 0, None) * cal.gain_ratio
    g = (a - b) / (a + b + EPS)
    return g.astype(np.float32), a, b


def render_gloss_colormap(g: np.ndarray) -> np.ndarray:
    """Map per-pixel float32 gloss [-0.08..0.55] into a crisp BGR uint8 false-colour map.

    Palette stops (BGR):
      <= 0.08 : #142334 (cool slate matte)
         0.18 : #1B6CA8 (fjord blue transition)
         0.25 : #E69B19 (amber gloss threshold)
      >= 0.38 : #D92D20 (crimson specular film)
    """
    stops = np.array([-0.08, 0.08, 0.18, 0.25, 0.38, 0.55], dtype=np.float32)
    bgr_stops = np.array([
        [0x34, 0x23, 0x14],  # #142334
        [0x34, 0x23, 0x14],  # #142334
        [0xA8, 0x6C, 0x1B],  # #1B6CA8
        [0x19, 0x9B, 0xE6],  # #E69B19
        [0x20, 0x2D, 0xD9],  # #D92D20
        [0x20, 0x2D, 0xD9],  # #D92D20
    ], dtype=np.float32)
    g_clean = np.nan_to_num(g, nan=-0.08)
    out = np.empty((*g.shape, 3), dtype=np.uint8)
    for ch in range(3):
        out[..., ch] = np.clip(np.interp(g_clean, stops, bgr_stops[:, ch]), 0, 255).astype(np.uint8)
    return out


def analyse(i0: np.ndarray, i90: np.ndarray, cal: Calibration | None = None, grid: tuple[int, int] = (4, 6),
            roi: tuple[int, int, int, int] | None = None) -> GlossMap:
    """Split the (optional) region of interest into a grid of patches and
    compute gloss / texture per patch."""
    g, a, b = gloss_image(i0, i90, cal)
    H, W = g.shape
    x0, y0, w, h = roi or (0, 0, W, H)
    rows, cols = grid
    out = GlossMap(grid=grid, gloss_image=g)
    for r in range(rows):
        for c in range(cols):
            px, py = x0 + c * w // cols, y0 + r * h // rows
            pw, ph = w // cols, h // rows
            out.patches.append(_patch(g, a, b, r, c, (px, py, pw, ph)))
    return out


def analyse_boxes(i0: np.ndarray, i90: np.ndarray, boxes: list[tuple[int, int, int, int]],
                  cal: Calibration | None = None) -> list[PatchResult]:
    """Analyse explicit boxes (used for the 3-tile demo)."""
    g, a, b = gloss_image(i0, i90, cal)
    return [_patch(g, a, b, 0, i, box) for i, box in enumerate(boxes)]


def _patch(g, a, b, r, c, box) -> PatchResult:
    x, y, w, h = box
    pa, pb, pg = a[y:y + h, x:x + w], b[y:y + h, x:x + w], g[y:y + h, x:x + w]
    ok = (pa > 0.01) & (pa < 0.99) & (pb > 0.002)
    valid = ok.mean() > 0.6
    if not valid:
        return PatchResult(r, c, box, float("nan"), float("nan"), float(np.mean(pa + pb)), False)
    gloss = float(np.median(pg[ok]))
    # texture: high-pass energy relative to mean, on the diffuse (cross-polar) channel
    hp = pb - cv2.GaussianBlur(pb, (0, 0), 3)
    texture = float(np.std(hp[ok]) / (np.mean(pb[ok]) + EPS))
    return PatchResult(r, c, box, gloss, texture, float(np.mean(pa + pb)), True)
