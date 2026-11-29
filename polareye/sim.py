"""Synthetic co-/cross-polar image generator for development without hardware.

Rendering model per pixel (D = diffuse albedo, S = polarised specular part):
    I0  = D/2 + S          (co-polar camera)
    I90 = D/2 + leak*S     (cross-polar camera)
    normal camera = I0 + I90 ~ D + S

Wet and icy tiles get a darker diffuse term (a film darkens pavement) plus a
specular term, chosen so the *normal* image has the same brightness as dry:
the three tiles look alike to an ordinary camera, as on Demo Day.
"""
from __future__ import annotations

import cv2
import numpy as np

STATES = ("dry", "wet", "ice", "gritted", "frost", "snow", "slush", "obstruction")


def pavement_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    t = rng.normal(0, 1, (h, w)).astype(np.float32)
    t = 0.6 * cv2.GaussianBlur(t, (0, 0), 1.0) + 0.4 * cv2.GaussianBlur(t, (0, 0), 4.0) * 3
    t = (t - t.mean()) / (t.std() + 1e-6)
    return t


def render_surface(state: str, h: int, w: int, rng: np.random.Generator, brightness: float = 0.5):
    tex = pavement_texture(h, w, rng)
    if state == "dry":
        D = brightness * (1 + 0.25 * tex)
        S = 0.01 * brightness * np.ones_like(D)  # rough surface: almost no preserved polarisation
    elif state in ("wet", "ice"):
        smooth = cv2.GaussianBlur(tex, (0, 0), 2.5)  # film fills micro-texture
        S = (0.45 if state == "ice" else 0.40) * brightness * (1 + 0.05 * rng.normal(0, 1, (h, w))).astype(np.float32)
        D = (brightness - S.mean()) * (1 + 0.15 * smooth)
    elif state == "gritted":
        # Cold pavement treated with coarse sand/salt grit: depolarises light & restores micro-texture
        grit = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32) > 0.68
        grit_tex = np.where(grit, 0.75 + 0.25 * tex, 0.22 * tex).astype(np.float32)
        S = 0.04 * brightness * np.ones_like(tex)
        D = (brightness - S.mean()) * (1 + 0.30 * grit_tex)
    elif state == "frost":
        # Matte white hoar frost crystals on cold pavement
        S = 0.03 * brightness * np.ones_like(tex)
        D = 0.62 * (1 + 0.20 * tex)
    elif state == "snow":  # bright, diffuse, depolarising
        D = 0.88 * (1 + 0.04 * tex)
        S = 0.005 * np.ones_like(D)
    elif state == "slush":  # mid-grey, wet and partly glossy
        S = 0.18 * np.ones_like(tex)
        D = 0.55 * (1 + 0.08 * tex)
    elif state == "obstruction":  # compacted snowbank / parked barrier encroaching on stop bay
        yy, xx = np.mgrid[0:h, 0:w]
        mound = ((yy > h * 0.40) & (xx > w * 0.14) & (xx < w * 0.86)).astype(np.float32)
        barrier = ((yy > h * 0.54) & (xx > w * 0.28) & (xx < w * 0.72)).astype(np.float32)
        asphalt = 0.34 * (1 + 0.22 * tex)
        snowbank = 0.84 * (1 + 0.08 * tex)
        obstacle = 0.16 * (1 + 0.10 * tex)
        D = np.where(barrier > 0.5, obstacle, np.where(mound > 0.5, snowbank, asphalt))
        S = 0.03 * brightness * np.ones_like(tex)
    else:
        raise ValueError(state)
    return D.astype(np.float32), S.astype(np.float32)


def render_pair(states, size=(240, 720), gain90: float = 0.9, shift_px: float = 1.5, noise: float = 0.01,
                seed: int = 0, leak: float = 0.03):
    """Render a frame with len(states) tiles side by side.

    Returns (i0_u8, i90_u8, normal_u8, boxes) where boxes are tile ROIs (x, y, w, h)."""
    rng = np.random.default_rng(seed)
    H, W = size
    n = len(states)
    tw = W // n
    D = np.zeros((H, W), np.float32)
    S = np.zeros((H, W), np.float32)
    boxes = []
    for i, st in enumerate(states):
        d, s = render_surface(st, H, tw, rng)
        D[:, i * tw:(i + 1) * tw], S[:, i * tw:(i + 1) * tw] = d, s
        m = max(8, tw // 8)  # inset ROI so grout lines / misalignment at edges don't matter
        boxes.append((i * tw + m, m, tw - 2 * m, H - 2 * m))
        D[:, i * tw:i * tw + 3] = 0.15  # grout between tiles
    i0 = D / 2 + S
    i90 = (D / 2 + leak * S) * gain90
    # small misalignment between the two cameras
    M = np.float32([[1, 0, shift_px], [0, 1, -shift_px / 2]])
    i90 = cv2.warpAffine(i90, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    i0 += rng.normal(0, noise, i0.shape).astype(np.float32)
    i90 += rng.normal(0, noise, i90.shape).astype(np.float32)
    to8 = lambda x: np.clip(x * 255, 0, 255).astype(np.uint8)
    normal = to8(D + S)
    return to8(i0), to8(i90), normal, boxes


class SimulatedWorld:
    """Ground truth for the simulated Riga bus network: patches of black ice / wet /
    snow / slush near bridges, crossings and bus stops, plus gritting & refreeze actions."""

    def __init__(self, seed: int = 1):
        self.rng = np.random.default_rng(seed)
        # (lat, lon, radius_m, state, label) — snapped onto Riga road & bridge coordinates
        self.hotspots: list[tuple] = [
            (56.945654, 24.105251, 75, "ice", "Akmens tilts — Vecrīga"),
            (56.954420, 24.125847, 70, "ice", "K. Barona — Ģertrūdes"),
            (56.944100, 24.115200, 65, "ice_near_zero", "Centrāltirgus — Prāgas"),
            (56.954783, 24.098888, 65, "ice_near_zero", "Vanšu tilts — Kronvalda bulv."),
            (56.946450, 24.116850, 55, "obstruction", "13. janvāra iela – Autoosta"),
            (56.959806, 24.129194, 70, "snow", "Brīvības — Matīsa"),
            (56.947391, 24.119384, 65, "slush", "Centrālā stacija — Origo"),
            (56.945693, 24.113909, 70, "wet_warm", "13. janvāra iela — Stockmann"),
            (56.951920, 24.113664, 75, "dry_warm", "Brīvības piemineklis"),
            (56.956841, 24.111252, 70, "dry_warm", "K. Valdemāra — Elizabetes"),
        ]

    def _raw_state_at(self, lat: float, lon: float) -> str:
        from .sensors import _haversine

        for item in self.hotspots:
            la, lo, r, st = item[0], item[1], item[2], item[3]
            if _haversine(lat, lon, la, lo) < r:
                return st
        return "dry"

    def state_at(self, lat: float, lon: float) -> str:
        raw = self._raw_state_at(lat, lon)
        if raw == "ice_near_zero":
            return "ice"
        if raw == "dry_warm":
            return "dry"
        if raw == "wet_warm":
            return "wet"
        return raw

    def surface_temp(self, state: str, lat: float | None = None, lon: float | None = None) -> float:
        raw = self._raw_state_at(lat, lon) if lat is not None and lon is not None else state
        if raw == "ice_near_zero":
            return float(0.1 + self.rng.normal(0, 0.15))
        if raw == "dry_warm":
            return float(2.3 + self.rng.normal(0, 0.20))
        if raw == "wet_warm":
            return float(2.4 + self.rng.normal(0, 0.20))
        base = {
            "ice": -2.5,
            "gritted": -2.2,
            "frost": -2.0,
            "obstruction": -1.4,
            "wet": 1.8,
            "snow": -1.5,
            "slush": 0.4,
            "dry": 1.1,
        }[state]
        return float(base + self.rng.normal(0, 0.25))

    def grit_at(self, lat: float, lon: float, radius_m: float = 120.0) -> str | None:
        from .sensors import _haversine

        for idx, item in enumerate(self.hotspots):
            la, lo, _, st = item[0], item[1], item[2], item[3]
            label = item[4] if len(item) > 4 else f"{la:.4f},{lo:.4f}"
            if _haversine(lat, lon, la, lo) <= radius_m and st in ("ice", "ice_near_zero", "frost"):
                self.hotspots[idx] = (la, lo, item[2], "gritted", label)
                return label
        return None

    def grit_next_ice(self) -> str | None:
        for idx, item in enumerate(self.hotspots):
            if item[3] in ("ice", "ice_near_zero"):
                label = item[4] if len(item) > 4 else f"{item[0]:.4f},{item[1]:.4f}"
                self.hotspots[idx] = (item[0], item[1], item[2], "gritted", label)
                return label
        return None

    def trigger_refreeze(self) -> str:
        # Turn wet / gritted bridge or street hotspots back into black ice
        changed = []
        for idx, item in enumerate(self.hotspots):
            if item[3] in ("wet", "gritted"):
                label = item[4] if len(item) > 4 else f"{item[0]:.4f},{item[1]:.4f}"
                self.hotspots[idx] = (item[0], item[1], item[2], "ice", label)
                changed.append(label)
        if not changed:
            self.hotspots.insert(0, (56.9550, 24.1155, 75, "ice", "Esplanāde — Kalpaka bulv."))
            changed.append("Esplanāde — Kalpaka bulv.")
        return ", ".join(changed)

    def snapshot(self) -> list[dict]:
        return [
            {
                "lat": item[0],
                "lon": item[1],
                "radius_m": item[2],
                "state": (
                    "ice_likely" if item[3] == "ice_near_zero" else
                    "dry" if item[3] == "dry_warm" else
                    "wet" if item[3] == "wet_warm" else
                    item[3]
                ),
                "label": item[4] if len(item) > 4 else "",
            }
            for item in self.hotspots
        ]
