"""Surface state rules: polarisation gloss + diffuse micro-texture + IR surface temperature.

    glossy + surface <= 0 C  -> BLACK_ICE
    glossy + surface  > 0 C  -> WET (refreeze watch if close to 0 C)
    matte                   -> DRY (or FROST_RISK if cold and air is near dew point)

The IR thermometer (MLX90614 class) is +/-0.5 C, so a band around 0 C is
reported as ICE_LIKELY instead of a hard call. Cross-polar micro-texture acts
as a second physical cue confirming smooth film vs coarse/gritted pavement.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum

from .polarisation import PatchResult


class Surface(str, Enum):
    DRY = "dry"
    WET = "wet"
    BLACK_ICE = "black_ice"
    ICE_LIKELY = "ice_likely"  # glossy, surface temperature within sensor error of 0 C
    FROST_RISK = "frost_risk"  # matte but cold and near dew point
    SNOW = "snow"
    SLUSH = "slush"
    OBSTRUCTION = "obstruction"  # snowbank / parked car / blocked stop (ops desk or vision cue)
    UNKNOWN = "unknown"


# danger score 0..1 used by the priority ranking
DANGER = {
    Surface.BLACK_ICE: 1.0,
    Surface.ICE_LIKELY: 0.8,
    Surface.OBSTRUCTION: 0.75,
    Surface.SLUSH: 0.55,
    Surface.SNOW: 0.5,
    Surface.FROST_RISK: 0.4,
    Surface.WET: 0.2,
    Surface.DRY: 0.0,
    Surface.UNKNOWN: 0.1,
}


@dataclass
class Thresholds:
    gloss: float = 0.25  # patch gloss index above which the surface is a film (tune on the tiles!)
    texture_smooth: float = 0.08  # second cue: cross-polar texture below this = filled micro-texture
    ice_temp: float = -0.5  # surface <= this: confident freezing
    warm_temp: float = 0.5  # surface > this: liquid
    frost_spread: float = 1.0  # surface temp - dew point below this => frost can deposit
    min_glossy_fraction: float = 0.15  # fraction of patches that must be glossy to flag a frame


@dataclass
class Decision:
    surface: Surface
    confidence: float
    gloss: float
    surface_temp: float | None
    glossy_fraction: float
    texture: float = float("nan")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["surface"] = self.surface.value
        return d


def classify_patch(p: PatchResult, surface_temp: float | None, th: Thresholds = Thresholds(),
                   dew_point: float | None = None, use_texture: bool = True) -> tuple[Surface, float]:
    if not p.valid:
        return Surface.UNKNOWN, 0.0
    has_tex = use_texture and not math.isnan(p.texture)
    gloss_hit = p.gloss >= th.gloss
    smooth_film = has_tex and p.texture <= th.texture_smooth
    # Borderline gloss + mirror-smooth diffuse channel still resolves as a thin film
    glossy = gloss_hit or (has_tex and p.gloss >= th.gloss * 0.78 and smooth_film)

    # confidence from distance to the gloss threshold, saturating
    gconf = min(1.0, abs(p.gloss - th.gloss) / max(th.gloss, 1e-3))
    if glossy and has_tex:
        if smooth_film:
            gconf = min(1.0, gconf + 0.10)
        elif p.texture > th.texture_smooth * 2.2:
            gconf = max(0.15, gconf - 0.12)

    if surface_temp is None:
        return (Surface.WET if glossy else Surface.DRY), 0.5 * gconf
    if glossy:
        if surface_temp <= th.ice_temp:
            return Surface.BLACK_ICE, min(1.0, 0.5 + 0.5 * gconf)
        if surface_temp <= th.warm_temp:
            return Surface.ICE_LIKELY, min(1.0, 0.5 * gconf + 0.25)
        return Surface.WET, gconf
    if dew_point is not None and surface_temp <= 0 and surface_temp - dew_point < th.frost_spread:
        return Surface.FROST_RISK, 0.5
    return Surface.DRY, gconf


def classify_frame(patches: list[PatchResult], surface_temp: float | None, th: Thresholds = Thresholds(),
                   dew_point: float | None = None, use_texture: bool = True) -> Decision:
    """One decision per frame (one GPS point). Worst sufficiently-supported state wins."""
    valid = [p for p in patches if p.valid]
    if not valid:
        return Decision(Surface.UNKNOWN, 0.0, float("nan"), surface_temp, 0.0, float("nan"))
    labels = [classify_patch(p, surface_temp, th, dew_point, use_texture=use_texture) for p in valid]
    glossy_fraction = sum(s in (Surface.BLACK_ICE, Surface.ICE_LIKELY, Surface.WET) for s, _ in labels) / len(valid)
    gloss = float(sorted(p.gloss for p in valid)[int(0.75 * (len(valid) - 1))])  # 75th percentile
    tex_vals = sorted(p.texture for p in valid if not math.isnan(p.texture))
    texture = float(tex_vals[len(tex_vals) // 2]) if tex_vals else float("nan")
    for state in (Surface.BLACK_ICE, Surface.ICE_LIKELY, Surface.WET):
        hits = [c for s, c in labels if s == state]
        if hits and len(hits) / len(valid) >= th.min_glossy_fraction:
            return Decision(state, float(sum(hits) / len(hits)), gloss, surface_temp, glossy_fraction, texture)
    frost = [c for s, c in labels if s == Surface.FROST_RISK]
    if len(frost) > len(valid) / 2:
        return Decision(Surface.FROST_RISK, 0.5, gloss, surface_temp, glossy_fraction, texture)
    return Decision(Surface.DRY, float(sum(c for _, c in labels) / len(labels)), gloss, surface_temp, glossy_fraction, texture)
