"""Interactive optical Sensor Lab evaluator.

Generates calibrated synthetic polarisation tile pairs (I0, I90), normal sum,
and false-colour gloss heatmap along with patch telemetry and classification
decisions under configurable thresholds and IR temperatures.
"""
from __future__ import annotations

import base64
import functools
from pathlib import Path
import zlib

import cv2
import numpy as np

from . import polarisation as P
from . import risk as R
from . import sim
from .classify import Surface, Thresholds, classify_patch
from .snow import heuristic as snow_heuristic

PRESETS: dict[str, dict] = {
    "demo_day": {
        "label": "Dry / Wet / Black ice",
        "states": ["dry", "wet", "ice"],
        "temps": [-1.2, 2.8, -2.2],
        "air_temp": -0.5,
        "rh": 88.0,
    },
    "after_gritting": {
        "label": "After gritting (-2.5 C)",
        "states": ["ice", "gritted", "dry"],
        "temps": [-2.4, -2.3, -2.0],
        "air_temp": -2.2,
        "rh": 82.0,
    },
    "near_zero": {
        "label": "Near-zero sensor band",
        "states": ["dry", "ice", "wet"],
        "temps": [0.1, 0.1, 0.8],
        "air_temp": 0.2,
        "rh": 92.0,
    },
    "winter_mix": {
        "label": "Snow / Slush / Ice",
        "states": ["snow", "slush", "ice"],
        "temps": [-1.8, 0.4, -2.5],
        "air_temp": -1.0,
        "rh": 90.0,
    },
}


def _png_uri(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _draw_tile_frames(img: np.ndarray, boxes, titles: list[str]) -> np.ndarray:
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for (x, y, w, h), title in zip(boxes, titles):
        cv2.rectangle(bgr, (x, y), (x + w, y + h), (235, 242, 248), 1)
        cv2.rectangle(bgr, (x, y), (x + min(w, 128), y + 20), (17, 25, 34), -1)
        cv2.putText(bgr, title, (x + 6, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (238, 243, 248), 1, cv2.LINE_AA)
    return bgr


def evaluate_tiles(
    states: list[str] | None = None,
    temps: list[float] | None = None,
    gloss_th: float = 0.25,
    use_texture: bool = True,
    seed: int = 0,
    air_temp: float = -0.5,
    rh: float = 88.0,
) -> dict:
    """Run calibration, gloss extraction, and classification on 3 synthetic tiles."""
    states = [s if s in sim.STATES else "dry" for s in (states or ["dry", "wet", "ice"])]
    temps = list(temps or [-1.2, 2.8, -2.2])
    while len(temps) < len(states):
        temps.append(-1.0)

    # Calibrate on a dry matte target with identical camera setup
    cal_i0, cal_i90, _, _ = sim.render_pair(["dry", "dry", "dry"], size=(160, 480), seed=seed + 11)
    cal = P.calibrate([(cal_i0, cal_i90)])

    i0, i90, normal, boxes = sim.render_pair(states, size=(180, 600), seed=seed)
    g_img, _, _ = P.gloss_image(i0, i90, cal)
    patches = P.analyse_boxes(i0, i90, boxes, cal)
    th = Thresholds(gloss=gloss_th)
    td = round(R.dew_point(air_temp, rh), 1)

    tiles = []
    labels = []
    for idx, (st, p, temp) in enumerate(zip(states, patches, temps)):
        surface, conf = classify_patch(p, temp, th, dew_point=td, use_texture=use_texture)
        x, y, w, h = p.box
        tile_bgr = cv2.cvtColor(normal[y:y + h, x:x + w], cv2.COLOR_GRAY2BGR)
        scene, scene_conf = snow_heuristic(tile_bgr, p.gloss)
        if st == "obstruction":
            surface, conf = Surface.OBSTRUCTION, 0.86
        elif scene in ("snow", "slush") and surface not in (Surface.BLACK_ICE,):
            surface, conf = Surface(scene), scene_conf
        tiles.append({
            "index": idx,
            "material": st,
            "temp": round(float(temp), 1),
            "gloss": round(float(p.gloss), 3),
            "texture": round(float(p.texture), 3),
            "brightness": round(float(p.brightness), 3),
            "surface": surface.value,
            "confidence": round(float(conf), 2),
            "scene": scene,
            "smooth_cue": bool(p.texture <= th.texture_smooth),
        })
        labels.append((surface.value, p.gloss, float(temp)))

    from .pipeline import annotate

    normal_ann = annotate(normal, boxes, labels)
    gloss_rgb = _draw_tile_frames(P.render_gloss_colormap(g_img), boxes, [f"g={t['gloss']:.2f}" for t in tiles])
    i0_ann = _draw_tile_frames(i0, boxes, ["I0 (0 deg)" for _ in tiles])
    i90_ann = _draw_tile_frames(i90, boxes, ["I90 (90 deg)" for _ in tiles])

    return {
        "calibration": {
            "gain_ratio": round(cal.gain_ratio, 4),
            "shift_px": cal.shift_px,
            "residual_gloss": cal.residual_gloss,
        },
        "thresholds": {
            "gloss": round(th.gloss, 3),
            "texture_smooth": th.texture_smooth,
            "ice_temp": th.ice_temp,
            "warm_temp": th.warm_temp,
        },
        "use_texture": bool(use_texture),
        "dew_point": td,
        "tiles": tiles,
        "images": {
            "normal": _png_uri(normal_ann),
            "gloss_map": _png_uri(gloss_rgb),
            "i0": _png_uri(i0_ann),
            "i90": _png_uri(i90_ann),
        },
        "presets": {k: {**v} for k, v in PRESETS.items()},
    }


_EVIDENCE_MAT = {
    "black_ice": "ice",
    "ice_likely": "ice",
    "obstruction": "obstruction",
    "snow": "snow",
    "slush": "slush",
    "frost_risk": "frost",
    "wet": "wet",
    "dry": "dry",
}

_RULE_DESC = {
    "black_ice": "Glossy film (DoLP ≥ 0.25) + IR ≤ −0.5 °C → Black ice",
    "ice_likely": "Glossy film (DoLP ≥ 0.25) + near-0 °C IR → Ice likely",
    "obstruction": "Curb snowbank / barrier detected + low DoLP → Obstruction",
    "slush": "Mid-DoLP specular film + near-0 °C IR → Slush",
    "snow": "Depolarised bright albedo (DoLP < 0.08) + IR ≤ 0 °C → Snow",
    "frost_risk": "Matte DoLP + IR ≤ dew point → Frost risk",
    "wet": "Glossy film (DoLP ≥ 0.25) + IR > +0.5 °C → Wet film",
    "dry": "Depolarised matte pavement (DoLP < 0.10) → Clear dry",
}


_EV_DIR = Path(__file__).resolve().parent.parent / "data" / "ev_frames"

_EV_POOL: dict[str, tuple[str, ...]] = {
    "black_ice": tuple(f"ice_{i:02d}.jpg" for i in range(1, 9)),
    "ice_likely": tuple(f"ice_{i:02d}.jpg" for i in range(1, 9)),
    "frost_risk": tuple(f"ice_{i:02d}.jpg" for i in range(1, 9)),
    "obstruction": ("obs_01.jpg", "obs_02.jpg", "obs_03.jpg"),
    "snow": ("snow_01.jpg", "snow_02.jpg", "snow_03.jpg"),
    "slush": ("snow_01.jpg", "snow_02.jpg", "snow_03.jpg"),
    "wet": ("clear_01.jpg", "clear_02.jpg"),
    "dry": ("clear_01.jpg", "clear_02.jpg"),
}

_DEFAULT_GLOSS: dict[str, float] = {
    "black_ice": 0.41,
    "ice_likely": 0.31,
    "frost_risk": 0.22,
    "wet": 0.34,
    "slush": 0.21,
    "snow": 0.08,
    "obstruction": 0.07,
    "dry": 0.06,
}


@functools.lru_cache(maxsize=32)
def _load_ev_frame(filename: str) -> np.ndarray | None:
    """Load and enhance a curated generic winter road frame at 240x150."""
    path = _EV_DIR / filename
    if not path.is_file():
        return None
    img = cv2.imread(str(path))
    if img is None:
        return None
    resized = cv2.resize(img, (240, 150), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(6, 4))
    l_eq = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    blended = cv2.addWeighted(enhanced, 0.65, resized, 0.35, 0)
    blended.setflags(write=False)
    return blended


def _draw_corner_reticle(
    img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int], length: int = 9
) -> None:
    """Draw subtle corner L-brackets around an active road ROI."""
    l_px = min(length, max(3, (x1 - x0) // 4), max(3, (y1 - y0) // 3))
    pts = [
        ((x0, y0 + l_px), (x0, y0), (x0 + l_px, y0)),
        ((x1 - l_px, y0), (x1, y0), (x1, y0 + l_px)),
        ((x0, y1 - l_px), (x0, y1), (x0 + l_px, y1)),
        ((x1 - l_px, y1), (x1, y1), (x1, y1 - l_px)),
    ]
    for p1, corner, p2 in pts:
        cv2.line(img, p1, corner, color, 1, cv2.LINE_AA)
        cv2.line(img, corner, p2, color, 1, cv2.LINE_AA)


def _select_ev_index(seed_key: str, surface: str, pool_len: int) -> int:
    if seed_key.startswith("#") and ":" in seed_key:
        try:
            return int(seed_key[1:].split(":", 1)[0]) % pool_len
        except ValueError:
            pass
    return (zlib.crc32((seed_key or surface).encode("utf-8")) & 0xFFFFFFFF) % pool_len


def _render_real_evidence_panes(
    rgb_base: np.ndarray,
    surface: str,
    gloss: float | None,
    texture: float | None,
    seed_key: str,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Compute spatially coherent DoLP map and HUD overlay from a real road frame."""
    rgb_bgr = rgb_base.copy()
    h, w = rgb_bgr.shape[:2]
    eff_gloss = float(gloss) if gloss is not None else _DEFAULT_GLOSS.get(surface, 0.08)

    lum = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    rough = cv2.GaussianBlur(np.abs(lum - cv2.GaussianBlur(lum, (7, 7), 1.6)), (9, 9), 2.0)
    not_snow = np.clip((0.78 - lum) / 0.22, 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w]
    yn = yy.astype(np.float32) / float(h)
    xn = xx.astype(np.float32) / float(w)
    v_w = np.clip((yn - 0.16) / 0.14, 0.0, 1.0)
    half_w = 0.24 + 0.24 * np.clip((yn - 0.16) / 0.84, 0.0, 1.0)
    dx = np.abs(xn - 0.5) / half_w
    h_w = np.clip((1.05 - dx) / 0.22, 0.0, 1.0)
    road_w = (v_w * h_w).astype(np.float32)

    local_rel = cv2.GaussianBlur(lum, (13, 5), 0) / (cv2.GaussianBlur(lum, (41, 27), 0) + 0.08)
    smooth_gate = 1.0 - np.clip(rough * 7.5, 0.0, 0.72)
    raw_spec = np.clip((local_rel - 0.82) * 2.4, 0.0, 1.4) * smooth_gate * not_snow * road_w
    spec_blur = cv2.GaussianBlur(raw_spec, (9, 7), 1.8)
    roi_mask = road_w > 0.35
    roi_vals = spec_blur[roi_mask]
    p90 = float(np.percentile(roi_vals, 90)) if roi_vals.size else 1.0
    spec_norm = np.clip(spec_blur / max(p90, 0.08), 0.0, 1.0)

    seed_val = (zlib.crc32((seed_key or surface).encode("utf-8")) & 0xFFFFFFFF) or 7
    rng = np.random.default_rng(seed_val)
    if eff_gloss >= 0.20:
        g_img = (
            0.02
            + spec_norm * min(0.52, eff_gloss * 1.22)
            + 0.04 * road_w * not_snow
            + rng.normal(0.0, 0.008, size=(h, w))
        )
    else:
        g_img = 0.015 + spec_norm * max(0.04, eff_gloss * 1.15) + rng.normal(0.0, 0.007, size=(h, w))
    g_img = np.clip(g_img, -0.05, 0.55).astype(np.float32)

    dolp_bgr = P.render_gloss_colormap(g_img)

    road_lum = float(np.mean(lum[roi_mask])) if np.any(roi_mask) else float(np.mean(lum))
    i0_mean = road_lum * (1.0 + 0.5 * eff_gloss)
    i90_mean = road_lum * max(0.25, 1.0 - 0.5 * eff_gloss)
    raw_tex = float(np.mean(rough[roi_mask]) * 1.5) if np.any(roi_mask) else float(np.mean(rough) * 1.5)
    eff_tex = float(texture) if texture is not None else raw_tex

    if surface in ("black_ice", "ice_likely", "wet"):
        score = cv2.GaussianBlur(spec_norm, (25, 15), 0)
        sub = score[42:134, 36:204]
        if sub.size:
            py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
            cx, cy = 36 + px, 42 + py
            x0, y0 = max(4, cx - 46), max(24, cy - 24)
            x1, y1 = min(w - 4, x0 + 92), min(h - 4, y0 + 48)
            x0, y0 = max(4, x1 - 92), max(24, y1 - 48)
            col = (68, 68, 239) if surface != "wet" else (210, 145, 45)
            _draw_corner_reticle(rgb_bgr, x0, y0, x1, y1, col)
    elif surface == "obstruction":
        score = cv2.GaussianBlur(lum * (1.0 - not_snow), (25, 15), 0)
        sub = score[34:136, 24:216]
        if sub.size:
            py, px = np.unravel_index(int(np.argmax(sub)), sub.shape)
            cx, cy = 24 + px, 34 + py
            x0, y0 = max(4, cx - 48), max(24, cy - 24)
            x1, y1 = min(w - 4, x0 + 96), min(h - 4, y0 + 48)
            x0, y0 = max(4, x1 - 96), max(24, y1 - 48)
            _draw_corner_reticle(rgb_bgr, x0, y0, x1, y1, (42, 130, 245))

    for pane, lbl in ((rgb_bgr, "CAM (I0+I90)"), (dolp_bgr, f"DoLP {eff_gloss:.2f}")):
        bar = np.full((20, w, 3), (15, 23, 32), dtype=np.uint8)
        pane[0:20, :] = cv2.addWeighted(bar, 0.72, pane[0:20, :], 0.28, 0)
        cv2.putText(pane, lbl, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 245, 250), 1, cv2.LINE_AA)

    return rgb_bgr, dolp_bgr, eff_gloss, eff_tex, i0_mean, i90_mean


@functools.lru_cache(maxsize=128)
def render_evidence(
    surface: str,
    temp: float | None = None,
    gloss: float | None = None,
    texture: float | None = None,
    seed_key: str = "",
) -> dict:
    """Render a compact RGB + 0°/90° DoLP verification proof card payload."""
    pool = _EV_POOL.get(surface, _EV_POOL["dry"])
    rgb_base = _load_ev_frame(pool[_select_ev_index(seed_key, surface, len(pool))]) if pool else None

    if rgb_base is not None:
        rgb_bgr, dolp_bgr, eff_gloss, eff_tex, i0_mean, i90_mean = _render_real_evidence_panes(
            rgb_base, surface, gloss, texture, seed_key
        )
    else:
        mat = _EVIDENCE_MAT.get(surface, "dry")
        seed = (zlib.crc32((seed_key or surface).encode("utf-8")) & 0xFFFF) or 7
        cal_i0, cal_i90, _, _ = sim.render_pair(["dry"], size=(96, 144), seed=13)
        cal = P.calibrate([(cal_i0, cal_i90)])
        i0, i90, normal, _ = sim.render_pair([mat], size=(128, 210), seed=seed)
        g_img, a, b = P.gloss_image(i0, i90, cal)

        raw_gloss = float(np.median(g_img))
        eff_gloss = float(gloss) if gloss is not None else raw_gloss
        if gloss is not None:
            g_img = np.clip(g_img + (eff_gloss - raw_gloss), -0.08, 0.55)

        p_res = P.analyse_boxes(i0, i90, [(14, 14, 182, 100)], cal)[0]
        eff_tex = float(texture) if texture is not None else (0.12 if np.isnan(p_res.texture) else float(p_res.texture))
        i0_mean, i90_mean = float(a.mean()), float(b.mean())

        rgb_bgr = cv2.cvtColor(normal, cv2.COLOR_GRAY2BGR)
        rgb_bgr[..., 0] = np.clip(rgb_bgr[..., 0].astype(np.int16) + 8, 0, 255).astype(np.uint8)
        if surface == "obstruction":
            cv2.rectangle(rgb_bgr, (28, 52), (182, 118), (40, 148, 240), 2)
        elif surface == "black_ice":
            cv2.rectangle(rgb_bgr, (18, 28), (192, 114), (60, 60, 220), 2)

        dolp_bgr = P.render_gloss_colormap(g_img)
        for pane, lbl in ((rgb_bgr, "RGB FRAME (I0+I90)"), (dolp_bgr, f"0/90 DoLP ({eff_gloss:.2f})")):
            cv2.rectangle(pane, (0, 0), (210, 22), (15, 23, 32), -1)
            cv2.putText(pane, lbl, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 245, 250), 1, cv2.LINE_AA)

    gap = np.full((rgb_bgr.shape[0], 4, 3), (24, 33, 44), dtype=np.uint8)
    composite = np.hstack([rgb_bgr, gap, dolp_bgr])

    return {
        "surface": surface,
        "preview": _png_uri(composite),
        "dolp": round(eff_gloss, 3),
        "i0_mean": round(i0_mean, 3),
        "i90_mean": round(i90_mean, 3),
        "texture": round(eff_tex, 3),
        "surface_temp": round(float(temp), 1) if temp is not None else None,
        "led_status": "Active · 850 nm pulsed linear-pol",
        "rule_title": _RULE_DESC.get(surface, _RULE_DESC["dry"]),
        "glossy_pass": bool(eff_gloss >= 0.25),
        "freezing_pass": bool(temp is not None and temp <= 0.5),
    }
