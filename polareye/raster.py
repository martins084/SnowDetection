"""Vectorised OpenStreetMap street-masked micro-grid risk scoring engine."""
from __future__ import annotations

import base64
import json
import threading
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

DRIVER_REFREEZE = 1
DRIVER_FROST = 2
DRIVER_FREEZING_RAIN = 4
DRIVER_BRIDGE = 8
DRIVER_SHADE = 16
DRIVER_WATER = 32
DRIVER_LIVE_ICE = 64

_CACHE_LOCK = threading.Lock()
_CACHED_RASTER: StreetRaster | None = None
_CACHED_PATH: Path | None = None


class StreetRaster:
    """Loads prebuilt 45m OSM street cells and evaluates 24h microclimate freeze risk."""

    def __init__(self, path: str | Path | None = None):
        p = Path(path) if path else DATA / "street_raster.json"
        self.path = p
        self.payload = json.loads(p.read_text(encoding="utf-8"))
        self.cell_m = float(self.payload["cell_m"])
        self.lat0 = float(self.payload["lat0"])
        self.lon0 = float(self.payload["lon0"])
        self.dlat = float(self.payload["dlat"])
        self.dlon = float(self.payload["dlon"])
        self.districts: list[str] = list(self.payload["districts"])
        self.streets: list[str] = list(self.payload["streets"])
        raw = self.payload["cells"]
        self.n_cells = len(raw)

        if self.n_cells == 0:
            self.gx = np.zeros(0, dtype=np.int32)
            self.gy = np.zeros(0, dtype=np.int32)
            self.lat = np.zeros(0, dtype=np.float32)
            self.lon = np.zeros(0, dtype=np.float32)
            self.cls = np.zeros(0, dtype=np.float32)
            self.bridge = np.zeros(0, dtype=np.float32)
            self.transit = np.zeros(0, dtype=np.float32)
            self.shade = np.zeros(0, dtype=np.float32)
            self.water = np.zeros(0, dtype=np.float32)
            self.d0 = self.d1 = self.d2 = np.zeros(0, dtype=np.int32)
            self.w0 = self.w1 = self.w2 = np.zeros(0, dtype=np.float32)
            self._cell_by_xy: dict[tuple[int, int], int] = {}
            return

        arr = np.asarray(raw, dtype=np.int32)
        self.gx = arr[:, 0]
        self.gy = arr[:, 1]
        self.lat = (self.lat0 + (self.gy + 0.5) * self.dlat).astype(np.float32)
        self.lon = (self.lon0 + (self.gx + 0.5) * self.dlon).astype(np.float32)
        self.cls = arr[:, 2].astype(np.float32)
        flags = arr[:, 3]
        self.bridge = ((flags & 1) != 0).astype(np.float32)
        self.transit = ((flags & 2) != 0).astype(np.float32)
        self.shade = arr[:, 4].astype(np.float32)
        self.water = arr[:, 5].astype(np.float32)
        self.d0 = arr[:, 7]
        self.w0 = (arr[:, 8].astype(np.float32) / 100.0)
        self.d1 = arr[:, 9]
        self.w1 = (arr[:, 10].astype(np.float32) / 100.0)
        self.d2 = arr[:, 11]
        self.w2 = np.maximum(0.0, 1.0 - self.w0 - self.w1)
        self._cell_by_xy = {(int(x), int(y)): idx for idx, (x, y) in enumerate(zip(self.gx, self.gy))}

        # Precompute static exposure + street-importance score and driver bits
        self._static_score = (
            0.12 * self.bridge
            + 0.09 * (self.shade / 10.0)
            + 0.06 * (self.water / 10.0)
            + 0.06 * (self.cls >= 3.0)
            + 0.04 * self.transit
            + 0.03 * (self.cls == 1.0)
        ).astype(np.float32)
        self._static_bits = np.zeros(self.n_cells, dtype=np.uint8)
        self._static_bits[self.bridge > 0.5] |= DRIVER_BRIDGE
        self._static_bits[self.shade >= 5.0] |= DRIVER_SHADE
        self._static_bits[self.water >= 5.0] |= DRIVER_WATER

    def grid_payload(self) -> dict:
        return self.payload

    def _idw(self, mat_d_h: np.ndarray) -> np.ndarray:
        return (
            self.w0[:, None] * mat_d_h[self.d0]
            + self.w1[:, None] * mat_d_h[self.d1]
            + self.w2[:, None] * mat_d_h[self.d2]
        )

    def score_24h(self, risk_payload: dict, live_cells: list[dict] | None = None) -> dict:
        sites = risk_payload.get("sites") or []
        by_id = {s["id"]: s for s in sites if s.get("hours")}
        fallback_hours = risk_payload.get("weather") or (sites[0]["hours"] if sites else [])
        n_hours = len(fallback_hours)
        if n_hours == 0 or self.n_cells == 0:
            return {
                "mode": risk_payload.get("mode", "live"),
                "source": risk_payload.get("source", "demo"),
                "period_label": risk_payload.get("period_label", "Live 24h"),
                "hours": [],
                "n_cells": self.n_cells,
                "n_hours": 0,
                "risk_b64": "",
                "temp_b64": "",
                "reason_b64": "",
                "summary": {"peak_risk": 0, "critical_cells_now": 0, "bridge_critical_now": 0, "cell_m": self.cell_m},
            }

        n_dist = len(self.districts)
        t_air_d = np.zeros((n_dist, n_hours), dtype=np.float32)
        rh_d = np.zeros((n_dist, n_hours), dtype=np.float32)
        precip_d = np.zeros((n_dist, n_hours), dtype=np.float32)
        cloud_d = np.zeros((n_dist, n_hours), dtype=np.float32)
        soil_d = np.zeros((n_dist, n_hours), dtype=np.float32)
        has_soil_d = np.zeros((n_dist, n_hours), dtype=np.float32)

        hour_meta = [{"time": h.get("time", f"+{i}h"), "hour": int(h.get("hour", i % 24))} for i, h in enumerate(fallback_hours)]
        hr_vec = np.array([m["hour"] for m in hour_meta], dtype=np.float32)[None, :]

        for d_idx, did in enumerate(self.districts):
            hrs = by_id[did]["hours"] if did in by_id else fallback_hours
            for h_idx in range(n_hours):
                row = hrs[h_idx] if h_idx < len(hrs) else fallback_hours[h_idx]
                t_air_d[d_idx, h_idx] = float(row.get("t_air", 0.0))
                rh_d[d_idx, h_idx] = float(row.get("rh", 85.0))
                precip_d[d_idx, h_idx] = float(row.get("precip", 0.0))
                cloud_d[d_idx, h_idx] = float(row.get("cloud", 50.0))
                st0 = row.get("soil_t0")
                if st0 is not None:
                    soil_d[d_idx, h_idx] = float(st0)
                    has_soil_d[d_idx, h_idx] = 1.0

        t_air = self._idw(t_air_d)
        rh = self._idw(rh_d)
        precip = self._idw(precip_d)
        cloud = self._idw(cloud_d)
        soil_t0 = self._idw(soil_d)
        soil_w = self._idw(has_soil_d)

        is_night = (hr_vec < 8.0) | (hr_vec >= 17.0)
        sky_clear = np.maximum(0.0, 1.0 - cloud / 100.0)
        rad = np.where(is_night, -2.0 * sky_clear, 1.0 * sky_clear * (1.0 - 0.75 * self.shade[:, None] / 10.0))
        model_ts = t_air + rad
        # Blend soil_t0 proportionally to soil availability across the 3 IDW anchor districts
        soil_blend = 0.65 * soil_w
        base_ts = soil_blend * soil_t0 + (1.0 - soil_blend) * model_ts

        ir_bias = float(risk_payload.get("ir_bias_c") or 0.0) if risk_payload.get("mode") == "live" else 0.0
        bias_decay = ir_bias * np.exp(-np.arange(n_hours, dtype=np.float32) / 6.0)[None, :]
        ts = (
            base_ts
            - 1.1 * self.bridge[:, None]
            - 0.65 * (self.shade[:, None] / 10.0)
            - 0.35 * (self.water[:, None] / 10.0)
            + bias_decay
        )

        rh_eff = np.clip(rh + 5.0 * (self.water[:, None] / 10.0), 1.0, 100.0)
        gamma = np.log(rh_eff / 100.0) + 17.62 * t_air / (243.12 + t_air)
        td = 243.12 * gamma / (17.62 - gamma)

        risk_mat = np.zeros((n_hours, self.n_cells), dtype=np.uint8)
        reason_mat = np.zeros((n_hours, self.n_cells), dtype=np.uint8)
        prev_wet = np.zeros(self.n_cells, dtype=bool)

        for h in range(n_hours):
            ts_h = ts[:, h]
            ta_h = t_air[:, h]
            pr_h = precip[:, h]
            rh_h = rh_eff[:, h]
            td_h = td[:, h]

            wet_now = (pr_h > 0.05) | ((ts_h > 0.5) & (rh_h > 85.0))
            is_refreeze = (ts_h <= 0.5) & (prev_wet | (pr_h > 0.05))
            is_frost = (ts_h <= 0.0) & (ts_h <= td_h)
            is_frz_rain = (pr_h > 0.05) & (ta_h >= -2.0) & (ta_h <= 1.0)
            is_near_zero = (ts_h >= -3.0) & (ts_h <= 1.0)

            score = self._static_score.copy()
            score += np.where(is_refreeze, 0.52, 0.0)
            score += np.where(is_frost, 0.30, 0.0)
            score += np.where(is_frz_rain, 0.25, 0.0)
            score += np.where(is_near_zero, 0.14, 0.0)

            prob = 1.0 / (1.0 + np.exp(-5.5 * (score - 0.53)))
            risk_mat[h] = np.rint(prob * 100.0).clip(0.0, 100.0).astype(np.uint8)

            bits = self._static_bits.copy()
            bits[is_refreeze] |= DRIVER_REFREEZE
            bits[is_frost] |= DRIVER_FROST
            bits[is_frz_rain] |= DRIVER_FREEZING_RAIN
            reason_mat[h] = bits

            prev_wet = wet_now | (prev_wet & (ts_h > 0.0))

        # Fuse live vehicle optical sensor detections within ~90 m onto nearby street cells
        if risk_payload.get("mode") == "live" and live_cells:
            r_cells = max(2, int(round(90.0 / self.cell_m)))
            r_lim_sq = 95.0 ** 2
            for lc in live_cells:
                lat = float(lc["lat"])
                lon = float(lc["lon"])
                surf = lc.get("surface", "")
                gx0 = int((lon - self.lon0) // self.dlon)
                gy0 = int((lat - self.lat0) // self.dlat)
                matched = []
                for dx in range(-r_cells, r_cells + 1):
                    for dy in range(-r_cells, r_cells + 1):
                        if (dx * self.cell_m) ** 2 + (dy * self.cell_m) ** 2 <= r_lim_sq:
                            c_idx = self._cell_by_xy.get((gx0 + dx, gy0 + dy))
                            if c_idx is not None:
                                matched.append(c_idx)
                if not matched:
                    continue
                idx_arr = np.asarray(matched, dtype=np.int32)
                if surf == "black_ice":
                    for hh, floor_v in ((0, 90), (1, 84), (2, 78)):
                        if hh < n_hours:
                            risk_mat[hh, idx_arr] = np.maximum(risk_mat[hh, idx_arr], floor_v)
                            reason_mat[hh, idx_arr] |= DRIVER_LIVE_ICE
                elif surf == "ice_likely":
                    for hh, floor_v in ((0, 74), (1, 68)):
                        if hh < n_hours:
                            risk_mat[hh, idx_arr] = np.maximum(risk_mat[hh, idx_arr], floor_v)
                            reason_mat[hh, idx_arr] |= DRIVER_LIVE_ICE
                elif surf in ("slush", "snow", "frost_risk"):
                    for hh, floor_v in ((0, 62), (1, 56)):
                        if hh < n_hours:
                            risk_mat[hh, idx_arr] = np.maximum(risk_mat[hh, idx_arr], floor_v)
                elif surf == "dry":
                    risk_mat[0, idx_arr] = np.maximum(5, risk_mat[0, idx_arr].astype(np.int16) - 10).astype(np.uint8)

        temp_q = np.rint(np.clip(ts.T, -31.5, 31.5) * 4.0).astype(np.int8)
        risk_c = np.ascontiguousarray(risk_mat)
        temp_c = np.ascontiguousarray(temp_q)
        reason_c = np.ascontiguousarray(reason_mat)

        r0 = risk_c[0]
        return {
            "mode": risk_payload.get("mode", "live"),
            "source": risk_payload.get("source", "demo"),
            "period_label": risk_payload.get("period_label", "Live 24h"),
            "hours": hour_meta,
            "n_cells": self.n_cells,
            "n_hours": n_hours,
            "risk_b64": base64.b64encode(risk_c.tobytes()).decode("ascii"),
            "temp_b64": base64.b64encode(temp_c.tobytes()).decode("ascii"),
            "reason_b64": base64.b64encode(reason_c.tobytes()).decode("ascii"),
            "summary": {
                "peak_risk": int(risk_c.max()),
                "critical_cells_now": int(np.sum(r0 >= 75)),
                "bridge_critical_now": int(np.sum((r0 >= 75) & (self.bridge > 0.5))),
                "cell_m": self.cell_m,
            },
        }


def load_raster(path: str | Path | None = None) -> StreetRaster:
    p = Path(path) if path else DATA / "street_raster.json"
    with _CACHE_LOCK:
        global _CACHED_RASTER, _CACHED_PATH
        if _CACHED_RASTER is None or _CACHED_PATH != p:
            _CACHED_RASTER = StreetRaster(p)
            _CACHED_PATH = p
        return _CACHED_RASTER
