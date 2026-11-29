"""Weather-based black-ice risk forecast + crew priority ranking.

Risk model (transparent rule-based score, 0..1, per location per forecast hour):
  * freeze-thaw: surface was wet / above 0 and is forecast to drop below 0
  * hoar frost / deposition: surface temp below 0 and below the dew point
  * freezing rain / drizzle: precipitation with air temp around or below 0
  * site factors: shaded streets, bridges, slopes cool faster / are more dangerous
  * live evidence: recent IR surface readings bias-correct the thermal model, and
    active ice detections amplify near-term forecast hours

Weather input is a list of hourly dicts. `fetch_open_meteo` gives a no-key
fallback; LVGMC observations (data.gov.lv open data) can be fed in through
`load_hourly_json` in the same format.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

RIGA = (56.9496, 24.1052)
SCENARIOS = ("freeze_thaw", "freezing_rain", "clear_frost")


def dew_point(t_air: float, rh: float) -> float:
    """Magnus formula, deg C."""
    a, b = 17.62, 243.12
    g = math.log(max(rh, 1e-3) / 100.0) + a * t_air / (b + t_air)
    return b * g / (a - g)


def estimate_surface_temp(t_air: float, cloud_cover: float, hour: int, shaded: bool = False,
                          bridge: bool = False) -> float:
    """Crude pavement temperature: clear nights radiate, bridges and shade run colder."""
    night = hour < 8 or hour >= 17  # Riga winter daylight ~9-16
    t = t_air
    if night:
        t -= 2.0 * (1 - cloud_cover / 100.0)
    elif not shaded:
        t += 1.0 * (1 - cloud_cover / 100.0)
    if bridge:
        t -= 1.0
    if shaded:
        t -= 0.5
    return t


@dataclass
class Site:
    id: str
    name: str
    lat: float
    lon: float
    kind: str = "sidewalk"  # bus_stop | crossing | school_route | bridge | sidewalk
    shaded: bool = False
    slope: bool = False
    foot_traffic: float = 0.5  # 0..1
    incidents: int = 0  # past fall reports


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def compute_ir_bias(readings: list[dict], weather_now: dict, now: float | None = None,
                    max_age_s: float = 1800.0) -> tuple[float, int]:
    """Compare recent vehicle IR surface temps against weather-model estimate.

    Returns (clamped_median_bias_c, sample_count). Bias decays across future
    forecast hours so live cooling or warming calibrates near-term risk.
    """
    if not weather_now:
        return 0.0, 0
    now = now or time.time()
    baseline = estimate_surface_temp(
        weather_now["t_air"], weather_now.get("cloud", 50), weather_now["hour"]
    )
    diffs = []
    for r in readings:
        t = r.get("t", 0.0)
        st = r.get("surface_temp")
        if st is None or (now - t) > max_age_s:
            continue
        diffs.append(float(st) - baseline)
    if not diffs:
        return 0.0, 0
    med = float(statistics.median(diffs))
    clamped = max(-4.0, min(4.0, med))
    return round(clamped, 2), len(diffs)


def hourly_risk(hours: list[dict], site: Site, ir_bias: float = 0.0,
                live_surface: str | None = None) -> list[dict]:
    """hours: [{time, hour, t_air, rh, precip, cloud, soil_t0?}] -> adds surface_t, model_surface_t, dew_point, risk, reasons."""
    out = []
    prev_wet = False
    for i, h in enumerate(hours):
        model_ts = estimate_surface_temp(
            h["t_air"], h.get("cloud", 50), h["hour"], site.shaded, site.kind == "bridge"
        )
        soil_t0 = h.get("soil_t0")
        if soil_t0 is not None:
            soil_site = float(soil_t0) - (1.0 if site.kind == "bridge" else 0.0) - (0.5 if site.shaded else 0.0)
            base_ts = 0.65 * soil_site + 0.35 * model_ts
        else:
            base_ts = model_ts
        # Apply IR bias with exponential decay (tau = 6h)
        ts = base_ts + ir_bias * math.exp(-i / 6.0)
        td = dew_point(h["t_air"], h["rh"])
        precip = h.get("precip", 0.0)
        reasons, score = [], 0.0
        wet_now = precip > 0.05 or (ts > 0.5 and h["rh"] > 85)
        if live_surface in ("black_ice", "ice_likely") and i <= 2:
            score += 0.25 * (1.0 - 0.3 * i)
            reasons.append("live sensor confirmation")
        if ts <= 0.5 and (prev_wet or precip > 0.05):
            score += 0.54
            reasons.append("refreeze of wet surface" if prev_wet else "precipitation on freezing surface")
        if ts <= 0 and ts <= td:
            score += 0.32
            reasons.append("frost deposition (surface below dew point)")
        if precip > 0.05 and -2.0 <= h["t_air"] <= 1.0:
            score += 0.25
            reasons.append("freezing rain/drizzle window")
        if -3 <= ts <= 1:
            score += 0.14  # near-zero band is where black ice lives
        if site.shaded:
            score += 0.08
        if site.slope:
            score += 0.06
        if site.kind == "bridge":
            score += 0.06
        score += min(0.14, 0.025 * site.incidents)
        risk = round(_sig(5.5 * (score - 0.53)), 3)
        row = {
            **h,
            "model_surface_t": round(base_ts, 1),
            "surface_t": round(ts, 1),
            "dew_point": round(td, 1),
            "risk": risk,
            "reasons": reasons,
        }
        if soil_t0 is not None:
            row["soil_t0"] = round(float(soil_t0), 1)
        out.append(row)
        prev_wet = wet_now or (prev_wet and ts > 0)  # surface stays wet until it freezes
    return out


def fetch_open_meteo(lat: float = RIGA[0], lon: float = RIGA[1], hours: int = 24, timeout=10) -> list[dict]:
    url = ("https://api.open-meteo.com/v1/forecast?latitude={:.4f}&longitude={:.4f}"
           "&hourly=temperature_2m,relative_humidity_2m,precipitation,cloud_cover"
           "&forecast_days=2&timezone=Europe%2FRiga").format(lat, lon)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        resp = json.load(r)
    d = resp["hourly"]
    # start at the current local hour in Riga (API times are local, without offset)
    now = time.gmtime(time.time() + resp.get("utc_offset_seconds", 0))
    now_key = time.strftime("%Y-%m-%dT%H:00", now)
    start = next((i for i, t in enumerate(d["time"]) if t >= now_key), 0)
    res = []
    for i in range(start, min(start + hours, len(d["time"]))):
        t = d["time"][i]
        res.append({"time": t, "hour": int(t[11:13]), "t_air": d["temperature_2m"][i],
                    "rh": d["relative_humidity_2m"][i], "precip": d["precipitation"][i],
                    "cloud": d["cloud_cover"][i]})
    return res


def _opt_num(arr: list | None, idx: int) -> float | None:
    if not arr or idx >= len(arr) or arr[idx] is None:
        return None
    return float(arr[idx])


def _slice_open_meteo_payload(payload: dict, hours: int, from_now: bool) -> list[dict]:
    d = payload["hourly"]
    start = 0
    if from_now:
        now = time.gmtime(time.time() + payload.get("utc_offset_seconds", 0))
        now_key = time.strftime("%Y-%m-%dT%H:00", now)
        start = next((i for i, t in enumerate(d["time"]) if t >= now_key), 0)
    winds = d.get("wind_speed_10m") or []
    soils = d.get("soil_temperature_0cm") or []
    dps = d.get("dew_point_2m") or []
    rains = d.get("rain") or []
    snows = d.get("snowfall") or []
    visib = d.get("visibility") or []
    wcode = d.get("weather_code") or []
    res = []
    for i in range(start, min(start + hours, len(d["time"]))):
        t = d["time"][i]
        row = {
            "time": t,
            "hour": int(t[11:13]),
            "t_air": float(d["temperature_2m"][i]),
            "rh": float(d["relative_humidity_2m"][i]),
            "precip": float(d["precipitation"][i]),
            "cloud": float(d["cloud_cover"][i]),
            "wind": _opt_num(winds, i) or 0.0,
        }
        st0 = _opt_num(soils, i)
        if st0 is not None:
            row["soil_t0"] = round(st0, 1)
        dp = _opt_num(dps, i)
        if dp is not None:
            row["dew_point_api"] = round(dp, 1)
        rn = _opt_num(rains, i)
        if rn is not None:
            row["rain"] = round(rn, 2)
        sn = _opt_num(snows, i)
        if sn is not None:
            row["snowfall"] = round(sn, 2)
        vs = _opt_num(visib, i)
        if vs is not None:
            row["visibility_m"] = round(vs)
        wc = _opt_num(wcode, i)
        if wc is not None:
            row["weather_code"] = int(wc)
        res.append(row)
    return res


def fetch_open_meteo_region(sites: list[Site], hours: int = 24, timeout: int = 12) -> dict[str, list[dict]]:
    """Batch-fetch real-time 24h Open-Meteo hourly forecast across all sites."""
    if not sites:
        return {}
    lats = ",".join(f"{s.lat:.4f}" for s in sites)
    lons = ",".join(f"{s.lon:.4f}" for s in sites)
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lats}&longitude={lons}"
        "&hourly=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m,"
        "soil_temperature_0cm,dew_point_2m,rain,snowfall,visibility,weather_code"
        "&current=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m,weather_code"
        "&forecast_days=2&timezone=Europe%2FRiga"
    )
    with urllib.request.urlopen(url, timeout=timeout) as r:
        resp = json.load(r)
    items = resp if isinstance(resp, list) else [resp]
    return {s.id: _slice_open_meteo_payload(p, hours, from_now=True) for s, p in zip(sites, items)}


def fetch_open_meteo_archive_region(sites: list[Site], date_str: str, hours: int = 24, timeout: int = 15) -> dict[str, list[dict]]:
    """Batch-fetch historical hourly weather across all sites for a YYYY-MM-DD date."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_str):
        raise ValueError("date must be YYYY-MM-DD")
    if not sites:
        return {}
    lats = ",".join(f"{s.lat:.4f}" for s in sites)
    lons = ",".join(f"{s.lon:.4f}" for s in sites)
    url = (
        f"https://archive-api.open-meteo.com/v1/archive?latitude={lats}&longitude={lons}"
        f"&start_date={date_str}&end_date={date_str}"
        "&hourly=temperature_2m,relative_humidity_2m,precipitation,cloud_cover,wind_speed_10m"
        "&timezone=Europe%2FRiga"
    )
    with urllib.request.urlopen(url, timeout=timeout) as r:
        resp = json.load(r)
    items = resp if isinstance(resp, list) else [resp]
    return {s.id: _slice_open_meteo_payload(p, hours, from_now=False) for s, p in zip(sites, items)}


def load_historical_events(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_hourly_json(path: str) -> list[dict]:
    """Load hourly forecast JSON (also normalising common LVGMC field aliases)."""
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    out = []
    for idx, r in enumerate(rows):
        t_str = r.get("time") or f"+{idx}h"
        hr = r.get("hour")
        if hr is None:
            hr = int(t_str[11:13]) if len(t_str) >= 13 and "T" in t_str else idx % 24
        out.append({
            "time": t_str,
            "hour": int(hr),
            "t_air": float(r.get("t_air", r.get("temperature", r.get("temp", 0.0)))),
            "rh": float(r.get("rh", r.get("humidity", 85.0))),
            "precip": float(r.get("precip", r.get("precipitation", 0.0))),
            "cloud": float(r.get("cloud", r.get("clouds", 50.0))),
        })
    return out


def demo_weather(hours: int = 24, start_hour: int = 17, scenario: str = "freeze_thaw") -> list[dict]:
    """Synthetic Riga winter weather scenarios when offline or running Demo Day."""
    res = []
    for i in range(hours):
        hr = (start_hour + i) % 24
        if scenario == "freezing_rain":
            t = 0.8 - 2.1 * min(1.0, i / 10)
            rh = 95
            precip = 0.5 if 1 <= i <= 8 else 0.1 if i <= 11 else 0.0
            cloud = 95 if i <= 12 else 65
        elif scenario == "clear_frost":
            t = 0.6 - 6.0 * min(1.0, i / 14)
            rh = 87 + 7 * min(1.0, i / 10)
            precip = 0.0
            cloud = 10 if i < 16 else 25
        else:  # freeze_thaw (default): damp +1.8 C evening -> clear radiative freeze overnight -> mild morning
            if i <= 11:
                t = 1.8 - 5.8 * (i / 11)
            else:
                t = -4.0 + 3.2 * ((i - 11) / 12)
            rh = 94 - 12 * min(1.0, i / 14)
            precip = 0.22 if i < 3 else 0.0
            cloud = 55 if i < 3 else max(15, 75 - 12 * (i - 2))
        res.append({"time": f"+{i}h", "hour": hr, "t_air": round(t, 1), "rh": round(rh),
                    "precip": round(precip, 2), "cloud": round(cloud)})
    return res


# ------------------------------------------------------------------ priorities
KIND_WEIGHT = {"bus_stop": 1.0, "crossing": 0.9, "school_route": 0.9, "bridge": 0.8, "sidewalk": 0.5}


def priority_score(danger: float, confidence: float, kind: str, foot_traffic: float, age_min: float) -> float:
    """Danger x exposure, decaying with the age of the observation (half-life 60 min)."""
    exposure = 0.5 * KIND_WEIGHT.get(kind, 0.5) + 0.5 * foot_traffic
    freshness = 0.5 ** (age_min / 60.0)
    return round(100 * danger * (0.5 + 0.5 * confidence) * exposure * (0.4 + 0.6 * freshness), 1)
