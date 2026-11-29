"""Live Riga real-time data adapters (stdlib only, zero API keys).

Sources:
  * LVGMC meteorological datastore on data.gov.lv (RIGASLU, DAUGAVGR)
  * AviationWeather live METAR for Riga International Airport (EVRA)
  * Rigas Satiksme real-time transit telemetry CSV (rt.pieturas.lv/vehicles.csv)
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .risk import dew_point
from .sensors import ROUTE_META, _haversine

LVGMC_RESOURCE_ID = "17460efb-ae99-4d1d-8144-1068f184b05f"
LVGMC_STATIONS = [
    ("RIGASLU", "Rīga — LU (Centrs)", 56.9506, 24.1160),
    ("DAUGAVGR", "Rīga — Daugavgrīva", 57.0581, 24.0211),
]
EVRA_URL = "https://aviationweather.gov/api/data/metar?ids=EVRA&format=json"
FLEET_CSV_URL = "https://rt.pieturas.lv/vehicles.csv"
HAGBERG_PORTAL_URL = "https://hagberg.pgis.lv/#/lv/dashboard"
HAGBERG_CLASSIFIERS_URL = "https://hagberg.pgis.lv/api/v1/classifiers/layers"
HAGBERG_LINES_URL = "https://hagberg.pgis.lv/api/v1/geoms/lines"
HAGBERG_SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "hagberg_sidewalks_seed.json"
HAGBERG_BBOX_3857 = {"minx": 2665000.0, "miny": 7735000.0, "maxx": 2705000.0, "maxy": 7770000.0}

RIGA_BBOX = (56.85, 57.10, 23.90, 24.35)
RIGA_CENTER = (56.9496, 24.1135)

_TRACKED_BY_KIND_SHORT: dict[tuple[str, str], str] = {
    (meta["kind"], str(meta["route_short"])): name
    for name, meta in ROUTE_META.items()
    if "route_short" in meta
}


def _f(val) -> float | None:
    if val is None or val == "":
        return None
    try:
        x = float(val)
        return None if (math.isnan(x) or math.isinf(x)) else x
    except (TypeError, ValueError):
        return None


def _http_get_text(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "PolarEye/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def parse_lvgmc_records(
    station_id: str,
    name: str,
    lat: float,
    lon: float,
    records: list[dict],
) -> dict | None:
    """Merge newest LVGMC datastore records (tall EAV or wide dicts) into a normalised dict."""
    if not records:
        return None

    latest_eav: dict[str, float] = {}
    for rec in records:
        abbr = (rec.get("ABBREVIATION") or "").strip()
        if abbr and abbr not in latest_eav:
            v = _f(rec.get("VALUE"))
            if v is not None:
                latest_eav[abbr] = v

    def first_val(*keys: str) -> float | None:
        for k in keys:
            if k in latest_eav:
                return latest_eav[k]
        for rec in records:
            for k in keys:
                v = _f(rec.get(k))
                if v is not None:
                    return v
        return None

    temp_c = first_val("TDRY", "HTDRY")
    rh = first_val("RLH", "HRLH")
    wind_ms = first_val("WNS10", "HWNDS", "WNSMX")
    gust_ms = first_val("HWSMX", "WPGST")
    wind_dir = first_val("WNDD10", "HWDAV", "HWDMX")
    precip_mm = first_val("HPRAB", "PRAB")
    snow_cm = first_val("HSNOW", "SNW")
    pressure_hpa = first_val("PRSL", "HPRSL", "PRSS")
    visibility_m = first_val("VSBA", "VSBAV")
    feels_c = first_val("SAJT")

    dp_c = round(dew_point(temp_c, rh), 1) if (temp_c is not None and rh is not None) else None
    wind_kmh = round(wind_ms * 3.6, 1) if wind_ms is not None else None

    return {
        "id": station_id,
        "name": name,
        "source": "lvgmc",
        "lat": lat,
        "lon": lon,
        "observed_at": records[0].get("DATETIME") or "",
        "temp_c": round(temp_c, 1) if temp_c is not None else None,
        "dew_point_c": dp_c,
        "feels_like_c": round(feels_c, 1) if feels_c is not None else None,
        "rh": round(rh) if rh is not None else None,
        "precip_mm": round(precip_mm, 2) if precip_mm is not None else None,
        "snow_cm": round(snow_cm, 1) if snow_cm is not None else None,
        "wind_ms": round(wind_ms, 1) if wind_ms is not None else None,
        "wind_kmh": wind_kmh,
        "gust_kmh": round(gust_ms * 3.6, 1) if gust_ms is not None else None,
        "wind_dir": round(wind_dir) if wind_dir is not None else None,
        "pressure_hpa": round(pressure_hpa, 1) if pressure_hpa is not None else None,
        "visibility_m": round(visibility_m) if visibility_m is not None else None,
        "wx": "",
    }


def fetch_lvgmc_riga(timeout: float = 10.0) -> list[dict]:
    """Fetch latest operational LVGMC station observations for central Riga & Daugavgriva."""
    out = []
    for st_id, name, lat, lon in LVGMC_STATIONS:
        params = urllib.parse.urlencode({
            "resource_id": LVGMC_RESOURCE_ID,
            "filters": json.dumps({"STATION_ID": st_id}),
            "sort": "DATETIME desc",
            "limit": 60,
        })
        url = f"https://data.gov.lv/dati/api/3/action/datastore_search?{params}"
        raw = json.loads(_http_get_text(url, timeout=timeout))
        records = raw.get("result", {}).get("records", [])
        parsed = parse_lvgmc_records(st_id, name, lat, lon, records)
        if parsed:
            out.append(parsed)
    return out


def parse_evra_metar(payload: list[dict] | dict) -> dict | None:
    """Parse AviationWeather JSON response for EVRA (Riga International Airport)."""
    row = payload[0] if isinstance(payload, list) and payload else payload if isinstance(payload, dict) else None
    if not row:
        return None
    temp_c = _f(row.get("temp"))
    dp_c = _f(row.get("dewp"))
    rh = None
    if temp_c is not None and dp_c is not None:
        es = math.exp(17.62 * temp_c / (243.12 + temp_c))
        e = math.exp(17.62 * dp_c / (243.12 + dp_c))
        rh = round(max(0.0, min(100.0, 100.0 * e / max(1e-6, es))))
    wspd_kt = _f(row.get("wspd"))
    wgst_kt = _f(row.get("wgst"))
    wdir = _f(row.get("wdir"))
    altim = _f(row.get("altim"))
    visib = row.get("visib")
    visib_m = None
    vis_num = _f(str(visib).rstrip("+")) if visib is not None else None
    if vis_num is not None:
        # AviationWeather METAR API reports visibility in statute miles
        visib_m = round(min(20000.0, vis_num * 1609.34))

    return {
        "id": str(row.get("icaoId") or "EVRA"),
        "name": "Rīga Lidosta (EVRA METAR)",
        "source": "evra-metar",
        "lat": _f(row.get("lat")) or 56.9236,
        "lon": _f(row.get("lon")) or 23.9711,
        "observed_at": str(row.get("reportTime") or row.get("obsTime") or ""),
        "temp_c": round(temp_c, 1) if temp_c is not None else None,
        "dew_point_c": round(dp_c, 1) if dp_c is not None else None,
        "feels_like_c": None,
        "rh": rh,
        "precip_mm": None,
        "snow_cm": None,
        "wind_ms": round(wspd_kt * 0.514444, 1) if wspd_kt is not None else None,
        "wind_kmh": round(wspd_kt * 1.852, 1) if wspd_kt is not None else None,
        "gust_kmh": round(wgst_kt * 1.852, 1) if wgst_kt is not None else None,
        "wind_dir": round(wdir) if wdir is not None else None,
        "pressure_hpa": round(altim, 1) if altim is not None else None,
        "visibility_m": visib_m,
        "visibility_raw": str(visib) if visib is not None else "",
        "wx": str(row.get("wxString") or ""),
        "raw_metar": str(row.get("rawOb") or ""),
    }


def fetch_evra_metar(timeout: float = 10.0) -> dict | None:
    raw = json.loads(_http_get_text(EVRA_URL, timeout=timeout))
    return parse_evra_metar(raw)


def parse_riga_fleet_csv(csv_text: str) -> list[dict]:
    """Parse rt.pieturas.lv/vehicles.csv into normalised Riga transit vehicle positions."""
    if not csv_text or not csv_text.strip():
        return []
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    lat_min, lat_max, lon_min, lon_max = RIGA_BBOX
    out: list[dict] = []
    for row in reader:
        lat = _f(row.get("lat"))
        lon = _f(row.get("lon"))
        if lat is None or lon is None:
            continue
        if not (lat_min <= lat <= lat_max and lon_min <= lon <= lon_max):
            continue
        t_raw = (row.get("type") or "").strip()
        kind = t_raw.lower() if t_raw else "bus"
        short = (row.get("route_short_name") or "").strip()
        corridor = _TRACKED_BY_KIND_SHORT.get((kind, short))
        hdg = _f(row.get("bearing"))
        spd = _f(row.get("speed"))
        if spd is not None and (spd < 0 or spd > 130):
            spd = None
        color = (row.get("route_color") or "").strip()
        if color and not color.startswith("#"):
            color = "#" + color
        vid = (row.get("id") or row.get("label") or "").strip() or f"{kind}-{short}-{len(out)}"
        out.append({
            "id": vid,
            "vehicle": f"{kind}-{short}-{vid[-4:]}" if short else vid,
            "label": (row.get("label") or vid).strip(),
            "kind": kind,
            "type_raw": t_raw or kind.title(),
            "short": short,
            "long_name": (row.get("route_long_name") or "").strip(),
            "headsign": (row.get("headsign") or "").strip(),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "heading": round(hdg % 360.0, 1) if hdg is not None else 0.0,
            "speed_kmh": round(spd, 1) if spd is not None else 0.0,
            "color": color or "#475569",
            "tracked": corridor is not None,
            "corridor": corridor,
            "ts": _f(row.get("ts")),
        })
    return out


def fetch_riga_fleet(timeout: float = 10.0) -> list[dict]:
    return parse_riga_fleet_csv(_http_get_text(FLEET_CSV_URL, timeout=timeout))


_WKT_RING_RE = re.compile(r"\(([^()]+)\)")


def _mercator_to_wgs84(x: float, y: float) -> tuple[float, float]:
    lon = x * 180.0 / 20037508.342789244
    lat = math.degrees(2.0 * math.atan(math.exp(y / 6378137.0)) - math.pi / 2.0)
    return lat, lon


def _parse_wkt_lines_3857(wkt: str, min_step_m: float = 8.0) -> list[list[list[float]]]:
    """Parse EPSG:3857 LINESTRING/MULTILINESTRING WKT into simplified WGS84 polyline parts."""
    parts: list[list[list[float]]] = []
    for ring in _WKT_RING_RE.findall(wkt or ""):
        raw_pts: list[tuple[float, float]] = []
        for token in ring.split(","):
            nums = token.strip().split()
            if len(nums) < 2:
                continue
            try:
                x, y = float(nums[0]), float(nums[1])
            except ValueError:
                continue
            raw_pts.append(_mercator_to_wgs84(x, y))
        if len(raw_pts) < 2:
            continue
        kept: list[list[float]] = [[round(raw_pts[0][0], 5), round(raw_pts[0][1], 5)]]
        prev_lat, prev_lon = raw_pts[0]
        for lat, lon in raw_pts[1:-1]:
            if _haversine(prev_lat, prev_lon, lat, lon) >= min_step_m:
                kept.append([round(lat, 5), round(lon, 5)])
                prev_lat, prev_lon = lat, lon
        end_pt = [round(raw_pts[-1][0], 5), round(raw_pts[-1][1], 5)]
        if end_pt != kept[-1] or len(kept) == 1:
            kept.append(end_pt)
        if len(kept) >= 2:
            parts.append(kept)
    return parts


def parse_hagberg_payload(classifiers_json: list[dict], lines_json: dict) -> list[dict]:
    """Normalise SIA Hagberg pGIS classifier + line geometry payloads to Riga WGS84 segments."""
    cmap: dict[int, str] = {}
    for c in classifiers_json or []:
        if c.get("id") is not None and c.get("name"):
            cmap[int(c["id"])] = str(c["name"]).strip()
        for child in c.get("childClassifiers") or []:
            if child.get("id") is not None and child.get("name"):
                cmap[int(child["id"])] = str(child["name"]).strip()

    styles = lines_json.get("geomStyles") or []
    lat_min, lat_max, lon_min, lon_max = RIGA_BBOX
    out: list[dict] = []
    for f in lines_json.get("features") or []:
        paths = _parse_wkt_lines_3857(f.get("geom") or "")
        if not paths:
            continue
        longest = max(paths, key=len)
        mid_lat, mid_lon = longest[len(longest) // 2]
        if not (lat_min <= mid_lat <= lat_max and lon_min <= mid_lon <= lon_max):
            continue

        style_idx = f.get("geomStyleIndex")
        rule = ""
        if isinstance(style_idx, int) and 0 <= style_idx < len(styles):
            rule = str(styles[style_idx].get("geomStyle", {}).get("rule") or "")
        if "Pabeigts" in rule:
            status = "cleaned"
        elif "Uzsākts" in rule:
            status = "in_progress"
        else:
            status = "pending"

        cid = f.get("classId")
        district = cmap.get(int(cid), "Rīga") if cid is not None else "Rīga"
        raw_name = (f.get("name") or "").strip()
        name = f"{district} ietve" if (not raw_name or raw_name.lower().startswith("imported")) else raw_name
        out.append({
            "id": int(f.get("id") or 0),
            "name": name,
            "district": district,
            "status": status,
            "tasks": int(f.get("totalTasks") or 0),
            "lat": mid_lat,
            "lon": mid_lon,
            "paths": paths,
        })

    rank = {"cleaned": 0, "in_progress": 1, "pending": 2}
    out.sort(key=lambda s: (rank.get(s["status"], 1), s["id"]))
    return out


def fetch_hagberg_sidewalks(timeout: float = 10.0) -> list[dict]:
    """Fetch public Riga sidewalk cleaning geometries & statuses from hagberg.pgis.lv."""
    cls_data = json.loads(_http_get_text(HAGBERG_CLASSIFIERS_URL, timeout=timeout))
    child_ids = [
        int(k["id"])
        for c in cls_data
        for k in (c.get("childClassifiers") or [])
        if k.get("id") is not None
    ]
    if not child_ids:
        child_ids = [int(c["id"]) for c in cls_data if c.get("id") is not None]
    body = json.dumps({
        **HAGBERG_BBOX_3857,
        "classifiers": child_ids,
        "geometriesLoaded": [],
        "objectFilter": None,
        "zoom": 13,
    }).encode("utf-8")
    req = urllib.request.Request(
        HAGBERG_LINES_URL,
        data=body,
        headers={
            "User-Agent": "PolarEye/1.0",
            "Content-Type": "application/json",
            "Referer": "https://hagberg.pgis.lv/",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        lines_data = json.loads(resp.read().decode("utf-8", "replace"))
    return parse_hagberg_payload(cls_data, lines_data)


def _load_hagberg_seed() -> list[dict]:
    if not HAGBERG_SEED_PATH.is_file():
        return []
    try:
        raw = json.loads(HAGBERG_SEED_PATH.read_text(encoding="utf-8"))
        return list(raw.get("segments") or [])
    except Exception:
        return []


class LiveFeedManager:
    """Thread-safe TTL cache for live Riga meteorological stations & GTFS-RT transit vehicles."""

    def __init__(self, station_ttl: float = 300.0, fleet_ttl: float = 6.0, sidewalk_ttl: float = 300.0, online: bool = True):
        self.station_ttl = station_ttl
        self.fleet_ttl = fleet_ttl
        self.sidewalk_ttl = sidewalk_ttl
        self.online = online
        self.lock = threading.Lock()
        self._stations_ts = 0.0
        self._stations_data: list[dict] = []
        self._stations_err = ""
        self._fleet_ts = 0.0
        self._fleet_data: list[dict] = []
        self._fleet_err = ""
        self._sidewalks_ts = 0.0
        self._sidewalks_data: list[dict] = []
        self._sidewalks_err = ""

    def get_stations(self, force: bool = False) -> dict:
        now = time.time()
        with self.lock:
            fresh = self._stations_data and not force and (now - self._stations_ts) < self.station_ttl
            if fresh or not self.online:
                return self._build_stations_resp("cached" if self._stations_data else "offline")

        stations: list[dict] = []
        errors: list[str] = []
        try:
            stations.extend(fetch_lvgmc_riga())
        except Exception as exc:
            errors.append(f"lvgmc: {exc}")
        try:
            evra = fetch_evra_metar()
            if evra:
                stations.append(evra)
        except Exception as exc:
            errors.append(f"evra: {exc}")

        with self.lock:
            if stations:
                self._stations_data = stations
                self._stations_ts = time.time()
                self._stations_err = "; ".join(errors)
                src = "live"
            else:
                self._stations_err = "; ".join(errors)
                src = "cached" if self._stations_data else "unavailable"
            return self._build_stations_resp(src)

    def _build_stations_resp(self, source: str) -> dict:
        st = list(self._stations_data)
        temps = [s["temp_c"] for s in st if s.get("temp_c") is not None]
        rhs = [s["rh"] for s in st if s.get("rh") is not None]
        return {
            "source": source,
            "fetched_at": self._stations_ts or None,
            "error": self._stations_err or None,
            "avg_temp_c": round(sum(temps) / len(temps), 1) if temps else None,
            "avg_rh": round(sum(rhs) / len(rhs)) if rhs else None,
            "stations": st,
        }

    def get_fleet(self, force: bool = False) -> dict:
        now = time.time()
        with self.lock:
            fresh = self._fleet_data and not force and (now - self._fleet_ts) < self.fleet_ttl
            if fresh or not self.online:
                return self._build_fleet_resp("cached" if self._fleet_data else "offline")

        rows: list[dict] = []
        err = ""
        try:
            rows = fetch_riga_fleet()
        except Exception as exc:
            err = str(exc)

        with self.lock:
            if rows:
                self._fleet_data = rows
                self._fleet_ts = time.time()
                self._fleet_err = ""
                src = "live"
            else:
                self._fleet_err = err
                src = "cached" if self._fleet_data else "unavailable"
            return self._build_fleet_resp(src)

    def _build_fleet_resp(self, source: str) -> dict:
        vehicles = list(self._fleet_data)
        by_kind: dict[str, int] = {}
        tracked_count = 0
        for v in vehicles:
            k = v["kind"]
            by_kind[k] = by_kind.get(k, 0) + 1
            if v["tracked"]:
                tracked_count += 1
        return {
            "source": source,
            "fetched_at": self._fleet_ts or None,
            "error": self._fleet_err or None,
            "total": len(vehicles),
            "tracked_count": tracked_count,
            "by_kind": by_kind,
            "vehicles": vehicles,
        }

    def get_sidewalks(self, force: bool = False) -> dict:
        now = time.time()
        with self.lock:
            fresh = self._sidewalks_data and not force and (now - self._sidewalks_ts) < self.sidewalk_ttl
            if fresh:
                return self._build_sidewalks_resp("cached")
            if not self.online:
                if not self._sidewalks_data:
                    self._sidewalks_data = _load_hagberg_seed()
                return self._build_sidewalks_resp("seed" if self._sidewalks_data else "offline")

        rows: list[dict] = []
        err = ""
        try:
            rows = fetch_hagberg_sidewalks()
        except Exception as exc:
            err = str(exc)

        with self.lock:
            if rows:
                self._sidewalks_data = rows
                self._sidewalks_ts = time.time()
                self._sidewalks_err = ""
                src = "live"
            else:
                self._sidewalks_err = err
                if self._sidewalks_data:
                    src = "cached"
                else:
                    self._sidewalks_data = _load_hagberg_seed()
                    src = "seed" if self._sidewalks_data else "unavailable"
            return self._build_sidewalks_resp(src)

    def _build_sidewalks_resp(self, source: str) -> dict:
        segs = list(self._sidewalks_data)
        cleaned = sum(1 for s in segs if s.get("status") == "cleaned")
        in_prog = sum(1 for s in segs if s.get("status") == "in_progress")
        pending = sum(1 for s in segs if s.get("status") == "pending")
        return {
            "source": source,
            "portal_url": HAGBERG_PORTAL_URL,
            "fetched_at": self._sidewalks_ts or None,
            "error": self._sidewalks_err or None,
            "counts": {
                "total": len(segs),
                "cleaned": cleaned,
                "in_progress": in_prog,
                "pending": pending,
            },
            "segments": segs,
        }

    def pick_tracked_corridor_vehicles(self, max_per_corridor: int = 2) -> list[dict]:
        """Return active live Rigas Satiksme vehicles on tracked corridors, prioritising central Riga."""
        fleet = self.get_fleet()
        vehicles = fleet.get("vehicles", [])
        by_corr: dict[str, list[dict]] = {}
        for v in vehicles:
            c = v.get("corridor")
            if c:
                by_corr.setdefault(c, []).append(v)

        picked: list[dict] = []
        for corr_name in ROUTE_META:
            cands = by_corr.get(corr_name, [])
            if not cands:
                continue
            # Prefer actively moving vehicles closest to Riga city centre so sensor dots land inside viewport
            cands_sorted = sorted(
                cands,
                key=lambda v: (
                    0 if (v.get("speed_kmh") or 0) > 1.0 else 1,
                    _haversine(RIGA_CENTER[0], RIGA_CENTER[1], v["lat"], v["lon"]),
                    v["id"],
                ),
            )
            for idx, v in enumerate(cands_sorted[:max_per_corridor]):
                meta = ROUTE_META[corr_name]
                tag = meta["vehicle"] if idx == 0 else f"{meta['vehicle']}#{idx + 1}"
                picked.append({**v, "sensor_id": tag})
        return picked
