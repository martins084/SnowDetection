"""SQLite storage: raw readings, ~30 m map cells, crew dispatches, fleet status, clearance log."""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from .classify import DANGER, Surface
from .risk import Site, priority_score
from .sensors import _haversine

CELL_M = 30.0
HAZARDS = {
    Surface.BLACK_ICE.value,
    Surface.ICE_LIKELY.value,
    Surface.OBSTRUCTION.value,
    Surface.SNOW.value,
    Surface.SLUSH.value,
    Surface.FROST_RISK.value,
}
CLEAR_CONFIRM = 3  # consecutive non-hazard readings needed before a hazard cell counts as cleared
SURFACE_ORDER = ["black_ice", "ice_likely", "obstruction", "slush", "snow", "frost_risk", "wet", "dry"]
DEFAULT_CREWS = ["Crew 1 · Gritter 04", "Crew 2 · Spreader 07", "Crew 3 · Plough 11"]

_LOCATOR = None
_LOCATOR_LOCK = threading.Lock()
_RIGA_CENTER = (56.9515, 24.1110)
_QUADRANTS = ["E", "SE", "S", "SW", "W", "NW", "N", "NE"]
_RAW_CELL_RE = re.compile(r"^-?\d+:-?\d+$")


def _norm_key(k: str) -> str:
    return re.sub(r"\s*[—–]\s*", " – ", str(k or "").strip())


def _pretty_vehicle(v: str | None) -> str:
    if not v:
        return "Sensor unit"
    base = str(v).split("#")[0].strip()
    if base == "ops-manual":
        return "Ops Desk"
    m = re.match(r"^(bus|tram|trol|train)-([0-9A-Za-z]+)$", base, re.I)
    if m:
        kind = m.group(1).capitalize()
        if kind.lower() == "trol":
            kind = "Trolleybus"
        return f"{kind} {m.group(2)}"
    return base


def _quadrant(lat: float, lon: float) -> str:
    """Compass quadrant of a point relative to central Riga (for fallback zone names)."""
    dy = lat - _RIGA_CENTER[0]
    dx = (lon - _RIGA_CENTER[1]) * 0.55  # cos(57 deg) lon shrink
    if abs(dx) < 0.003 and abs(dy) < 0.003:
        return "centre"
    ang = math.atan2(dy, dx)
    return _QUADRANTS[int((ang + math.pi) / (math.pi / 4)) % 8]


class _RigaLocator:
    """Fast vectorised spatial reverse-geocoder using OSM street raster + GTFS stops."""

    def __init__(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"
        self.s_lat = np.zeros(0, dtype=np.float64)
        self.s_lon = np.zeros(0, dtype=np.float64)
        self.s_cls = np.zeros(0, dtype=np.int32)
        self.s_br = np.zeros(0, dtype=bool)
        self.s_names: list[str] = []
        self.bridge_mid_lon: dict[str, float] = {}

        try:
            from .raster import load_raster

            r = load_raster()
            if r and r.n_cells > 0:
                cells = r.payload["cells"]
                named_idx = [i for i, c in enumerate(cells) if r.streets[int(c[6])]]
                if named_idx:
                    idx_arr = np.asarray(named_idx, dtype=np.int32)
                    self.s_lat = r.lat[idx_arr].astype(np.float64)
                    self.s_lon = r.lon[idx_arr].astype(np.float64)
                    self.s_cls = r.cls[idx_arr].astype(np.int32)
                    self.s_br = r.bridge[idx_arr] > 0.5
                    self.s_names = [r.streets[int(cells[i][6])] for i in named_idx]
                    br_lons: dict[str, list[float]] = {}
                    for lat_v, lon_v, br, nm in zip(self.s_lat, self.s_lon, self.s_br, self.s_names):
                        if br:
                            br_lons.setdefault(nm, []).append(float(lon_v))
                    self.bridge_mid_lon = {nm: sum(vs) / len(vs) for nm, vs in br_lons.items()}
        except Exception:
            pass

        self.st_lat = np.zeros(0, dtype=np.float64)
        self.st_lon = np.zeros(0, dtype=np.float64)
        self.st_names: list[str] = []
        stops_path = data_dir / "stops.json"
        if stops_path.exists():
            try:
                raw_stops = json.loads(stops_path.read_text(encoding="utf-8"))
                if raw_stops:
                    self.st_lat = np.asarray([s[0] for s in raw_stops], dtype=np.float64)
                    self.st_lon = np.asarray([s[1] for s in raw_stops], dtype=np.float64)
                    self.st_names = [str(s[2]) for s in raw_stops]
            except Exception:
                pass

        self._point_cache: dict[str, dict] = {}

    def _nearest_street_info(self, lat: float, lon: float) -> tuple[str | None, str | None, int, bool, float]:
        if len(self.s_lat) == 0:
            return None, None, 0, False, 1e9
        dy = (self.s_lat - lat) * 111_320.0
        dx = (self.s_lon - lon) * 60_717.0
        d2 = dx * dx + dy * dy
        best_i = int(np.argmin(d2))
        d_min = math.sqrt(float(d2[best_i]))
        if d_min > 1200.0:
            return None, None, 0, False, d_min
        street1 = self.s_names[best_i]
        cls1 = int(self.s_cls[best_i])
        br1 = bool(self.s_br[best_i])

        street2 = None
        if d_min <= 140.0:
            near_mask = d2 <= (75.0 * 75.0)
            if np.any(near_mask):
                cand_idxs = np.flatnonzero(near_mask)
                cand_idxs = cand_idxs[np.argsort(d2[cand_idxs])]
                for ci in cand_idxs:
                    nm = self.s_names[int(ci)]
                    if nm != street1:
                        street2 = nm
                        break
        return street1, street2, cls1, br1, d_min

    def _nearest_stop_info(self, lat: float, lon: float) -> tuple[str | None, float]:
        if len(self.st_lat) == 0:
            return None, 1e9
        dy = (self.st_lat - lat) * 111_320.0
        dx = (self.st_lon - lon) * 60_717.0
        d2 = dx * dx + dy * dy
        best_i = int(np.argmin(d2))
        return self.st_names[best_i], math.sqrt(float(d2[best_i]))

    def describe_point(self, lat: float, lon: float, sites: list[Site] | None = None) -> dict:
        cid = cell_id(lat, lon)
        if cid in self._point_cache:
            return self._point_cache[cid]
        info = self.describe_coords(lat, lon, sites or [])
        if len(self._point_cache) < 4096:
            self._point_cache[cid] = info
        return info

    def describe_coords(self, lat: float, lon: float, sites: list[Site]) -> dict:
        site = None
        best_sd = 75.0
        for s in sites:
            d = _haversine(lat, lon, s.lat, s.lon)
            if d < best_sd:
                site, best_sd = s, d

        street1, street2, cls1, br1, _ = self._nearest_street_info(lat, lon)
        stop_name, stop_dist = self._nearest_stop_info(lat, lon)
        is_intersection = bool(street1 and street2)

        if site is not None:
            target_key = site.name
            display_name = site.name.replace(" — ", " – ")
            kind = site.kind
            traffic = site.foot_traffic
            incidents = site.incidents
            is_br = br1 or (site.kind == "bridge")
        else:
            if br1 and street1:
                mid = self.bridge_mid_lon.get(street1, lon)
                ramp = "East ramp" if lon >= mid else "West ramp"
                base = f"{street1} – {ramp}"
            elif street1 and street2:
                base = f"{street1} / {street2}"
            elif street1 and stop_name and stop_dist <= 95.0:
                base = f"{stop_name} stop" if stop_name.lower() in street1.lower() else f"{street1} – {stop_name}"
            elif stop_name and stop_dist <= 250.0:
                base = f"{stop_name} stop"
            elif street1 and stop_name:
                base = f"{street1} – {stop_name}"
            elif street1:
                base = f"{street1} – {_quadrant(lat, lon)}"
            elif stop_name:
                base = f"{stop_name} corridor"
            else:
                base = f"Rīga – {_quadrant(lat, lon)} corridor"

            target_key = base
            display_name = base
            is_br = br1
            kind = (
                "bridge" if is_br else
                "bus_stop" if (stop_name and stop_dist <= 90.0) else
                "crossing" if is_intersection else
                "sidewalk"
            )
            traffic = 0.85 if (cls1 >= 3 or (stop_name and stop_dist <= 90.0)) else 0.55
            incidents = 2 if is_br or is_intersection else 0

        return {
            "target_key": target_key,
            "display_name": display_name,
            "site_obj": site,
            "kind": kind,
            "foot_traffic": traffic,
            "incidents": incidents,
            "street1": street1,
            "street2": street2,
            "street_cls": cls1,
            "street_bridge": is_br,
            "is_intersection": is_intersection,
            "stop_name": stop_name,
            "stop_dist": stop_dist,
        }

    def describe_cluster(self, members: list[dict], sites: list[Site]) -> dict:
        clat = sum(m["lat"] for m in members) / len(members)
        clon = sum(m["lon"] for m in members) / len(members)
        # Prefer explicit Site match within 75 m of any member cell or centroid
        best_site = None
        best_d = 75.0
        for s in sites:
            dc = _haversine(clat, clon, s.lat, s.lon)
            dm = min(_haversine(m["lat"], m["lon"], s.lat, s.lon) for m in members)
            d = min(dc, dm)
            if d < best_d:
                best_site, best_d = s, d
        info = self.describe_coords(clat, clon, [best_site] if best_site else [])
        info["lat"] = clat
        info["lon"] = clon
        return info


def _locator() -> _RigaLocator:
    global _LOCATOR
    with _LOCATOR_LOCK:
        if _LOCATOR is None:
            _LOCATOR = _RigaLocator()
        return _LOCATOR


_KIND_BADGE = {
    "bus_stop": "Bus stop",
    "bridge": "Bridge",
    "school_route": "School route",
    "crossing": "Crossing",
}


def _priority_reasons(p: dict) -> list[str]:
    """1-2 compact tags explaining why this zone ranks where it does."""
    reasons: list[str] = []
    badge = _KIND_BADGE.get(p.get("kind") or "")
    if badge:
        reasons.append(badge)
    if p.get("street_bridge") and "Bridge" not in reasons:
        reasons.append("Bridge")
    if (p.get("stop_dist") or 1e9) <= 95.0 and "Bus stop" not in reasons and len(reasons) < 2:
        reasons.append("Bus stop")
    if p.get("is_intersection") and "Crossing" not in reasons and len(reasons) < 2:
        reasons.append("Crossing")
    if ((p.get("foot_traffic") or 0) >= 0.80 or (p.get("street_cls") or 0) >= 3) and len(reasons) < 2:
        reasons.append("High footfall")
    if not reasons:
        reasons.append("High footfall" if (p.get("foot_traffic") or 0) >= 0.55 else "Transit stop")
    return reasons[:2]

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
  id INTEGER PRIMARY KEY, t REAL, vehicle TEXT, lat REAL, lon REAL, surface TEXT,
  confidence REAL, gloss REAL, surface_temp REAL, scene TEXT, extra TEXT);
CREATE INDEX IF NOT EXISTS readings_t ON readings(t);
CREATE TABLE IF NOT EXISTS cells (
  cell TEXT PRIMARY KEY, lat REAL, lon REAL, surface TEXT, confidence REAL, surface_temp REAL,
  t REAL, vehicle TEXT, first_hazard_t REAL, clear_votes INTEGER DEFAULT 0,
  gloss REAL, texture REAL, site_id TEXT);
CREATE TABLE IF NOT EXISTS clearances (
  id INTEGER PRIMARY KEY, cell TEXT, lat REAL, lon REAL, was TEXT, hazard_since REAL,
  cleared_t REAL, vehicle TEXT, site_name TEXT, dispatch_crew TEXT, verified_passes INTEGER DEFAULT 3);
CREATE TABLE IF NOT EXISTS dispatches (
  id INTEGER PRIMARY KEY, target_key TEXT UNIQUE, site_id TEXT, site_name TEXT,
  cell TEXT, lat REAL, lon REAL, surface TEXT, status TEXT, crew TEXT,
  action TEXT, note TEXT, created_t REAL, updated_t REAL, resolved_t REAL);
CREATE TABLE IF NOT EXISTS vehicles (
  vehicle TEXT PRIMARY KEY, route TEXT, lat REAL, lon REAL, speed_kmh REAL,
  heading REAL, last_t REAL, surface TEXT, surface_temp REAL, gloss REAL,
  frames INTEGER DEFAULT 0, hazards_seen INTEGER DEFAULT 0);
"""

MIGRATIONS = [
    "ALTER TABLE cells ADD COLUMN gloss REAL",
    "ALTER TABLE cells ADD COLUMN texture REAL",
    "ALTER TABLE cells ADD COLUMN site_id TEXT",
    "ALTER TABLE clearances ADD COLUMN site_name TEXT",
    "ALTER TABLE clearances ADD COLUMN dispatch_crew TEXT",
    "ALTER TABLE clearances ADD COLUMN verified_passes INTEGER DEFAULT 3",
]


def cell_id(lat: float, lon: float) -> str:
    dy = CELL_M / 111_320.0
    dx = CELL_M / (111_320.0 * math.cos(math.radians(lat)))
    return f"{int(lat // dy)}:{int(lon // dx)}"


class Store:
    def __init__(self, path: str | Path = "polareye.db", sites: list[Site] | None = None):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        for sql in MIGRATIONS:
            try:
                self.db.execute(sql)
            except sqlite3.OperationalError:
                pass
        self.db.commit()
        self.lock = threading.Lock()
        self.sites = sites or []

    def add(self, r: dict) -> None:
        """r: {t?, vehicle, lat, lon, surface, confidence, gloss, texture?, surface_temp, scene?, route?, speed_kmh?, heading?}"""
        t = r.get("t") or time.time()
        vehicle = r.get("vehicle", "?")
        lat, lon = float(r["lat"]), float(r["lon"])
        extra = r.get("extra") if isinstance(r.get("extra"), dict) else {}
        gloss = _num(r.get("gloss"))
        texture = _num(r.get("texture", extra.get("texture")))
        temp = _num(r.get("surface_temp"))
        conf = float(r.get("confidence", 0.0))
        raw_surface = r["surface"]
        site = self.nearest_site(lat, lon)
        site_id = site.id if site else None

        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO readings(t,vehicle,lat,lon,surface,confidence,gloss,surface_temp,scene,extra) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (t, vehicle, lat, lon, raw_surface, conf, gloss, temp, r.get("scene"), json.dumps(extra)),
            )

            # Update vehicle telemetry table (skip manual ops desk entries)
            hazard = raw_surface in HAZARDS
            if vehicle != "ops-manual":
                v_prev = self.db.execute("SELECT frames, hazards_seen, route FROM vehicles WHERE vehicle=?", (vehicle,)).fetchone()
                frames = (v_prev["frames"] if v_prev else 0) + 1
                haz_seen = (v_prev["hazards_seen"] if v_prev else 0) + (1 if hazard else 0)
                route = r.get("route") or (v_prev["route"] if v_prev else None)
                self.db.execute(
                    "INSERT OR REPLACE INTO vehicles(vehicle,route,lat,lon,speed_kmh,heading,last_t,surface,surface_temp,gloss,frames,hazards_seen) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    (vehicle, route, lat, lon, _num(r.get("speed_kmh")) or 0.0, _num(r.get("heading")) or 0.0,
                     t, raw_surface, temp, gloss, frames, haz_seen),
                )

            c = cell_id(lat, lon)
            prev = self.db.execute("SELECT * FROM cells WHERE cell=?", (c,)).fetchone()
            votes = 0
            surface, cell_conf, cell_temp = raw_surface, conf, temp
            cell_gloss, cell_tex = gloss, texture
            first = (prev["first_hazard_t"] if prev and prev["first_hazard_t"] else t) if hazard else None

            if prev and prev["surface"] in HAZARDS and not hazard:
                # hysteresis: one clean frame is not proof of clearing (GPS jitter, cell edges, noise)
                votes = (prev["clear_votes"] or 0) + 1
                if votes < CLEAR_CONFIRM:
                    surface, cell_conf, cell_temp, first = (
                        prev["surface"], prev["confidence"], prev["surface_temp"], prev["first_hazard_t"]
                    )
                    cell_gloss, cell_tex = prev["gloss"], prev["texture"]
                else:
                    votes = 0
                    loc_info = _locator().describe_point(prev["lat"], prev["lon"], self.sites)
                    resolved_name = site.name.replace(" — ", " – ") if site else loc_info["display_name"]
                    target_key = site.name if site else loc_info["target_key"]
                    norm_target = _norm_key(target_key)
                    active_disps = self.db.execute(
                        "SELECT * FROM dispatches WHERE status IN ('open','dispatched','gritted')"
                    ).fetchall()
                    disp = None
                    for cand in active_disps:
                        if (
                            _norm_key(cand["target_key"]) == norm_target
                            or cand["cell"] == c
                            or (
                                cand["lat"] is not None
                                and cand["lon"] is not None
                                and _haversine(lat, lon, cand["lat"], cand["lon"]) <= 95.0
                            )
                        ):
                            disp = cand
                            break
                    disp_crew = disp["crew"] if disp else None
                    if disp:
                        self.db.execute(
                            "UPDATE dispatches SET status='verified', updated_t=?, resolved_t=? WHERE id=?",
                            (t, t, disp["id"]),
                        )
                    self.db.execute(
                        "INSERT INTO clearances(cell,lat,lon,was,hazard_since,cleared_t,vehicle,site_name,dispatch_crew,verified_passes) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (c, prev["lat"], prev["lon"], prev["surface"], prev["first_hazard_t"], t,
                         vehicle, resolved_name, disp_crew, CLEAR_CONFIRM),
                    )
            self.db.execute(
                "INSERT OR REPLACE INTO cells(cell,lat,lon,surface,confidence,surface_temp,t,vehicle,first_hazard_t,"
                "clear_votes,gloss,texture,site_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (c, lat, lon, surface, cell_conf, cell_temp, t, vehicle, first, votes, cell_gloss, cell_tex, site_id),
            )

    def dispatch_action(
        self,
        target_key: str,
        action: str,
        crew: str | None = None,
        note: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        surface: str | None = None,
        site_id: str | None = None,
        site_name: str | None = None,
        cell: str | None = None,
        now: float | None = None,
    ) -> dict:
        t = now or time.time()
        status_map = {
            "dispatch": "dispatched",
            "pretreat": "dispatched",
            "gritted": "gritted",
            "snooze": "snoozed",
            "reopen": "open",
        }
        if action not in status_map:
            raise ValueError(f"unsupported dispatch action: {action}")
        status = status_map[action]
        default_crew = DEFAULT_CREWS[2] if surface in ("snow", "slush", "obstruction") else DEFAULT_CREWS[0]
        act_label = "pre-treat" if action == "pretreat" else ("plough/clear" if surface in ("snow", "slush", "obstruction") else "grit")

        norm_target = _norm_key(target_key)
        with self.lock, self.db:
            prev = self.db.execute("SELECT * FROM dispatches WHERE target_key=?", (target_key,)).fetchone()
            if not prev:
                for row_cand in self.db.execute("SELECT * FROM dispatches").fetchall():
                    if _norm_key(row_cand["target_key"]) == norm_target:
                        prev = row_cand
                        break
            created_t = prev["created_t"] if prev else t
            final_crew = crew or (prev["crew"] if prev and prev["crew"] else default_crew)
            final_note = note if note is not None else (prev["note"] if prev else "")
            final_lat = lat if lat is not None else (prev["lat"] if prev else None)
            final_lon = lon if lon is not None else (prev["lon"] if prev else None)
            final_surface = surface or (prev["surface"] if prev else "black_ice")
            final_site_id = site_id if site_id is not None else (prev["site_id"] if prev else None)
            final_site_name = site_name if site_name is not None else (prev["site_name"] if prev else target_key)
            final_cell = cell if cell is not None else (prev["cell"] if prev else None)

            if prev:
                self.db.execute(
                    "UPDATE dispatches SET status=?, crew=?, action=?, note=?, updated_t=?, resolved_t=NULL, "
                    "surface=COALESCE(?, surface) WHERE id=?",
                    (status, final_crew, act_label, final_note, t, surface, prev["id"]),
                )
            else:
                self.db.execute(
                    "INSERT INTO dispatches(target_key,site_id,site_name,cell,lat,lon,surface,status,crew,action,note,created_t,updated_t) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (target_key, final_site_id, final_site_name, final_cell, final_lat, final_lon, final_surface,
                     status, final_crew, act_label, final_note, created_t, t),
                )
            row = self.db.execute("SELECT * FROM dispatches WHERE target_key=?", (target_key,)).fetchone()
            return dict(row)

    def dispatches(self) -> list[dict]:
        with self.lock:
            return [dict(x) for x in self.db.execute("SELECT * FROM dispatches ORDER BY updated_t DESC").fetchall()]

    def readings(self, since_s: float = 3600, limit: int = 5000, now: float | None = None) -> list[dict]:
        now = now or time.time()
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM readings WHERE t>=? ORDER BY t DESC LIMIT ?",
                (now - since_s, limit),
            ).fetchall()
            return [dict(x) for x in rows]

    def cells(self) -> list[dict]:
        with self.lock:
            rows = [dict(x) for x in self.db.execute("SELECT * FROM cells").fetchall()]
        loc = _locator()
        for d in rows:
            d["vehicle_label"] = _pretty_vehicle(d.get("vehicle"))
            if d["surface"] in HAZARDS:
                info = loc.describe_point(d["lat"], d["lon"], self.sites)
                d["location"] = info["display_name"]
        return rows

    def clearances(self, limit: int = 200) -> list[dict]:
        with self.lock:
            rows = [dict(x) for x in self.db.execute("SELECT * FROM clearances ORDER BY cleared_t DESC LIMIT ?", (limit,)).fetchall()]
        loc = _locator()
        for d in rows:
            d["vehicle_label"] = _pretty_vehicle(d.get("vehicle"))
            if not d.get("site_name") or _RAW_CELL_RE.match(str(d["site_name"])):
                d["site_name"] = loc.describe_point(d["lat"], d["lon"], self.sites)["display_name"]
        return rows

    def vehicles(self, now: float | None = None, online_s: float = 45.0) -> list[dict]:
        now = now or time.time()
        with self.lock:
            rows = self.db.execute("SELECT * FROM vehicles ORDER BY vehicle").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                age_s = max(0.0, now - (d["last_t"] or 0.0))
                d["age_s"] = round(age_s, 1)
                d["online"] = age_s <= online_s
                d["vehicle_label"] = _pretty_vehicle(d.get("vehicle"))
                out.append(d)
            return out

    def nearest_site(self, lat: float, lon: float, max_m: float = 75.0) -> Site | None:
        best, bd = None, max_m
        for s in self.sites:
            d = _haversine(lat, lon, s.lat, s.lon)
            if d < bd:
                best, bd = s, d
        return best

    def priorities(self, now: float | None = None, include_snoozed: bool = False) -> list[dict]:
        """Current hazards spatially clustered & ranked for crew dispatch.

        All nearby hazard cells (within ~95 m or anchored to the same Site) merge into a
        single dispatchable street segment or transit stop zone. Every cluster receives
        a human-readable Latvian street intersection, bridge ramp, or transit stop name
        (never raw row:col cell IDs), and dispatch state is resolved post-clustering.
        """
        now = now or time.time()
        disps = self.dispatches()
        disp_by_norm = {_norm_key(d["target_key"]): d for d in disps}
        disp_by_cell = {d["cell"]: d for d in disps if d.get("cell")}
        loc = _locator()

        raw_haz: list[dict] = []
        for c in self.cells():
            if c["surface"] not in HAZARDS:
                continue
            site = self.nearest_site(c["lat"], c["lon"])
            pt_info = loc.describe_point(c["lat"], c["lon"], self.sites)
            kind = site.kind if site else pt_info["kind"]
            traffic = site.foot_traffic if site else pt_info["foot_traffic"]
            age = max(0.0, (now - c["t"]) / 60.0)
            score = priority_score(DANGER[Surface(c["surface"])], c["confidence"], kind, traffic, age)
            raw_haz.append({
                **c,
                "site_id": site.id if site else None,
                "kind": kind,
                "foot_traffic": traffic,
                "incidents": site.incidents if site else pt_info["incidents"],
                "age_min": round(age, 1),
                "score": score,
            })

        if not raw_haz:
            return []

        parent = list(range(len(raw_haz)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(raw_haz)):
            for j in range(i + 1, len(raw_haz)):
                same_site = raw_haz[i]["site_id"] is not None and raw_haz[i]["site_id"] == raw_haz[j]["site_id"]
                if same_site or _haversine(raw_haz[i]["lat"], raw_haz[i]["lon"], raw_haz[j]["lat"], raw_haz[j]["lon"]) <= 95.0:
                    parent[find(i)] = find(j)

        clusters: dict[int, list[dict]] = {}
        for i, o in enumerate(raw_haz):
            clusters.setdefault(find(i), []).append(o)

        res: list[dict] = []
        seen_keys: dict[str, tuple[float, float]] = {}

        # Process highest-severity clusters first so deterministic disambiguation preserves primary zone keys
        ordered_clusters = sorted(
            clusters.values(),
            key=lambda mems: (
                -max(DANGER[Surface(m["surface"])] for m in mems),
                -max(m["score"] for m in mems),
            ),
        )

        for members in ordered_clusters:
            members_sorted = sorted(members, key=lambda x: (-DANGER[Surface(x["surface"])], -x["score"]))
            rep = dict(members_sorted[0])
            info = loc.describe_cluster(members, self.sites)
            target_key = info["target_key"]
            display_base = info["display_name"]

            # Disambiguate rare collisions >180 m apart on the same long street
            norm_k = _norm_key(target_key)
            if norm_k in seen_keys and _haversine(info["lat"], info["lon"], *seen_keys[norm_k]) > 180.0:
                stop_suffix = info["stop_name"] or _quadrant(info["lat"], info["lon"])
                if stop_suffix and stop_suffix.lower() not in display_base.lower():
                    target_key = f"{target_key} ({stop_suffix})"
                    display_base = f"{display_base} ({stop_suffix})"
                else:
                    quad = _quadrant(info["lat"], info["lon"])
                    target_key = f"{target_key} ({quad})"
                    display_base = f"{display_base} ({quad})"
                norm_k = _norm_key(target_key)
            seen_keys[norm_k] = (info["lat"], info["lon"])

            n_cells = len(members)
            member_cells = [m["cell"] for m in members]
            same_surf_temps = [
                m["surface_temp"]
                for m in members
                if m["surface"] == rep["surface"] and m.get("surface_temp") is not None
            ]
            if same_surf_temps:
                rep["surface_temp"] = min(same_surf_temps)
            rep_site = info["site_obj"]
            kind = rep_site.kind if rep_site else info["kind"]
            traffic = rep_site.foot_traffic if rep_site else info["foot_traffic"]
            incidents = rep_site.incidents if rep_site else info["incidents"]
            rep_score = priority_score(DANGER[Surface(rep["surface"])], rep["confidence"], kind, traffic, rep["age_min"])

            disp = disp_by_norm.get(norm_k)
            if not disp:
                for mc in member_cells:
                    if mc in disp_by_cell:
                        disp = disp_by_cell[mc]
                        break
            if not disp:
                for cand in disps:
                    if (
                        cand.get("lat") is not None
                        and cand.get("lon") is not None
                        and cand["status"] in ("open", "dispatched", "gritted", "snoozed")
                        and _haversine(info["lat"], info["lon"], cand["lat"], cand["lon"]) <= 95.0
                    ):
                        disp = cand
                        break

            disp_status = disp["status"] if disp else "open"
            if disp_status == "verified":
                disp_status = "open"

            zone_label = f"{display_base} ({n_cells} cells)" if n_cells > 1 else display_base
            entry = {
                **rep,
                "target_key": target_key,
                "site_id": rep_site.id if rep_site else None,
                "site": zone_label,
                "kind": kind,
                "foot_traffic": traffic,
                "incidents": incidents,
                "score": rep_score,
                "cells": n_cells,
                "member_cells": member_cells,
                "street_cls": info["street_cls"],
                "street_bridge": info["street_bridge"],
                "is_intersection": info["is_intersection"],
                "stop_dist": info["stop_dist"],
                "vehicle_label": _pretty_vehicle(rep.get("vehicle")),
                "action": (
                    "grit"
                    if "ice" in rep["surface"] or rep["surface"] == "frost_risk"
                    else "plough/clear"
                ),
                "dispatch_status": disp_status,
                "crew": disp["crew"] if disp and disp_status != "open" else None,
                "dispatch_note": disp["note"] if disp and disp_status != "open" else "",
                "dispatch_updated_t": disp["updated_t"] if disp and disp_status != "open" else None,
            }
            entry["reasons"] = _priority_reasons(entry)
            res.append(entry)

        res.sort(key=lambda x: -x["score"])
        if not include_snoozed:
            res = [x for x in res if x["dispatch_status"] != "snoozed"]
        return res

    def overview(self, now: float | None = None, window_s: float = 3600.0) -> dict:
        """Single source of truth for KPIs, queue, fleet, cells, surface breakdown, and timeline."""
        now = now or time.time()
        all_prio = self.priorities(now=now, include_snoozed=True)
        prio = [p for p in all_prio if p["dispatch_status"] != "snoozed"]
        snoozed = [p for p in all_prio if p["dispatch_status"] == "snoozed"]
        cells = self.cells()
        clearances = self.clearances()
        vehicles = self.vehicles(now=now)
        reads = self.readings(since_s=window_s * 2, limit=5000, now=now)

        curr_reads = [r for r in reads if r["t"] >= now - window_s]
        prev_reads = [r for r in reads if r["t"] < now - window_s]

        temps = [c["surface_temp"] for c in cells if c.get("surface_temp") is not None]
        avg_temp = round(sum(temps) / len(temps), 1) if temps else None

        counts = {s: 0 for s in SURFACE_ORDER}
        for c in cells:
            s = c["surface"]
            counts[s] = counts.get(s, 0) + 1
        surface_breakdown = [
            {"surface": s, "count": counts.get(s, 0), "pct": round(100.0 * counts.get(s, 0) / max(1, len(cells)), 1)}
            for s in SURFACE_ORDER
        ]

        # Build 12 evenly spaced timeline buckets over window_s
        n_bins = 12
        start_t = now - window_s
        step = window_s / n_bins
        buckets = []
        for i in range(n_bins):
            b0, b1 = start_t + i * step, start_t + (i + 1) * step
            sub = [r for r in curr_reads if b0 <= r["t"] < b1 or (i == n_bins - 1 and r["t"] == b1)]
            b_temps = [r["surface_temp"] for r in sub if r.get("surface_temp") is not None]
            haz_n = sum(1 for r in sub if r["surface"] in HAZARDS)
            ice_n = sum(1 for r in sub if r["surface"] in ("black_ice", "ice_likely"))
            tm = time.localtime(b1)
            if b_temps:
                srt = sorted(b_temps)
                p5 = srt[max(0, min(len(srt) - 1, round(0.05 * (len(srt) - 1))))]
                mn = srt[0]
            else:
                p5 = mn = None
            buckets.append({
                "t": round(b1, 1),
                "label": f"{tm.tm_hour:02d}:{tm.tm_min:02d}",
                "total": len(sub),
                "hazards": haz_n,
                "black_ice": ice_n,
                "avg_temp": round(sum(b_temps) / len(b_temps), 1) if b_temps else None,
                "p5_temp": round(p5, 1) if p5 is not None else None,
                "min_temp": round(mn, 1) if mn is not None else None,
            })

        black_ice_targets = sum(1 for p in prio if p["surface"] == Surface.BLACK_ICE.value)
        ice_likely_targets = sum(1 for p in prio if p["surface"] == Surface.ICE_LIKELY.value)
        dispatched_count = sum(1 for p in prio if p["dispatch_status"] in ("dispatched", "gritted"))
        kpis = {
            "black_ice_targets": black_ice_targets,
            "ice_likely_targets": ice_likely_targets,
            "ice_alert_targets": black_ice_targets + ice_likely_targets,
            "black_ice_cells": sum(1 for c in cells if c["surface"] == Surface.BLACK_ICE.value),
            "open_hazards": len(prio),
            "dispatched_count": dispatched_count,
            "unassigned_count": len(prio) - dispatched_count,
            "snoozed_count": len(snoozed),
            "cleared_count": len(clearances),
            "vehicles_online": sum(1 for v in vehicles if v["online"]),
            "vehicles_total": len(vehicles),
            "readings_window": len(curr_reads),
            "readings_prev_window": len(prev_reads),
            "avg_surface_temp": avg_temp,
            "total_cells": len(cells),
        }
        return {
            "generated_at": now,
            "kpis": kpis,
            "priorities": prio,
            "snoozed": snoozed,
            "cells": cells,
            "clearances": clearances,
            "vehicles": vehicles,
            "surface_breakdown": surface_breakdown,
            "timeline": buckets,
        }

    def reset(self) -> None:
        with self.lock, self.db:
            self.db.executescript(
                "DELETE FROM readings; DELETE FROM cells; DELETE FROM clearances; "
                "DELETE FROM dispatches; DELETE FROM vehicles;"
            )

    def seed_fixture(self, now: float | None = None) -> dict:
        """Populate a deterministic Riga winter snapshot with known totals for QA."""
        from .sensors import RIGA_ROUTES

        now = now or time.time()
        self.reset()

        # Select road-snapped coordinates directly from official GTFS routes & sites
        r_bus3_key = "Bus 3 · Daugavgrīva – Pļavnieki"
        r_bus22_key = "Bus 22 · Abrenes iela – Lidosta"
        r_tram1_key = "Tram 1 · Imanta – Jugla"
        r_bus3 = RIGA_ROUTES.get(r_bus3_key) or next(iter(RIGA_ROUTES.values()))
        r_tram1 = RIGA_ROUTES.get(r_tram1_key) or r_bus3
        r_bus22 = RIGA_ROUTES.get(r_bus22_key) or r_bus3

        akmens_base = (56.945654, 24.105251)
        akmens_c2 = next(
            (pt for pt in r_bus22 if 31.0 <= _haversine(*akmens_base, *pt) <= 55.0 and cell_id(*pt) != cell_id(*akmens_base)),
            (56.94545, 24.10475),
        )
        obs_pt = (56.944250, 24.115500)
        # Pick 3 distinct calm road vertices inside central Riga well away (> 100 m) from hazard/wet sites
        busy = [
            (56.955317, 24.116029), (56.945693, 24.113909), (56.956841, 24.111252),
            (56.950685, 24.116397), (56.947391, 24.119384), (56.959806, 24.129194),
            (56.954783, 24.098888), akmens_base, akmens_c2, obs_pt,
            (56.954420, 24.125847), (56.951920, 24.113664),
        ]
        used_cids = {cell_id(*p) for p in busy}
        calm_pts = []
        for route in (r_bus3, r_tram1, r_bus22):
            for pt in route:
                if not (56.942 <= pt[0] <= 56.963 and 24.095 <= pt[1] <= 24.135):
                    continue
                cid = cell_id(*pt)
                if cid not in used_cids and all(_haversine(*pt, *b) > 100.0 for b in busy):
                    calm_pts.append(pt)
                    used_cids.add(cid)
                    busy.append(pt)
                    break
        while len(calm_pts) < 3:
            calm_pts.append(r_bus3[len(calm_pts) * 20 % len(r_bus3)])

        # 1. Esplanāde clearance history: Crew 1 gritted initial black_ice, then Tram 1 verified 3 clean passes
        self.add({
            "t": now - 3180, "vehicle": "bus-3", "route": r_bus3_key,
            "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
            "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.3,
        })
        self.add({
            "t": now - 3160, "vehicle": "bus-3", "route": r_bus3_key,
            "lat": 56.955317, "lon": 24.116029, "speed_kmh": 22.0, "heading": 195.0,
            "surface": "black_ice", "confidence": 0.91, "gloss": 0.44, "texture": 0.055, "surface_temp": -2.4,
        })
        self.dispatch_action(
            target_key="Esplanāde — Kalpaka bulv.",
            action="gritted",
            crew="Crew 1 · Gritter 04",
            note="Gritted bus bay and crossing",
            lat=56.955317,
            lon=24.116029,
            surface="black_ice",
            site_id="s10",
            site_name="Esplanāde — Kalpaka bulv.",
            cell=cell_id(56.955317, 24.116029),
            now=now - 2900,
        )
        for off, temp in ((2500, 0.8), (1850, 1.3), (1200, 1.7)):
            self.add({
                "t": now - off, "vehicle": "tram-1", "route": r_tram1_key,
                "lat": 56.955317, "lon": 24.116029, "speed_kmh": 21.5, "heading": 195.0,
                "surface": "dry", "confidence": 0.90, "gloss": 0.04, "texture": 0.20, "surface_temp": temp,
            })

        # 2. Active hazard targets & balanced warm/cold corridor history across every 5-min bucket
        samples = [
            # Warm salted main arterials & wet crossings paired with sub-zero Akmens bridge deck passes
            {"t": now - 3150, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.950685, "lon": 24.116397, "speed_kmh": 21.0, "heading": 135.0,
             "surface": "dry", "confidence": 0.92, "gloss": 0.02, "texture": 0.21, "surface_temp": 2.4},
            {"t": now - 2950, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": 56.945693, "lon": 24.113909, "speed_kmh": 20.0, "heading": 268.0,
             "surface": "wet", "confidence": 0.81, "gloss": 0.33, "texture": 0.072, "surface_temp": 2.2},
            {"t": now - 2850, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.92, "gloss": 0.45, "texture": 0.052, "surface_temp": -2.5},
            {"t": now - 2800, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.4},
            {"t": now - 2350, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.956841, "lon": 24.111252, "speed_kmh": 21.0, "heading": 152.0,
             "surface": "wet", "confidence": 0.77, "gloss": 0.31, "texture": 0.075, "surface_temp": 1.9},
            {"t": now - 2300, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.93, "gloss": 0.46, "texture": 0.051, "surface_temp": -2.6},
            {"t": now - 2260, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.3},
            {"t": now - 1720, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.91, "gloss": 0.45, "texture": 0.053, "surface_temp": -2.4},
            {"t": now - 1700, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.950685, "lon": 24.116397, "speed_kmh": 20.5, "heading": 135.0,
             "surface": "dry", "confidence": 0.92, "gloss": 0.02, "texture": 0.21, "surface_temp": 2.1},
            {"t": now - 1400, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": calm_pts[0][0], "lon": calm_pts[0][1], "speed_kmh": 23.0, "heading": 42.0,
             "surface": "dry", "confidence": 0.90, "gloss": 0.03, "texture": 0.20, "surface_temp": 2.0},
            {"t": now - 1350, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.92, "gloss": 0.45, "texture": 0.052, "surface_temp": -2.5},
            {"t": now - 1310, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.4},
            # Centrālā stacija — Origo (slush) + concurrent warm arterial & cold bridge pass
            {"t": now - 1050, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.947391, "lon": 24.119384, "speed_kmh": 16.0, "heading": 38.0,
             "surface": "slush", "confidence": 0.78, "gloss": 0.21, "texture": 0.11, "surface_temp": 0.2},
            {"t": now - 1030, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.950685, "lon": 24.116397, "speed_kmh": 21.0, "heading": 135.0,
             "surface": "dry", "confidence": 0.92, "gloss": 0.02, "texture": 0.21, "surface_temp": 2.2},
            {"t": now - 950, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.93, "gloss": 0.46, "texture": 0.050, "surface_temp": -2.6},
            # Autoosta / Centrāltirgus curb snowbank obstruction
            {"t": now - 920, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": obs_pt[0], "lon": obs_pt[1], "speed_kmh": 14.0, "heading": 115.0,
             "surface": "obstruction", "confidence": 0.85, "gloss": 0.07, "texture": 0.23, "surface_temp": -1.4},
            {"t": now - 880, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.4},
            # Brīvības — Matīsa (snow) + concurrent warm dry arterial pass
            {"t": now - 780, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.959806, "lon": 24.129194, "speed_kmh": 18.0, "heading": 225.0,
             "surface": "snow", "confidence": 0.86, "gloss": 0.04, "texture": 0.16, "surface_temp": -1.5},
            {"t": now - 760, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.3},
            {"t": now - 740, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.950685, "lon": 24.116397, "speed_kmh": 21.0, "heading": 135.0,
             "surface": "dry", "confidence": 0.92, "gloss": 0.02, "texture": 0.21, "surface_temp": 2.1},
            # Vanšu tilts (ice_likely near 0 C) + cold bridge & warm arterial baseline
            {"t": now - 620, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": 56.954783, "lon": 24.098888, "speed_kmh": 26.0, "heading": 72.0,
             "surface": "ice_likely", "confidence": 0.72, "gloss": 0.36, "texture": 0.068, "surface_temp": -0.1},
            {"t": now - 610, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.93, "gloss": 0.46, "texture": 0.050, "surface_temp": -2.5},
            {"t": now - 595, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.950685, "lon": 24.116397, "speed_kmh": 21.0, "heading": 135.0,
             "surface": "dry", "confidence": 0.92, "gloss": 0.02, "texture": 0.21, "surface_temp": 2.4},
            # Akmens tilts (2 cells along bridge deck, black_ice, unassigned) + warm dry arterial baseline
            {"t": now - 420, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.94, "gloss": 0.47, "texture": 0.049, "surface_temp": -2.7},
            {"t": now - 405, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.5},
            {"t": now - 390, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_c2[0], "lon": akmens_c2[1], "speed_kmh": 23.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.89, "gloss": 0.43, "texture": 0.056, "surface_temp": -2.4},
            # K. Barona — Ģertrūdes (black_ice, dispatched to Crew 2)
            {"t": now - 240, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.954420, "lon": 24.125847, "speed_kmh": 19.0, "heading": 38.0,
             "surface": "black_ice", "confidence": 0.90, "gloss": 0.42, "texture": 0.058, "surface_temp": -2.2},
            # Warm corridor dry baseline reading to contrast sub-zero pockets in timeline buckets
            {"t": now - 210, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.3},
            {"t": now - 160, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": 56.950685, "lon": 24.116397, "speed_kmh": 21.0, "heading": 135.0,
             "surface": "dry", "confidence": 0.92, "gloss": 0.02, "texture": 0.21, "surface_temp": 2.1},
            # Recent black_ice bridge pass + calm corridor passes (keeps bus-22 vehicle dot on calm_pts[2])
            {"t": now - 25, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": akmens_base[0], "lon": akmens_base[1], "speed_kmh": 24.0, "heading": 242.0,
             "surface": "black_ice", "confidence": 0.94, "gloss": 0.47, "texture": 0.049, "surface_temp": -2.7},
            {"t": now - 18, "vehicle": "tram-1", "route": r_tram1_key,
             "lat": calm_pts[1][0], "lon": calm_pts[1][1], "speed_kmh": 19.5, "heading": 225.0,
             "surface": "dry", "confidence": 0.91, "gloss": 0.01, "texture": 0.22, "surface_temp": 1.6},
            {"t": now - 14, "vehicle": "bus-22", "route": r_bus22_key,
             "lat": calm_pts[2][0], "lon": calm_pts[2][1], "speed_kmh": 25.0, "heading": 15.0,
             "surface": "dry", "confidence": 0.89, "gloss": 0.02, "texture": 0.19, "surface_temp": 1.8},
            {"t": now - 10, "vehicle": "bus-3", "route": r_bus3_key,
             "lat": 56.951920, "lon": 24.113664, "speed_kmh": 22.0, "heading": 35.0,
             "surface": "dry", "confidence": 0.93, "gloss": 0.02, "texture": 0.20, "surface_temp": 2.1},
        ]
        for s in samples:
            self.add(s)

        # Pre-dispatch K. Barona — Ģertrūdes to Crew 2
        self.dispatch_action(
            target_key="K. Barona — Ģertrūdes",
            action="dispatch",
            crew="Crew 2 · Spreader 07",
            note="En route from Brīvības depot",
            lat=56.954420,
            lon=24.125847,
            surface="black_ice",
            site_id="s8",
            site_name="K. Barona — Ģertrūdes",
            cell=cell_id(56.954420, 24.125847),
            now=now - 40,
        )

        return {
            "black_ice_targets": 2,
            "ice_alert_targets": 3,
            "open_hazards": 6,
            "dispatched_count": 1,
            "unassigned_count": 5,
            "cleared_count": 1,
            "vehicles_online": 3,
            "vehicles_total": 3,
            "total_cells": 15,
        }


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def load_sites(path: str | Path) -> list[Site]:
    with open(path, encoding="utf-8") as f:
        return [Site(**s) for s in json.load(f)]
