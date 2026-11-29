"""Dashboard server (stdlib only, runs on a laptop or a small VPS).

GET  /                    dashboard (web/index.html)
GET  /styles.css          dashboard stylesheet
GET  /app.js              dashboard client script
GET  /favicon.svg         app icon
GET  /api/overview        single-source KPIs, queue, fleet, cells, clearances, timeline
POST /api/readings        list of readings from vehicles
GET  /api/readings?since=seconds
GET  /api/priorities      ranked crew dispatch list
GET  /api/clearances      log of hazards that a later vehicle saw cleared
GET  /api/cells           latest 30m cell states
GET  /api/vehicles        live fleet telemetry
POST /api/dispatch        persist crew dispatch / gritted / snooze / reopen / pre-treat action
GET  /api/risk            IR-corrected weather risk forecast per site
GET  /api/lab/tiles       interactive optical Sensor Lab evaluation
GET  /api/sim | POST      demo simulation status & controls (when enabled)
"""
from __future__ import annotations

import gzip
import json
import mimetypes
import os
import socket
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import lab as L
from . import risk as R
from .raster import load_raster
from .realtime import LiveFeedManager
from .sensors import RIGA_ROUTES, ROUTE_META, _haversine
from .store import HAZARDS, Store, load_sites


def _try_get_engine():
    """Return local VisionEngine when heavy ML deps are installed, else None."""
    try:
        from .vision_engine import get_engine
        return get_engine()
    except ImportError:
        return None


def _load_static_json(path: Path, default: dict) -> dict:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default

DATA = Path(__file__).resolve().parent.parent / "data"
WEB = Path(__file__).resolve().parent.parent / "web"
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class RiskCache:
    def __init__(self, store: Store, source: str = "auto", ttl: float = 900):
        self.store, self.source, self.ttl = store, source, ttl
        reg_path = DATA / "riga_region.json"
        self.region_sites = load_sites(reg_path) if reg_path.exists() else list(store.sites)
        self.events = R.load_historical_events(DATA / "historical_events.json")
        self.live_cache: dict[str, tuple[float, dict[str, list[dict]], str]] = {}
        self.archive_cache: dict[tuple[str, str], dict[str, list[dict]]] = {}
        self.lock = threading.Lock()

    def _sites_for(self, scope: str):
        return self.region_sites if scope == "region" and self.region_sites else self.store.sites

    def _nearest_region_id(self, lat: float, lon: float) -> str | None:
        if not self.region_sites:
            return None
        return min(self.region_sites, key=lambda r: _haversine(lat, lon, r.lat, r.lon)).id

    def _live_weather_map(self, scope: str, scenario: str) -> tuple[dict[str, list[dict]], str]:
        sites = self._sites_for(scope)
        now = time.time()
        cache_key = f"{scope}:{scenario}"
        with self.lock:
            cached = self.live_cache.get(cache_key)
            if cached and (now - cached[0]) < self.ttl:
                return cached[1], cached[2]

        by_site: dict[str, list[dict]] | None = None
        used = "demo"
        if self.source in ("auto", "open-meteo") and scenario == "freeze_thaw":
            try:
                by_site = R.fetch_open_meteo_region(sites)
                used = "open-meteo-region"
            except Exception:
                by_site = None
        elif self.source not in ("auto", "open-meteo", "demo"):
            rows = R.load_hourly_json(self.source)
            by_site = {s.id: rows for s in sites}
            used = self.source

        if not by_site:
            demo_rows = R.demo_weather(scenario=scenario)
            by_site = {s.id: demo_rows for s in sites}
            used = "demo"

        with self.lock:
            self.live_cache[cache_key] = (now, by_site, used)
        return by_site, used

    def _archive_weather_map(self, date_str: str, scope: str) -> dict[str, list[dict]]:
        key = (date_str, scope)
        with self.lock:
            if key in self.archive_cache:
                return self.archive_cache[key]
        sites = self._sites_for(scope)
        by_site = R.fetch_open_meteo_archive_region(sites, date_str)
        with self.lock:
            self.archive_cache[key] = by_site
        return by_site

    def get(self, mode: str = "live", event: str = "", date_str: str = "",
            scope: str = "region", scenario: str = "freeze_thaw") -> dict:
        if scope not in ("region", "stops"):
            scope = "region"
        if scenario not in R.SCENARIOS:
            scenario = "freeze_thaw"
        sites = self._sites_for(scope)
        used = "demo"
        period_label = "Live 24h"
        ir_bias, ir_samples = 0.0, 0
        live_by_site: dict[str, str] = {}

        if mode == "event" and event in self.events:
            ev = self.events[event]
            raw_map = ev["by_site"]
            by_site = {}
            for s in sites:
                if s.id in raw_map:
                    by_site[s.id] = raw_map[s.id]
                else:
                    rid = self._nearest_region_id(s.lat, s.lon)
                    by_site[s.id] = raw_map.get(rid) or next(iter(raw_map.values()))
            used = "archive-region"
            period_label = ev["label"]
        elif mode == "date" and date_str:
            try:
                by_site = self._archive_weather_map(date_str, scope)
                used = "archive-region"
                period_label = date_str
            except Exception:
                mode = "live"
                by_site, used = self._live_weather_map(scope, scenario)
                period_label = "Live 24h"
        else:
            mode = "live"
            by_site, used = self._live_weather_map(scope, scenario)
            period_label = "Live 24h" if used != "demo" else f"Demo · {scenario.replace('_', ' ')}"

        ref_weather = by_site[sites[0].id] if sites and sites[0].id in by_site else R.demo_weather(scenario=scenario)

        if mode == "live":
            recent = self.store.readings(since_s=1800)
            ir_bias, ir_samples = R.compute_ir_bias(recent, ref_weather[0]) if ref_weather else (0.0, 0)
            for p in self.store.priorities():
                if p.get("site_id"):
                    if scope == "stops":
                        live_by_site[p["site_id"]] = p["surface"]
                    else:
                        rid = self._nearest_region_id(p["lat"], p["lon"])
                        if rid and rid not in live_by_site:
                            live_by_site[rid] = p["surface"]

        out_sites = []
        for s in sites:
            w_rows = by_site.get(s.id, ref_weather)
            live_surf = live_by_site.get(s.id) if mode == "live" else None
            hours = R.hourly_risk(w_rows, s, ir_bias=ir_bias, live_surface=live_surf)
            peak = max(hours, key=lambda h: h["risk"])
            out_sites.append({
                **asdict(s),
                "hours": hours,
                "peak_risk": peak["risk"],
                "peak_time": peak["time"],
                "now_risk": hours[0]["risk"],
                "live_surface": live_surf,
            })

        catalog = [
            {"id": k, "label": v["label"], "start_time": v["start_time"], "summary": v.get("summary", "")}
            for k, v in self.events.items()
        ]
        return {
            "source": used,
            "mode": mode,
            "event": event if mode == "event" else "",
            "date": date_str if mode == "date" else "",
            "scope": scope,
            "scenario": scenario,
            "period_label": period_label,
            "events_catalog": catalog,
            "ir_bias_c": ir_bias,
            "ir_samples": ir_samples,
            "generated": time.time(),
            "weather": ref_weather,
            "sites": out_sites,
        }


def make_handler(store: Store, risk: RiskCache, sim_ctrl=None, feeds: LiveFeedManager | None = None):
    if feeds is None:
        if sim_ctrl and getattr(sim_ctrl, "feeds", None) is not None:
            feeds = sim_ctrl.feeds
        else:
            feeds = LiveFeedManager(online=(risk.source != "demo"))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200, cache_control="no-store"):
            body = json.dumps(obj, separators=(",", ":")).encode()
            use_gzip = "gzip" in self.headers.get("Accept-Encoding", "").lower() and len(body) > 2048
            if use_gzip:
                body = gzip.compress(body, compresslevel=5)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", cache_control)
            if use_gzip:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, rel_path: str, send_body: bool = True):
            rel = "index.html" if rel_path in ("", "/") else rel_path.lstrip("/")
            web_root = WEB.resolve()
            try:
                target = (web_root / rel).resolve()
            except ValueError:
                return self._json({"error": "invalid path"}, 400)
            if not target.is_relative_to(web_root) or not target.is_file():
                return self._json({"error": "not found"}, 404)
            ctype = STATIC_TYPES.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            body = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if target.suffix.lower() in (".html", ".htm"):
                self.send_header("Cache-Control", "no-cache")
            else:
                self.send_header("Cache-Control", "public, max-age=3600")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if send_body:
                self.wfile.write(body)

        def do_HEAD(self):
            u = urlparse(self.path)
            if (
                u.path in ("/", "/index.html", "/styles.css", "/app.js", "/favicon.svg",
                           "/vision.css", "/vision.js")
                or u.path.startswith("/samples/")
            ):
                self._serve_static(u.path, send_body=False)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()

        def _read_json(self, max_bytes: int = 20 * 1024 * 1024) -> dict | list:
            n = int(self.headers.get("Content-Length", 0))
            if n > max_bytes:
                raise ValueError(f"payload too large ({n} > {max_bytes})")
            return json.loads(self.rfile.read(n) if n > 0 else b"{}")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if (
                u.path in ("/", "/index.html", "/styles.css", "/app.js", "/favicon.svg",
                           "/vision.css", "/vision.js")
                or u.path.startswith("/samples/")
            ):
                self._serve_static(u.path)
            elif u.path == "/api/overview":
                win = float(q.get("window", ["3600"])[0])
                self._json(store.overview(window_s=win))
            elif u.path == "/api/readings":
                self._json(store.readings(float(q.get("since", ["3600"])[0])))
            elif u.path == "/api/priorities":
                self._json(store.priorities())
            elif u.path == "/api/clearances":
                self._json(store.clearances())
            elif u.path == "/api/cells":
                self._json(store.cells())
            elif u.path == "/api/vehicles":
                self._json(store.vehicles())
            elif u.path == "/api/routes":
                self._json(RIGA_ROUTES)
            elif u.path == "/api/transit":
                self._json([
                    {"name": name, **ROUTE_META.get(name, {"short": name, "kind": "bus", "vehicle": "", "color": "#0B63A3", "dark_color": "#38BDF8"}), "points": pts}
                    for name, pts in RIGA_ROUTES.items()
                ])
            elif u.path == "/api/stations":
                force = q.get("refresh", ["0"])[0] == "1"
                self._json(feeds.get_stations(force=force))
            elif u.path == "/api/live-fleet":
                force = q.get("refresh", ["0"])[0] == "1"
                self._json(feeds.get_fleet(force=force))
            elif u.path == "/api/sidewalks":
                force = q.get("refresh", ["0"])[0] == "1"
                self._json(feeds.get_sidewalks(force=force))
            elif u.path == "/api/risk":
                default_sc = sim_ctrl.scenario if sim_ctrl else "freeze_thaw"
                mode = q.get("mode", ["live"])[0]
                event = q.get("event", [""])[0]
                date_str = q.get("date", [""])[0]
                scope = q.get("scope", ["region"])[0]
                sc = q.get("scenario", [default_sc])[0]
                rk = risk.get(mode=mode, event=event, date_str=date_str, scope=scope, scenario=sc)
                st_pack = feeds.get_stations()
                rk["stations"] = st_pack.get("stations", [])
                rk["stations_source"] = st_pack.get("source")
                self._json(rk)
            elif u.path == "/api/raster/grid":
                self._json(load_raster().grid_payload(), cache_control="public, max-age=3600")
            elif u.path == "/api/raster/scores":
                default_sc = sim_ctrl.scenario if sim_ctrl else "freeze_thaw"
                mode = q.get("mode", ["live"])[0]
                event = q.get("event", [""])[0]
                date_str = q.get("date", [""])[0]
                sc = q.get("scenario", [default_sc])[0]
                rk = risk.get(mode=mode, event=event, date_str=date_str, scope="region", scenario=sc)
                live_cells = store.cells() if rk.get("mode") == "live" else None
                self._json(load_raster().score_24h(rk, live_cells=live_cells))
            elif u.path == "/api/lab/tiles":
                preset = q.get("preset", [""])[0]
                if preset in L.PRESETS:
                    p = L.PRESETS[preset]
                    states = p["states"]
                    temps = p["temps"]
                    air_temp = p["air_temp"]
                    rh = p["rh"]
                else:
                    states = q.get("states", ["dry,wet,ice"])[0].split(",")
                    temps = [float(x) for x in q.get("temps", ["-1.2,2.8,-2.2"])[0].split(",")]
                    air_temp = float(q.get("air_temp", ["-0.5"])[0])
                    rh = float(q.get("rh", ["88"])[0])
                gloss_th = float(q.get("gloss", ["0.25"])[0])
                use_tex = q.get("texture", ["1"])[0] not in ("0", "false", "False")
                seed = int(q.get("seed", ["0"])[0])
                self._json(L.evaluate_tiles(states, temps, gloss_th=gloss_th, use_texture=use_tex,
                                            seed=seed, air_temp=air_temp, rh=rh))
            elif u.path == "/api/evidence":
                surf = q.get("surface", ["black_ice"])[0]
                def _fopt(key_name: str) -> float | None:
                    raw = q.get(key_name, [""])[0]
                    if not raw:
                        return None
                    try:
                        return float(raw)
                    except ValueError:
                        return None
                self._json(
                    L.render_evidence(
                        surface=surf,
                        temp=_fopt("temp"),
                        gloss=_fopt("gloss"),
                        texture=_fopt("texture"),
                        seed_key=q.get("key", [""])[0],
                    ),
                    cache_control="public, max-age=300",
                )
            elif u.path == "/api/sim":
                self._json(sim_ctrl.status() if sim_ctrl else {"enabled": False})
            elif u.path == "/api/vision/status":
                eng = _try_get_engine()
                if eng is not None:
                    manifest = eng.load_manifest()
                    self._json({**eng.status(), "sample_count": len(manifest.get("samples", []))}, cache_control="no-cache")
                else:
                    manifest = _load_static_json(WEB / "samples" / "manifest.json", {"samples": []})
                    self._json(
                        {"ready": True, "mode": "proof_gallery", "device": "precomputed", "sample_count": len(manifest.get("samples", []))},
                        cache_control="no-cache",
                    )
            elif u.path == "/api/vision/samples":
                eng = _try_get_engine()
                manifest = eng.load_manifest() if eng is not None else _load_static_json(WEB / "samples" / "manifest.json", {"samples": []})
                self._json(manifest, cache_control="no-cache")
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/api/readings":
                try:
                    data = self._read_json()
                    rows = data if isinstance(data, list) else [data]
                    for r in rows:
                        store.add(r)
                    self._json({"ok": True, "n": len(rows)})
                except (ValueError, KeyError, TypeError) as e:
                    self._json({"error": str(e)}, 400)
            elif u.path == "/api/dispatch":
                try:
                    d = self._read_json()
                    if not isinstance(d, dict) or not d.get("target_key") or not d.get("action"):
                        raise ValueError("target_key and action are required")
                    row = store.dispatch_action(
                        target_key=d["target_key"],
                        action=d["action"],
                        crew=d.get("crew"),
                        note=d.get("note"),
                        lat=d.get("lat"),
                        lon=d.get("lon"),
                        surface=d.get("surface"),
                        site_id=d.get("site_id"),
                        site_name=d.get("site_name"),
                        cell=d.get("cell"),
                    )
                    sim_msg = None
                    if sim_ctrl and d["action"] == "gritted" and row.get("lat") is not None and row.get("lon") is not None:
                        sim_msg = sim_ctrl.grit_target(float(row["lat"]), float(row["lon"]))
                    self._json({"ok": True, "dispatch": row, "sim_gritted": sim_msg})
                except (ValueError, KeyError, TypeError) as e:
                    self._json({"error": str(e)}, 400)
            elif u.path == "/api/sim":
                if not sim_ctrl:
                    return self._json({"error": "simulation controller not active"}, 404)
                try:
                    d = self._read_json()
                    cmd = d.get("cmd") if isinstance(d, dict) else None
                    if cmd == "pause":
                        res = sim_ctrl.pause()
                    elif cmd == "resume":
                        res = sim_ctrl.resume()
                    elif cmd == "speedup":
                        res = sim_ctrl.set_speedup(float(d.get("speedup", 8.0)))
                    elif cmd == "scenario":
                        res = sim_ctrl.set_scenario(str(d.get("scenario", "freeze_thaw")))
                    elif cmd == "grit_next":
                        res = sim_ctrl.grit_next_ice()
                    elif cmd == "trigger_refreeze":
                        res = sim_ctrl.trigger_refreeze()
                    elif cmd == "load_fixture":
                        res = sim_ctrl.load_fixture()
                    elif cmd == "use_live_gps":
                        res = sim_ctrl.use_live_gps()
                    elif cmd == "use_sim_fleet":
                        res = sim_ctrl.use_sim_fleet()
                    elif cmd == "inject_hotspots":
                        res = sim_ctrl.inject_hotspots()
                    elif cmd == "reset":
                        res = sim_ctrl.reset()
                    else:
                        raise ValueError(f"unknown sim cmd: {cmd}")
                    self._json({"ok": True, "sim": res})
                except (ValueError, KeyError, TypeError) as e:
                    self._json({"error": str(e)}, 400)
            elif u.path == "/api/vision/analyze":
                try:
                    d = self._read_json()
                    if not isinstance(d, dict):
                        raise ValueError("JSON object required")
                    eng = _try_get_engine()
                    if eng is not None:
                        res = eng.analyze(
                            sample_id=d.get("sample_id"),
                            image_b64=d.get("image_b64"),
                            force=bool(d.get("force", False)),
                            label_hint=d.get("label_hint"),
                        )
                        self._json(res)
                    else:
                        sid = d.get("sample_id")
                        gallery = _load_static_json(WEB / "samples" / "proof_gallery.json", {"items": []})
                        match = next((it for it in gallery.get("items", []) if it.get("id") == sid), None)
                        if match is not None:
                            self._json(match)
                        else:
                            self._json({"error": "live GPU inference not installed on lightweight host"}, 503)
                except (ValueError, KeyError, TypeError) as e:
                    self._json({"error": str(e)}, 400)
                except Exception as e:
                    self._json({"error": f"vision inference error: {e}"}, 500)
            else:
                self._json({"error": "not found"}, 404)

    return H


class _Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(store: Store, host="127.0.0.1", port=8780, weather="auto", sim_ctrl=None, feeds=None) -> ThreadingHTTPServer:
    srv = _Server((host, port), make_handler(store, RiskCache(store, weather), sim_ctrl=sim_ctrl, feeds=feeds))
    return srv
