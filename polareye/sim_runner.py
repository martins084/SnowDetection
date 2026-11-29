"""Live vehicle & simulation controller (live Rigas Satiksme GPS + simulated fleet + QA fixture)."""
from __future__ import annotations

import threading
import time

from . import polarisation as P
from . import sim
from .pipeline import Pipeline
from .realtime import LiveFeedManager
from .risk import estimate_surface_temp
from .sensors import RIGA_ROUTES, SimulatedGPS
from .store import Store


class DemoController:
    """Drives either live Rigas Satiksme GPS vehicles or simulated corridor vehicles into Store."""

    def __init__(
        self,
        store: Store,
        vehicles: int = 4,
        speedup: float = 8.0,
        clear_after: float = 400.0,
        fixture: bool = False,
        live_gps: bool = True,
        feeds: LiveFeedManager | None = None,
    ):
        self.store = store
        self.num_vehicles = max(1, min(6, vehicles))
        self.speedup = max(0.5, float(speedup))
        self.clear_after = float(clear_after)
        self.scenario = "freeze_thaw"
        self.paused = bool(fixture)
        if fixture:
            self.mode = "fixture"
        elif live_gps:
            self.mode = "live_gps"
        else:
            self.mode = "demo"
        self.feeds = feeds or LiveFeedManager(online=(not fixture and live_gps))
        self.gps_source = "fixture" if fixture else ("rigas-satiksme-live" if live_gps else "simulated")
        self.live_hotspots_enabled = (self.mode != "live_gps")
        self.t_sim = 0.0
        self.frame = 0
        self.auto_cleared = False
        self.fleet_tracked = 0
        self.last_event = (
            "Fixture seeded" if fixture else
            "Live Rīgas Satiksme GPS active" if self.mode == "live_gps" else
            "Simulated Riga fleet running"
        )
        self.lock = threading.Lock()
        self.world = sim.SimulatedWorld()
        self.pipe = Pipeline(cal=P.Calibration(gain_ratio=1 / 0.9))
        self._vehicles: list[tuple[str, str, SimulatedGPS]] = []
        self._last_live_pos: dict[str, tuple[float, float, float]] = {}
        self._init_vehicles()
        self._stop = False
        self._thread: threading.Thread | None = None

        if fixture:
            self.store.seed_fixture()

    def _init_vehicles(self) -> None:
        route_items = list(RIGA_ROUTES.items())
        names = ["bus-3", "bus-22", "tram-1", "tram-7", "bus-15", "tram-5"]
        self._vehicles = []
        for i in range(self.num_vehicles):
            rname, rcoords = route_items[i % len(route_items)]
            g = SimulatedGPS(route=rcoords, speed_kmh=19.0 + 2.5 * i)
            g.d = (i * sum(g.legs) / max(1, self.num_vehicles)) * 0.45
            self._vehicles.append((names[i % len(names)], rname, g))

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        if self.mode in ("live_gps", "demo") and not self.store.cells():
            self._seed_demo_workflow_examples()
            self._step_once(dt=2.0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _seed_demo_workflow_examples(self) -> None:
        """Seed baseline IR spread, obstruction, Crew 2 dispatch, and Tram 1 clearance examples."""
        now = time.time()
        r_bus22_key = "Bus 22 · Abrenes iela – Lidosta"
        r_tram1_key = "Tram 1 · Imanta – Jugla"
        r_bus3_key = "Bus 3 · Daugavgrīva – Pļavnieki"
        # Esplanāde clearance verified by Tram 1 after Crew 1 treatment
        self.store.add({
            "t": now - 2700, "vehicle": "bus-3", "route": r_bus3_key,
            "lat": 56.955317, "lon": 24.116029, "speed_kmh": 21.0, "heading": 195.0,
            "surface": "black_ice", "confidence": 0.91, "gloss": 0.44, "texture": 0.055, "surface_temp": -2.4,
        })
        self.store.dispatch_action(
            target_key="Esplanāde — Kalpaka bulv.",
            action="gritted",
            crew="Crew 1 · Gritter 04",
            note="Gritted stop apron",
            lat=56.955317, lon=24.116029,
            surface="black_ice", site_id="s10", site_name="Esplanāde — Kalpaka bulv.",
            now=now - 2400,
        )
        for off, temp in ((2000, 0.9), (1400, 1.4), (900, 1.8)):
            self.store.add({
                "t": now - off, "vehicle": "tram-1", "route": r_tram1_key,
                "lat": 56.955317, "lon": 24.116029, "speed_kmh": 20.0, "heading": 195.0,
                "surface": "dry", "confidence": 0.90, "gloss": 0.03, "texture": 0.21, "surface_temp": temp,
            })

        # Historical timeline contrast: warm salted main arterials vs continuous sub-zero bridge pockets
        history = [
            (2550, "bus-3", r_bus3_key, 56.951920, 24.113664, "dry", 0.92, 0.02, 0.21, 2.2),
            (2520, "bus-22", r_bus22_key, 56.945654, 24.105251, "black_ice", 0.93, 0.45, 0.052, -2.5),
            (2150, "bus-22", r_bus22_key, 56.945693, 24.113909, "wet", 0.81, 0.33, 0.072, 2.1),
            (2120, "bus-22", r_bus22_key, 56.945654, 24.105251, "black_ice", 0.93, 0.46, 0.051, -2.6),
            (1650, "bus-22", r_bus22_key, 56.945654, 24.105251, "black_ice", 0.94, 0.46, 0.050, -2.7),
            (1620, "bus-3", r_bus3_key, 56.951920, 24.113664, "dry", 0.92, 0.02, 0.21, 2.3),
            (1150, "tram-1", r_tram1_key, 56.950685, 24.116397, "dry", 0.93, 0.02, 0.20, 2.1),
            (1120, "bus-22", r_bus22_key, 56.945654, 24.105251, "black_ice", 0.93, 0.45, 0.052, -2.5),
            (620, "tram-1", r_tram1_key, 56.954420, 24.125847, "black_ice", 0.90, 0.42, 0.058, -2.2),
            (600, "bus-3", r_bus3_key, 56.951920, 24.113664, "dry", 0.92, 0.02, 0.21, 2.4),
            (420, "bus-22", r_bus22_key, 56.944250, 24.115500, "obstruction", 0.85, 0.07, 0.23, -1.4),
            (400, "tram-1", r_tram1_key, 56.950685, 24.116397, "dry", 0.93, 0.02, 0.20, 2.2),
            (210, "bus-3", r_bus3_key, 56.956841, 24.111252, "dry", 0.91, 0.03, 0.20, 2.0),
            (25, "bus-22", r_bus22_key, 56.945654, 24.105251, "black_ice", 0.94, 0.47, 0.049, -2.7),
        ]
        for off, vid, rn, la, lo, surf, conf, gl, tex, tmp in history:
            self.store.add({
                "t": now - off, "vehicle": vid, "route": rn,
                "lat": la, "lon": lo, "speed_kmh": 21.0, "heading": 180.0,
                "surface": surf, "confidence": conf, "gloss": gl, "texture": tex, "surface_temp": tmp,
            })

        self.store.dispatch_action(
            target_key="K. Barona — Ģertrūdes",
            action="dispatch",
            crew="Crew 2 · Spreader 07",
            note="En route from Brīvības depot",
            lat=56.954420, lon=24.125847,
            surface="black_ice", site_id="s8", site_name="K. Barona — Ģertrūdes",
            now=now - 120,
        )

    def stop(self) -> None:
        self._stop = True

    def _live_weather_state(self, lat: float, lon: float) -> tuple[str, float]:
        if self.live_hotspots_enabled:
            h_state = self.world._raw_state_at(lat, lon)
            if h_state not in ("dry", "dry_warm"):
                st_norm = (
                    "ice" if h_state == "ice_near_zero" else
                    "wet" if h_state == "wet_warm" else
                    h_state
                )
                return st_norm, self.world.surface_temp(st_norm, lat, lon)

        st = self.feeds.get_stations()
        t_air = st.get("avg_temp_c")
        rh = st.get("avg_rh") or 80
        if t_air is None:
            s = self.world.state_at(lat, lon)
            return s, self.world.surface_temp(s, lat, lon)

        stations = st.get("stations", [])
        precip = max((s.get("precip_mm") or 0.0 for s in stations), default=0.0)
        snow = max((s.get("snow_cm") or 0.0 for s in stations), default=0.0)
        hr = time.localtime().tm_hour
        est_ts = estimate_surface_temp(float(t_air), 70.0, hr)
        # Deterministic micro-variation (+-0.35 C) by location
        jitter = ((int(round((lat + lon) * 10000)) % 7) - 3) * 0.1
        est_ts = round(est_ts + jitter, 2)

        if snow >= 0.5 and est_ts <= 0.5:
            state = "snow" if precip > 0.1 else "slush"
        elif precip > 0.15 and est_ts <= 0.2:
            state = "ice"
        elif precip > 0.05 or (rh >= 90 and est_ts > 0.3):
            state = "wet"
        elif est_ts <= -0.3 and rh >= 85:
            state = "frost"
        else:
            state = "dry"
        return state, est_ts

    def _emit_reading(self, state: str, temp: float, lat: float, lon: float, vid: str,
                      rname: str, speed_kmh: float, heading: float, extra: dict | None = None) -> None:
        i0, i90, _, _ = sim.render_pair([state], size=(96, 128), seed=self.frame)
        self.frame += 1
        dec, scene, _, _ = self.pipe.process(i0, i90, temp)
        rec = self.pipe.reading(dec, scene, lat, lon, vid, speed_kmh=speed_kmh, heading=heading)
        rec["route"] = rname
        if extra:
            rec["extra"] = extra
        self.store.add(rec)

    def _step_live_gps(self) -> bool:
        picked = self.feeds.pick_tracked_corridor_vehicles(max_per_corridor=2)
        if not picked:
            return False
        now = time.time()
        emitted = 0
        for v in picked:
            sid = v["sensor_id"]
            lat, lon = float(v["lat"]), float(v["lon"])
            prev = self._last_live_pos.get(sid)
            if prev and (now - prev[2]) < 5.5 and abs(lat - prev[0]) < 1e-5 and abs(lon - prev[1]) < 1e-5:
                continue
            self._last_live_pos[sid] = (lat, lon, now)
            state, temp = self._live_weather_state(lat, lon)
            self._emit_reading(
                state,
                temp,
                lat,
                lon,
                sid,
                v["corridor"],
                speed_kmh=float(v.get("speed_kmh") or 0.0),
                heading=float(v.get("heading") or 0.0),
                extra={
                    "gps": "rigas-satiksme-live",
                    "rs_id": v.get("id"),
                    "label": v.get("label"),
                    "headsign": v.get("headsign"),
                },
            )
            emitted += 1
        self.fleet_tracked = len(picked)
        self.gps_source = "rigas-satiksme-live"
        return True

    def _step_simulated(self, dt: float = 2.0) -> None:
        for vid, rname, g in self._vehicles:
            fix = g.step(dt)
            state = self.world.state_at(fix.lat, fix.lon)
            temp = self.world.surface_temp(state, fix.lat, fix.lon)
            self._emit_reading(state, temp, fix.lat, fix.lon, vid, rname, fix.speed_kmh, fix.heading)
        self.gps_source = "simulated"
        self.t_sim += dt
        if not self.auto_cleared and self.clear_after > 0 and self.t_sim > self.clear_after:
            label = self.world.grit_next_ice()
            self.auto_cleared = True
            if label:
                self.last_event = f"Auto-gritted {label} at t={self.t_sim:.0f}s"

    def _step_once(self, dt: float = 2.0) -> None:
        if self.mode == "live_gps":
            if self._step_live_gps():
                return
            self._step_simulated(dt=dt)
            self.gps_source = "fallback-sim"
            return
        self._step_simulated(dt=dt)

    def _loop(self) -> None:
        dt = 2.0
        while not self._stop:
            with self.lock:
                paused = self.paused
                mode = self.mode
                sp = self.speedup
                if not paused:
                    self._step_once(dt=dt)
            if paused:
                time.sleep(0.25)
            elif mode == "live_gps":
                time.sleep(1.5)
            else:
                time.sleep(max(0.08, dt / max(0.5, sp)))

    def pause(self) -> dict:
        with self.lock:
            self.paused = True
            self.last_event = "Feed paused"
        return self.status()

    def resume(self) -> dict:
        with self.lock:
            self.paused = False
            if self.mode == "fixture":
                self.mode = "demo"
            self.last_event = "Live GPS resumed" if self.mode == "live_gps" else "Simulation running"
        return self.status()

    def use_live_gps(self) -> dict:
        with self.lock:
            self.store.reset()
            self._last_live_pos.clear()
            self.mode = "live_gps"
            self.paused = False
            self.live_hotspots_enabled = False
            self.feeds.online = True
            self._step_once(dt=2.0)
            self.last_event = "Switched to live Rīgas Satiksme GPS"
        return self.status()

    def use_sim_fleet(self) -> dict:
        with self.lock:
            self.store.reset()
            self.world = sim.SimulatedWorld()
            self._init_vehicles()
            self.t_sim = 0.0
            self.frame = 0
            self.auto_cleared = False
            self.live_hotspots_enabled = True
            self.mode = "demo"
            self.paused = False
            self._seed_demo_workflow_examples()
            self._step_once(dt=2.0)
            self.last_event = "Switched to simulated GTFS fleet"
        return self.status()

    def inject_hotspots(self) -> dict:
        with self.lock:
            self.live_hotspots_enabled = True
            what = self.world.trigger_refreeze()
            now = time.time()
            # Probe active bridge/corridor hotspots immediately so operators can test dispatch workflow in any weather
            for lat, lon, _, st, _ in self.world.hotspots[:3]:
                st_norm = (
                    "ice" if st == "ice_near_zero" else
                    "dry" if st == "dry_warm" else
                    "wet" if st == "wet_warm" else
                    st
                )
                temp = self.world.surface_temp(st_norm, lat, lon)
                vid = "bus-22" if lat < 56.95 else "tram-1"
                rname = "Bus 22 · Abrenes iela – Lidosta" if lat < 56.95 else "Tram 1 · Imanta – Jugla"
                self._emit_reading(st_norm, temp, lat, lon, vid, rname, 22.0, 210.0, extra={"injected": True})
                now += 0.1
            # Plant an obstruction (snowbank blocking a busy stop) and seed Crew 2 / Tram 1 workflow states
            self._seed_demo_workflow_examples()
            self.last_event = f"Injected hotspots: {what}"
        return self.status()

    def set_speedup(self, speedup: float) -> dict:
        with self.lock:
            self.speedup = max(0.5, min(60.0, float(speedup)))
            self.last_event = f"Speed set to {self.speedup:g}x"
        return self.status()

    def set_scenario(self, name: str) -> dict:
        with self.lock:
            self.scenario = name
            self.last_event = f"Weather scenario: {name}"
        return self.status()

    def grit_target(self, lat: float, lon: float) -> str | None:
        with self.lock:
            label = self.world.grit_at(lat, lon, radius_m=150.0)
            if label:
                self.last_event = f"Gritted {label} (awaiting 3 clean passes)"
            return label

    def grit_next_ice(self) -> dict:
        with self.lock:
            label = self.world.grit_next_ice()
            self.last_event = f"Gritted {label}" if label else "No untreated ice hotspot left"
        return self.status()

    def trigger_refreeze(self) -> dict:
        with self.lock:
            self.live_hotspots_enabled = True
            what = self.world.trigger_refreeze()
            self.last_event = f"Refreeze triggered: {what}"
        return self.status()

    def load_fixture(self) -> dict:
        with self.lock:
            self.paused = True
            self.mode = "fixture"
            self.gps_source = "fixture"
            self.live_hotspots_enabled = True
            totals = self.store.seed_fixture()
            self.last_event = "Deterministic QA fixture loaded"
        return {**self.status(), "fixture_totals": totals}

    def reset(self) -> dict:
        with self.lock:
            self.store.reset()
            self._last_live_pos.clear()
            self.world = sim.SimulatedWorld()
            self.t_sim = 0.0
            self.frame = 0
            self.auto_cleared = False
            self._init_vehicles()
            if self.mode == "fixture":
                self.mode = "demo"
            self.paused = False
            self._step_once(dt=2.0)
            self.last_event = "Reset complete"
        return self.status()

    def status(self) -> dict:
        return {
            "enabled": True,
            "mode": self.mode,
            "gps_source": self.gps_source,
            "fleet_tracked": self.fleet_tracked,
            "hotspots_active": self.live_hotspots_enabled,
            "paused": self.paused,
            "speedup": self.speedup,
            "t_sim": round(self.t_sim, 1),
            "scenario": self.scenario,
            "last_event": self.last_event,
            "hotspots": self.world.snapshot(),
        }
