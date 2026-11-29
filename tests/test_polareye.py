import gzip
import io
import json
import os
import tempfile
import time
import unittest

from polareye import lab as L
from polareye import polarisation as P
from polareye import raster as RS
from polareye import realtime as RT
from polareye import risk as R
from polareye import sim
from polareye.classify import Surface, Thresholds, classify_patch
from polareye.pipeline import Pipeline
from polareye.sensors import RIGA_ROUTES, SimulatedGPS, nmea_checksum_ok, parse_rmc
from polareye.server import RiskCache, make_handler
from polareye.sim_runner import DemoController
from polareye.store import Store, load_sites


class TestPolarisation(unittest.TestCase):
    def setUp(self):
        self.cal = P.calibrate([sim.render_pair(["dry", "dry", "dry"], seed=11)[:2]])

    def test_tiles_identical_to_normal_camera_but_separated_by_gloss(self):
        for seed in range(5):
            i0, i90, _, boxes = sim.render_pair(["dry", "wet", "ice"], seed=seed)
            dry, wet, ice = P.analyse_boxes(i0, i90, boxes, self.cal)
            self.assertLess(abs(dry.brightness - ice.brightness), 0.03)  # looks the same
            self.assertLess(dry.gloss, 0.1)
            self.assertGreater(wet.gloss, 0.25)
            self.assertGreater(ice.gloss, 0.25)
            self.assertLess(ice.texture, dry.texture)

    def test_calibration_recovers_gain(self):
        self.assertAlmostEqual(self.cal.gain_ratio, 1 / 0.9, delta=0.05)

    def test_demo_rule_marks_only_ice_tile(self):
        i0, i90, _, boxes = sim.render_pair(["dry", "wet", "ice"], seed=3)
        temps = [-1.0, 3.0, -2.0]  # the dry tile is cold too: gloss must matter, not temperature
        labels = [classify_patch(p, t)[0] for p, t in zip(P.analyse_boxes(i0, i90, boxes, self.cal), temps)]
        self.assertEqual(labels, [Surface.DRY, Surface.WET, Surface.BLACK_ICE])

    def test_near_zero_is_ice_likely(self):
        i0, i90, _, boxes = sim.render_pair(["ice"], seed=1)
        p = P.analyse_boxes(i0, i90, boxes, self.cal)[0]
        self.assertEqual(classify_patch(p, 0.2)[0], Surface.ICE_LIKELY)

    def test_pipeline_frame_and_snow(self):
        pipe = Pipeline(cal=P.Calibration(gain_ratio=1 / 0.9))
        for state, temp, want in [("ice", -3, Surface.BLACK_ICE), ("dry", -3, Surface.DRY),
                                  ("wet", 2, Surface.WET), ("snow", -2, Surface.SNOW)]:
            i0, i90, _, _ = sim.render_pair([state], size=(96, 128), seed=2)
            dec, *_ = pipe.process(i0, i90, temp)
            self.assertEqual(dec.surface, want, state)

    def test_gritted_cold_pavement_classifies_dry(self):
        i0, i90, _, boxes = sim.render_pair(["ice", "gritted", "dry"], seed=4)
        p_ice, p_grit, p_dry = P.analyse_boxes(i0, i90, boxes, self.cal)
        self.assertLess(p_grit.gloss, 0.12)
        self.assertGreater(p_grit.texture, p_ice.texture)
        self.assertEqual(classify_patch(p_grit, -2.5)[0], Surface.DRY)

    def test_texture_cue_confirms_borderline_film(self):
        patch = P.PatchResult(0, 0, (0, 0, 20, 20), gloss=0.21, texture=0.05, brightness=0.5, valid=True)
        self.assertEqual(classify_patch(patch, -2.0, Thresholds(gloss=0.25), use_texture=True)[0], Surface.BLACK_ICE)
        self.assertEqual(classify_patch(patch, -2.0, Thresholds(gloss=0.25), use_texture=False)[0], Surface.DRY)

    def test_sensor_lab_evaluate_tiles(self):
        res = L.evaluate_tiles(["dry", "wet", "ice"], [-1.2, 2.8, -2.2], gloss_th=0.25, seed=2)
        self.assertEqual([t["surface"] for t in res["tiles"]], ["dry", "wet", "black_ice"])
        for k in ("normal", "gloss_map", "i0", "i90"):
            self.assertTrue(res["images"][k].startswith("data:image/png;base64,"))


class TestGPS(unittest.TestCase):
    def test_rmc(self):
        line = "$GPRMC,123519,A,5657.000,N,02407.000,E,022.4,084.4,230394,003.1,W*"
        body = line[1:-1]
        cs = 0
        for ch in body:
            cs ^= ord(ch)
        line += f"{cs:02X}"
        self.assertTrue(nmea_checksum_ok(line))
        f = parse_rmc(line)
        self.assertAlmostEqual(f.lat, 56.95, places=4)
        self.assertAlmostEqual(f.lon, 24.11667, places=4)
        self.assertIsNone(parse_rmc(line[:-2] + "00"))

    def test_simulated_routes_have_heading(self):
        self.assertGreaterEqual(len(RIGA_ROUTES), 3)
        g = SimulatedGPS(route=next(iter(RIGA_ROUTES.values())), speed_kmh=22.0)
        fix = g.step(5.0)
        self.assertGreaterEqual(fix.heading, 0.0)
        self.assertLess(fix.heading, 360.0)

    def test_routes_follow_dense_road_geometry(self):
        from polareye.sensors import _haversine
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        routes_path = os.path.join(root, "data", "routes.json")
        self.assertTrue(os.path.exists(routes_path))
        with open(routes_path, encoding="utf-8") as f:
            routes = json.load(f)
        self.assertEqual(len(routes), 4)
        for key in (
            "Bus 3 · Daugavgrīva – Pļavnieki",
            "Bus 22 · Abrenes iela – Lidosta",
            "Tram 1 · Imanta – Jugla",
            "Tram 7 · Ausekļa iela – Ķengarags",
        ):
            self.assertIn(key, routes)
        t7 = routes["Tram 7 · Ausekļa iela – Ķengarags"]
        self.assertLess(t7[0][0], 56.960)
        self.assertLess(t7[0][1], 24.110)

        all_pts = []
        for name, pts in routes.items():
            self.assertGreaterEqual(len(pts), 200, name)
            steps = [_haversine(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]
            self.assertLessEqual(max(steps), 200.0, name)
            all_pts.extend(pts)

        sites = load_sites(os.path.join(root, "data", "sites.json"))
        corridor_ids = {"s1", "s2", "s3", "s4", "s7", "s8", "s9"}
        for s in sites:
            nearest = min(_haversine(s.lat, s.lon, pt[0], pt[1]) for pt in all_pts)
            if s.id == "s1":
                self.assertLessEqual(nearest, 10.0, s.name)
            elif s.id in corridor_ids:
                self.assertLessEqual(nearest, 90.0, s.name)

    def test_simulated_gps_ping_pong_on_open_corridor(self):
        from polareye.sensors import _haversine
        route = RIGA_ROUTES["Tram 7 · Ausekļa iela – Ķengarags"]
        g = SimulatedGPS(route=route, speed_kmh=36.0)  # 10 m/s
        g.d = sum(g.legs) - 20.0
        fix_before = g.step(1.0)
        fix_after = g.step(4.0)  # overshoots terminus by ~30 m and reverses cleanly
        self.assertLess(_haversine(fix_before.lat, fix_before.lon, fix_after.lat, fix_after.lon), 250.0)
        self.assertEqual(g._dir, -1)

    def test_region_and_historical_events_data(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        reg = load_sites(os.path.join(root, "data", "riga_region.json"))
        self.assertEqual(len(reg), 12)
        evs = R.load_historical_events(os.path.join(root, "data", "historical_events.json"))
        for eid in ("jan2025_storm", "jan2025_sleet", "nov2024_ice"):
            self.assertIn(eid, evs)
            self.assertEqual(len(evs[eid]["by_site"]), 12)
            first = next(iter(evs[eid]["by_site"].values()))
            self.assertEqual(len(first), 24)


class TestRiskAndStore(unittest.TestCase):
    def test_refreeze_raises_risk(self):
        site = R.Site("x", "x", 56.95, 24.1, shaded=True)
        hours = R.hourly_risk(R.demo_weather(), site)
        self.assertLess(hours[0]["risk"], max(h["risk"] for h in hours))
        self.assertGreater(max(h["risk"] for h in hours), 0.7)

    def test_dew_point(self):
        self.assertAlmostEqual(R.dew_point(0.0, 100.0), 0.0, places=3)
        self.assertLess(R.dew_point(0.0, 80.0), -2.5)

    def test_ir_bias_and_live_fusion(self):
        weather = R.demo_weather(scenario="freezing_rain")
        now = time.time()
        model_t0 = R.estimate_surface_temp(weather[0]["t_air"], weather[0]["cloud"], weather[0]["hour"])
        readings = [{"t": now - 60, "surface_temp": model_t0 - 2.0} for _ in range(4)]
        bias, count = R.compute_ir_bias(readings, weather[0], now=now)
        self.assertEqual(count, 4)
        self.assertAlmostEqual(bias, -2.0, places=1)
        site = R.Site("s4", "Bridge", 56.9453, 24.1045, kind="bridge", slope=True)
        h_plain = R.hourly_risk(weather, site)
        h_fused = R.hourly_risk(weather, site, ir_bias=bias, live_surface="black_ice")
        self.assertGreater(h_fused[0]["risk"], h_plain[0]["risk"])
        self.assertIn("live sensor confirmation", h_fused[0]["reasons"])

    def test_priority_and_clearance(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "t.db"), load_sites(os.path.join(root, "data", "sites.json")))
            now = time.time()
            st.add({"t": now - 60, "vehicle": "bus-1", "lat": 56.9520, "lon": 24.1130, "surface": "black_ice", "confidence": 0.9})
            st.add({"t": now - 60, "vehicle": "bus-1", "lat": 56.9600, "lon": 24.1300, "surface": "snow", "confidence": 0.9})
            pr = st.priorities(now)
            self.assertEqual(pr[0]["surface"], "black_ice")
            self.assertEqual(pr[0]["kind"], "bus_stop")
            dry = {"vehicle": "bus-2", "lat": 56.9520, "lon": 24.1130, "surface": "dry", "confidence": 0.9}
            st.add({**dry, "t": now - 2})
            st.add({**dry, "t": now - 1})
            self.assertEqual(len(st.priorities(now)), 2)  # two clean frames: not yet cleared
            self.assertEqual(st.clearances(), [])
            st.add({**dry, "t": now})
            self.assertEqual(len(st.priorities(now)), 1)
            self.assertEqual(st.clearances()[0]["was"], "black_ice")
            # a hazard reading in between resets the count
            st.add({**dry, "t": now + 1, "surface": "snow"})
            st.add({**dry, "t": now + 2})
            st.add({**dry, "t": now + 3, "surface": "snow"})
            st.add({**dry, "t": now + 4})
            st.add({**dry, "t": now + 5})
            self.assertEqual(len(st.clearances()), 1)
            st.db.close()

    def test_seed_fixture_and_dispatch_lifecycle(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "f.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                now = time.time()
                expected = st.seed_fixture(now=now)
                ov = st.overview(now=now)
                for k, v in expected.items():
                    self.assertEqual(ov["kpis"][k], v, f"mismatch for {k}")
                # Dispatch Akmens tilts and verify 3-pass clearance records crew
                st.dispatch_action("Akmens tilts — Vecrīga", "gritted", crew="Crew A · Gritter 04",
                                   lat=56.945654, lon=24.105251, surface="black_ice", now=now + 5)
                for i in range(3):
                    st.add({"t": now + 10 + i, "vehicle": "bus-22", "lat": 56.945654, "lon": 24.105251,
                            "surface": "dry", "confidence": 0.9, "surface_temp": -2.1})
                clrs = st.clearances()
                self.assertEqual(len(clrs), 2)
                self.assertEqual(clrs[0]["dispatch_crew"], "Crew A · Gritter 04")
                self.assertEqual(clrs[0]["vehicle_label"], "Bus 22")
                self.assertEqual(clrs[1]["vehicle_label"], "Tram 1")
            finally:
                st.db.close()

    def test_spatial_clustering_and_no_raw_cell_ids(self):
        import re

        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "cl.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                now = time.time()
                # Plant 3 adjacent black-ice cells ~35 m apart away from curated sites (211307:48805 area)
                pts = [
                    (56.94597, 24.11440, -2.1),
                    (56.94624, 24.11440, -2.6),
                    (56.94597, 24.11489, -2.3),
                ]
                for idx, (la, lo, tmp) in enumerate(pts):
                    st.add({
                        "t": now - idx, "vehicle": "bus-22", "lat": la, "lon": lo,
                        "surface": "black_ice", "confidence": 0.92, "gloss": 0.45, "surface_temp": tmp,
                    })
                pr = st.priorities(now=now)
                self.assertEqual(len(pr), 1)
                z = pr[0]
                self.assertEqual(z["cells"], 3)
                self.assertIn("(3 cells)", z["site"])
                self.assertIsNone(re.match(r"^-?\d+:-?\d+$", z["target_key"]))
                self.assertIsNone(re.match(r"^-?\d+:-?\d+$", z["site"]))
                self.assertGreaterEqual(len(z["reasons"]), 1)
                self.assertLessEqual(len(z["reasons"]), 2)
                self.assertEqual(z["surface_temp"], -2.6)

                # Dispatch clustered zone and confirm status persists across re-evaluation
                st.dispatch_action(z["target_key"], "dispatch", crew="Crew 2 · Spreader 07", lat=z["lat"], lon=z["lon"], now=now + 1)
                pr2 = st.priorities(now=now + 2)
                self.assertEqual(pr2[0]["dispatch_status"], "dispatched")
                self.assertEqual(pr2[0]["crew"], "Crew 2 · Spreader 07")
            finally:
                st.db.close()

    def test_timeline_min_and_p5_temp(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "tm.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                now = time.time()
                for i in range(6):
                    st.add({"t": now - 60 - i, "vehicle": "bus-3", "lat": 56.9519, "lon": 24.1136,
                            "surface": "dry", "confidence": 0.9, "surface_temp": 2.4})
                st.add({"t": now - 62, "vehicle": "bus-22", "lat": 56.945654, "lon": 24.105251,
                        "surface": "black_ice", "confidence": 0.94, "surface_temp": -2.7})
                ov = st.overview(now=now)
                non_empty = [b for b in ov["timeline"] if b["avg_temp"] is not None]
                self.assertTrue(non_empty)
                last = non_empty[-1]
                self.assertGreater(last["avg_temp"], 0.0)
                self.assertEqual(last["min_temp"], -2.7)
                self.assertLess(last["p5_temp"], 0.0)
            finally:
                st.db.close()

    def test_latvian_diacritics_in_region_sites(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        names = {s.name for s in load_sites(os.path.join(root, "data", "riga_region.json"))}
        for expected_name in (
            "Ķengarags / Krasta",
            "Jugla / Teika",
            "Imanta / Zolitūde",
            "Purvciems / Dārzciems",
            "Pļavnieki / Dreiliņi",
            "Centrs / Vecrīga",
        ):
            self.assertIn(expected_name, names)


class _FakeSock:
    def __init__(self, req_bytes: bytes):
        self._rb = io.BytesIO(req_bytes)
        self.wb = io.BytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self._rb if "r" in mode else self.wb

    def sendall(self, data):
        self.wb.write(data)

    def close(self):
        pass


def _call_handler(handler_cls, method: str, path: str, body: bytes = b"", headers: dict | None = None) -> tuple[int, dict, bytes]:
    hdr = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n"
    if body:
        hdr += "Content-Type: application/json\r\n"
    for k, v in (headers or {}).items():
        hdr += f"{k}: {v}\r\n"
    sock = _FakeSock(hdr.encode("ascii") + b"\r\n" + body)
    handler_cls(sock, ("127.0.0.1", 9999), None)
    raw = sock.wb.getvalue()
    head, _, payload = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin1").splitlines()
    code = int(lines[0].split()[1])
    resp_hdrs = {k.strip().lower(): v.strip() for ln in lines[1:] if ":" in ln for k, v in [ln.split(":", 1)]}
    return code, resp_hdrs, payload


class TestServerAPI(unittest.TestCase):
    def test_http_endpoints_and_security(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "srv.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                ctrl = DemoController(st, fixture=True)
                handler_cls = make_handler(st, RiskCache(st, "demo"), sim_ctrl=ctrl)

                code, _, body = _call_handler(handler_cls, "GET", "/api/overview")
                self.assertEqual(code, 200)
                ov = json.loads(body)
                self.assertEqual(ov["kpis"]["black_ice_targets"], 2)
                self.assertEqual(ov["kpis"]["open_hazards"], 6)
                self.assertTrue(any(p["surface"] == "obstruction" for p in ov["priorities"]))
                self.assertTrue(any("Crew 2" in (p.get("crew") or "") for p in ov["priorities"]))

                code, _, body = _call_handler(handler_cls, "GET", "/api/evidence?surface=black_ice&temp=-2.3&gloss=0.46&key=test")
                self.assertEqual(code, 200)
                ev = json.loads(body)
                self.assertTrue(ev["preview"].startswith("data:image/png;base64,"))
                self.assertTrue(ev["glossy_pass"])
                self.assertTrue(ev["freezing_pass"])
                self.assertIn("850 nm", ev["led_status"])

                code, _, body = _call_handler(handler_cls, "GET", "/api/evidence?surface=obstruction&temp=-1.4&gloss=0.07")
                self.assertEqual(code, 200)
                self.assertEqual(json.loads(body)["surface"], "obstruction")

                code, _, body_a = _call_handler(
                    handler_cls, "GET", "/api/evidence?surface=black_ice&temp=-2.3&gloss=0.46&key=%230:dotA"
                )
                code_b, _, body_b = _call_handler(
                    handler_cls, "GET", "/api/evidence?surface=black_ice&temp=-2.1&gloss=0.42&key=%231:dotB"
                )
                self.assertEqual(code, 200)
                self.assertEqual(code_b, 200)
                ev_a = json.loads(body_a)
                ev_b = json.loads(body_b)
                self.assertTrue(ev_a["preview"].startswith("data:image/png;base64,"))
                self.assertTrue(ev_b["preview"].startswith("data:image/png;base64,"))
                self.assertNotEqual(ev_a["preview"], ev_b["preview"])

                code, _, body = _call_handler(handler_cls, "GET", "/api/routes")
                self.assertEqual(code, 200)
                routes = json.loads(body)
                self.assertGreaterEqual(len(routes), 3)

                code, _, body = _call_handler(handler_cls, "GET", "/api/transit")
                self.assertEqual(code, 200)
                transit = json.loads(body)
                self.assertEqual(len(transit), 4)
                self.assertEqual({t["kind"] for t in transit}, {"bus", "tram"})

                code, _, body = _call_handler(handler_cls, "GET", "/api/stations")
                self.assertEqual(code, 200)
                stations = json.loads(body)
                self.assertIn("stations", stations)

                code, _, body = _call_handler(handler_cls, "GET", "/api/live-fleet")
                self.assertEqual(code, 200)
                fleet = json.loads(body)
                self.assertIn("vehicles", fleet)

                code, _, body = _call_handler(handler_cls, "GET", "/api/sidewalks")
                self.assertEqual(code, 200)
                sw = json.loads(body)
                self.assertIn("hagberg.pgis.lv", sw["portal_url"])
                self.assertGreater(sw["counts"]["total"], 0)
                self.assertEqual(len(sw["segments"]), sw["counts"]["total"])

                code, hdrs, gz_body = _call_handler(handler_cls, "GET", "/api/raster/grid", headers={"Accept-Encoding": "gzip"})
                self.assertEqual(code, 200)
                self.assertEqual(hdrs.get("content-encoding"), "gzip")
                grid = json.loads(gzip.decompress(gz_body))
                self.assertGreaterEqual(len(grid["cells"]), 5000)

                code, _, body = _call_handler(handler_cls, "GET", "/api/raster/scores?mode=event&event=jan2025_storm")
                self.assertEqual(code, 200)
                sc = json.loads(body)
                self.assertEqual(sc["n_cells"], len(grid["cells"]))
                self.assertEqual(sc["n_hours"], 24)

                code, _, body = _call_handler(handler_cls, "GET", "/api/risk?mode=event&event=jan2025_storm&scope=region")
                self.assertEqual(code, 200)
                rk_reg = json.loads(body)
                self.assertEqual(rk_reg["source"], "archive-region")
                self.assertEqual(len(rk_reg["sites"]), 12)
                self.assertIn("stations", rk_reg)

                code, _, body = _call_handler(handler_cls, "GET", "/api/risk?mode=event&event=jan2025_storm&scope=stops")
                self.assertEqual(code, 200)
                rk_stops = json.loads(body)
                self.assertEqual(rk_stops["source"], "archive-region")
                self.assertEqual(len(rk_stops["sites"]), 10)

                code, _, body = _call_handler(handler_cls, "GET", "/api/lab/tiles?preset=after_gritting")
                self.assertEqual(code, 200)
                lab = json.loads(body)
                self.assertEqual(lab["tiles"][1]["surface"], "dry")

                payload = json.dumps({
                    "target_key": "Akmens tilts — Vecrīga",
                    "action": "dispatch",
                    "crew": "Crew A · Gritter 04",
                }).encode()
                code, _, body = _call_handler(handler_cls, "POST", "/api/dispatch", payload)
                self.assertEqual(code, 200)
                resp = json.loads(body)
                self.assertTrue(resp["ok"])
                self.assertEqual(resp["dispatch"]["status"], "dispatched")

                code, _, _ = _call_handler(handler_cls, "POST", "/api/sim", json.dumps({"cmd": "use_sim_fleet"}).encode())
                self.assertEqual(code, 200)
                code, _, body = _call_handler(handler_cls, "POST", "/api/sim", json.dumps({"cmd": "inject_hotspots"}).encode())
                self.assertEqual(code, 200)
                self.assertTrue(json.loads(body)["ok"])

                code, _, _ = _call_handler(handler_cls, "GET", "/styles.css")
                self.assertEqual(code, 200)

                code, _, _ = _call_handler(handler_cls, "GET", "/../README.md")
                self.assertEqual(code, 404)
            finally:
                st.db.close()


class TestRealtimeAdapters(unittest.TestCase):
    def test_parse_lvgmc_records(self):
        # Tall EAV records as returned live by data.gov.lv CKAN datastore
        eav_recs = [
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "TDRY", "VALUE": 2.6},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "RLH", "VALUE": 83},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "WNS10", "VALUE": 4.0},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "PRSL", "VALUE": 1016.3},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "HPRAB", "VALUE": 0.2},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "HSNOW", "VALUE": 1.5},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "SAJT", "VALUE": -0.5},
            {"DATETIME": "2026-11-24T18:00:00", "ABBREVIATION": "VSBA", "VALUE": 20000},
            {"DATETIME": "2026-11-24T17:50:00", "ABBREVIATION": "TDRY", "VALUE": 2.1},
        ]
        st = RT.parse_lvgmc_records("RIGASLU", "Rīga — LU (Centrs)", 56.9506, 24.1160, eav_recs)
        self.assertIsNotNone(st)
        self.assertEqual(st["temp_c"], 2.6)
        self.assertEqual(st["rh"], 83)
        self.assertEqual(st["wind_kmh"], 14.4)
        self.assertEqual(st["pressure_hpa"], 1016.3)
        self.assertEqual(st["precip_mm"], 0.2)
        self.assertEqual(st["snow_cm"], 1.5)
        self.assertEqual(st["feels_like_c"], -0.5)
        self.assertEqual(st["visibility_m"], 20000)
        self.assertIsNotNone(st["dew_point_c"])

        # Wide dict fallback
        wide_recs = [
            {"DATETIME": "2026-11-24T18:10:00", "TDRY": "2.4", "RLH": "88", "WNS10": "3.0"},
        ]
        st_wide = RT.parse_lvgmc_records("RIGASLU", "Rīga — LU (Centrs)", 56.9506, 24.1160, wide_recs)
        self.assertEqual(st_wide["temp_c"], 2.4)
        self.assertEqual(st_wide["wind_kmh"], 10.8)

    def test_parse_evra_metar(self):
        payload = [{
            "icaoId": "EVRA",
            "temp": 1.0,
            "dewp": 0.0,
            "wspd": 10,
            "wgst": 16,
            "wdir": 210,
            "altim": 1014.0,
            "visib": "6+",
            "wxString": "BR",
            "rawOb": "EVRA 241820Z 21010G16KT 9999 BR 01/00 Q1014",
            "reportTime": "2026-11-24T18:20:00Z",
        }]
        st = RT.parse_evra_metar(payload)
        self.assertIsNotNone(st)
        self.assertEqual(st["id"], "EVRA")
        self.assertEqual(st["wind_kmh"], 18.5)
        self.assertGreaterEqual(st["rh"], 90)
        self.assertEqual(st["wx"], "BR")

    def test_parse_riga_fleet_csv(self):
        csv_text = (
            "id,lat,lon,bearing,speed,type,route_id,route_short_name,route_long_name,route_color,route_text_color,trip_id,headsign,displayed_icon,icons,accessible,make_model,ts,block_trips,label,carriages\n"
            "3011,56.9519,24.1136,145,28,Bus,riga_bus_3,3,Daugavgriva - Plavnieki,0072CE,FFFFFF,t1,Plavnieki,,,,,,,,\n"
            "7012,56.9441,24.1152,, ,Tram,riga_tram_7,7,Ausekla iela - Kengarags,E53935,FFFFFF,t2,Kengarags,,,,,,,,\n"
            "9999,56.9490,24.1120,90,22,Trol,riga_trol_15,15,Kengarags - LU,1E88E5,FFFFFF,t3,LU,,,,,,,,\n"
            "8888,58.1000,24.1000,0,0,Bus,out,99,Outside BBox,,,,,,,,,,,\n"
        )
        rows = RT.parse_riga_fleet_csv(csv_text)
        self.assertEqual(len(rows), 3)
        b3, t7, tr15 = rows
        self.assertTrue(b3["tracked"])
        self.assertEqual(b3["corridor"], "Bus 3 · Daugavgrīva – Pļavnieki")
        self.assertTrue(t7["tracked"])
        self.assertEqual(t7["corridor"], "Tram 7 · Ausekļa iela – Ķengarags")
        self.assertEqual(t7["speed_kmh"], 0.0)
        self.assertFalse(tr15["tracked"])

    def test_parse_hagberg_payload(self):
        cls_json = [{"id": 10261, "name": "RDVC", "childClassifiers": [{"id": 10300, "name": "Centrs"}]}]
        lines_json = {
            "geomStyles": [
                {"geomStyle": {"rule": "data.latestTaskStatus=Pabeigts"}},
                {"geomStyle": {"rule": "data.latestTaskStatus=Uzsākts"}},
                {"geomStyle": {"rule": "data.latestTaskStatus=Reģistrēts"}},
            ],
            "features": [
                {
                    "id": 1,
                    "name": "Imported line",
                    "classId": 10300,
                    "totalTasks": 14,
                    "geomStyleIndex": 0,
                    "geom": "LINESTRING (2684500 7749500, 2684620 7749620)",
                },
                {
                    "id": 2,
                    "name": "Brīvības iela",
                    "classId": 10300,
                    "totalTasks": 5,
                    "geomStyleIndex": 1,
                    "geom": "LINESTRING (2684800 7749800, 2684920 7749900)",
                },
                {
                    "id": 3,
                    "name": "Tērbatas iela",
                    "classId": 10300,
                    "totalTasks": 1,
                    "geomStyleIndex": 2,
                    "geom": "LINESTRING (2684900 7749700, 2685000 7749810)",
                },
            ],
        }
        segs = RT.parse_hagberg_payload(cls_json, lines_json)
        self.assertEqual(len(segs), 3)
        by_id = {s["id"]: s for s in segs}
        self.assertEqual(by_id[1]["name"], "Centrs ietve")
        self.assertEqual(by_id[1]["status"], "cleaned")
        self.assertEqual(by_id[2]["status"], "in_progress")
        self.assertEqual(by_id[3]["status"], "pending")
        self.assertTrue(56.90 <= by_id[1]["lat"] <= 57.00)
        self.assertTrue(24.05 <= by_id[1]["lon"] <= 24.20)

    def test_hourly_risk_blends_soil_t0_when_present(self):
        site = R.Site("s", "Test", 56.95, 24.11, shaded=True)
        hrs_no_soil = R.hourly_risk([{"time": "+0h", "hour": 22, "t_air": 1.0, "rh": 90, "precip": 0.2, "cloud": 80}], site)
        hrs_with_soil = R.hourly_risk([{"time": "+0h", "hour": 22, "t_air": 1.0, "rh": 90, "precip": 0.2, "cloud": 80, "soil_t0": -1.6}], site)
        self.assertLess(hrs_with_soil[0]["surface_t"], hrs_no_soil[0]["surface_t"])
        self.assertEqual(hrs_with_soil[0]["soil_t0"], -1.6)


class TestStreetRaster(unittest.TestCase):
    def test_raster_geometry_excludes_water_and_includes_bridges(self):
        r = RS.load_raster()
        self.assertEqual(r.cell_m, 35.0)
        self.assertGreaterEqual(r.n_cells, 5000)
        bridge_names = {r.streets[int(c[6])] for c in r.payload["cells"] if int(c[3]) & 1}
        self.assertIn("Akmens tilts", bridge_names)
        self.assertIn("Vanšu tilts", bridge_names)
        self.assertGreaterEqual(sum(1 for c in r.payload["cells"] if int(c[4]) >= 6), 200)

        # Mid-Daugava open water (56.9502, 24.0972) must have zero cells
        gx = int((24.0972 - r.lon0) / r.dlon)
        gy = int((56.9502 - r.lat0) / r.dlat)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                self.assertNotIn((gx + dx, gy + dy), r._cell_by_xy)

    def test_vectorised_scoring_and_live_fusion(self):
        import base64
        import numpy as np

        r = RS.load_raster()
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sites = load_sites(os.path.join(root, "data", "riga_region.json"))
        rk_sites = [{"id": s.id, "hours": R.hourly_risk(R.demo_weather(), s)} for s in sites]
        live_cells = [{"lat": 56.945654, "lon": 24.105251, "surface": "black_ice"}]
        out = r.score_24h(
            {"mode": "live", "source": "demo", "sites": rk_sites, "weather": rk_sites[0]["hours"], "ir_bias_c": 0.0},
            live_cells=live_cells,
        )
        self.assertEqual(out["n_cells"], r.n_cells)
        self.assertEqual(out["n_hours"], 24)
        risk_u8 = np.frombuffer(base64.b64decode(out["risk_b64"]), dtype=np.uint8).reshape(24, r.n_cells)
        temp_q = np.frombuffer(base64.b64decode(out["temp_b64"]), dtype=np.int8).reshape(24, r.n_cells)
        reason_u8 = np.frombuffer(base64.b64decode(out["reason_b64"]), dtype=np.uint8).reshape(24, r.n_cells)

        # Bridge decks run colder and higher risk than unshaded open roads
        br_mask = r.bridge > 0.5
        open_mask = (r.bridge < 0.5) & (r.shade < 1.0) & (r.water < 1.0)
        self.assertLess(temp_q[0, br_mask].mean(), temp_q[0, open_mask].mean())
        self.assertGreater(risk_u8[0, br_mask].mean(), risk_u8[0, open_mask].mean())

        # Live black_ice detection lifts overlapping Akmens tilts cells >= 90 and sets live driver bit
        gx0 = int((24.105251 - r.lon0) // r.dlon)
        gy0 = int((56.945654 - r.lat0) // r.dlat)
        akmens_idxs = [r._cell_by_xy[(gx0 + dx, gy0 + dy)] for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2) if (gx0 + dx, gy0 + dy) in r._cell_by_xy]
        self.assertTrue(akmens_idxs)
        self.assertGreaterEqual(int(risk_u8[0, akmens_idxs].max()), 90)
        self.assertTrue(bool((reason_u8[0, akmens_idxs] & RS.DRIVER_LIVE_ICE).any()))


class TestVisionAI(unittest.TestCase):
    def test_vision_static_samples_manifest_and_status(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "vis.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                ctrl = DemoController(st, fixture=True)
                handler_cls = make_handler(st, RiskCache(st, "demo"), sim_ctrl=ctrl)

                for path, ctype in (
                    ("/vision.css", "text/css"),
                    ("/vision.js", "application/javascript"),
                    ("/samples/manifest.json", "application/json"),
                ):
                    code, hdrs, _ = _call_handler(handler_cls, "GET", path)
                    self.assertEqual(code, 200, path)
                    self.assertIn(ctype, hdrs.get("content-type", ""))

                code, _, body = _call_handler(handler_cls, "GET", "/api/vision/samples")
                self.assertEqual(code, 200)
                manifest = json.loads(body)
                self.assertGreaterEqual(len(manifest["samples"]), 6)
                self.assertLessEqual(len(manifest["samples"]), 8)
                self.assertNotIn("clearing_pairs", manifest)
                for s in manifest["samples"]:
                    self.assertIn("source_url", s)
                    self.assertIn("license", s)
                    self.assertIn("width", s)
                    self.assertIn("height", s)
                    self.assertNotIn("detections", s)
                    self.assertNotIn("corridor_label", s)
                    self.assertNotIn("target_key", s)
                    img_file = os.path.join(root, "web", s["filename"].lstrip("/"))
                    self.assertTrue(os.path.isfile(img_file), img_file)
                    code_i, hdr_i, _ = _call_handler(handler_cls, "GET", s["filename"])
                    self.assertEqual(code_i, 200)
                    self.assertIn("image/jpeg", hdr_i.get("content-type", ""))

                code, _, body = _call_handler(handler_cls, "GET", "/api/vision/status")
                self.assertEqual(code, 200)
                status = json.loads(body)
                self.assertEqual(status["rgb_black_ice_policy"], "rgb_cannot_confirm_black_ice")
                self.assertEqual(status["sample_count"], len(manifest["samples"]))
            finally:
                st.db.close()

    def test_vision_real_inference_dynamic_and_clean_routes(self):
        import base64
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "vis_h.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                ctrl = DemoController(st, fixture=True)
                handler_cls = make_handler(st, RiskCache(st, "demo"), sim_ctrl=ctrl)

                # Analyze 2 distinct real photos and verify pure dynamic CV outputs
                code1, _, b1 = _call_handler(
                    handler_cls, "POST", "/api/vision/analyze",
                    json.dumps({"sample_id": "icy_footway_glare"}).encode(),
                )
                self.assertEqual(code1, 200)
                r1 = json.loads(b1)
                self.assertNotIn("fusion", r1)
                self.assertNotIn("severity", r1)
                self.assertNotEqual(r1["surface_pred"]["top_class"], "black_ice")
                self.assertGreater(r1["timing_ms"]["total_ms"], 0.0)
                self.assertGreater(r1["ground_segmentation"]["ground_pct"], 10.0)
                if r1["surface_masks"]:
                    self.assertGreaterEqual(len(r1["surface_masks"][0]["polygons"][0]), 12)

                code2, _, b2 = _call_handler(
                    handler_cls, "POST", "/api/vision/analyze",
                    json.dumps({"sample_id": "pothole_wet_pavement"}).encode(),
                )
                self.assertEqual(code2, 200)
                r2 = json.loads(b2)
                self.assertNotEqual(r1["surface_pred"]["snow_coverage_pct"], r2["surface_pred"]["snow_coverage_pct"])
                self.assertNotEqual(r1["detections"], r2["detections"])
                self.assertTrue(any(det["kind"] == "pothole_crack" for det in r2["detections"]))

                # Base64 upload inference
                with open(os.path.join(root, "web", "samples", "snowbank_sidewalk.jpg"), "rb") as up_f:
                    up_bytes = up_f.read()
                b64 = "data:image/jpeg;base64," + base64.b64encode(up_bytes).decode("ascii")
                code3, _, b3 = _call_handler(
                    handler_cls, "POST", "/api/vision/analyze",
                    json.dumps({"image_b64": b64, "label_hint": "Snowbank test"}).encode(),
                )
                self.assertEqual(code3, 200)
                r3 = json.loads(b3)
                self.assertGreater(r3["surface_pred"]["snow_coverage_pct"], 30.0)

                # Dispatch handoff and compare routes were cleanly removed from Vision AI
                code_rm, _, _ = _call_handler(handler_cls, "POST", "/api/vision/handoff", b"{}")
                self.assertEqual(code_rm, 404)
                code_cmp, _, _ = _call_handler(handler_cls, "POST", "/api/vision/compare", b"{}")
                self.assertEqual(code_cmp, 404)
            finally:
                st.db.close()

    def test_vision_proof_gallery_bundle(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            st = Store(os.path.join(d, "gal.db"), load_sites(os.path.join(root, "data", "sites.json")))
            try:
                ctrl = DemoController(st, fixture=True)
                handler_cls = make_handler(st, RiskCache(st, "demo"), sim_ctrl=ctrl)
                code, hdrs, body = _call_handler(handler_cls, "GET", "/samples/proof_gallery.json")
                self.assertEqual(code, 200)
                self.assertIn("application/json", hdrs.get("content-type", ""))
                pack = json.loads(body)
                self.assertNotEqual(pack.get("model_version"), "zero-shot")
                self.assertEqual(len(pack.get("items", [])), 8)
                for item in pack["items"]:
                    self.assertNotEqual(item["surface_pred"]["top_class"], "black_ice")
                    for det in item.get("detections", []):
                        for pt in (det.get("mask_polygon") or []):
                            self.assertGreaterEqual(pt[0], 0.0)
                            self.assertLessEqual(pt[0], 1.0)
                            self.assertGreaterEqual(pt[1], 0.0)
                            self.assertLessEqual(pt[1], 1.0)
            finally:
                st.db.close()


if __name__ == "__main__":
    unittest.main()
