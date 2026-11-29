"""PolarEye command line.

  python -m polareye serve      [--port 8780] [--db polareye.db] [--weather auto|demo|file.json]
  python -m polareye simulate   [--server http://127.0.0.1:8780] [--vehicles 3] [--speedup 8]
  python -m polareye demo       (serve + live simulated Riga fleet + Demo Day controls)
  python -m polareye tiles      [--i0 a.png --i90 b.png --boxes x,y,w,h ...] --temps 4.0 3.5 -2.0
  python -m polareye calibrate  --i0 dry0.png --i90 dry90.png [--out calibration.json]
  python -m polareye run        --server URL --vehicle bus-22  (on the Raspberry Pi)
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import cv2

from . import polarisation as P
from . import sim
from .classify import Thresholds, classify_patch
from .pipeline import Pipeline, annotate, annotate_comparison, post_readings
from .sensors import RIGA_ROUTES, SimulatedGPS
from .snow import SnowDetector

ROOT = Path(__file__).resolve().parent.parent


def load_cal(path: str | None) -> P.Calibration:
    if path and Path(path).exists():
        return P.Calibration.from_dict(json.loads(Path(path).read_text()))
    return P.Calibration()


def cmd_serve(a, block=True, sim_ctrl=None):
    from .server import serve
    from .sim_runner import DemoController
    from .store import Store, load_sites

    store = Store(a.db, load_sites(ROOT / "data" / "sites.json"))
    if getattr(a, "fixture", False) and sim_ctrl is None:
        store.seed_fixture()
    if getattr(a, "enable_sim", False) and sim_ctrl is None:
        sim_ctrl = DemoController(
            store,
            fixture=getattr(a, "fixture", False),
            live_gps=not getattr(a, "no_live_gps", False),
        )
        sim_ctrl.start()

    srv = serve(store, a.host, a.port, a.weather, sim_ctrl=sim_ctrl)
    print(f"PolarEye dashboard: http://{a.host}:{a.port}/", flush=True)
    if block:
        srv.serve_forever()
    else:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def cmd_simulate(a):
    """Simulated vehicles drive Riga routes, render polarisation frames from the
    ground-truth world, run the real pipeline and post readings."""
    world = sim.SimulatedWorld()
    pipe = Pipeline(cal=P.Calibration(gain_ratio=1 / 0.9))  # simulator's known camera gain
    route_items = list(RIGA_ROUTES.items())
    names = ["bus-3", "tram-1", "bus-22", "bus-7", "tram-5", "bus-15"]
    vehicles = []
    for i in range(a.vehicles):
        rname, rcoords = route_items[i % len(route_items)]
        g = SimulatedGPS(route=rcoords, speed_kmh=19 + 2.5 * i)
        g.d = i * sum(g.legs) / a.vehicles
        vehicles.append((names[i % len(names)], rname, g))
    dt, t_sim, frame = 2.0, 0.0, 0
    cleared = False
    print(f"simulating {a.vehicles} vehicles -> {a.server}", flush=True)
    while a.duration <= 0 or t_sim < a.duration:
        batch = []
        for vid, rname, g in vehicles:
            fix = g.step(dt)
            state = world.state_at(fix.lat, fix.lon)
            i0, i90, _, _ = sim.render_pair([state], size=(96, 128), seed=frame)
            frame += 1
            dec, scene, _, _ = pipe.process(i0, i90, world.surface_temp(state, fix.lat, fix.lon))
            rec = pipe.reading(dec, scene, fix.lat, fix.lon, vid, speed_kmh=fix.speed_kmh, heading=fix.heading)
            rec["route"] = rname
            batch.append(rec)
        post_readings(a.server, batch)
        t_sim += dt
        if not cleared and a.clear_after > 0 and t_sim > a.clear_after:
            label = world.grit_next_ice()
            cleared = True
            print(f"[t={t_sim:.0f}s] crew gritted {label}; next passes should log a clearance", flush=True)
        time.sleep(dt / a.speedup)


def cmd_demo(a):
    from .sim_runner import DemoController
    from .store import Store, load_sites

    store = Store(a.db, load_sites(ROOT / "data" / "sites.json"))
    ctrl = DemoController(
        store,
        vehicles=a.vehicles,
        speedup=a.speedup,
        clear_after=a.clear_after,
        fixture=getattr(a, "fixture", False),
        live_gps=not getattr(a, "no_live_gps", False),
    )
    ctrl.start()
    srv = cmd_serve(a, block=True, sim_ctrl=ctrl)
    return srv


def cmd_tiles(a):
    if a.i0 and a.i90:
        i0, i90 = cv2.imread(a.i0, cv2.IMREAD_UNCHANGED), cv2.imread(a.i90, cv2.IMREAD_UNCHANGED)
        boxes = [tuple(int(v) for v in b.split(",")) for b in a.boxes]
        normal = cv2.addWeighted(P.to_gray_float(i0), 0.5, P.to_gray_float(i90), 0.5, 0)
        normal = (normal * 255).clip(0, 255).astype("uint8")
        cal = load_cal(a.cal)
    else:
        i0, i90, normal, boxes = sim.render_pair(["dry", "wet", "ice"], seed=a.seed)
        cal = P.Calibration(gain_ratio=1 / 0.9)
        print("synthetic tiles: dry | wet | ice (left -> right)")
    temps = a.temps or [3.0, 3.0, -2.0]
    th = Thresholds(gloss=a.gloss)
    g_img, _, _ = P.gloss_image(i0, i90, cal)
    labels = []
    for i, p in enumerate(P.analyse_boxes(i0, i90, boxes, cal)):
        s, conf = classify_patch(p, temps[i] if i < len(temps) else None, th)
        labels.append((s.value, p.gloss, temps[i]))
        print(f"tile {i + 1}: gloss={p.gloss:.3f} texture={p.texture:.3f} brightness={p.brightness:.3f} "
              f"T={temps[i]:+.1f}C -> {s.value} ({conf:.0%})")
    out = annotate(normal, boxes, labels)
    comp = annotate_comparison(normal, g_img, boxes, labels)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), out):
        raise SystemExit(f"could not write {a.out}")
    cv2.imwrite(str(out_path.with_name("normal_camera.png")), normal)
    cv2.imwrite(str(out_path.with_name("tiles_comparison.png")), comp)
    print(f"wrote {a.out}")


def cmd_calibrate(a):
    cal = P.calibrate([(cv2.imread(a.i0, cv2.IMREAD_UNCHANGED), cv2.imread(a.i90, cv2.IMREAD_UNCHANGED))])
    Path(a.out).write_text(json.dumps(cal.to_dict(), indent=2))
    print(f"gain_ratio={cal.gain_ratio:.4f} shift_px={cal.shift_px:.2f} residual_gloss={cal.residual_gloss:.4f}; wrote {a.out}")


def cmd_run(a):
    from .sensors import MLX90614, PolarCameraPair, SerialGPS

    cams, ir, gps = PolarCameraPair(a.exposure), MLX90614(), SerialGPS(a.gps)
    pipe = Pipeline(load_cal(a.cal), Thresholds(gloss=a.gloss), SnowDetector(a.model))
    queue: list[dict] = []
    try:
        while True:
            t0 = time.time()
            i0, i90 = cams.grab()
            fix = gps.fix()
            dec, scene, _, _ = pipe.process(i0, i90, ir.surface_temp())
            if fix:
                queue.append(pipe.reading(dec, scene, fix.lat, fix.lon, a.vehicle,
                                            speed_kmh=fix.speed_kmh, heading=fix.heading))
            if len(queue) >= a.batch and post_readings(a.server, queue):
                queue.clear()
            queue = queue[-5000:]  # keep buffering through mobile dead zones
            print(f"{dec.surface.value:10s} gloss={dec.gloss:.2f} T={dec.surface_temp:+.1f} "
                  f"{'%.5f,%.5f' % (fix.lat, fix.lon) if fix else 'no fix'}")
            time.sleep(max(0.0, a.period - (time.time() - t0)))
    finally:
        cams.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="polareye")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def server_args(p):
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8780)
        p.add_argument("--db", default="polareye.db")
        p.add_argument("--weather", default="auto", help="auto | open-meteo | demo | path to hourly JSON")
        p.add_argument("--fixture", action="store_true", help="seed deterministic Riga QA snapshot")
        p.add_argument("--enable-sim", action="store_true", help="enable in-browser demo controls")
        p.add_argument("--no-live-gps", action="store_true", help="use simulated GTFS fleet instead of live Rigas Satiksme GPS")

    def sim_args(p):
        p.add_argument("--server", default="http://127.0.0.1:8780")
        p.add_argument("--vehicles", type=int, default=4)
        p.add_argument("--speedup", type=float, default=8.0)
        p.add_argument("--duration", type=float, default=0, help="sim seconds, 0 = forever")
        p.add_argument("--clear-after", type=float, default=400, help="sim seconds until a crew grits one spot")

    p = sub.add_parser("serve"); server_args(p)
    p = sub.add_parser("simulate"); sim_args(p)
    p = sub.add_parser("demo"); server_args(p); sim_args(p)
    p = sub.add_parser("tiles")
    p.add_argument("--i0"); p.add_argument("--i90"); p.add_argument("--boxes", nargs="*", default=[])
    p.add_argument("--temps", type=float, nargs="*"); p.add_argument("--cal")
    p.add_argument("--gloss", type=float, default=0.25); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="tiles_annotated.png")
    p = sub.add_parser("calibrate")
    p.add_argument("--i0", required=True); p.add_argument("--i90", required=True)
    p.add_argument("--out", default="calibration.json")
    p = sub.add_parser("run")
    p.add_argument("--server", required=True); p.add_argument("--vehicle", default="bus-test")
    p.add_argument("--cal", default="calibration.json"); p.add_argument("--model")
    p.add_argument("--gps", default="/dev/serial0"); p.add_argument("--gloss", type=float, default=0.25)
    p.add_argument("--exposure", type=int, default=2000); p.add_argument("--period", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=10)

    a = ap.parse_args(argv)
    if a.cmd == "serve":
        cmd_serve(a)
    elif a.cmd == "simulate":
        cmd_simulate(a)
    elif a.cmd == "demo":
        cmd_demo(a)
    else:
        {"tiles": cmd_tiles, "calibrate": cmd_calibrate, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
