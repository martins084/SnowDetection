"""Hardware drivers for the Raspberry Pi sensor box, each with a simulator twin.

* Two Pi cameras (CSI 0 = 0 deg filter, CSI 1 = 90 deg filter) via picamera2
* MLX90614 IR surface thermometer on I2C (address 0x5A) via smbus2
* GPS (u-blox NEO-6M/M8N style) on serial, NMEA RMC/GGA sentences via pyserial

Hardware libraries are imported lazily so the package runs on a laptop.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------- cameras
class PolarCameraPair:
    """Grabs a near-simultaneous frame from both cameras with locked exposure."""

    def __init__(self, exposure_us: int = 2000, gain: float = 2.0, size=(1280, 720)):
        from picamera2 import Picamera2  # type: ignore

        self.cams = [Picamera2(0), Picamera2(1)]
        for cam in self.cams:
            cfg = cam.create_still_configuration(main={"size": size, "format": "RGB888"})
            cam.configure(cfg)
            # fixed exposure/gain/white balance so the two channels are comparable
            cam.set_controls({"ExposureTime": exposure_us, "AnalogueGain": gain, "AeEnable": False,
                              "AwbEnable": False, "ColourGains": (1.5, 1.5)})
            cam.start()
        time.sleep(1.0)

    def grab(self) -> tuple[np.ndarray, np.ndarray]:
        r0 = self.cams[0].capture_request()
        r1 = self.cams[1].capture_request()
        try:
            return r0.make_array("main"), r1.make_array("main")
        finally:
            r0.release()
            r1.release()

    def close(self):
        for cam in self.cams:
            cam.stop()


# ----------------------------------------------------------------- thermometer
class MLX90614:
    ADDR = 0x5A
    T_OBJ1 = 0x07
    T_AMB = 0x06

    def __init__(self, bus: int = 1, addr: int = ADDR):
        from smbus2 import SMBus  # type: ignore

        self.bus = SMBus(bus)
        self.addr = addr

    def _read(self, reg: int) -> float:
        raw = self.bus.read_word_data(self.addr, reg)
        return raw * 0.02 - 273.15

    def surface_temp(self) -> float:
        return self._read(self.T_OBJ1)

    def ambient_temp(self) -> float:
        return self._read(self.T_AMB)


# ------------------------------------------------------------------------- GPS
@dataclass
class Fix:
    lat: float
    lon: float
    speed_kmh: float = 0.0
    heading: float = 0.0
    t: float = 0.0


def _nmea_deg(value: str, hemi: str) -> float:
    if not value:
        return float("nan")
    dot = value.index(".")
    deg = float(value[: dot - 2]) + float(value[dot - 2:]) / 60.0
    return -deg if hemi in ("S", "W") else deg


def nmea_checksum_ok(line: str) -> bool:
    if not line.startswith("$") or "*" not in line:
        return False
    body, cs = line[1:].split("*", 1)
    x = 0
    for ch in body:
        x ^= ord(ch)
    return f"{x:02X}" == cs.strip()[:2].upper()


def parse_rmc(line: str) -> Fix | None:
    """Parse $GPRMC / $GNRMC. Returns None for invalid/no-fix sentences."""
    if not nmea_checksum_ok(line):
        return None
    f = line.split("*")[0].split(",")
    if not f[0].endswith("RMC") or len(f) < 9 or f[2] != "A":
        return None
    speed = float(f[7]) * 1.852 if f[7] else 0.0
    heading = float(f[8]) if f[8] else 0.0
    return Fix(_nmea_deg(f[3], f[4]), _nmea_deg(f[5], f[6]), speed, heading, time.time())


class SerialGPS:
    def __init__(self, port: str = "/dev/serial0", baud: int = 9600):
        import serial  # type: ignore

        self.ser = serial.Serial(port, baud, timeout=1)
        self.last: Fix | None = None

    def fix(self) -> Fix | None:
        for _ in range(20):
            line = self.ser.readline().decode("ascii", "ignore").strip()
            f = parse_rmc(line)
            if f:
                self.last = f
                break
        return self.last


# ------------------------------------------------------------------ simulators
# Official Rīgas Satiksme GTFS public transit corridors
_FALLBACK_ROUTES: dict[str, list[tuple[float, float]]] = {
    "Bus 3 · Daugavgrīva – Pļavnieki": [
        (56.95192, 24.113664), (56.950685, 24.116397), (56.947391, 24.119384),
        (56.959806, 24.129194), (56.955317, 24.116029), (56.95192, 24.113664),
    ],
    "Bus 22 · Abrenes iela – Lidosta": [
        (56.945654, 24.105251), (56.945693, 24.113909), (56.947391, 24.119384),
        (56.945654, 24.105251),
    ],
    "Tram 1 · Imanta – Jugla": [
        (56.945654, 24.105251), (56.945693, 24.113909), (56.950685, 24.116397),
        (56.95442, 24.125847), (56.959806, 24.129194), (56.945654, 24.105251),
    ],
    "Tram 7 · Ausekļa iela – Ķengarags": [
        (56.95889, 24.10004), (56.950685, 24.116397), (56.945693, 24.113909),
        (56.94120, 24.12250), (56.95889, 24.10004),
    ],
}


def _load_routes() -> dict[str, list[tuple[float, float]]]:
    path = Path(__file__).resolve().parent.parent / "data" / "routes.json"
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {name: [(float(a), float(b)) for a, b in pts] for name, pts in raw.items() if len(pts) >= 2}
    return _FALLBACK_ROUTES


RIGA_ROUTES: dict[str, list[tuple[float, float]]] = _load_routes()
RIGA_ROUTE = RIGA_ROUTES.get("Bus 3 · Daugavgrīva – Pļavnieki") or next(iter(RIGA_ROUTES.values()))

ROUTE_META: dict[str, dict] = {
    "Bus 3 · Daugavgrīva – Pļavnieki": {
        "short": "Bus 3",
        "kind": "bus",
        "route_short": "3",
        "gtfs_type": "Bus",
        "vehicle": "bus-3",
        "color": "#3B4A5A",
        "dark_color": "#8A9BB0",
    },
    "Bus 22 · Abrenes iela – Lidosta": {
        "short": "Bus 22",
        "kind": "bus",
        "route_short": "22",
        "gtfs_type": "Bus",
        "vehicle": "bus-22",
        "color": "#3B4A5A",
        "dark_color": "#8A9BB0",
    },
    "Tram 1 · Imanta – Jugla": {
        "short": "Tram 1",
        "kind": "tram",
        "route_short": "1",
        "gtfs_type": "Tram",
        "vehicle": "tram-1",
        "color": "#3B4A5A",
        "dark_color": "#8A9BB0",
    },
    "Tram 7 · Ausekļa iela – Ķengarags": {
        "short": "Tram 7",
        "kind": "tram",
        "route_short": "7",
        "gtfs_type": "Tram",
        "vehicle": "tram-7",
        "color": "#3B4A5A",
        "dark_color": "#8A9BB0",
    },
}


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


class SimulatedGPS:
    def __init__(self, route=RIGA_ROUTE, speed_kmh: float = 20.0):
        self.route, self.speed = route, speed_kmh
        self.d = 0.0  # distance travelled along route, metres
        self.legs = [_haversine(*route[i], *route[i + 1]) for i in range(len(route) - 1)]
        self._dir = 1
        self._closed = len(route) >= 2 and _haversine(*route[0], *route[-1]) <= 150.0

    def step(self, dt: float) -> Fix:
        total = max(1e-6, sum(self.legs))
        step_m = self.speed / 3.6 * dt
        if self._closed:
            self.d = (self.d + step_m) % total
        else:
            self.d += self._dir * step_m
            while self.d > total or self.d < 0.0:
                if self.d > total:
                    self.d = 2.0 * total - self.d
                    self._dir = -1
                elif self.d < 0.0:
                    self.d = -self.d
                    self._dir = 1
        rem = self.d
        for i, L in enumerate(self.legs):
            if L <= 1e-3:
                rem -= L
                continue
            if rem <= L or i == len(self.legs) - 1:
                f = max(0.0, min(1.0, rem / L))
                (a, b), (c, d) = self.route[i], self.route[i + 1]
                hdg = _bearing_deg(a, b, c, d) if self._dir >= 0 else _bearing_deg(c, d, a, b)
                return Fix(a + (c - a) * f, b + (d - b) * f, self.speed, round(hdg, 1), time.time())
            rem -= L
        return Fix(*self.route[0], self.speed, 0.0, time.time())


def _haversine(lat1, lon1, lat2, lon2) -> float:
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))
