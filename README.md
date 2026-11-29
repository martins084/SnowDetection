# PolarEye — Winter Sidewalk Operations & Black-Ice Telemetry

PolarEye turns public transit buses and trams in Riga into rolling winter-roadway probes. Co-/cross-polarised imaging (`0° / 90°`) paired with a non-contact IR surface thermometer distinguishes invisible black ice from wet asphalt and dry or gritted pavement, feeds an IR-calibrated 24-hour freeze-risk matrix, and drives an actionable crew dispatch dashboard.

## Quick start (laptop, no hardware)

```bash
pip install -r requirements.txt
python -m unittest -v tests.test_polareye
python -m polareye tiles --out out/tiles_annotated.png   # synthetic Demo Day comparison tiles
python -m polareye demo --db out/demo.db --speedup 8     # live dashboard + 3 simulated Riga transit routes
```

Open `http://127.0.0.1:8780/`. For a fixed, repeatable QA snapshot, add `--fixture` (`python -m polareye demo --fixture`).

## Dashboard views

- **Operations (`web/index.html`)** — Top 5-metric KPI strip (`Black ice`, `Open hazards`, `Cleared`, `Fleet online`, `24h peak risk`), live Riga transit map (OpenStreetMap street tiles + built-in architectural Riga SVG fallback), ranked crew dispatch queue with inline `Dispatch` / `Mark gritted` actions, slide-in telemetry inspector (`gloss` bullet bar, IR temp, texture, confidence), fleet tracker, 3-pass clearance audit log, next-12h freeze-risk preview, and surface mix / IR trend chart.
- **Forecast 24h** — 10 central Riga transit sites × 24h classed freeze-risk heatmap (`<30%` calm through `≥75%` underlined critical), site thermal curve (air, IR-biased pavement temperature, and dew point), weather scenario switcher (`Freeze-thaw`, `Freezing rain`, `Clear frost`), and 1-click `Pre-treat` actions.
- **Sensor Lab** — Live interactive simulator for the optical physics pipeline (`Normal camera I₀ + I₉₀`, `Polarisation gloss map`, `Co-polar 0°`, `Cross-polar 90°`), presets (`Dry / Wet / Black ice`, `After gritting`, `Near-zero band`, `Snow / Slush / Ice`), tunable gloss threshold slider, and micro-texture toggle.

## How detection & fusion work

| Step | File | What |
|---|---|---|
| Polarisation gloss & colormap | [polareye/polarisation.py](polareye/polarisation.py) | ECC homography alignment, gain calibration `k`, per-patch `gloss = (I0 − k·I90)/(I0 + k·I90)`, cross-polar diffuse micro-texture, and false-colour gloss map |
| Surface rules | [polareye/classify.py](polareye/classify.py) | Gloss + cross-polar micro-texture + IR temperature (`≤ −0.5 °C` → `black_ice`, `−0.5…+0.5 °C` → `ice_likely`, `> +0.5 °C` → `wet`; matte below dew point → `frost_risk`) |
| Snow / slush | [polareye/snow.py](polareye/snow.py) | Optional ONNX model via OpenCV DNN (`--model`), with HSV colour heuristic fallback |
| Optical Sensor Lab | [polareye/lab.py](polareye/lab.py) | Evaluates synthetic or preset tile triplets and returns annotated PNGs + patch metrics |
| Storage & dispatch | [polareye/store.py](polareye/store.py) | SQLite WAL-safe ~30 m cells, priority ranking, persistent `dispatches` & `vehicles` tables, and 3-consecutive-clean-pass `clearances` verification |
| IR-corrected forecast | [polareye/risk.py](polareye/risk.py) | Open-Meteo / LVĢMC hourly JSON / offline winter scenarios, bias-corrected by recent vehicle IR readings and live hazard confirmations |
| Server & demo controller | [polareye/server.py](polareye/server.py), [polareye/sim_runner.py](polareye/sim_runner.py) | Zero-dependency stdlib HTTP server (`GET /api/overview`, `/api/risk`, `/api/lab/tiles`, `POST /api/dispatch`, `/api/sim`) |

## HTTP API

- `GET /api/overview?window=3600` — single-source KPIs, ranked priorities, cells, fleet vehicles, clearances, surface breakdown, and timeline
- `POST /api/readings` / `GET /api/readings?since=3600` — ingest or query vehicle readings
- `POST /api/dispatch` — persist crew dispatch actions (`dispatch`, `gritted`, `pretreat`, `snooze`, `reopen`)
- `GET /api/risk?scenario=freeze_thaw` — IR-corrected 24h site risk forecast
- `GET /api/lab/tiles` — live optical Sensor Lab evaluation
- `GET /api/sim` / `POST /api/sim` — Demo Day simulation controls (when started with `demo` or `--enable-sim`)

## On the vehicle (Raspberry Pi)

```bash
pip install picamera2 smbus2 pyserial numpy opencv-python-headless
python -m polareye calibrate --i0 dry_0.png --i90 dry_90.png --out calibration.json
python -m polareye run --server http://<dashboard>:8780 --vehicle bus-22 --cal calibration.json [--model snow.onnx]
```

Cameras: CSI 0 = `0°` filter (parallel to LED polariser), CSI 1 = `90°`. MLX90614 on I2C `0x5A`. GPS NMEA on `/dev/serial0`.
