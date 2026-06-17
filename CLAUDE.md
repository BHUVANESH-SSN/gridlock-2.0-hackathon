# GRIDLOCK 2.0 — Claude Code Context

## Project at a glance
AI-driven parking-enforcement intelligence for Bengaluru Traffic Police (BTP).
Ingests a ~298K-row illegal-parking violation CSV, clusters spatial hotspots, scores them by
congestion-impact proxy, and produces a self-contained HTML operations dashboard.

## File map
| File | Role |
|------|------|
| `parking_intel.py` | End-to-end pipeline: load → sweep-dedup → DBSCAN cluster → priority score → enforcement schedule |
| `build_dashboard.py` | Runs the pipeline then injects JSON into `dashboard_template.html` |
| `dashboard_template.html` | Leaflet map + hotspot rail + temporal heat-grid UI; placeholders `__HOTSPOTS__`, `__SCHEDULE__`, `__SUMMARY__`, `__HEAT__` |
| `problem1.csv` | Raw BTP violations dataset (298 277 rows, ~105 MB) |
| `out_hotspots.csv` | Ranked hotspot table (113 hotspots) |
| `out_enforcement_schedule.csv` | Per-hotspot deployment windows |
| `out_hotspots.geojson` | GeoJSON for map overlay |
| `out_summary.json` | Headline stats used in dashboard header |
| `parkwatch_dashboard.html` | Final self-contained dashboard (open in browser) |

## How to run

```bash
# Pipeline only (writes out_*.csv / .geojson / .json)
python parking_intel.py problem1.csv --min-samples 150 --eps 60

# Full dashboard rebuild
python build_dashboard.py problem1.csv --min-samples 150 --eps 60
# open parkwatch_dashboard.html in browser
```

Key CLI parameters:
- `--min-samples` — minimum violations to form a hotspot (default 150). Lower = more hotspots, weaker signal.
- `--eps` — DBSCAN cluster radius in metres (default 60).

## Dataset schema (key columns)
```
id, latitude, longitude, location, vehicle_number, vehicle_type,
violation_type   # JSON array e.g. ["WRONG PARKING","PARKING NEAR ROAD CROSSING"]
offence_code     # JSON array of int codes e.g. [112,104]
created_datetime # ISO 8601 UTC
closed_datetime  # NULL if not yet resolved
police_station, junction_name, device_id, center_code
data_sent_to_scita, validation_status
```

Bengaluru bounding box filter: lat 12.7–13.2, lon 77.3–77.9.
Timestamps are stored UTC; pipeline converts to IST (Asia/Kolkata) before hour/DOW analysis.

## Priority score formula
```
priority = 0.45 × norm(log_volume) + 0.40 × mean_severity + 0.15 × norm(peak_share)
```
Severity weights (in `SEVERITY` dict):
- `PARKING IN A MAIN ROAD` → 1.0
- `PARKING NEAR ROAD CROSSING` / `NEAR JUNCTION` → 0.9
- `WRONG PARKING` → 0.6
- `NO PARKING` → 0.5
- `FOOTPATH PARKING` → 0.4

## Known data limitations (do not paper over these)
1. **Caught-violation bias**: hotspots reflect where patrols already went. `n_devices` per hotspot surfaces patrol intensity as a transparency signal.
2. **No congestion ground-truth**: "congestion impact" is a proxy from violation severity × density, not measured traffic delay.
3. **Sweep deduplication**: same device/10-min window/35 m grid-cell deduped to one event to prevent a single officer sweep from inflating a hotspot. This removes 44 % of raw records.

## Dependencies
```
pandas, numpy, scikit-learn, json, ast, math
```
No requirements.txt yet — add one when packaging.

## Output columns — hotspots
`hotspot_id, lat, lon, police_station, area, volume, mean_severity, peak_share,
top_hours, weekend_pct, n_devices, volume_n, peak_n, priority`

## Coding conventions
- Keep the pipeline a single importable module (`parking_intel.py`); `build_dashboard.py` is a thin driver.
- All heavy computation stays in `parking_intel.py`; the dashboard template is pure HTML/JS.
- Prefer vectorised pandas/numpy over row-by-row loops. The sweep-dedup function documents why O(n²) haversine is avoided.
- Do not silently drop the `n_devices` patrol-bias column — enforcement officers need it to distinguish genuine hotspots from patrol artefacts.
