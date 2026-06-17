# GRIDLOCK 2.0 — Parking-Induced Congestion Intelligence

> AI-driven hotspot detection and enforcement scheduling for Bengaluru Traffic Police

---

## Problem Statement

On-street illegal parking near commercial areas, metro stations, and event venues chokes
carriageways and intersections across Bengaluru. Today, enforcement is entirely patrol-based
and reactive — officers have no visibility into *where* violations cluster, *when* they peak,
or *how much* each location actually impacts traffic flow.

**Core question:** How can AI detect illegal-parking hotspots and quantify their congestion
impact to enable targeted, data-driven enforcement?

---

## What This System Does

```
298 277 BTP violation records
        │
        ▼
  Load + sanitise (Bengaluru bbox, IST timestamps)
        │
        ▼
  Sweep deduplication  ─── removes 44 % of records that are
  (vectorised, O(n))        single-officer batch sweeps
        │
        ▼
  Spatial DBSCAN clustering (eps = 60 m, min_samples = 150)
        │
        ▼
  Priority scoring per hotspot
  (volume × severity × temporal concentration)
        │
        ▼
  Enforcement schedule  ─── hour × weekday windows covering
  (top 20 hotspots)         ~60 % of each hotspot's activity
        │
        ▼
  ParkWatch Dashboard  ─── single self-contained HTML file
  (Leaflet map + hotspot rail + heat grid)
```

### Key outputs
| Output | Description |
|--------|-------------|
| **113 ranked hotspots** | Each with lat/lon, police station, area name, priority score 0–100 |
| **Enforcement schedule** | Best deployment windows (day + hour) per top-20 hotspot |
| **ParkWatch dashboard** | Interactive map, sortable hotspot list, temporal heat-grid for selected hotspot |

---

## Quickstart

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn

# 2. Run full pipeline + build dashboard
python build_dashboard.py problem1.csv --min-samples 150 --eps 60

# 3. Open in browser
open parkwatch_dashboard.html          # macOS
xdg-open parkwatch_dashboard.html     # Linux
```

**Pipeline only** (no dashboard):
```bash
python parking_intel.py problem1.csv --min-samples 150 --eps 60
# writes: out_hotspots.csv, out_enforcement_schedule.csv,
#         out_hotspots.geojson, out_summary.json
```

### Tuning parameters
| Flag | Default | Effect |
|------|---------|--------|
| `--min-samples` | 150 | Raise to get fewer, stronger hotspots; lower for more granular clusters |
| `--eps` | 60 m | Cluster radius — 60 m ≈ one city block |

---

## Dataset

- **Source:** Bengaluru Traffic Police (BTP) violation records
- **Records:** 298 277 rows (after bbox filter; Nov 2023 – Apr 2024)
- **Key fields:** `latitude`, `longitude`, `violation_type` (JSON array),
  `created_datetime` (UTC), `police_station`, `device_id`, `vehicle_number`

---

## Priority Score

```
priority = 0.45 × norm(log volume)
         + 0.40 × mean severity weight
         + 0.15 × norm(temporal concentration)
```

Severity weights reflect physical lane-blockage impact:

| Violation type | Weight |
|----------------|--------|
| Parking in a main road | 1.0 |
| Parking near road crossing / junction | 0.9 |
| Wrong parking | 0.6 |
| No parking | 0.5 |
| Footpath parking | 0.4 |

---

## Current State

### What works
- Full end-to-end pipeline from raw CSV to ranked hotspots in a single command
- Vectorised sweep deduplication (scales to millions of rows without O(n²) haversine)
- 113 hotspots identified; top 10 account for **47.6 %** of clustered violations
- Self-contained dashboard — no server needed, works offline
- Patrol-bias transparency: `n_devices` column flags hotspots driven by patrol concentration

### Honest limitations
1. **Caught-violation bias** — hotspots map where patrols *already go*, not necessarily the worst-offending streets that have never been patrolled.
2. **No real congestion signal** — "impact" is a proxy (severity × density). No ground-truth traffic-delay data is in the dataset.
3. **Static batch analysis** — pipeline re-runs from scratch; no incremental updates or real-time feed.

---

## Improvements Needed

### High priority (directly addresses the problem statement)

| # | Improvement | Why |
|---|-------------|-----|
| 1 | **Integrate traffic speed / volume data** (e.g. Google Maps API, HERE, or city ATCS feeds) | Replace severity proxy with measured congestion delta — turns a heuristic into a ground-truth metric |
| 2 | **Patrol-bias correction** | Weight hotspot scores down when `n_devices` is high relative to `volume`; surface "under-patrolled" candidate zones via anomaly detection on violation density vs. patrol density |
| 3 | **Temporal drift tracking** | Month-over-month hotspot comparison to detect emerging zones and dissolved ones; currently all data is treated as a flat snapshot |
| 4 | **Repeat-offender analysis** | `vehicle_number` column is present; link repeat violators to hotspot intensity and feed into deterrence scoring |

### Medium priority (operational value)

| # | Improvement | Why |
|---|-------------|-----|
| 5 | **Closed-violation outcome analysis** | `closed_datetime` is mostly NULL — when populated, time-to-resolution per station/hotspot reveals enforcement efficacy |
| 6 | **Junction-type enrichment** | `junction_name` field is populated but unused; crossing vs. mid-block vs. signal junction affects severity differently |
| 7 | **SCITA integration audit** | `data_sent_to_scita` flag exists; analyse whether SCITA-forwarded violations correlate with faster resolution or lower recurrence |
| 8 | **Center-code / zone analysis** | `center_code` groups precincts — aggregate hotspot density by zone to support strategic resource allocation |

### Lower priority (engineering / productionisation)

| # | Improvement | Why |
|---|-------------|-----|
| 9 | **Incremental pipeline** | Currently full re-scan of 105 MB CSV on each run; partition by month, cache cluster labels, only reprocess new data |
| 10 | **Confidence intervals on priority scores** | Bootstrap or Poisson CI on `volume` to distinguish statistically significant hotspots from marginal ones |
| 11 | **GeoJSON + WMS export for GIS tools** | `out_hotspots.geojson` already exists; add styling properties and a WMS-compatible tile endpoint for integration with city GIS platforms |
| 12 | **`requirements.txt` and packaging** | No dependency file exists yet; add versioned requirements and a `pyproject.toml` |

---

## Project Structure

```
GRIDLOCK_2.0/
├── parking_intel.py          # Core pipeline module
├── build_dashboard.py        # Pipeline runner + dashboard builder
├── dashboard_template.html   # HTML/JS/CSS dashboard shell
├── problem1.csv              # Raw violations dataset (~105 MB)
├── out_hotspots.csv          # Pipeline output: ranked hotspots
├── out_enforcement_schedule.csv  # Pipeline output: deployment windows
├── out_hotspots.geojson      # Pipeline output: map overlay
├── out_summary.json          # Pipeline output: headline stats
└── parkwatch_dashboard.html  # Final built dashboard (open in browser)
```

---

## Competition Context

Built for **Smart India Hackathon / GRIDLOCK challenge** — Problem: *Poor Visibility on
Parking-Induced Congestion*. The system directly addresses the stated need for an AI heatmap
of parking violations vs. congestion impact to prioritise enforcement zones.
