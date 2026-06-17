# GRIDLOCK 2.0 — AI-Driven Parking Enforcement Intelligence

> Detecting illegal parking hotspots and quantifying their congestion impact to enable targeted enforcement across Bengaluru.

---

## Problem

On-street illegal parking and spillover parking near commercial areas, metro stations, and events choke carriageways and intersections. Enforcement today is **patrol-based and reactive** — officers have no heatmap of where violations cluster, no insight into when they peak, and no way to prioritise zones by actual congestion impact.

**How can AI detect illegal parking hotspots and quantify their impact on traffic flow to enable targeted enforcement?**

---

## Solution

GRIDLOCK 2.0 is an end-to-end parking intelligence pipeline that transforms raw BTP violation data into an actionable operations dashboard in a single command.

```
298 277 BTP violation records
        │
        ▼
  Load + sanitise
  (Bengaluru bbox · IST timestamps · severity tagging)
        │
        ▼
  Sweep deduplication — removes 44% of records that are
  single-officer batch sweeps inflating hotspot counts
        │
        ▼
  Spatial DBSCAN clustering (eps=60 m · min_samples=150)
  → 113 enforcement hotspots
        │
        ├── Patrol bias correction
        │   Deflates scores where n_devices/volume is high;
        │   surfaces under-patrolled candidate zones
        │
        ├── Temporal drift analysis
        │   Month-over-month trend tags (rising/stable/declining)
        │   Sparkline per hotspot · flags 3 emerging zones
        │
        ├── Repeat offender intelligence
        │   Vehicles with 3+ violations boosted in priority
        │   Top-30 offender leaderboard per hotspot
        │
        ├── Enforcement quality metrics
        │   Per-hotspot approval / rejection / unreviewed rates
        │   from validation_status — flags poor-documentation zones
        │
        └── Optimised deployment windows
            Day × hour slots covering ~60% of each hotspot's activity
                    │
                    ▼
          ParkWatch Dashboard
          (self-contained HTML · Leaflet map · no server needed)
```

---

## Dashboard

The ParkWatch dashboard is a single offline HTML file. Open it in any browser — no install, no server.

**Features:**
- Interactive Leaflet map with per-hotspot boundary circles, convex hull overlay, gold selection highlight
- Three-tab left rail: Priority · Emerging · Repeat Offenders
- Right detail panel per hotspot:
  - Priority score, bias-corrected score, volume, severity, patrol units, trend tag
  - Monthly trend sparkline (Nov 2023 → Apr 2024)
  - Repeat offender concentration bar
  - 3-segment enforcement quality bar (approved / rejected / unreviewed)
  - Hour × weekday heat grid of when violations peak
  - Recommended deployment windows (top 4 time slots)
- "Show Under-Patrolled" toggle highlights zones with high violation density but low patrol coverage

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place problem1.csv in the project root

# 3. Build the dashboard
python build_dashboard.py problem1.csv --min-samples 150 --eps 60

# 4. Open in browser
xdg-open parkwatch_dashboard.html   # Linux
open parkwatch_dashboard.html       # macOS
```

**Pipeline only** (writes CSVs and GeoJSON, no dashboard):
```bash
python -m gridlock.parking_intel problem1.csv
```

**Run tests:**
```bash
python -m pytest tests/ -v
```

### CLI flags
| Flag | Default | Effect |
|------|---------|--------|
| `--min-samples` | 150 | Minimum violations to form a hotspot |
| `--eps` | 60 | DBSCAN cluster radius in metres (≈ one city block) |
| `--no-osm` | off | Skip OpenStreetMap road-type enrichment (faster, offline) |

---

## Key Results

| Metric | Value |
|--------|-------|
| Raw violation records | 298 277 |
| After sweep deduplication | ~166 000 (44% removed) |
| Hotspots identified | 113 |
| Top-10 hotspots share | 48.6% of clustered violations |
| Emerging hotspots flagged | 3 |
| Repeat offenders tracked | 30 (top leaderboard) |

---

## Priority Score

```
priority = 0.45 × norm(log volume)
         + 0.40 × mean severity weight
         + 0.15 × norm(temporal concentration)
```

| Violation type | Severity weight |
|----------------|-----------------|
| Parking in a main road | 1.0 |
| Parking near road crossing / junction | 0.9 |
| Wrong parking | 0.6 |
| No parking | 0.5 |
| Footpath parking | 0.4 |

Patrol bias correction applies a penalty of up to −40% where `n_devices/volume` is high, producing a `corrected_priority` alongside the raw score.

---

## Project Structure

```
GRIDLOCK_2.0/
├── build_dashboard.py          # Entry point — runs pipeline + builds HTML
├── requirements.txt
├── gridlock/                   # Core pipeline package
│   ├── __init__.py
│   ├── parking_intel.py        # Load · dedup · cluster · score · run()
│   ├── patrol_bias.py          # Patrol-concentration penalty + under-patrolled zones
│   ├── temporal_drift.py       # Month-over-month trend + emerging flag
│   ├── repeat_offenders.py     # Repeat-vehicle scoring + leaderboard
│   └── enforcement_quality.py  # Approval/rejection/unreviewed rates per hotspot
├── dashboard/
│   └── template.html           # Leaflet map + hotspot rail + detail panel
└── tests/
    ├── test_patrol_bias.py
    ├── test_temporal_drift.py
    ├── test_repeat_offenders.py
    └── test_enforcement_quality.py
```

**Outputs written after a run:**
| File | Contents |
|------|----------|
| `out_hotspots.csv` | 113 ranked hotspots with all enrichment columns |
| `out_enforcement_schedule.csv` | Deployment windows per top-20 hotspot |
| `out_hotspots.geojson` | Map overlay |
| `out_underpatrolled.csv` | Under-patrolled zone candidates |
| `out_repeat_offenders.csv` | Top-30 repeat offender leaderboard |
| `out_summary.json` | Headline stats for dashboard header |
| `parkwatch_dashboard.html` | Final self-contained dashboard |

---

## Known Limitations

1. **Caught-violation bias** — hotspots reflect where patrols already went, not necessarily the worst unpatrolled streets. `n_devices` is surfaced as a transparency signal.
2. **No congestion ground-truth** — "congestion impact" is a severity × density proxy, not measured traffic delay. Integration with ATCS or commercial speed-data APIs would make this a real metric.
3. **Static batch analysis** — pipeline re-runs from scratch on each invocation; no incremental updates or real-time feed.

---

## Dataset

- **Source:** Bengaluru Traffic Police (BTP) illegal parking violation records
- **Period:** November 2023 – April 2024
- **Records:** 298 277 rows
- **Key fields:** `latitude`, `longitude`, `violation_type` (JSON array), `created_datetime` (UTC), `vehicle_number`, `device_id`, `police_station`, `validation_status`
- **Spatial filter:** Bengaluru bounding box (lat 12.7–13.2, lon 77.3–77.9)
