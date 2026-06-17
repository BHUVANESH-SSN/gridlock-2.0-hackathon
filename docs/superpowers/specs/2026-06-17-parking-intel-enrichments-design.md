# Parking Intelligence — High-Priority Enrichments Design

**Date:** 2026-06-17
**Status:** Approved
**Scope:** Three new enrichment modules + dashboard panels for GRIDLOCK 2.0

---

## Overview

Three independent enrichment modules added to the pipeline after OSM road-type enrichment:

```
load → dedup_sweeps → enrich_osm_severity
  → apply_patrol_bias      (patrol_bias.py)
  → enrich_temporal_drift  (temporal_drift.py)   [post-cluster]
  → enrich_repeat_offenders (repeat_offenders.py) [post-cluster]
  → score_hotspots → build_schedule → write outputs → build dashboard
```

Each module is a standalone file exporting one primary public function. `parking_intel.py`'s `run()` imports and calls them in sequence. Each adds columns to the hotspot table and/or writes additional output files.

---

## Module 1 — `patrol_bias.py`

### Purpose
Prevent patrol-manufactured hotspots from outranking genuinely congested streets. Surface areas that may be worse than the data shows because they've never been patrolled.

### Public function
```python
def apply_patrol_bias(hot: pd.DataFrame, threshold: float = 0.05) -> pd.DataFrame:
    """Add bias_penalty and corrected_priority columns to hotspot table."""
```

### Score deflation
- Input: hotspot table with `volume`, `n_devices`, `priority` columns
- `patrol_concentration = n_devices / volume`
- `bias_penalty = clamp(patrol_concentration / threshold, 0.0, 1.0)`
- `corrected_priority = priority × (1 − 0.4 × bias_penalty)`
- Columns added: `patrol_concentration`, `bias_penalty`, `corrected_priority`
- Max deflation: 40% — hotspots are discounted, never zeroed

### Under-patrolled zones
```python
def find_underpatrolled_zones(df: pd.DataFrame, grid_m: int = 200) -> pd.DataFrame:
    """Return ranked grid cells with high violation density but low device diversity."""
```
- Snap all violations to a 200m grid (same vectorised grid-snap logic as `dedup_sweeps`)
- Per cell: `density = violation_count`, `device_diversity = unique_devices`
- Score: `density / log1p(device_diversity)` — high violations, few devices = under-watched
- Output: `out_underpatrolled.csv` + `out_underpatrolled.geojson`
- Dashboard: second map layer toggled via a "Under-Patrolled" button; separate tab in left rail

---

## Module 2 — `temporal_drift.py`

### Purpose
Show whether each hotspot is getting worse, stable, or improving — and surface locations climbing fast that enforcement hasn't caught up with yet.

### Public function
```python
def enrich_temporal_drift(hot: pd.DataFrame, clustered: pd.DataFrame) -> pd.DataFrame:
    """Add trend, monthly_counts, and emerging columns to hotspot table."""
```

### Trend tag
- Group `clustered` by `(cluster, year-month)`, count violations per bucket
- Compare mean of first 2 months (Nov–Dec 2023) vs last 2 months (Mar–Apr 2024):
  - `ratio = mean(last_2) / mean(first_2)`
  - `rising` if ratio > 1.3
  - `declining` if ratio < 0.7
  - `stable` otherwise
- Columns added: `trend` (string), `trend_ratio` (float)
- Dashboard: badge on each hotspot card in the left rail (▲ rising, ▼ declining, — stable)

### Monthly sparkline data
- Per hotspot: list of 6 monthly counts (Nov 2023 → Apr 2024), zero-padded for missing months
- Added as `monthly_counts` column (JSON-serialised list) in hotspot table
- Dashboard: 6-bar inline sparkline rendered in the right-panel detail view when a hotspot is selected

### Emerging zones
- Rank hotspots by sum of last 2 months only
- Flag as `emerging = True` if: top-20 by recent volume AND outside top-20 by total volume
- Written to `out_emerging.csv`
- Dashboard: "Emerging" tab in the left rail alongside the main ranked list

---

## Module 3 — `repeat_offenders.py`

### Purpose
Identify structural parking problems (the same vehicles returning) vs random violations, and surface the worst repeat offenders for targeted enforcement.

### Public functions
```python
def enrich_repeat_offenders(hot: pd.DataFrame, df: pd.DataFrame,
                            clustered: pd.DataFrame,
                            min_repeats: int = 3) -> pd.DataFrame:
    """Add repeat_score and apply priority boost to hotspot table."""

def build_offender_leaderboard(df: pd.DataFrame, clustered: pd.DataFrame,
                               top_n: int = 30) -> pd.DataFrame:
    """Return top vehicles by total violation count with primary hotspot info."""
```

### Repeat score + priority boost
- A vehicle is a "repeat offender" if it appears ≥ `min_repeats` times in the full dataset
- Per hotspot cluster: `repeat_score = repeat_violations / total_violations` (0–1 fraction)
- Priority boost: `boosted_priority = corrected_priority × (1 + 0.2 × repeat_score)`
- Re-normalise all `final_priority` values to 0–100 after boost
- Columns added: `repeat_score`, `final_priority`
- `final_priority` becomes the sort key for the dashboard (replaces raw `priority`)

### Offender leaderboard
- Exclude NULL / blank / "NULL" vehicle numbers
- Columns: `vehicle_number`, `total_violations`, `primary_hotspot_id`, `primary_area`, `top_violation_types`
- Written to `out_repeat_offenders.csv`
- Dashboard: "Repeat Offenders" tab — sortable table with top 30 vehicles

---

## Dashboard changes (`dashboard_template.html`)

### Left rail — three tabs
Replace current single hotspot list with tabbed navigation:
- **Priority** (default) — existing ranked list, now sorted by `final_priority`, with trend badge
- **Emerging** — hotspots flagged `emerging = True`, sorted by recent-2-month volume
- **Repeat Offenders** — leaderboard table (vehicle_number, violations, area)

### Map — second layer
- Existing: hotspot circles coloured by `final_priority`
- New toggle button: "Under-Patrolled Zones" — renders `out_underpatrolled.geojson` as a separate circle layer in a distinct colour (e.g. teal vs amber)

### Right panel — hotspot detail additions
- `corrected_priority` alongside raw `priority` (shows how much patrol bias deflated the score)
- `repeat_score` as a percentage bar ("X% of violations are repeat offenders")
- Monthly sparkline (6-bar chart, Nov→Apr)
- Trend badge with ratio value

---

## Output files added
| File | Content |
|------|---------|
| `out_underpatrolled.csv` | Ranked under-patrolled grid cells |
| `out_underpatrolled.geojson` | GeoJSON for map overlay |
| `out_emerging.csv` | Hotspots with recent upward trend |
| `out_repeat_offenders.csv` | Top 30 repeat offender vehicles |

`out_hotspots.csv` gains new columns: `patrol_concentration`, `bias_penalty`, `corrected_priority`, `trend`, `trend_ratio`, `monthly_counts`, `repeat_score`, `final_priority`.

`out_summary.json` gains: `n_emerging`, `n_rising`, `n_declining`, `top_repeat_offender_violations`.

---

## Pipeline integration (`parking_intel.py` `run()`)

```python
def run(path, out_prefix="out", min_samples=150, eps_m=60, use_osm=True):
    df = load(path)
    df = dedup_sweeps(df)
    if use_osm:
        df = enrich_osm_severity(df)
    clustered = cluster_hotspots(df, eps_m=eps_m, min_samples=min_samples)
    hot = score_hotspots(clustered, df)

    # enrichments
    hot = apply_patrol_bias(hot)
    hot = enrich_temporal_drift(hot, clustered)
    offenders = build_offender_leaderboard(df, clustered)
    hot = enrich_repeat_offenders(hot, df, clustered)
    under = find_underpatrolled_zones(df)

    # write outputs ...
```

---

## Constraints
- All enrichment functions must be tolerant of missing columns (vehicle_number nulls, sparse monthly data)
- No new required dependencies beyond what's already installed (pandas, numpy, scipy, scikit-learn, requests)
- `--no-osm` flag behaviour unchanged; enrichments always run
- `build_dashboard.py` picks up new columns automatically via JSON injection
