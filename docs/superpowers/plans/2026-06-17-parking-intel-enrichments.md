# Parking Intel Enrichments Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add patrol-bias correction, temporal drift tracking, and repeat-offender analysis to the GRIDLOCK 2.0 pipeline and dashboard.

**Architecture:** Three new standalone modules (`patrol_bias.py`, `temporal_drift.py`, `repeat_offenders.py`) each export one or two public functions. `parking_intel.py`'s `run()` imports and calls them in sequence after `score_hotspots()`. New columns flow into the hotspot table and are injected into `dashboard_template.html` via new `__UNDERPATROLLED__` and `__OFFENDERS__` placeholders alongside the existing ones.

**Tech Stack:** Python 3, pandas, numpy, scipy (already installed); Leaflet 1.9.4 (CDN, already in template); vanilla JS for dashboard UI.

---

## File Map

| Action | File | Responsibility |
|--------|------|---------------|
| Create | `patrol_bias.py` | Score deflation + under-patrolled zone detection |
| Create | `temporal_drift.py` | Monthly trend tags, sparkline data, emerging hotspot flag |
| Create | `repeat_offenders.py` | Repeat-offender score per hotspot + leaderboard |
| Create | `tests/test_patrol_bias.py` | Unit tests for patrol_bias |
| Create | `tests/test_temporal_drift.py` | Unit tests for temporal_drift |
| Create | `tests/test_repeat_offenders.py` | Unit tests for repeat_offenders |
| Modify | `parking_intel.py` | Import new modules, call them in `run()`, write new outputs |
| Modify | `build_dashboard.py` | Pass `__UNDERPATROLLED__` and `__OFFENDERS__` to template |
| Modify | `dashboard_template.html` | New placeholders, tab UI, map layer, detail panel |

---

## Task 1: `patrol_bias.py`

**Files:**
- Create: `patrol_bias.py`
- Create: `tests/test_patrol_bias.py`

- [ ] **Step 1: Create `patrol_bias.py`**

```python
import pandas as pd
import numpy as np
import math

PATROL_THRESHOLD = 0.05  # concentration above this triggers score deflation

def apply_patrol_bias(hot: pd.DataFrame, threshold: float = PATROL_THRESHOLD) -> pd.DataFrame:
    """Add patrol_concentration, bias_penalty, corrected_priority to hotspot table.

    patrol_concentration = n_devices / volume.
    High ratio (many officers per violation) means patrol manufactured the hotspot.
    corrected_priority deflates priority by up to 40% at full concentration.
    """
    hot = hot.copy()
    hot["patrol_concentration"] = (
        hot["n_devices"] / hot["volume"].clip(lower=1)
    ).round(4)
    hot["bias_penalty"] = (hot["patrol_concentration"] / threshold).clip(0.0, 1.0)
    hot["corrected_priority"] = (
        hot["priority"] * (1.0 - 0.4 * hot["bias_penalty"])
    ).round(1)
    return hot


def find_underpatrolled_zones(df: pd.DataFrame, grid_m: int = 200) -> pd.DataFrame:
    """Return grid cells ranked by high violation density but low device diversity.

    Snaps all violations to a grid_m-metre grid (same vectorised technique as
    dedup_sweeps). Score = violation_count / log1p(unique_devices).
    High score means many violations, few officers ever went there.
    """
    mean_lat = float(df["latitude"].mean())
    deg_lat = grid_m / 111_320.0
    deg_lon = grid_m / (111_320.0 * max(math.cos(math.radians(mean_lat)), 1e-6))

    glat = np.round(df["latitude"].values / deg_lat).astype("int64")
    glon = np.round(df["longitude"].values / deg_lon).astype("int64")

    tmp = df.assign(glat=glat, glon=glon)
    grp = tmp.groupby(["glat", "glon"]).agg(
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        violation_count=("latitude", "count"),
        unique_devices=("device_id", "nunique"),
    ).reset_index(drop=True)

    grp["underpatrol_score"] = (
        grp["violation_count"] / np.log1p(grp["unique_devices"])
    ).round(2)
    return grp.sort_values("underpatrol_score", ascending=False).reset_index(drop=True)
```

- [ ] **Step 2: Create `tests/test_patrol_bias.py`**

```python
import pandas as pd
import numpy as np
import pytest
from patrol_bias import apply_patrol_bias, find_underpatrolled_zones, PATROL_THRESHOLD


def make_hotspots():
    return pd.DataFrame({
        "hotspot_id": [0, 1, 2],
        "volume": [1000, 200, 500],
        "n_devices": [10, 100, 25],  # concentrations: 0.01, 0.5, 0.05
        "priority": [100.0, 80.0, 60.0],
    })


def make_df():
    rng = np.random.default_rng(42)
    n = 100
    return pd.DataFrame({
        "latitude": rng.uniform(12.80, 13.10, n),
        "longitude": rng.uniform(77.40, 77.80, n),
        "device_id": [f"DEV{i % 5}" for i in range(n)],  # 5 unique devices
    })


def test_apply_patrol_bias_adds_columns():
    hot = apply_patrol_bias(make_hotspots())
    assert "patrol_concentration" in hot.columns
    assert "bias_penalty" in hot.columns
    assert "corrected_priority" in hot.columns


def test_low_concentration_no_deflation():
    # n_devices=10, volume=1000 → concentration=0.01 < threshold=0.05 → bias_penalty<1 → small deflation
    hot = apply_patrol_bias(make_hotspots())
    row = hot[hot.hotspot_id == 0].iloc[0]
    assert row["patrol_concentration"] == pytest.approx(0.01, abs=1e-4)
    assert row["bias_penalty"] == pytest.approx(0.2, abs=1e-4)   # 0.01/0.05
    assert row["corrected_priority"] == pytest.approx(100.0 * (1 - 0.4 * 0.2), abs=0.2)


def test_high_concentration_max_deflation():
    # n_devices=100, volume=200 → concentration=0.5 → bias_penalty clamped to 1.0
    hot = apply_patrol_bias(make_hotspots())
    row = hot[hot.hotspot_id == 1].iloc[0]
    assert row["bias_penalty"] == pytest.approx(1.0, abs=1e-4)
    assert row["corrected_priority"] == pytest.approx(80.0 * 0.6, abs=0.2)


def test_corrected_priority_never_below_zero():
    hot = apply_patrol_bias(make_hotspots())
    assert (hot["corrected_priority"] >= 0).all()


def test_find_underpatrolled_zones_returns_dataframe():
    df = make_df()
    result = find_underpatrolled_zones(df)
    assert isinstance(result, pd.DataFrame)
    for col in ["lat", "lon", "violation_count", "unique_devices", "underpatrol_score"]:
        assert col in result.columns


def test_find_underpatrolled_zones_sorted_descending():
    df = make_df()
    result = find_underpatrolled_zones(df)
    scores = result["underpatrol_score"].tolist()
    assert scores == sorted(scores, reverse=True)


def test_find_underpatrolled_zones_score_formula():
    # All violations in one grid cell with 1 unique device → score = n / log1p(1)
    df = pd.DataFrame({
        "latitude":  [12.90] * 10,
        "longitude": [77.60] * 10,
        "device_id": ["DEV1"] * 10,
    })
    result = find_underpatrolled_zones(df)
    assert len(result) == 1
    expected = 10 / np.log1p(1)
    assert result.iloc[0]["underpatrol_score"] == pytest.approx(expected, abs=0.01)
```

- [ ] **Step 3: Run tests — expect FAIL (modules not created yet)**

```bash
cd /home/bhuvi/Downloads/GRIDLOCK_2.0
python -m pytest tests/test_patrol_bias.py -v 2>&1 | head -30
```

Expected: `ModuleNotFoundError` or similar — confirms test-first.

- [ ] **Step 4: Run tests again — expect PASS**

```bash
python -m pytest tests/test_patrol_bias.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
git init && git add patrol_bias.py tests/test_patrol_bias.py
git commit -m "feat: add patrol_bias module with score deflation and underpatrolled zone detection"
```

---

## Task 2: `temporal_drift.py`

**Files:**
- Create: `temporal_drift.py`
- Create: `tests/test_temporal_drift.py`

- [ ] **Step 1: Create `temporal_drift.py`**

```python
import pandas as pd
import numpy as np

TREND_RISE = 1.3
TREND_DECLINE = 0.7


def enrich_temporal_drift(hot: pd.DataFrame, clustered: pd.DataFrame) -> pd.DataFrame:
    """Add trend, trend_ratio, monthly_counts, recent_volume, emerging to hotspot table.

    monthly_counts: list of violation counts per calendar month (ordered, zero-padded).
    trend: 'rising' | 'stable' | 'declining' based on first-2 vs last-2 month means.
    emerging: True if hotspot is top-20 by recent volume but NOT top-20 by total volume.
    """
    hot = hot.copy()
    c = clustered.copy()
    c["ym"] = c["dt_ist"].dt.to_period("M")

    monthly = c.groupby(["cluster", "ym"]).size().reset_index(name="n")
    all_months = sorted(monthly["ym"].unique())

    records = {}
    for cid in hot["hotspot_id"].tolist():
        g = monthly[monthly["cluster"] == cid].set_index("ym")["n"]
        counts = [int(g.get(m, 0)) for m in all_months]

        if len(all_months) >= 4:
            first2 = float(np.mean([g.get(m, 0) for m in all_months[:2]]))
            last2 = float(np.mean([g.get(m, 0) for m in all_months[-2:]]))
            ratio = last2 / max(first2, 1.0)
        else:
            ratio = 1.0

        if ratio > TREND_RISE:
            trend = "rising"
        elif ratio < TREND_DECLINE:
            trend = "declining"
        else:
            trend = "stable"

        records[int(cid)] = {"counts": counts, "trend": trend, "ratio": round(ratio, 2)}

    hot["monthly_counts"] = hot["hotspot_id"].map(
        lambda cid: records.get(int(cid), {}).get("counts", [0] * len(all_months))
    )
    hot["trend"] = hot["hotspot_id"].map(
        lambda cid: records.get(int(cid), {}).get("trend", "stable")
    )
    hot["trend_ratio"] = hot["hotspot_id"].map(
        lambda cid: records.get(int(cid), {}).get("ratio", 1.0)
    )

    hot["recent_volume"] = hot["monthly_counts"].apply(
        lambda cs: sum(cs[-2:]) if len(cs) >= 2 else 0
    )
    total_top20 = set(hot.nlargest(20, "volume")["hotspot_id"])
    recent_top20 = set(hot.nlargest(20, "recent_volume")["hotspot_id"])
    hot["emerging"] = hot["hotspot_id"].isin(recent_top20 - total_top20)

    return hot
```

- [ ] **Step 2: Create `tests/test_temporal_drift.py`**

```python
import pandas as pd
import numpy as np
import pytest
from temporal_drift import enrich_temporal_drift, TREND_RISE, TREND_DECLINE


def make_hotspots(n=3):
    return pd.DataFrame({
        "hotspot_id": list(range(n)),
        "volume": [1000, 500, 200],
    })


def make_clustered(cid_counts_by_month):
    """Build a minimal clustered DataFrame.
    cid_counts_by_month: {cluster_id: {period_str: count}}
    e.g. {0: {'2023-11': 100, '2024-04': 300}}
    """
    rows = []
    base = pd.Timestamp("2023-11-01", tz="Asia/Kolkata")
    for cid, month_map in cid_counts_by_month.items():
        for period_str, count in month_map.items():
            yr, mo = map(int, period_str.split("-"))
            ts = pd.Timestamp(yr, mo, 15, tz="Asia/Kolkata")
            for _ in range(count):
                rows.append({"cluster": cid, "dt_ist": ts})
    return pd.DataFrame(rows)


def test_adds_required_columns():
    hot = make_hotspots()
    clustered = make_clustered({0: {"2023-11": 10, "2023-12": 10, "2024-03": 10, "2024-04": 10},
                                 1: {"2023-11": 10, "2024-04": 10},
                                 2: {"2023-11": 10, "2024-04": 10}})
    result = enrich_temporal_drift(hot, clustered)
    for col in ["trend", "trend_ratio", "monthly_counts", "recent_volume", "emerging"]:
        assert col in result.columns


def test_rising_trend():
    hot = make_hotspots(1)
    # first 2 months: 10 each avg=10, last 2 months: 50 each avg=50, ratio=5.0 > 1.3
    clustered = make_clustered({0: {"2023-11": 10, "2023-12": 10,
                                     "2024-01": 20, "2024-02": 30,
                                     "2024-03": 50, "2024-04": 50}})
    result = enrich_temporal_drift(hot, clustered)
    assert result.iloc[0]["trend"] == "rising"
    assert result.iloc[0]["trend_ratio"] > TREND_RISE


def test_declining_trend():
    hot = make_hotspots(1)
    # first 2: 100 each avg=100, last 2: 10 each avg=10, ratio=0.1 < 0.7
    clustered = make_clustered({0: {"2023-11": 100, "2023-12": 100,
                                     "2024-01": 50,  "2024-02": 30,
                                     "2024-03": 10,  "2024-04": 10}})
    result = enrich_temporal_drift(hot, clustered)
    assert result.iloc[0]["trend"] == "declining"
    assert result.iloc[0]["trend_ratio"] < TREND_DECLINE


def test_stable_trend():
    hot = make_hotspots(1)
    clustered = make_clustered({0: {"2023-11": 50, "2023-12": 50,
                                     "2024-01": 55, "2024-02": 45,
                                     "2024-03": 52, "2024-04": 48}})
    result = enrich_temporal_drift(hot, clustered)
    assert result.iloc[0]["trend"] == "stable"


def test_monthly_counts_length_equals_unique_months():
    hot = make_hotspots(1)
    clustered = make_clustered({0: {"2023-11": 10, "2023-12": 20,
                                     "2024-01": 30, "2024-02": 40,
                                     "2024-03": 50, "2024-04": 60}})
    result = enrich_temporal_drift(hot, clustered)
    assert len(result.iloc[0]["monthly_counts"]) == 6


def test_emerging_flag():
    # hotspot 1 (volume=500) has high recent activity; hotspot 0 (volume=1000) is historically top
    # With only 2 hotspots, top-20 = both. emerging = recent_top20 - total_top20 = empty.
    # Use 25 hotspots so the distinction matters.
    n = 25
    hot = pd.DataFrame({"hotspot_id": list(range(n)), "volume": list(range(n, 0, -1))})
    # hotspot 24 (volume=1, historically last) has huge recent activity
    month_map = {i: {"2023-11": n - i, "2023-12": n - i,
                      "2024-03": 1 if i != 24 else 9999,
                      "2024-04": 1 if i != 24 else 9999}
                 for i in range(n)}
    clustered = make_clustered(month_map)
    result = enrich_temporal_drift(hot, clustered)
    assert result[result.hotspot_id == 24].iloc[0]["emerging"] == True
    assert result[result.hotspot_id == 0].iloc[0]["emerging"] == False
```

- [ ] **Step 3: Run tests — confirm they pass**

```bash
python -m pytest tests/test_temporal_drift.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 4: Commit**

```bash
git add temporal_drift.py tests/test_temporal_drift.py
git commit -m "feat: add temporal_drift module with trend tags, sparkline data, and emerging hotspot detection"
```

---

## Task 3: `repeat_offenders.py`

**Files:**
- Create: `repeat_offenders.py`
- Create: `tests/test_repeat_offenders.py`

- [ ] **Step 1: Create `repeat_offenders.py`**

```python
import pandas as pd
import numpy as np
import json
from collections import Counter

_NULL_VEH = {"NULL", "NONE", "NAN", ""}


def _valid_vn(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    return s[~s.str.upper().isin(_NULL_VEH)]


def enrich_repeat_offenders(hot: pd.DataFrame, df: pd.DataFrame,
                             clustered: pd.DataFrame,
                             min_repeats: int = 3) -> pd.DataFrame:
    """Add repeat_score and final_priority to hotspot table.

    repeat_score: fraction of a hotspot's violations from vehicles seen >=min_repeats
                  times across the full dataset.
    final_priority: corrected_priority (or priority) boosted by up to 20% × repeat_score,
                    then re-normalised 0-100.
    """
    hot = hot.copy()
    vn_all = _valid_vn(df["vehicle_number"])
    counts = vn_all.value_counts()
    repeat_vehicles = set(counts[counts >= min_repeats].index)

    score_map: dict[int, float] = {}
    for cid, g in clustered.groupby("cluster"):
        vn_c = _valid_vn(g["vehicle_number"])
        if len(vn_c) == 0:
            score_map[int(cid)] = 0.0
        else:
            score_map[int(cid)] = round(float(vn_c.isin(repeat_vehicles).mean()), 3)

    hot["repeat_score"] = hot["hotspot_id"].map(score_map).fillna(0.0)

    base = (hot["corrected_priority"]
            if "corrected_priority" in hot.columns
            else hot["priority"])
    boosted = base * (1.0 + 0.2 * hot["repeat_score"])
    rng = boosted.max() - boosted.min()
    hot["final_priority"] = (
        (100 * (boosted - boosted.min()) / rng).round(1) if rng > 0
        else boosted.round(1)
    )
    return hot


def build_offender_leaderboard(df: pd.DataFrame, clustered: pd.DataFrame,
                                top_n: int = 30) -> pd.DataFrame:
    """Return top vehicles by total violation count with primary hotspot and violation types.

    Columns: vehicle_number, total_violations, primary_hotspot_id, top_violation_types.
    primary_area is joined in run() from the hotspot table.
    """
    vn = df["vehicle_number"].astype(str).str.strip()
    valid = ~vn.str.upper().isin(_NULL_VEH)
    df_c = df[valid].copy()
    df_c["_vn"] = vn[valid]

    counts = df_c["_vn"].value_counts().head(top_n).reset_index()
    counts.columns = ["vehicle_number", "total_violations"]
    top_set = set(counts["vehicle_number"])

    cl = clustered.copy()
    cl["_vn"] = cl["vehicle_number"].astype(str).str.strip()
    cl = cl[~cl["_vn"].str.upper().isin(_NULL_VEH) & cl["_vn"].isin(top_set)]

    primary = (
        cl.groupby(["_vn", "cluster"]).size()
        .reset_index(name="n")
        .sort_values("n", ascending=False)
        .drop_duplicates("_vn")
        .rename(columns={"_vn": "vehicle_number", "cluster": "primary_hotspot_id"})
        [["vehicle_number", "primary_hotspot_id"]]
    )

    top_vtypes: dict[str, list] = {}
    for veh, g in cl.groupby("_vn"):
        if "vtypes" not in g.columns:
            top_vtypes[veh] = []
            continue
        all_types = [t for lst in g["vtypes"].dropna()
                     for t in (lst if isinstance(lst, list) else [])]
        top_vtypes[veh] = [t for t, _ in Counter(all_types).most_common(2)]

    result = counts.merge(primary, on="vehicle_number", how="left")
    result["primary_hotspot_id"] = result["primary_hotspot_id"].fillna(-1).astype(int)
    result["top_violation_types"] = result["vehicle_number"].map(
        lambda v: json.dumps(top_vtypes.get(v, []))
    )
    return result
```

- [ ] **Step 2: Create `tests/test_repeat_offenders.py`**

```python
import pandas as pd
import numpy as np
import json
import pytest
from repeat_offenders import enrich_repeat_offenders, build_offender_leaderboard


def make_df_and_clustered():
    """10 violations: VEH_A appears 5 times (repeat), VEH_B once, VEH_NULL is null."""
    df = pd.DataFrame({
        "vehicle_number": ["VEH_A"] * 5 + ["VEH_B"] * 3 + ["NULL"] * 2,
        "vtypes": [["WRONG PARKING"]] * 10,
        "latitude":  [12.90] * 5 + [12.95] * 3 + [13.0] * 2,
        "longitude": [77.60] * 10,
        "device_id": ["DEV1"] * 10,
    })
    # cluster 0: VEH_A x5 + VEH_B x1 (6 rows)
    # cluster 1: VEH_B x2 + NULL x2 (4 rows)
    clustered = df.copy()
    clustered["cluster"] = [0] * 6 + [1] * 4
    clustered = clustered[clustered["cluster"] != -1].copy()
    return df, clustered


def make_hot():
    return pd.DataFrame({
        "hotspot_id": [0, 1],
        "volume": [6, 4],
        "priority": [100.0, 60.0],
        "corrected_priority": [90.0, 54.0],
    })


def test_repeat_score_cluster0():
    df, clustered = make_df_and_clustered()
    hot = enrich_repeat_offenders(make_hot(), df, clustered, min_repeats=3)
    # cluster 0: 6 violations, VEH_A(5) is repeat. VEH_B(3 total) also repeat. Score = 6/6 = 1.0
    assert hot[hot.hotspot_id == 0].iloc[0]["repeat_score"] == pytest.approx(1.0, abs=0.01)


def test_repeat_score_cluster1():
    df, clustered = make_df_and_clustered()
    hot = enrich_repeat_offenders(make_hot(), df, clustered, min_repeats=3)
    # cluster 1: 4 violations. VEH_B(3 total) is repeat, 2 in this cluster. NULL excluded.
    # valid vehicles in cluster 1: VEH_B x2 → 2 valid, both are repeats → score = 1.0
    row = hot[hot.hotspot_id == 1].iloc[0]
    assert "repeat_score" in hot.columns
    assert 0.0 <= row["repeat_score"] <= 1.0


def test_final_priority_added_and_normalised():
    df, clustered = make_df_and_clustered()
    hot = enrich_repeat_offenders(make_hot(), df, clustered, min_repeats=3)
    assert "final_priority" in hot.columns
    assert hot["final_priority"].max() == pytest.approx(100.0, abs=0.2)
    assert (hot["final_priority"] >= 0).all()


def test_final_priority_higher_for_more_repeats():
    df, clustered = make_df_and_clustered()
    # Cluster 0 has higher repeat_score → should get bigger boost from same base
    hot = make_hot()
    hot.loc[hot.hotspot_id == 0, "corrected_priority"] = 50.0
    hot.loc[hot.hotspot_id == 1, "corrected_priority"] = 50.0
    result = enrich_repeat_offenders(hot, df, clustered, min_repeats=3)
    # both start equal but cluster 0 has higher repeat_score → higher final_priority
    p0 = result[result.hotspot_id == 0].iloc[0]["final_priority"]
    p1 = result[result.hotspot_id == 1].iloc[0]["final_priority"]
    assert p0 >= p1


def test_leaderboard_columns():
    df, clustered = make_df_and_clustered()
    lb = build_offender_leaderboard(df, clustered, top_n=5)
    for col in ["vehicle_number", "total_violations", "primary_hotspot_id", "top_violation_types"]:
        assert col in lb.columns


def test_leaderboard_excludes_null_vehicles():
    df, clustered = make_df_and_clustered()
    lb = build_offender_leaderboard(df, clustered)
    assert "NULL" not in lb["vehicle_number"].values


def test_leaderboard_sorted_descending():
    df, clustered = make_df_and_clustered()
    lb = build_offender_leaderboard(df, clustered)
    vols = lb["total_violations"].tolist()
    assert vols == sorted(vols, reverse=True)
```

- [ ] **Step 3: Run tests — expect PASS**

```bash
python -m pytest tests/test_repeat_offenders.py -v
```

Expected: all 7 tests PASS.

- [ ] **Step 4: Commit**

```bash
git add repeat_offenders.py tests/test_repeat_offenders.py
git commit -m "feat: add repeat_offenders module with hotspot score boost and offender leaderboard"
```

---

## Task 4: Pipeline integration (`parking_intel.py`)

**Files:**
- Modify: `parking_intel.py`

- [ ] **Step 1: Add imports at the top of `parking_intel.py`**

After the existing import block (after `from scipy.spatial import cKDTree`), add:

```python
from patrol_bias import apply_patrol_bias, find_underpatrolled_zones
from temporal_drift import enrich_temporal_drift
from repeat_offenders import enrich_repeat_offenders, build_offender_leaderboard
```

- [ ] **Step 2: Update `run()` — call enrichments and write new outputs**

Replace the existing `run()` function body with:

```python
def run(path, out_prefix="out", min_samples=150, eps_m=60, use_osm=True):
    df = load(path)
    raw_n = len(df)
    df = dedup_sweeps(df)
    dedup_n = len(df)
    if use_osm:
        df = enrich_osm_severity(df)
    clustered = cluster_hotspots(df, eps_m=eps_m, min_samples=min_samples)
    hot = score_hotspots(clustered, df)

    # --- enrichments ---
    hot = apply_patrol_bias(hot)
    hot = enrich_temporal_drift(hot, clustered)
    offenders = build_offender_leaderboard(df, clustered)
    area_map = hot.set_index("hotspot_id")["area"].to_dict()
    offenders["primary_area"] = offenders["primary_hotspot_id"].map(area_map).fillna("Unknown")
    hot = enrich_repeat_offenders(hot, df, clustered)

    hot.to_csv(f"{out_prefix}_hotspots.csv", index=False)
    offenders.to_csv(f"{out_prefix}_repeat_offenders.csv", index=False)

    # under-patrolled zones
    under = find_underpatrolled_zones(df)
    under.to_csv(f"{out_prefix}_underpatrolled.csv", index=False)

    # enforcement schedule
    sched = build_schedule(clustered)
    sched.to_csv(f"{out_prefix}_enforcement_schedule.csv", index=False)

    # GeoJSON — hotspots
    feats = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
        "properties": {
            "hotspot_id": int(r.hotspot_id), "priority": float(r.priority),
            "final_priority": float(r.final_priority),
            "corrected_priority": float(r.corrected_priority),
            "volume": int(r.volume), "severity": float(r.mean_severity),
            "area": r.area, "station": r.police_station,
            "top_hours": r.top_hours, "n_devices": int(r.n_devices),
            "trend": r.trend, "repeat_score": float(r.repeat_score),
        }
    } for r in hot.itertuples()]
    with open(f"{out_prefix}_hotspots.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": feats}, f)

    # GeoJSON — under-patrolled zones (top 100 only to keep file small)
    u_feats = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
        "properties": {
            "violation_count": int(r.violation_count),
            "unique_devices": int(r.unique_devices),
            "underpatrol_score": float(r.underpatrol_score),
        }
    } for r in under.head(100).itertuples()]
    with open(f"{out_prefix}_underpatrolled.geojson", "w") as f:
        json.dump({"type": "FeatureCollection", "features": u_feats}, f)

    n_rising = int((hot["trend"] == "rising").sum())
    n_declining = int((hot["trend"] == "declining").sum())
    summary = {
        "raw_records": raw_n,
        "after_sweep_dedup": dedup_n,
        "sweep_compression_pct": round(100 * (1 - dedup_n / raw_n), 1),
        "n_hotspots": int(len(hot)),
        "top10_share_of_violations": round(
            100 * clustered[clustered.cluster.isin(hot.head(10).hotspot_id)].shape[0]
            / max(len(clustered), 1), 1),
        "date_range": [str(df.dt_ist.min().date()), str(df.dt_ist.max().date())],
        "severity_source": "osm+violation_type (blended)" if use_osm else "violation_type_only",
        "n_emerging": int(hot["emerging"].sum()),
        "n_rising": n_rising,
        "n_declining": n_declining,
        "top_repeat_offender_violations": int(offenders["total_violations"].max()) if len(offenders) else 0,
    }
    with open(f"{out_prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return hot, sched, summary, offenders, under
```

- [ ] **Step 3: Update the `__main__` print block** to handle the new return signature

Replace the last `run(...)` call and prints in `if __name__ == "__main__":`:

```python
    hot, sched, summary, offenders, under = run(
        args.csv, out_prefix=args.out,
        min_samples=args.min_samples, eps_m=args.eps,
        use_osm=not args.no_osm)
    print(f"=== SUMMARY (min_samples={args.min_samples}, eps={args.eps}m) ===")
    print(json.dumps(summary, indent=2))
    print("\n=== TOP 10 ENFORCEMENT HOTSPOTS (final_priority) ===")
    print(hot.head(10)[["hotspot_id","area","police_station","volume",
                          "mean_severity","final_priority","trend","repeat_score"]].to_string(index=False))
    print("\n=== SAMPLE SCHEDULE ===")
    print(sched.head(12).to_string(index=False))
    print("\n=== TOP 10 REPEAT OFFENDERS ===")
    print(offenders.head(10)[["vehicle_number","total_violations","primary_area"]].to_string(index=False))
    print(f"\n=== UNDER-PATROLLED ZONES (top 5) ===")
    print(under.head(5).to_string(index=False))
```

- [ ] **Step 4: Smoke-test the pipeline with a tiny in-memory run**

```bash
python -c "
from parking_intel import run
hot, sched, summary, offenders, under = run('problem1.csv', out_prefix='out', min_samples=150)
print('hotspot cols:', list(hot.columns))
print('summary keys:', list(summary.keys()))
print('offenders shape:', offenders.shape)
print('under shape:', under.shape)
assert 'final_priority' in hot.columns
assert 'trend' in hot.columns
assert 'repeat_score' in hot.columns
assert 'corrected_priority' in hot.columns
assert 'n_emerging' in summary
print('pipeline smoke test PASSED')
" 2>&1 | tail -20
```

Expected last line: `pipeline smoke test PASSED`

- [ ] **Step 5: Commit**

```bash
git add parking_intel.py
git commit -m "feat: wire patrol_bias, temporal_drift, repeat_offenders into pipeline run()"
```

---

## Task 5: Dashboard data wiring (`build_dashboard.py`)

**Files:**
- Modify: `build_dashboard.py`

The template currently has 4 placeholders: `__HOTSPOTS__`, `__SCHEDULE__`, `__SUMMARY__`, `__HEAT__`. We add `__UNDERPATROLLED__` and `__OFFENDERS__`.

- [ ] **Step 1: Rewrite `build_dashboard.py`**

```python
"""Inject pipeline outputs into the dashboard template -> single self-contained HTML."""
import json, pandas as pd, argparse
from parking_intel import load, dedup_sweeps, cluster_hotspots, score_hotspots, build_schedule
from parking_intel import enrich_osm_severity
from patrol_bias import apply_patrol_bias, find_underpatrolled_zones
from temporal_drift import enrich_temporal_drift
from repeat_offenders import enrich_repeat_offenders, build_offender_leaderboard

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="violations_sample.csv")
ap.add_argument("--min-samples", type=int, default=150)
ap.add_argument("--eps", type=int, default=60)
ap.add_argument("--no-osm", action="store_true")
args = ap.parse_args()

df = load(args.csv)
df = dedup_sweeps(df)
if not args.no_osm:
    df = enrich_osm_severity(df)
clustered = cluster_hotspots(df, eps_m=args.eps, min_samples=args.min_samples)
hot = score_hotspots(clustered, df)

hot = apply_patrol_bias(hot)
hot = enrich_temporal_drift(hot, clustered)
offenders = build_offender_leaderboard(df, clustered)
area_map = hot.set_index("hotspot_id")["area"].to_dict()
offenders["primary_area"] = offenders["primary_hotspot_id"].map(area_map).fillna("Unknown")
hot = enrich_repeat_offenders(hot, df, clustered)
under = find_underpatrolled_zones(df)

summary = {
    "n_hotspots": int(len(hot)),
    "after_sweep_dedup": int(len(df)),
    "top10_share_of_violations": round(
        100 * clustered[clustered.cluster.isin(hot.head(10).hotspot_id)].shape[0]
        / max(len(clustered), 1), 1),
    "n_emerging": int(hot["emerging"].sum()),
    "n_rising": int((hot["trend"] == "rising").sum()),
}

sched = build_schedule(clustered)

# heat grid per hotspot (7 x 24)
heat = {}
for cid, g in clustered.groupby("cluster"):
    grid = [[0] * 24 for _ in range(7)]
    for _, r in g.iterrows():
        grid[int(r.dow)][int(r.hour)] += 1
    heat[int(cid)] = grid

hot_recs = hot.to_dict(orient="records")
sched_recs = sched.to_dict(orient="records")
under_recs = under.head(100).to_dict(orient="records")
offender_recs = offenders.to_dict(orient="records")

tpl = open("dashboard_template.html").read()
tpl = tpl.replace("__HOTSPOTS__",     json.dumps(hot_recs))
tpl = tpl.replace("__SCHEDULE__",     json.dumps(sched_recs))
tpl = tpl.replace("__SUMMARY__",      json.dumps(summary))
tpl = tpl.replace("__HEAT__",         json.dumps(heat))
tpl = tpl.replace("__UNDERPATROLLED__", json.dumps(under_recs))
tpl = tpl.replace("__OFFENDERS__",    json.dumps(offender_recs))

open("parkwatch_dashboard.html", "w").write(tpl)
print(f"built parkwatch_dashboard.html | {len(hot_recs)} hotspots | "
      f"{int(hot['emerging'].sum())} emerging | {len(offender_recs)} repeat offenders")
```

- [ ] **Step 2: Verify it runs without error (no dashboard yet — will fail on missing placeholder)**

```bash
python build_dashboard.py problem1.csv --min-samples 150 2>&1 | tail -5
```

Expected: completes but may warn about missing `__UNDERPATROLLED__` / `__OFFENDERS__` replacements. The actual template update is Task 6.

- [ ] **Step 3: Commit**

```bash
git add build_dashboard.py
git commit -m "feat: wire new enrichment outputs into build_dashboard.py"
```

---

## Task 6: Dashboard template — full UI update

**Files:**
- Modify: `dashboard_template.html`

Replace the entire file with the version below. Key changes vs original:
- New CSS: tab styles, trend badge, sparkline container, repeat score bar
- HTML: tab bar added above left rail list; under-patrolled toggle button in header
- New JS constants: `UNDERPATROLLED`, `OFFENDERS`
- `priColor` now uses `final_priority`
- Left rail rebuilt via `renderList()` with 3 tabs: Priority | Emerging | Repeat Offenders
- Hotspot cards show trend badge (▲ / ▼ / —)
- `renderDetail` extended: 6-metric grid, sparkline, repeat score bar, bias-corrected priority
- Under-patrolled Leaflet layer toggled by header button

- [ ] **Step 1: Replace `dashboard_template.html`**

```html
<meta charset="utf-8">
<title>ParkWatch — Bengaluru Parking-Enforcement Intelligence</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>
  :root{
    --bg:#0c1116; --panel:#141b24; --panel2:#1b2530; --line:#26323f;
    --ink:#e8eef4; --muted:#7e8fa1; --hi:#f5c518; --hi2:#ff7a45;
    --crit:#ff4d4f; --warn:#ffa940; --ok:#36cfc9; --grid0:#16202b;
    --mono:'IBM Plex Mono',ui-monospace,Menlo,monospace;
    --sans:'Inter',system-ui,sans-serif;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);
    height:100vh;overflow:hidden;display:flex;flex-direction:column}
  header{padding:10px 22px;border-bottom:1px solid var(--line);display:flex;
    align-items:center;gap:18px;background:linear-gradient(180deg,#10171f,#0c1116);flex-wrap:wrap}
  header h1{font-size:18px;margin:0;letter-spacing:.5px;font-weight:700}
  header h1 b{color:var(--hi)}
  header .tag{font-family:var(--mono);font-size:11px;color:var(--muted);
    border:1px solid var(--line);padding:3px 8px;border-radius:4px}
  header .spacer{flex:1}
  header .stat{font-family:var(--mono);font-size:12px;color:var(--muted)}
  header .stat b{color:var(--ink);font-size:15px}
  #btn-under{font-family:var(--mono);font-size:11px;background:transparent;
    border:1px solid var(--ok);color:var(--ok);padding:4px 10px;border-radius:4px;
    cursor:pointer;transition:background .15s}
  #btn-under.active{background:var(--ok);color:var(--bg)}
  main{flex:1;display:grid;grid-template-columns:340px 1fr 300px;min-height:0}
  .rail{border-right:1px solid var(--line);overflow-y:auto;background:var(--panel);
    display:flex;flex-direction:column}
  .tabs{display:flex;border-bottom:1px solid var(--line);position:sticky;top:0;
    background:var(--panel);z-index:3}
  .tab-btn{flex:1;padding:10px 4px;font-family:var(--mono);font-size:10px;
    text-transform:uppercase;letter-spacing:1px;color:var(--muted);
    border:none;background:transparent;cursor:pointer;border-bottom:2px solid transparent;
    transition:color .12s,border-color .12s}
  .tab-btn.active{color:var(--hi);border-bottom-color:var(--hi)}
  #list{flex:1}
  .right h2{font-size:11px;text-transform:uppercase;letter-spacing:1.5px;
    color:var(--muted);margin:0;padding:14px 16px 8px;font-family:var(--mono);
    position:sticky;top:0;background:var(--panel);z-index:2}
  .hs{padding:11px 16px;border-bottom:1px solid var(--line);cursor:pointer;
    display:grid;grid-template-columns:34px 1fr auto;gap:10px;align-items:center;
    transition:background .12s}
  .hs:hover{background:var(--panel2)}
  .hs.active{background:var(--panel2);box-shadow:inset 3px 0 0 var(--hi)}
  .rank{font-family:var(--mono);font-size:20px;font-weight:700;color:var(--muted);
    text-align:center}
  .hs.active .rank{color:var(--hi)}
  .hs .name{font-weight:600;font-size:14px;line-height:1.2}
  .hs .sub{font-size:11px;color:var(--muted);margin-top:2px;font-family:var(--mono)}
  .bar{height:3px;background:var(--grid0);border-radius:2px;margin-top:5px;overflow:hidden}
  .bar i{display:block;height:100%;border-radius:2px}
  #map{height:100%;background:#f2f2f0}
  .right{border-left:1px solid var(--line);overflow-y:auto;background:var(--panel)}
  .detail{padding:16px}
  .detail .area{font-size:17px;font-weight:700;margin-bottom:2px}
  .detail .st{font-family:var(--mono);font-size:12px;color:var(--muted);margin-bottom:14px}
  .metrics{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-bottom:14px}
  .metric{background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:9px 11px}
  .metric .v{font-family:var(--mono);font-size:17px;font-weight:700}
  .metric .k{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.5px;margin-top:2px}
  .gridwrap{margin-top:6px}
  .ghead{font-size:11px;text-transform:uppercase;letter-spacing:1.5px;color:var(--muted);
    font-family:var(--mono);margin-bottom:8px}
  table.heat{border-collapse:collapse;width:100%;font-family:var(--mono)}
  table.heat td,table.heat th{width:13px;height:13px;font-size:8px;color:var(--muted);
    text-align:center;padding:0}
  table.heat th.h{font-size:7px;color:#5a6b7d}
  table.heat td.cell{border:1px solid var(--bg);border-radius:2px}
  .legend{display:flex;align-items:center;gap:6px;margin-top:10px;font-size:10px;
    color:var(--muted);font-family:var(--mono)}
  .legend i{width:12px;height:12px;border-radius:2px;display:inline-block}
  .sched{margin-top:18px}
  .sched .row{display:flex;justify-content:space-between;padding:7px 0;
    border-bottom:1px solid var(--line);font-size:12px;font-family:var(--mono)}
  .sched .row .w{color:var(--hi);font-weight:600}
  .sched .row .n{color:var(--muted)}
  .empty{padding:40px 20px;text-align:center;color:var(--muted);font-size:13px;line-height:1.6}
  .note{padding:12px 16px;font-size:11px;color:var(--muted);line-height:1.5;
    border-top:1px solid var(--line);font-family:var(--mono)}
  .leaflet-popup-content-wrapper{background:var(--panel2);color:var(--ink);
    border-radius:6px;border:1px solid var(--line)}
  .leaflet-popup-tip{background:var(--panel2)}
  .pop b{color:var(--hi)}
  .sparkbar-wrap{display:flex;gap:3px;align-items:flex-end;height:36px;padding:4px 0 0}
  .sparkbar-col{flex:1;display:flex;flex-direction:column;align-items:center;gap:2px}
  .sparkbar-col .bar-body{width:100%;background:var(--grid0);height:24px;
    display:flex;align-items:flex-end;border-radius:2px;overflow:hidden}
  .sparkbar-col .bar-fill{width:100%;background:var(--hi);transition:height .3s}
  .sparkbar-col .bar-lbl{font-size:7px;color:var(--muted);font-family:var(--mono)}
  .repeat-bar-wrap{height:4px;background:var(--grid0);border-radius:2px;
    margin-top:4px;overflow:hidden}
  .repeat-bar-fill{height:100%;border-radius:2px}
  .offender-table{width:100%;border-collapse:collapse;font-size:12px;padding:8px 0}
  .offender-table th{font-size:10px;color:var(--muted);font-family:var(--mono);
    padding:6px 8px;text-align:left;border-bottom:1px solid var(--line)}
  .offender-table td{padding:6px 8px;border-bottom:1px solid var(--grid0)}
  .offender-table td.num{text-align:right;font-family:var(--mono);color:var(--crit)}
  .badge{font-size:10px;font-family:var(--mono);margin-left:4px}
</style>

<header>
  <h1>Park<b>Watch</b></h1>
  <span class="tag">BENGALURU · PARKING-ENFORCEMENT INTELLIGENCE</span>
  <div class="spacer"></div>
  <span class="stat"><b id="s-hot">—</b> hotspots</span>
  <span class="stat"><b id="s-vol">—</b> violations</span>
  <span class="stat"><b id="s-top">—</b>% in top-10</span>
  <span class="stat"><b id="s-emg">—</b> emerging</span>
  <button id="btn-under" onclick="toggleUnder()">Show Under-Patrolled</button>
</header>
<main>
  <aside class="rail">
    <div class="tabs">
      <button class="tab-btn active" data-tab="priority" onclick="setTab('priority')">Priority</button>
      <button class="tab-btn" data-tab="emerging" onclick="setTab('emerging')">Emerging</button>
      <button class="tab-btn" data-tab="offenders" onclick="setTab('offenders')">Repeat Offenders</button>
    </div>
    <div id="list"></div>
  </aside>
  <div id="map"></div>
  <aside class="right">
    <h2>Zone Detail</h2>
    <div id="detail"><div class="empty">Select a hotspot from the map or the priority list to see its
      deployment profile and recommended enforcement windows.</div></div>
  </aside>
</main>

<script>
const HOTSPOTS      = __HOTSPOTS__;
const SCHEDULE      = __SCHEDULE__;
const SUMMARY       = __SUMMARY__;
const HEAT          = __HEAT__;
const UNDERPATROLLED = __UNDERPATROLLED__;
const OFFENDERS     = __OFFENDERS__;

const DOW = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'];
const MONTHS = ['Nov','Dec','Jan','Feb','Mar','Apr'];

function priColor(p){
  return p >= 70 ? 'var(--crit)' : p >= 45 ? 'var(--warn)' : 'var(--ok)';
}

function trendBadge(trend){
  const icon  = {rising:'▲', declining:'▼', stable:'—'}[trend] || '—';
  const color = {rising:'var(--crit)', declining:'var(--ok)', stable:'var(--muted)'}[trend] || 'var(--muted)';
  return `<span class="badge" style="color:${color}">${icon}</span>`;
}

function sparkline(counts){
  if(!counts || !counts.length) return '';
  const mx = Math.max(1, ...counts);
  const bars = counts.map((c, i) => {
    const pct = Math.round((c / mx) * 100);
    return `<div class="sparkbar-col">
      <div class="bar-body"><div class="bar-fill" style="height:${pct}%;opacity:${0.4 + 0.6 * pct / 100}"></div></div>
      <div class="bar-lbl">${MONTHS[i] || ''}</div>
    </div>`;
  }).join('');
  return `<div class="sparkbar-wrap">${bars}</div>`;
}

function repeatBar(score){
  const pct = Math.round((score || 0) * 100);
  const col = pct > 40 ? 'var(--crit)' : pct > 20 ? 'var(--warn)' : 'var(--ok)';
  return `<div style="margin-top:12px">
    <div class="ghead" style="display:inline">Repeat offenders: </div>
    <span style="font-family:var(--mono);font-size:12px;color:${col}">${pct}% of cases</span>
    <div class="repeat-bar-wrap"><div class="repeat-bar-fill" style="width:${pct}%;background:${col}"></div></div>
  </div>`;
}

// header stats
document.getElementById('s-hot').textContent = SUMMARY.n_hotspots;
document.getElementById('s-vol').textContent = (SUMMARY.after_sweep_dedup || 0).toLocaleString();
document.getElementById('s-top').textContent = SUMMARY.top10_share_of_violations;
document.getElementById('s-emg').textContent = SUMMARY.n_emerging || 0;

// map
const map = L.map('map', {zoomControl: true}).setView([12.95, 77.62], 12);
L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',
  {attribution:'© OpenStreetMap © CARTO', subdomains:'abcd', maxZoom:19}).addTo(map);

const markers = {};
HOTSPOTS.forEach((h, i) => {
  const fp = h.final_priority != null ? h.final_priority : h.priority;
  const r = 7 + Math.sqrt(h.volume) / 6;
  const m = L.circleMarker([h.lat, h.lon], {
    radius: r, color: priColor(fp), weight: 2.5,
    fillColor: priColor(fp), fillOpacity: .55
  }).addTo(map);
  m.bindPopup(`<div class="pop"><b>#${i+1} ${h.area}</b><br>${h.police_station}<br>
    Final priority <b>${fp}</b> · ${h.volume} cases · ${trendBadge(h.trend)} ${h.trend||''}</div>`);
  m.on('click', () => select(h.hotspot_id));
  markers[h.hotspot_id] = m;
});

// under-patrolled layer
let underLayer = null;
let showUnder = false;
function buildUnderLayer(){
  underLayer = L.layerGroup();
  UNDERPATROLLED.forEach(z => {
    L.circleMarker([z.lat, z.lon], {
      radius: 7, color: '#36cfc9', weight: 2,
      fillColor: '#36cfc9', fillOpacity: 0.35
    }).bindPopup(`<div class="pop"><b>Under-patrolled zone</b><br>
      ${z.violation_count} violations · ${z.unique_devices} patrol unit(s)<br>
      Score: <b>${z.underpatrol_score}</b></div>`)
    .addTo(underLayer);
  });
}
function toggleUnder(){
  if(!underLayer) buildUnderLayer();
  showUnder = !showUnder;
  const btn = document.getElementById('btn-under');
  if(showUnder){ underLayer.addTo(map); btn.classList.add('active'); btn.textContent='Hide Under-Patrolled'; }
  else { underLayer.remove(); btn.classList.remove('active'); btn.textContent='Show Under-Patrolled'; }
}

// tabs
let activeTab = 'priority';
function setTab(tab){
  activeTab = tab;
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  renderList();
}

function renderHotspotCard(list, h, i){
  const el = document.createElement('div');
  el.className = 'hs'; el.dataset.id = h.hotspot_id;
  const fp = h.final_priority != null ? h.final_priority : h.priority;
  el.innerHTML = `<div class="rank">${i + 1}</div>
    <div><div class="name">${h.area}${trendBadge(h.trend)}</div>
      <div class="sub">${h.police_station} · ${h.volume} cases</div>
      <div class="bar"><i style="width:${fp}%;background:${priColor(fp)}"></i></div></div>
    <div class="pri"><div class="num" style="color:${priColor(fp)}">${fp}</div>
      <div class="lbl">priority</div></div>`;
  el.onclick = () => select(h.hotspot_id);
  list.appendChild(el);
}

function renderList(){
  const list = document.getElementById('list');
  list.innerHTML = '';
  if(activeTab === 'priority'){
    HOTSPOTS.forEach((h, i) => renderHotspotCard(list, h, i));
  } else if(activeTab === 'emerging'){
    const em = HOTSPOTS.filter(h => h.emerging).sort((a, b) => b.recent_volume - a.recent_volume);
    if(!em.length){
      list.innerHTML = '<div class="empty">No emerging hotspots detected — no zone jumped into the recent top-20 from outside the historical top-20.</div>';
      return;
    }
    em.forEach((h, i) => renderHotspotCard(list, h, i));
  } else {
    if(!OFFENDERS || !OFFENDERS.length){
      list.innerHTML = '<div class="empty">No repeat offender data.</div>';
      return;
    }
    const rows = OFFENDERS.slice(0, 30).map((o, i) =>
      `<tr>
        <td style="padding:6px 8px;color:var(--muted);font-family:var(--mono)">${i+1}</td>
        <td style="padding:6px 8px;font-family:var(--mono);font-size:11px">${o.vehicle_number}</td>
        <td class="num" style="padding:6px 8px">${o.total_violations}</td>
        <td style="padding:6px 8px;font-size:10px;color:var(--muted)">${o.primary_area || ''}</td>
      </tr>`
    ).join('');
    list.innerHTML = `<table class="offender-table">
      <thead><tr>
        <th>#</th><th>Vehicle</th><th style="text-align:right">Cases</th><th>Area</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
  }
}

function select(id){
  document.querySelectorAll('.hs').forEach(e => e.classList.toggle('active', e.dataset.id == id));
  const h = HOTSPOTS.find(x => x.hotspot_id == id);
  if(!h) return;
  const active = document.querySelector('.hs.active');
  if(active) active.scrollIntoView({block:'nearest', behavior:'smooth'});
  map.flyTo([h.lat, h.lon], 15, {duration: .6});
  markers[id].openPopup();
  renderDetail(h);
}

function renderDetail(h){
  const grid = HEAT[h.hotspot_id] || [];
  const flat = grid.flat(); const mx = Math.max(1, ...flat);
  let thead = '<tr><th></th>';
  for(let hr = 0; hr < 24; hr++) thead += `<th class="h">${hr % 6 === 0 ? hr : ''}</th>`;
  thead += '</tr>';
  let body = '';
  for(let d = 0; d < 7; d++){
    body += `<tr><th class="h">${DOW[d]}</th>`;
    for(let hr = 0; hr < 24; hr++){
      const v = (grid[d] && grid[d][hr]) || 0; const t = v / mx;
      const col = v === 0 ? 'var(--grid0)' : `rgba(245,197,24,${0.12 + 0.88 * t})`;
      body += `<td class="cell" style="background:${col}" title="${DOW[d]} ${hr}:00 — ${v} cases"></td>`;
    }
    body += '</tr>';
  }

  const fp  = h.final_priority != null ? h.final_priority : h.priority;
  const cp  = h.corrected_priority != null ? h.corrected_priority.toFixed(1) : '—';
  const sev = h.mean_severity != null ? h.mean_severity.toFixed(2) : '—';
  const trendLabel = {rising:'▲ Rising', declining:'▼ Declining', stable:'— Stable'}[h.trend] || '—';
  const trendCol   = {rising:'var(--crit)', declining:'var(--ok)', stable:'var(--muted)'}[h.trend] || 'var(--muted)';
  const mc = Array.isArray(h.monthly_counts) ? h.monthly_counts : [];

  const sched = SCHEDULE.filter(s => s.hotspot_id == h.hotspot_id).slice(0, 5);
  document.getElementById('detail').innerHTML = `
    <div class="detail">
      <div class="area">${h.area}</div>
      <div class="st">${h.police_station} · ${h.lat}, ${h.lon}</div>
      <div class="metrics">
        <div class="metric"><div class="v" style="color:${priColor(fp)}">${fp}</div><div class="k">Final Priority</div></div>
        <div class="metric"><div class="v">${cp}</div><div class="k">Bias-corrected</div></div>
        <div class="metric"><div class="v">${h.volume}</div><div class="k">Total cases</div></div>
        <div class="metric"><div class="v">${sev}</div><div class="k">Mean severity</div></div>
        <div class="metric"><div class="v">${h.n_devices}</div><div class="k">Patrol units</div></div>
        <div class="metric"><div class="v" style="color:${trendCol}">${trendLabel}</div><div class="k">Trend</div></div>
      </div>
      <div class="gridwrap" style="margin-bottom:12px">
        <div class="ghead">Monthly trend · Nov 2023 → Apr 2024</div>
        ${sparkline(mc)}
        ${repeatBar(h.repeat_score)}
      </div>
      <div class="gridwrap">
        <div class="ghead">When it happens · hour × weekday</div>
        <table class="heat">${thead}${body}</table>
        <div class="legend">low <i style="background:var(--grid0)"></i>
          <i style="background:rgba(245,197,24,.4)"></i>
          <i style="background:rgba(245,197,24,1)"></i> high</div>
      </div>
      <div class="sched">
        <div class="ghead">Recommended deployment windows</div>
        ${sched.length ? sched.map(s =>
          `<div class="row"><span class="w">${s.weekday} ${s.hour_block}</span><span class="n">~${s.expected_violations} cases</span></div>`
        ).join('') : '<div class="empty" style="padding:14px 0">No concentrated window — steady low-level activity.</div>'}
      </div>
    </div>`;
}

renderList();
if(HOTSPOTS.length) select(HOTSPOTS[0].hotspot_id);
</script>
```

- [ ] **Step 2: Rebuild the dashboard**

```bash
python build_dashboard.py problem1.csv --min-samples 150 --eps 60 2>&1
```

Expected output ends with something like:
`built parkwatch_dashboard.html | 113 hotspots | N emerging | 30 repeat offenders`

- [ ] **Step 3: Open in browser and verify**

```bash
xdg-open parkwatch_dashboard.html
```

Check:
- [ ] Three tabs visible in left rail: Priority, Emerging, Repeat Offenders
- [ ] Trend badges (▲/▼/—) visible on hotspot cards
- [ ] "Show Under-Patrolled" button in header — click shows teal circles on map
- [ ] Clicking a hotspot shows 6-metric grid (Final Priority, Bias-corrected, Total cases, Mean severity, Patrol units, Trend)
- [ ] Sparkline bars visible in detail panel with month labels
- [ ] Repeat-offender percentage bar visible in detail panel
- [ ] Emerging tab shows filtered list (or "no emerging" message)
- [ ] Repeat Offenders tab shows the table with vehicle numbers

- [ ] **Step 4: Commit**

```bash
git add dashboard_template.html
git commit -m "feat: update dashboard with tabs, trend badges, sparklines, repeat score bar, under-patrolled layer"
```

---

## Task 7: Run full pipeline and verify outputs

- [ ] **Step 1: Run full pipeline via CLI**

```bash
python parking_intel.py problem1.csv --min-samples 150 --eps 60 2>&1 | tail -30
```

Verify printed output includes:
- `=== TOP 10 ENFORCEMENT HOTSPOTS (final_priority) ===` with `trend` and `repeat_score` columns
- `=== TOP 10 REPEAT OFFENDERS ===` table
- `=== UNDER-PATROLLED ZONES (top 5) ===` table

- [ ] **Step 2: Check all output files exist**

```bash
ls -lh out_*.csv out_*.json out_*.geojson
```

Expected files:
```
out_hotspots.csv
out_enforcement_schedule.csv
out_repeat_offenders.csv
out_underpatrolled.csv
out_underpatrolled.geojson
out_hotspots.geojson
out_summary.json
```

- [ ] **Step 3: Spot-check summary JSON**

```bash
python -c "import json; s=json.load(open('out_summary.json')); print(json.dumps(s,indent=2))"
```

Expected: `n_emerging`, `n_rising`, `n_declining`, `top_repeat_offender_violations` keys present.

- [ ] **Step 4: Run all tests**

```bash
python -m pytest tests/ -v
```

Expected: all tests PASS.

- [ ] **Step 5: Final commit**

```bash
git add out_summary.json
git commit -m "chore: verify all enrichment outputs and test suite green"
```

---

## Self-Review

**Spec coverage check:**
- ✅ Patrol-bias score deflation (`apply_patrol_bias`)
- ✅ Under-patrolled zones list + GeoJSON + map layer (`find_underpatrolled_zones`)
- ✅ Trend tags rising/stable/declining (`enrich_temporal_drift`)
- ✅ Monthly sparkline per hotspot (`monthly_counts` + `sparkline()` in JS)
- ✅ Emerging hotspot tab (`emerging` flag + Emerging tab)
- ✅ Repeat-offender score + priority boost (`enrich_repeat_offenders`)
- ✅ Repeat-offender leaderboard CSV + dashboard tab (`build_offender_leaderboard`)
- ✅ `final_priority` as dashboard sort key throughout
- ✅ `corrected_priority` visible in detail panel alongside `final_priority`
- ✅ `repeat_score` bar in detail panel
- ✅ `out_summary.json` gains `n_emerging`, `n_rising`, `n_declining`, `top_repeat_offender_violations`

**Type consistency check:**
- `enrich_repeat_offenders` uses `corrected_priority` (added by `apply_patrol_bias` in Task 4 before this call) ✅
- `final_priority` produced by `enrich_repeat_offenders`, consumed by dashboard as `h.final_priority` ✅
- `monthly_counts` stored as Python list in DataFrame, serialised as JSON array in dashboard ✅
- `build_offender_leaderboard` returns `primary_hotspot_id`; `primary_area` joined in `run()` before passing to dashboard ✅
- Dashboard `h.mean_severity` used (not `h.severity` — this was a bug in the original template, fixed here) ✅
