import pandas as pd
import numpy as np
import pytest
from gridlock.temporal_drift import enrich_temporal_drift, TREND_RISE, TREND_DECLINE


def make_hotspots(n=3):
    volumes = [1000, 500, 200, 100, 50, 25, 10, 5, 1]  # enough for most tests
    return pd.DataFrame({
        "hotspot_id": list(range(n)),
        "volume": volumes[:n],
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
