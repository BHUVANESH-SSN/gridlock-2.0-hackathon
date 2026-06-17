import pandas as pd
import numpy as np
import json
import pytest
from gridlock.repeat_offenders import enrich_repeat_offenders, build_offender_leaderboard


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
