import pandas as pd
import numpy as np
import pytest
from gridlock.patrol_bias import apply_patrol_bias, find_underpatrolled_zones, PATROL_THRESHOLD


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
