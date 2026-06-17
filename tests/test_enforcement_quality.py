import pandas as pd
import numpy as np
import pytest
from gridlock.enforcement_quality import enrich_enforcement_quality


def make_clustered(status_by_cluster: dict) -> pd.DataFrame:
    """Build minimal clustered df. status_by_cluster: {cluster_id: [status, ...]}"""
    rows = []
    for cid, statuses in status_by_cluster.items():
        for s in statuses:
            rows.append({"cluster": cid, "validation_status": s})
    return pd.DataFrame(rows)


def make_hot(cluster_ids):
    return pd.DataFrame({"hotspot_id": cluster_ids, "volume": [100] * len(cluster_ids)})


def make_df(n=10):
    return pd.DataFrame({"validation_status": ["approved"] * n})


def test_adds_required_columns():
    clustered = make_clustered({0: ["approved", "rejected", "created1"]})
    hot = enrich_enforcement_quality(make_hot([0]), make_df(), clustered)
    for col in ["approval_rate", "rejection_rate", "unreviewed_rate"]:
        assert col in hot.columns


def test_approval_rate_formula():
    # 4 approved out of 5 total → 0.8
    clustered = make_clustered({0: ["approved"] * 4 + ["rejected"]})
    hot = enrich_enforcement_quality(make_hot([0]), make_df(), clustered)
    assert hot.iloc[0]["approval_rate"] == pytest.approx(0.8, abs=0.001)


def test_rejection_rate_formula():
    # 2 rejected out of 5 total → 0.4
    clustered = make_clustered({0: ["approved", "approved", "approved", "rejected", "rejected"]})
    hot = enrich_enforcement_quality(make_hot([0]), make_df(), clustered)
    assert hot.iloc[0]["rejection_rate"] == pytest.approx(0.4, abs=0.001)


def test_unreviewed_includes_null_and_processing():
    # 1 null + 1 processing + 1 created1 = 3 unreviewed out of 5 → 0.6
    clustered = make_clustered({0: ["approved", "rejected", "created1", "processing", None]})
    hot = enrich_enforcement_quality(make_hot([0]), make_df(), clustered)
    assert hot.iloc[0]["unreviewed_rate"] == pytest.approx(0.6, abs=0.001)


def test_rates_sum_at_most_one():
    clustered = make_clustered({
        0: ["approved"] * 3 + ["rejected"] * 2 + ["created1"] * 1,
        1: ["approved"] * 1 + ["rejected"] * 4 + [None] * 1,
    })
    hot = enrich_enforcement_quality(make_hot([0, 1]), make_df(), clustered)
    total = hot["approval_rate"] + hot["rejection_rate"] + hot["unreviewed_rate"]
    assert (total <= 1.0 + 1e-6).all()


def test_hotspot_with_no_cluster_data_gets_zero():
    # hotspot 99 has no rows in clustered → all 0.0
    clustered = make_clustered({0: ["approved", "rejected"]})
    hot = enrich_enforcement_quality(make_hot([0, 99]), make_df(), clustered)
    row = hot[hot.hotspot_id == 99].iloc[0]
    assert row["approval_rate"] == 0.0
    assert row["rejection_rate"] == 0.0
    assert row["unreviewed_rate"] == 0.0


def test_absent_validation_status_column_returns_zeros():
    clustered = make_clustered({0: ["approved", "rejected"]})
    clustered = clustered.drop(columns=["validation_status"])
    hot = enrich_enforcement_quality(make_hot([0]), make_df(), clustered)
    assert hot.iloc[0]["approval_rate"] == 0.0
    assert hot.iloc[0]["rejection_rate"] == 0.0
    assert hot.iloc[0]["unreviewed_rate"] == 0.0
