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
    c["ym"] = c["dt_ist"].dt.tz_localize(None).dt.to_period("M")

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
