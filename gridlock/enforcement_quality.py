import pandas as pd

_UNREVIEWED = {"created1", "processing"}


def enrich_enforcement_quality(
    hot: pd.DataFrame,
    df: pd.DataFrame,
    clustered: pd.DataFrame,
) -> pd.DataFrame:
    """Add approval_rate, rejection_rate, unreviewed_rate to hotspot table.

    validation_status flows through from load() into clustered automatically.
    All rates are 0-1 floats rounded to 3 decimal places.
    Hotspots with no cluster data get 0.0 for all three rates.
    """
    hot = hot.copy()

    if "validation_status" not in clustered.columns:
        hot["approval_rate"] = 0.0
        hot["rejection_rate"] = 0.0
        hot["unreviewed_rate"] = 0.0
        return hot

    score_map: dict[int, dict] = {}
    # cluster_hotspots() does df.copy() before adding cluster labels, so clustered
    # retains all original columns including validation_status from load().
    for cid, g in clustered.groupby("cluster"):
        vs = g["validation_status"]
        n = max(len(vs), 1)
        approval = round(float((vs == "approved").sum() / n), 3)
        rejection = round(float((vs == "rejected").sum() / n), 3)
        unreviewed = round(float(
            (vs.isin(_UNREVIEWED) | vs.isna()).sum() / n
        ), 3)
        # Ensure sum doesn't exceed 1.0 due to rounding
        total = approval + rejection + unreviewed
        if total > 1.0:
            unreviewed = round(max(0.0, 1.0 - approval - rejection), 3)
        score_map[int(cid)] = {
            "approval_rate": approval,
            "rejection_rate": rejection,
            "unreviewed_rate": unreviewed,
        }

    default = {"approval_rate": 0.0, "rejection_rate": 0.0, "unreviewed_rate": 0.0}
    hot["approval_rate"]   = hot["hotspot_id"].map(lambda c: score_map.get(int(c), default)["approval_rate"])
    hot["rejection_rate"]  = hot["hotspot_id"].map(lambda c: score_map.get(int(c), default)["rejection_rate"])
    hot["unreviewed_rate"] = hot["hotspot_id"].map(lambda c: score_map.get(int(c), default)["unreviewed_rate"])
    return hot
