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
