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
