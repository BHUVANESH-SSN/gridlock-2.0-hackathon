"""
Parking Intelligence Pipeline — Bengaluru Illegal-Parking Hotspot & Enforcement-Priority Engine
=================================================================================================
Input : violations CSV with the BTP schema (id, latitude, longitude, location, violation_type,
        offence_code, created_datetime, police_station, junction_name, vehicle_type, ...)
Output: hotspots.csv          -> ranked enforcement zones with priority scores
        enforcement_schedule.csv -> per-hotspot best deployment windows (hour x weekday)
        hotspots.geojson       -> for map rendering
        summary.json           -> headline stats for the dashboard

Design notes (honest about data limits):
  * This is *caught*-violation data, so hotspots reflect where patrols already went.
    We surface this as patrol-activity context, not hide it.
  * No congestion ground-truth exists in the CSV, so "impact" is PROXIED from
    violation severity (main-road / near-crossing types choke flow more) x density.
  * Officer batch-sweeps (same device, same minute, ~30m apart) are collapsed to one
    event before clustering so a single sweep can't masquerade as a hotspot.
"""
import pandas as pd, numpy as np, json, ast, math, os
import requests
from sklearn.cluster import DBSCAN
from scipy.spatial import cKDTree
from .patrol_bias import apply_patrol_bias, find_underpatrolled_zones
from .temporal_drift import enrich_temporal_drift
from .repeat_offenders import enrich_repeat_offenders, build_offender_leaderboard
from .enforcement_quality import enrich_enforcement_quality

EARTH_R = 6371000.0  # metres

# ---- Severity weights: how much each violation TYPE physically impacts traffic flow ----
# Main-road / crossing / junction parking blocks moving lanes -> high weight.
SEVERITY = {
    "PARKING IN A MAIN ROAD":      1.0,
    "PARKING NEAR ROAD CROSSING":  0.9,
    "PARKING NEAR JUNCTION":       0.9,
    "WRONG PARKING":               0.6,
    "NO PARKING":                  0.5,
    "FOOTPATH PARKING":            0.4,
}
DEFAULT_SEV = 0.5

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OSM_ROADS_CACHE = str(__import__("pathlib").Path(__file__).parent.parent / "osm_roads_cache.json")

# OSM highway tag → congestion-impact weight.
# Higher = blocks more moving lanes when illegally parked against.
OSM_HIGHWAY_SEVERITY = {
    "motorway": 1.0,       "trunk": 1.0,
    "primary": 0.95,
    "motorway_link": 0.9,  "trunk_link": 0.9,  "primary_link": 0.9,
    "secondary": 0.85,     "secondary_link": 0.8,
    "tertiary": 0.7,       "tertiary_link": 0.65,
    "unclassified": 0.5,
    "residential": 0.4,
    "living_street": 0.3,  "service": 0.3,
    "pedestrian": 0.2,     "track": 0.2,
    "footway": 0.1,        "cycleway": 0.1,  "path": 0.1,
}


def _parse_list(x):
    """violation_type / offence_code arrive as JSON-ish strings: '[\"WRONG PARKING\"]'."""
    if pd.isna(x) or x in ("NULL", "", None):
        return []
    try:
        v = json.loads(x)
    except Exception:
        try:
            v = ast.literal_eval(x)
        except Exception:
            return [str(x)]
    return v if isinstance(v, list) else [v]


def load(path):
    df = pd.read_csv(path, dtype=str)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"]).copy()
    # keep Bengaluru bbox sanity
    df = df[(df.latitude.between(12.7, 13.2)) & (df.longitude.between(77.3, 77.9))]

    df["dt"] = pd.to_datetime(df["created_datetime"], errors="coerce", utc=True)
    df = df.dropna(subset=["dt"]).copy()
    # Convert to IST for human-meaningful hours
    df["dt_ist"] = df["dt"].dt.tz_convert("Asia/Kolkata")
    df["hour"] = df["dt_ist"].dt.hour
    df["dow"] = df["dt_ist"].dt.dayofweek          # 0=Mon
    df["is_weekend"] = df["dow"].isin([5, 6])

    df["vtypes"] = df["violation_type"].apply(_parse_list)
    df["severity"] = df["vtypes"].apply(
        lambda lst: max([SEVERITY.get(str(v).upper().strip(), DEFAULT_SEV) for v in lst], default=DEFAULT_SEV)
    )
    df["device_id"] = df.get("device_id", "NA")
    return df.reset_index(drop=True)


def dedup_sweeps(df, time_window_min=10, space_m=35):
    """Collapse same-officer batch sweeps into single events — VECTORIZED, O(n).

    A batch sweep = same device, same ~10-min window, near-identical location.
    Instead of pairwise haversine (O(n^2), unusable at 100MB+), we snap each point
    to a coarse spatial grid (~space_m) and drop duplicate (device, time-bucket,
    grid-cell) combos, keeping one representative. Scales to millions of rows.
    """
    df = df.sort_values("dt").copy()
    tbucket = df["dt"].dt.floor(f"{time_window_min}min")
    # metres-per-degree: lat ~111_320 m; lon scaled by cos(lat). Use city-mean lat.
    mean_lat = float(df["latitude"].mean())
    deg_lat = space_m / 111_320.0
    deg_lon = space_m / (111_320.0 * max(math.cos(math.radians(mean_lat)), 1e-6))
    glat = np.round(df["latitude"].values / deg_lat).astype("int64")
    glon = np.round(df["longitude"].values / deg_lon).astype("int64")
    key = (df["device_id"].astype(str) + "|"
           + tbucket.astype("int64").astype(str) + "|"
           + pd.Series(glat, index=df.index).astype(str) + "|"
           + pd.Series(glon, index=df.index).astype(str))
    out = df.loc[~key.duplicated(keep="first")].reset_index(drop=True)
    return out


def _haversine(la1, lo1, la2, lo2):
    p = math.pi / 180
    a = (math.sin((la2 - la1) * p / 2) ** 2
         + math.cos(la1 * p) * math.cos(la2 * p) * math.sin((lo2 - lo1) * p / 2) ** 2)
    return 2 * EARTH_R * math.asin(math.sqrt(a))


def fetch_bengaluru_roads(cache_file=OSM_ROADS_CACHE):
    """Download every road way in Bengaluru from Overpass API and cache as JSON.

    Bounding box: 12.7–13.2 N, 77.3–77.9 E.  One network download (~30–60 s),
    then reads from cache on every subsequent run.
    Returns list of {lat, lon, highway} dicts (centroid of each way segment).
    """
    if os.path.exists(cache_file):
        print(f"  OSM road cache found ({cache_file}), loading...")
        with open(cache_file) as f:
            return json.load(f)

    query = (
        "[out:json][timeout:120];\n"
        "way[highway](12.7,77.3,13.2,77.9);\n"
        "out center tags;"
    )
    print("Fetching Bengaluru road network from OpenStreetMap (one-time, ~30–60 s)…")
    headers = {"User-Agent": "GRIDLOCK-parking-intel/2.0"}
    resp = requests.get(OVERPASS_URL, params={"data": query},
                        headers=headers, timeout=150)
    resp.raise_for_status()
    roads = [
        {
            "lat": el["center"]["lat"],
            "lon": el["center"]["lon"],
            "highway": el.get("tags", {}).get("highway", "unclassified"),
        }
        for el in resp.json().get("elements", [])
        if "center" in el
    ]
    with open(cache_file, "w") as f:
        json.dump(roads, f)
    print(f"  Cached {len(roads):,} road segments → {cache_file}")
    return roads


def enrich_osm_severity(df, cache_file=OSM_ROADS_CACHE):
    """Replace the violation-type severity proxy with OSM-road-type severity.

    Spatial join: for each violation, find the nearest road segment centre via
    cKDTree (Euclidean on lat/lon — valid approximation at city scale) and look
    up its OSM highway tag.  Blends road-type severity (70 %) with the existing
    violation-type severity (30 %) so both signals contribute: a wrong-park on a
    primary road still scores higher than the same violation on a service lane.

    Adds column: osm_highway.  Overwrites column: severity (blended).
    Falls back gracefully to violation-type severity only if OSM fetch fails.
    """
    try:
        roads = fetch_bengaluru_roads(cache_file)
    except Exception as exc:
        print(f"  OSM enrichment skipped ({exc}); using violation-type severity only")
        df["osm_highway"] = "unknown"
        return df

    coords = np.array([[r["lat"], r["lon"]] for r in roads])
    tree = cKDTree(coords)
    _, idx = tree.query(df[["latitude", "longitude"]].values, k=1)

    df = df.copy()
    df["osm_highway"] = [roads[i]["highway"] for i in idx]
    osm_sev = df["osm_highway"].map(
        lambda hw: OSM_HIGHWAY_SEVERITY.get(hw, DEFAULT_SEV)
    )
    df["severity"] = (0.7 * osm_sev + 0.3 * df["severity"]).clip(0.0, 1.0)
    print(f"  OSM enrichment done — top road types: "
          f"{df['osm_highway'].value_counts().head(5).to_dict()}")
    return df


def cluster_hotspots(df, eps_m=60, min_samples=150):
    """Spatial DBSCAN on haversine distance. eps in metres."""
    coords = np.radians(df[["latitude", "longitude"]].values)
    db = DBSCAN(eps=eps_m / EARTH_R, min_samples=min_samples,
                metric="haversine", algorithm="ball_tree").fit(coords)
    df = df.copy()
    df["cluster"] = db.labels_
    return df[df.cluster != -1].copy()      # drop noise


def score_hotspots(clustered):
    """Build ranked hotspot table with a defensible PRIORITY SCORE.
    priority = norm(volume) * 0.45 + mean_severity * 0.40 + norm(temporal_concentration) * 0.15
    Temporal concentration = how peaky a hotspot is (worth scheduled enforcement)."""
    recs = []
    for cid, g in clustered.groupby("cluster"):
        vol = len(g)
        sev = g.severity.mean()
        # peakiness: share of events in the single busiest (hour,dow) bucket
        hb = g.groupby(["dow", "hour"]).size()
        peak_share = hb.max() / vol
        top_hours = g.hour.value_counts().head(3).index.tolist()
        # area name: most common non-null location's first comma-segment
        locs = g["location"].dropna() if "location" in g else pd.Series([], dtype=str)
        locs = locs[locs.astype(str).str.strip().str.upper().ne("NULL")]
        if len(locs):
            area = str(locs.mode().iat[0]).split(",")[0].strip()
        else:
            area = "Unknown area"
        # police station: most common non-null, else NA
        stns = g["police_station"].dropna() if "police_station" in g else pd.Series([], dtype=str)
        stns = stns[stns.astype(str).str.strip().str.upper().ne("NULL")]
        station = str(stns.mode().iat[0]) if len(stns) else "NA"
        recs.append({
            "hotspot_id": int(cid),
            "lat": round(g.latitude.mean(), 6),
            "lon": round(g.longitude.mean(), 6),
            "police_station": station,
            "area": area,
            "volume": int(vol),
            "mean_severity": round(float(sev), 3),
            "peak_share": round(float(peak_share), 3),
            "top_hours": top_hours,
            "weekend_pct": round(float(g.is_weekend.mean() * 100), 1),
            "n_devices": int(g.device_id.nunique()),     # patrol-bias indicator
        })
    h = pd.DataFrame(recs)
    if h.empty:
        return h
    # normalize components 0..1
    h["volume_n"] = _minmax(np.log1p(h.volume))
    h["peak_n"] = _minmax(h.peak_share)
    h["priority"] = (0.45 * h.volume_n + 0.40 * h.mean_severity + 0.15 * h.peak_n)
    h["priority"] = (100 * _minmax(h.priority)).round(1)
    return h.sort_values("priority", ascending=False).reset_index(drop=True)


def _minmax(s):
    s = np.asarray(s, dtype=float)
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else np.zeros_like(s)


def build_schedule(clustered, top_n=20):
    """Per top hotspot, the hour x weekday windows that account for most violations
    -> 'deploy here, this window'. This is the enforcement-scheduling output."""
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rows = []
    top = clustered.cluster.value_counts().head(top_n).index
    for cid in top:
        g = clustered[clustered.cluster == cid]
        grid = g.groupby(["dow", "hour"]).size().reset_index(name="n").sort_values("n", ascending=False)
        prior_cum = grid.n.cumsum().shift(1, fill_value=0) / grid.n.sum()
        windows = grid[prior_cum < 0.6].head(4)   # smallest set covering ~60% of activity
        for _, w in windows.iterrows():
            rows.append({
                "hotspot_id": int(cid),
                "weekday": dow_names[int(w.dow)],
                "hour_block": f"{int(w.hour):02d}:00-{int(w.hour)+1:02d}:00",
                "expected_violations": int(w.n),
            })
    return pd.DataFrame(rows)


def run(path, out_prefix="out", min_samples=150, eps_m=60, use_osm=True):
    df = load(path)
    raw_n = len(df)
    df = dedup_sweeps(df)
    dedup_n = len(df)
    if use_osm:
        df = enrich_osm_severity(df)
    clustered = cluster_hotspots(df, eps_m=eps_m, min_samples=min_samples)
    hot = score_hotspots(clustered)

    # --- enrichments ---
    hot = apply_patrol_bias(hot)
    hot = enrich_temporal_drift(hot, clustered)
    offenders = build_offender_leaderboard(df, clustered)
    area_map = hot.set_index("hotspot_id")["area"].to_dict()
    offenders["primary_area"] = offenders["primary_hotspot_id"].map(area_map).fillna("Unknown")
    hot = enrich_repeat_offenders(hot, df, clustered)
    hot = enrich_enforcement_quality(hot, df, clustered)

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
    return hot, sched, summary, offenders, under, clustered


if __name__ == "__main__":
    import sys, argparse
    ap = argparse.ArgumentParser(description="Parking-intelligence hotspot pipeline")
    ap.add_argument("csv", nargs="?", default="violations_sample.csv", help="path to violations CSV")
    ap.add_argument("--min-samples", type=int, default=150,
                    help="min violations to form a hotspot (higher = fewer, stronger hotspots). Default 150.")
    ap.add_argument("--eps", type=int, default=60, help="cluster radius in metres. Default 60.")
    ap.add_argument("--out", default="out", help="output file prefix")
    ap.add_argument("--no-osm", action="store_true",
                    help="skip OSM road-type enrichment (uses violation-type severity only)")
    args = ap.parse_args()

    hot, sched, summary, offenders, under, clustered = run(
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
