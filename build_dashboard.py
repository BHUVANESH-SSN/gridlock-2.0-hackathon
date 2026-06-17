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
