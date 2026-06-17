"""Inject pipeline outputs into the dashboard template -> single self-contained HTML."""
import json, pandas as pd, argparse
from parking_intel import load, dedup_sweeps, cluster_hotspots, score_hotspots, build_schedule

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="violations_sample.csv")
ap.add_argument("--min-samples", type=int, default=150,
                help="min violations to form a hotspot (higher = fewer). Default 150.")
ap.add_argument("--eps", type=int, default=60, help="cluster radius in metres. Default 60.")
ap.add_argument("--no-osm", action="store_true",
                help="skip OSM road-type enrichment")
args = ap.parse_args()
path = args.csv

from parking_intel import enrich_osm_severity
df = load(path); df = dedup_sweeps(df)
if not args.no_osm:
    df = enrich_osm_severity(df)
clustered = cluster_hotspots(df, eps_m=args.eps, min_samples=args.min_samples)
hot = score_hotspots(clustered, df)
sched = build_schedule(clustered)

# header summary
summary = {
  "n_hotspots": int(len(hot)),
  "after_sweep_dedup": int(len(df)),
  "top10_share_of_violations": round(100*clustered[clustered.cluster.isin(hot.head(10).hotspot_id)].shape[0]/max(len(clustered),1),1),
}

# hour x weekday heat grid per hotspot (7 x 24)
heat={}
for cid,g in clustered.groupby("cluster"):
    grid=[[0]*24 for _ in range(7)]
    for _,r in g.iterrows():
        grid[int(r.dow)][int(r.hour)]+=1
    heat[int(cid)]=grid

hot_recs = hot.to_dict(orient="records")
sched_recs = sched.to_dict(orient="records")

tpl=open("dashboard_template.html").read()
tpl=tpl.replace("__HOTSPOTS__", json.dumps(hot_recs))
tpl=tpl.replace("__SCHEDULE__", json.dumps(sched_recs))
tpl=tpl.replace("__SUMMARY__", json.dumps(summary))
tpl=tpl.replace("__HEAT__", json.dumps(heat))
open("parkwatch_dashboard.html","w").write(tpl)
print(f"built parkwatch_dashboard.html (min_samples={args.min_samples}) |", len(hot_recs), "hotspots,", len(sched_recs), "schedule rows")
