"""Inject pipeline outputs into the dashboard template -> single self-contained HTML."""
import json
import argparse
from pathlib import Path
from parking_intel import run

ap = argparse.ArgumentParser()
ap.add_argument("csv", nargs="?", default="violations_sample.csv")
ap.add_argument("--min-samples", type=int, default=150)
ap.add_argument("--eps", type=int, default=60)
ap.add_argument("--no-osm", action="store_true")
args = ap.parse_args()

hot, sched, summary, offenders, under = run(
    args.csv, out_prefix="out",
    min_samples=args.min_samples, eps_m=args.eps,
    use_osm=not args.no_osm
)

# Re-run cluster_hotspots to get clustered (needed for heat grid)
import pandas as pd
from parking_intel import load, dedup_sweeps, enrich_osm_severity, cluster_hotspots

df = load(args.csv)
df = dedup_sweeps(df)
if not args.no_osm:
    from parking_intel import enrich_osm_severity
    df = enrich_osm_severity(df)
clustered = cluster_hotspots(df, eps_m=args.eps, min_samples=args.min_samples)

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

here = Path(__file__).parent
tpl = (here / "dashboard_template.html").read_text()
tpl = tpl.replace("__HOTSPOTS__",      json.dumps(hot_recs))
tpl = tpl.replace("__SCHEDULE__",      json.dumps(sched_recs))
tpl = tpl.replace("__SUMMARY__",       json.dumps(summary))
tpl = tpl.replace("__HEAT__",          json.dumps(heat))
tpl = tpl.replace("__UNDERPATROLLED__", json.dumps(under_recs))
tpl = tpl.replace("__OFFENDERS__",     json.dumps(offender_recs))

out = here / "parkwatch_dashboard.html"
out.write_text(tpl)
print(f"built parkwatch_dashboard.html | {len(hot_recs)} hotspots | "
      f"{summary.get('n_emerging', 0)} emerging | {len(offender_recs)} repeat offenders")
