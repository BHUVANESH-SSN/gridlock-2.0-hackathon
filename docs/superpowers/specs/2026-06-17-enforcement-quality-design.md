# Enforcement Quality Analysis — Design Spec

**Date:** 2026-06-17
**Status:** Approved
**Scope:** Per-hotspot enforcement quality metrics derived from `validation_status` column

---

## Background

`closed_datetime` is entirely NULL across all 298,450 rows — BTP never populated it.
`validation_status` is the available proxy for enforcement quality:

| Status | Meaning | Count | % |
|--------|---------|-------|---|
| `approved` | Violation valid, processed | 115,400 | 38.7% |
| `rejected` | Invalid submission (bad photo, wrong plate, etc.) | 49,754 | 16.7% |
| `created1` | Initial state, not yet reviewed | 7,044 | 2.4% |
| `processing` | In review pipeline | 678 | 0.2% |
| `duplicate` | Duplicate submission | 320 | 0.1% |
| NULL / other | Untracked | ~125,254 | 41.9% |

High rejection rate at a hotspot = officers are submitting poor-quality violations there
(bad lighting, rushed documentation, ambiguous parking situations).
This is a **transparency signal** — it does not change the priority ranking,
but tells commanders to treat that hotspot's volume with more skepticism.

---

## Module: `gridlock/enforcement_quality.py`

### Public function

```python
def enrich_enforcement_quality(
    hot: pd.DataFrame,
    df: pd.DataFrame,
    clustered: pd.DataFrame,
) -> pd.DataFrame:
    """Add approval_rate, rejection_rate, unreviewed_rate to hotspot table.

    approval_rate:   fraction of cluster violations with status 'approved'
    rejection_rate:  fraction with status 'rejected'
    unreviewed_rate: fraction with status in {'created1', 'processing'} or null

    All rates are 0-1 floats rounded to 3 decimal places.
    Hotspots with no validation data get 0.0 for all three rates.
    """
```

### Logic

1. `clustered` retains the original `df` row index through `dedup_sweeps` and
   `cluster_hotspots` (both preserve index). Join `validation_status` from `df`
   into `clustered` via `clustered.index` → `df.index` using `df.loc[clustered.index, "validation_status"]`.
2. Per cluster (`clustered.groupby("cluster")`):
   - `n_total` = len(group)
   - `n_approved` = (status == "approved").sum()
   - `n_rejected` = (status == "rejected").sum()
   - `n_unreviewed` = status.isin({"created1", "processing"}).sum() + status.isna().sum()
   - Rates = n_x / max(n_total, 1), rounded to 3dp
3. Map onto `hot` by `hotspot_id`; fill missing with 0.0

### New columns in hotspot table

| Column | Type | Description |
|--------|------|-------------|
| `approval_rate` | float [0,1] | Fraction of violations approved |
| `rejection_rate` | float [0,1] | Fraction of violations rejected |
| `unreviewed_rate` | float [0,1] | Fraction not yet reviewed |

---

## Tests: `tests/test_enforcement_quality.py`

Six unit tests:

1. `test_adds_required_columns` — all three columns present after enrichment
2. `test_approval_rate_formula` — manual fixture with known counts, verify exact rate
3. `test_rejection_rate_formula` — same fixture, verify rejection rate
4. `test_unreviewed_includes_null_and_processing` — status=null and status='processing' both counted
5. `test_rates_sum_at_most_one` — approval + rejection + unreviewed ≤ 1.0 for all rows
6. `test_hotspot_with_no_data_gets_zero` — cluster with no matching df rows → all 0.0

---

## Pipeline integration (`gridlock/parking_intel.py`)

Add import:
```python
from .enforcement_quality import enrich_enforcement_quality
```

In `run()`, after `enrich_repeat_offenders` and before writing CSV outputs:
```python
hot = enrich_enforcement_quality(hot, df, clustered)
```

`df` already holds `validation_status` from `load()` — no extra I/O.

New columns appear automatically in `out_hotspots.csv`.

---

## Dashboard (`dashboard/template.html`)

### Detail panel — rejection rate bar

In `renderDetail(h)`, after the `repeatBar()` call, add a `qualityBar()`:

```javascript
function qualityBar(rejRate) {
  const pct = Math.round((rejRate || 0) * 100);
  const col = pct > 35 ? 'var(--crit)' : pct > 20 ? 'var(--warn)' : 'var(--ok)';
  return `<div style="margin-top:10px">
    <div class="ghead" style="display:inline">Rejection rate: </div>
    <span style="font-family:var(--mono);font-size:12px;color:${col}">${pct}% of submissions</span>
    <div class="repeat-bar-wrap">
      <div class="repeat-bar-fill" style="width:${pct}%;background:${col}"></div>
    </div>
  </div>`;
}
```

Colour thresholds:
- **Green** (`--ok`): < 20% — acceptable quality
- **Amber** (`--warn`): 20–35% — investigate
- **Red** (`--crit`): > 35% — poor documentation quality

### 6-metric grid — add approval rate

Replace the 6th metric slot (currently "Trend" text) with a seventh metric card
or add `approval_rate` as a new metric card:

```javascript
<div class="metric">
  <div class="v">${Math.round((h.approval_rate||0)*100)}%</div>
  <div class="k">Approved</div>
</div>
```

The metrics grid moves to `grid-template-columns: 1fr 1fr 1fr` (already set) — adding a 7th card
wraps naturally.

---

## Constraints

- No new dependencies
- `enrich_enforcement_quality` must be tolerant of `validation_status` being absent
  from `df` (falls back to 0.0 for all rates)
- Does NOT alter `final_priority` — quality metrics are transparency signals only
- `--no-osm` flag behaviour unchanged; quality enrichment always runs
