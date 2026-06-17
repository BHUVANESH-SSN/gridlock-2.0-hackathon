# Enforcement Quality Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add per-hotspot enforcement quality metrics (approval_rate, rejection_rate, unreviewed_rate) to the pipeline and show a rejection-rate bar in the dashboard detail panel.

**Architecture:** A standalone `gridlock/enforcement_quality.py` module reads `validation_status` directly from `clustered` (it flows through the pipeline automatically from `load()`). `parking_intel.py` calls it after `enrich_repeat_offenders`. The dashboard adds a `qualityBar()` JS function rendered inside the existing hotspot detail panel — no new tab or output file.

**Tech Stack:** Python 3, pandas, numpy (already installed); vanilla JS + existing CSS classes in dashboard template.

## Global Constraints

- No new dependencies beyond: pandas, numpy, scipy, scikit-learn, requests
- `validation_status` is already in `clustered` — do NOT re-read the CSV
- Enforcement quality metrics are transparency signals only — do NOT alter `final_priority`
- `enrich_enforcement_quality` must be tolerant of `validation_status` absent from `clustered` (returns 0.0 for all rates)
- Colour thresholds: rejection < 20% → green (`var(--ok)`), 20–35% → amber (`var(--warn)`), > 35% → red (`var(--crit)`)
- Working directory for all commands: `/home/bhuvi/Downloads/GRIDLOCK_2.0`

---

## File Map

| Action | File | Responsibility |
|--------|------|----------------|
| Create | `gridlock/enforcement_quality.py` | Compute per-cluster approval/rejection/unreviewed rates |
| Create | `tests/test_enforcement_quality.py` | 6 unit tests |
| Modify | `gridlock/parking_intel.py` | Import + call `enrich_enforcement_quality` in `run()` |
| Modify | `dashboard/template.html` | Add `qualityBar()` JS function + render in `renderDetail()` |

---

## Task 1: `enforcement_quality.py` + tests

**Files:**
- Create: `gridlock/enforcement_quality.py`
- Create: `tests/test_enforcement_quality.py`

**Interfaces:**
- Produces: `enrich_enforcement_quality(hot, df, clustered) -> pd.DataFrame`
  - `hot`: hotspot DataFrame (has `hotspot_id` column)
  - `df`: full raw violations DataFrame (has `validation_status` column)
  - `clustered`: DBSCAN-clustered subset of df (has `cluster` and `validation_status` columns)
  - Returns: `hot` with three new float columns: `approval_rate`, `rejection_rate`, `unreviewed_rate`

- [ ] **Step 1: Create `tests/test_enforcement_quality.py` with all 6 tests (expect ImportError)**

```python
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
```

- [ ] **Step 2: Run tests — expect ImportError (module not yet created)**

```bash
python -m pytest tests/test_enforcement_quality.py -v 2>&1 | head -15
```

Expected: `ModuleNotFoundError: No module named 'gridlock.enforcement_quality'`

- [ ] **Step 3: Create `gridlock/enforcement_quality.py`**

```python
import pandas as pd
import numpy as np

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
    for cid, g in clustered.groupby("cluster"):
        vs = g["validation_status"]
        n = max(len(vs), 1)
        score_map[int(cid)] = {
            "approval_rate":   round(float((vs == "approved").sum() / n), 3),
            "rejection_rate":  round(float((vs == "rejected").sum() / n), 3),
            "unreviewed_rate": round(float(
                (vs.isin(_UNREVIEWED) | vs.isna()).sum() / n
            ), 3),
        }

    default = {"approval_rate": 0.0, "rejection_rate": 0.0, "unreviewed_rate": 0.0}
    hot["approval_rate"]   = hot["hotspot_id"].map(lambda c: score_map.get(int(c), default)["approval_rate"])
    hot["rejection_rate"]  = hot["hotspot_id"].map(lambda c: score_map.get(int(c), default)["rejection_rate"])
    hot["unreviewed_rate"] = hot["hotspot_id"].map(lambda c: score_map.get(int(c), default)["unreviewed_rate"])
    return hot
```

- [ ] **Step 4: Run tests — expect all 6 PASS**

```bash
python -m pytest tests/test_enforcement_quality.py -v
```

Expected output ends with: `6 passed`

- [ ] **Step 5: Commit**

```bash
git add gridlock/enforcement_quality.py tests/test_enforcement_quality.py
git commit -m "feat: add enforcement_quality module with approval/rejection/unreviewed rates per hotspot"
```

---

## Task 2: Wire into `parking_intel.py` run()

**Files:**
- Modify: `gridlock/parking_intel.py`

**Interfaces:**
- Consumes: `enrich_enforcement_quality(hot, df, clustered) -> pd.DataFrame` from Task 1
- `run()` already returns `hot, sched, summary, offenders, under, clustered` — no signature change needed

- [ ] **Step 1: Add import at top of `gridlock/parking_intel.py`**

Find the existing enrichment imports block (around line 23–25):
```python
from .patrol_bias import apply_patrol_bias, find_underpatrolled_zones
from .temporal_drift import enrich_temporal_drift
from .repeat_offenders import enrich_repeat_offenders, build_offender_leaderboard
```

Add one line after it:
```python
from .enforcement_quality import enrich_enforcement_quality
```

- [ ] **Step 2: Call `enrich_enforcement_quality` in `run()`**

Find this block in `run()` (after `enrich_repeat_offenders` call):
```python
    hot = enrich_repeat_offenders(hot, df, clustered)
```

Add immediately after it:
```python
    hot = enrich_enforcement_quality(hot, df, clustered)
```

- [ ] **Step 3: Smoke-test pipeline imports and new columns**

```bash
python -c "
from gridlock.parking_intel import run
print('import ok')
" 2>&1
```

Expected: `import ok`

- [ ] **Step 4: Run full test suite — all 26 tests should pass**

```bash
python -m pytest tests/ -v 2>&1 | tail -10
```

Expected: `26 passed` (20 existing + 6 new)

- [ ] **Step 5: Commit**

```bash
git add gridlock/parking_intel.py
git commit -m "feat: wire enrich_enforcement_quality into pipeline run()"
```

---

## Task 3: Dashboard — `qualityBar()` + detail panel

**Files:**
- Modify: `dashboard/template.html`

**Interfaces:**
- Consumes: `h.rejection_rate` and `h.approval_rate` from hotspot JSON (added by Task 2)
- Reuses existing CSS: `.repeat-bar-wrap`, `.repeat-bar-fill`, `.ghead`, `var(--ok)`, `var(--warn)`, `var(--crit)`

- [ ] **Step 1: Add `qualityBar()` JS function**

In `dashboard/template.html`, find the `repeatBar` function:
```javascript
function repeatBar(score){
```

Add this new function immediately after `repeatBar`'s closing `}`:

```javascript
function qualityBar(rejRate, appRate){
  const rejPct = Math.round((rejRate || 0) * 100);
  const appPct = Math.round((appRate || 0) * 100);
  const col = rejPct > 35 ? 'var(--crit)' : rejPct > 20 ? 'var(--warn)' : 'var(--ok)';
  return `<div style="margin-top:10px">
    <div class="ghead" style="display:inline">Rejection rate: </div>
    <span style="font-family:var(--mono);font-size:12px;color:${col}">${rejPct}% rejected · ${appPct}% approved</span>
    <div class="repeat-bar-wrap"><div class="repeat-bar-fill" style="width:${rejPct}%;background:${col}"></div></div>
  </div>`;
}
```

- [ ] **Step 2: Call `qualityBar()` in `renderDetail()`**

Find this line inside `renderDetail`:
```javascript
        ${repeatBar(h.repeat_score)}
```

Add `qualityBar` call immediately after it:
```javascript
        ${repeatBar(h.repeat_score)}
        ${qualityBar(h.rejection_rate, h.approval_rate)}
```

- [ ] **Step 3: Rebuild the dashboard**

```bash
python build_dashboard.py problem1.csv --min-samples 150 --eps 60 2>&1 | tail -3
```

Expected: `built parkwatch_dashboard.html | 113 hotspots | 3 emerging | 30 repeat offenders`

- [ ] **Step 4: Verify in the browser**

Open `parkwatch_dashboard.html`. Click any hotspot in the left rail. In the right detail panel, below the "Repeat offenders" bar, a "Rejection rate" bar should appear with:
- Green bar if rejection < 20%
- Amber bar if rejection 20–35%
- Red bar if rejection > 35%
- Both the rejection % and approval % shown as text

- [ ] **Step 5: Commit**

```bash
git add dashboard/template.html
git commit -m "feat: add qualityBar() to dashboard detail panel showing per-hotspot rejection rate"
```

---

## Self-Review

**Spec coverage check:**
- ✅ `enrich_enforcement_quality(hot, df, clustered)` module created (Task 1)
- ✅ `approval_rate`, `rejection_rate`, `unreviewed_rate` columns added to hotspot table (Task 1)
- ✅ `validation_status` read from `clustered` directly — no extra CSV read (Task 1)
- ✅ Tolerant of `validation_status` absent → returns 0.0 (Task 1, guarded in module)
- ✅ Wired into `run()` after `enrich_repeat_offenders` (Task 2)
- ✅ Does NOT alter `final_priority` (Tasks 1–2, no priority modification anywhere)
- ✅ 6 unit tests (Task 1)
- ✅ `qualityBar()` with correct colour thresholds < 20/20–35/> 35 (Task 3)
- ✅ No new dependencies (pure pandas/numpy)

**Type consistency:**
- `enrich_enforcement_quality` defined in Task 1 → called in Task 2 with same signature `(hot, df, clustered)` ✅
- `h.rejection_rate` / `h.approval_rate` produced by Task 2 → consumed in Task 3 JS ✅
- CSS classes `.repeat-bar-wrap` / `.repeat-bar-fill` already exist in template — reused in Task 3 ✅
