#!/usr/bin/env python3
"""Select top concepts per model for labeling and prepare row samples.

Per model, selects the union of:
  - Top-100 by ablation count (any-pick from top_features_per_model.json)
  - Top-100 by selectivity (firing rate 5–50% from concept activation cache)
Deduplicates to ~150–180 features per model.

For each selected feature, samples ~50 firing rows stratified across
datasets (not top-K) and bundles raw parquet data + preprocessed data
+ target values for agent consumption.

Output:
    output/concept_labeling/labeling_queue/
        {model}/
            manifest.json          — list of selected features with metadata
            f{idx}_rows.json       — sampled rows for each feature
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._project_root import PROJECT_ROOT

RANKING_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "top_features_per_model.json"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
RAW_DIR = PROJECT_ROOT / "data" / "cache" / "tabarena"
OUT_DIR = PROJECT_ROOT / "output" / "concept_labeling" / "labeling_queue"

CACHE_KEY = {
    "TabPFN": "tabpfn", "TabICL": "tabicl", "TabICL-v2": "tabicl_v2",
    "TabDPT": "tabdpt", "Mitra": "mitra", "CARTE": "carte",
}
MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]

TOP_BY_ABLATION = 100
TOP_BY_SELECTIVITY = 100
SELECTIVITY_RANGE = (0.05, 0.50)  # firing rate between 5% and 50%
ROWS_PER_FEATURE = 50
MAX_COLS_RAW = 30  # cap raw columns to keep context manageable


def load_firing_rates(model: str) -> dict[int, float]:
    """Compute per-feature firing rate from activation cache."""
    ck = CACHE_KEY[model]
    mdir = CACHE_DIR / ck
    fire_counts: dict[int, int] = defaultdict(int)
    total_rows = 0
    for npz in sorted(mdir.glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        d = np.load(npz, allow_pickle=True)
        acts = d["activations"]
        n = acts.shape[0]
        total_rows += n
        for fi in range(acts.shape[1]):
            fire_counts[fi] += int((acts[:, fi] > 0).sum())
    return {fi: c / total_rows for fi, c in fire_counts.items()} if total_rows else {}


def load_ablation_ranking(model: str) -> list[tuple[int, int]]:
    """Return [(feat_idx, n_rows_in_ablation_set), ...] sorted desc."""
    ranking = json.loads(RANKING_JSON.read_text())
    info = ranking.get(model)
    if not info:
        return []
    return [
        (f["feat_idx"], f["n_rows_in_ablation_set"])
        for f in info["top_features"]
    ]


def select_features(model: str) -> list[dict]:
    """Select union of top-by-ablation + top-by-selectivity."""
    firing_rates = load_firing_rates(model)
    ablation_ranking = load_ablation_ranking(model)

    # Top by ablation count
    by_ablation = set()
    for fi, count in ablation_ranking[:TOP_BY_ABLATION]:
        by_ablation.add(fi)

    # Top by selectivity (sorted by firing rate closest to center of range)
    lo, hi = SELECTIVITY_RANGE
    selective = [
        (fi, rate) for fi, rate in firing_rates.items()
        if lo <= rate <= hi
    ]
    # Sort by ablation count among selective features (most ablation-relevant
    # selective features first), falling back to firing rate
    ablation_counts = {fi: c for fi, c in ablation_ranking}
    selective.sort(key=lambda x: -ablation_counts.get(x[0], 0))
    by_selectivity = set()
    for fi, rate in selective[:TOP_BY_SELECTIVITY]:
        by_selectivity.add(fi)

    # Union
    all_selected = by_ablation | by_selectivity
    features = []
    for fi in sorted(all_selected):
        rate = firing_rates.get(fi, 0.0)
        abl_count = ablation_counts.get(fi, 0)
        features.append({
            "feat_idx": fi,
            "firing_rate": round(rate, 4),
            "ablation_count": abl_count,
            "source": (
                "both" if fi in by_ablation and fi in by_selectivity
                else "ablation" if fi in by_ablation
                else "selectivity"
            ),
        })
    return features


def sample_firing_rows(model: str, feat_idx: int) -> list[dict]:
    """Sample firing rows stratified across datasets.

    Returns list of dicts with raw + target data per row.
    """
    ck = CACHE_KEY[model]
    mdir = CACHE_DIR / ck

    # Collect all firing rows with activations
    firing_rows: list[tuple[str, int, float]] = []  # (dataset, row_idx, activation)
    for npz in sorted(mdir.glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        d = np.load(npz, allow_pickle=True)
        acts = d["activations"][:, feat_idx]
        ris = d["row_indices"]
        ds = str(d["dataset"])
        for i in range(len(acts)):
            if acts[i] > 0:
                firing_rows.append((ds, int(ris[i]), float(acts[i])))

    if not firing_rows:
        return []

    # Stratify: spread samples across datasets
    by_ds: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for ds, ri, act in firing_rows:
        by_ds[ds].append((ri, act))

    n_datasets = len(by_ds)
    rows_per_ds = max(1, ROWS_PER_FEATURE // n_datasets)
    rng = np.random.RandomState(feat_idx)  # deterministic per feature

    sampled: list[tuple[str, int, float]] = []
    for ds in sorted(by_ds.keys()):
        rows = by_ds[ds]
        # Sample from the FULL firing distribution, not top-K
        if len(rows) > rows_per_ds:
            idx = rng.choice(len(rows), rows_per_ds, replace=False)
            rows = [rows[i] for i in idx]
        for ri, act in rows:
            sampled.append((ds, ri, act))

    # Cap at ROWS_PER_FEATURE
    if len(sampled) > ROWS_PER_FEATURE:
        idx = rng.choice(len(sampled), ROWS_PER_FEATURE, replace=False)
        sampled = [sampled[i] for i in idx]

    # Load raw data for each sampled row
    raw_cache: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    result = []
    for ds, ri, act in sampled:
        if ds not in raw_cache:
            pq = RAW_DIR / f"{ds}_v2.parquet"
            yp = RAW_DIR / f"{ds}_v2_y.npy"
            if not pq.exists() or not yp.exists():
                continue
            raw_cache[ds] = (pd.read_parquet(pq), np.load(yp, allow_pickle=True))

        df, y = raw_cache[ds]
        if ri >= len(df):
            continue

        row = df.iloc[ri]
        target = y[ri] if ri < len(y) else None

        # Build compact row representation
        cols = df.columns[:MAX_COLS_RAW]
        raw_values = {}
        for c in cols:
            v = row[c]
            if pd.isna(v):
                raw_values[c] = None
            elif isinstance(v, (int, np.integer)):
                raw_values[c] = int(v)
            elif isinstance(v, (float, np.floating)):
                raw_values[c] = round(float(v), 4)
            else:
                raw_values[c] = str(v)[:50]

        result.append({
            "dataset": ds,
            "row_idx": ri,
            "activation": round(act, 3),
            "target": float(target) if target is not None else None,
            "n_cols_total": len(df.columns),
            "n_cols_shown": len(cols),
            "raw_values": raw_values,
        })

    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict] = {}
    for model in MODELS:
        print(f"\n=== {model} ===")
        model_dir = OUT_DIR / CACHE_KEY[model]
        model_dir.mkdir(parents=True, exist_ok=True)

        features = select_features(model)
        n_abl = sum(1 for f in features if f["source"] in ("ablation", "both"))
        n_sel = sum(1 for f in features if f["source"] in ("selectivity", "both"))
        n_both = sum(1 for f in features if f["source"] == "both")
        print(f"  Selected {len(features)} features "
              f"(ablation={n_abl}, selectivity={n_sel}, overlap={n_both})")

        for i, feat in enumerate(features):
            fi = feat["feat_idx"]
            rows = sample_firing_rows(model, fi)
            row_path = model_dir / f"f{fi}_rows.json"
            row_path.write_text(json.dumps(rows, indent=2))
            n_ds = len({r["dataset"] for r in rows})
            feat["n_sampled_rows"] = len(rows)
            feat["n_datasets_sampled"] = n_ds
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(features)} features sampled...")

        manifest = {
            "model": model,
            "n_features": len(features),
            "features": features,
        }
        (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        summary[model] = {
            "n_features": len(features),
            "n_ablation": n_abl,
            "n_selectivity": n_sel,
            "n_overlap": n_both,
        }
        print(f"  Wrote {model_dir.relative_to(PROJECT_ROOT)}")

    # Overall summary
    total = sum(s["n_features"] for s in summary.values())
    print(f"\nTotal features to label: {total}")
    for m, s in summary.items():
        print(f"  {m}: {s['n_features']} "
              f"(abl={s['n_ablation']}, sel={s['n_selectivity']}, "
              f"overlap={s['n_overlap']})")


if __name__ == "__main__":
    main()
