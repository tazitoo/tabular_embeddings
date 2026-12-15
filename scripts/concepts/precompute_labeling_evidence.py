#!/usr/bin/env python3
"""Precompute compact evidence summaries for concept labeling agents.

For each feature in the labeling queue, reads the full rows JSON and
extracts key statistics into a compact summary (~20 lines per feature
instead of ~500). This allows labeling agents to read all features for
a model in one pass without needing Bash or hitting context limits.

Output per model:
    labeling_queue/{model}/evidence_summaries.json
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

QUEUE_DIR = PROJECT_ROOT / "output" / "concept_labeling" / "labeling_queue"
MODELS = ["tabpfn", "tabicl", "tabicl_v2", "tabdpt", "mitra", "carte"]


def summarize_feature(rows: list[dict]) -> dict:
    """Extract compact evidence from a feature's sampled rows."""
    if not rows:
        return {"n_rows": 0}

    n = len(rows)
    datasets = [r["dataset"] for r in rows]
    targets = [r["target"] for r in rows if r["target"] is not None]
    activations = [r["activation"] for r in rows]
    n_cols = [r["n_cols_total"] for r in rows]

    # Target analysis
    target_arr = np.array(targets) if targets else np.array([])
    binary_targets = [t for t in targets if t in (0.0, 1.0)]
    binary_frac = len(binary_targets) / n if n else 0

    # Count target=0 and target=1 specifically
    target_0_frac = sum(1 for t in targets if t == 0.0) / n if n else 0
    target_1_frac = sum(1 for t in targets if t == 1.0) / n if n else 0

    # Missing values: count None values in raw_values
    missing_counts = []
    total_shown_cols = []
    for r in rows:
        rv = r.get("raw_values", {})
        n_null = sum(1 for v in rv.values() if v is None)
        missing_counts.append(n_null)
        total_shown_cols.append(len(rv))

    missing_arr = np.array(missing_counts)
    shown_cols_arr = np.array(total_shown_cols)
    missing_frac = float(missing_arr.sum() / max(shown_cols_arr.sum(), 1))

    # Data type analysis from raw_values
    numeric_counts = []
    categorical_counts = []
    for r in rows:
        rv = r.get("raw_values", {})
        n_num = sum(1 for v in rv.values() if isinstance(v, (int, float)) and v is not None)
        n_cat = sum(1 for v in rv.values() if isinstance(v, str))
        numeric_counts.append(n_num)
        categorical_counts.append(n_cat)
    mean_numeric = float(np.mean(numeric_counts)) if numeric_counts else 0
    mean_categorical = float(np.mean(categorical_counts)) if categorical_counts else 0
    if mean_numeric > mean_categorical * 3:
        data_type = "predominantly_numeric"
    elif mean_categorical > mean_numeric * 3:
        data_type = "predominantly_categorical"
    else:
        data_type = "mixed"

    # Dataset diversity
    ds_counter = Counter(datasets)
    n_datasets = len(ds_counter)
    top_dataset = ds_counter.most_common(1)[0] if ds_counter else ("", 0)

    # Example rows: pick 3 diverse ones (first, middle, last dataset alphabetically)
    ds_sorted = sorted(set(datasets))
    example_datasets = [ds_sorted[0], ds_sorted[len(ds_sorted)//2], ds_sorted[-1]] if len(ds_sorted) >= 3 else ds_sorted
    examples = []
    for ds in example_datasets:
        for r in rows:
            if r["dataset"] == ds:
                # Compact: first 8 columns only
                rv = r.get("raw_values", {})
                compact_rv = dict(list(rv.items())[:8])
                examples.append({
                    "dataset": ds,
                    "target": r["target"],
                    "n_cols": r["n_cols_total"],
                    "activation": r["activation"],
                    "sample_values": compact_rv,
                })
                break

    return {
        "n_rows": n,
        "n_datasets": n_datasets,
        "binary_frac": round(binary_frac, 3),
        "target_0_frac": round(target_0_frac, 3),
        "target_1_frac": round(target_1_frac, 3),
        "target_median": round(float(np.median(target_arr)), 4) if len(target_arr) else None,
        "target_min": round(float(target_arr.min()), 4) if len(target_arr) else None,
        "target_max": round(float(target_arr.max()), 4) if len(target_arr) else None,
        "missing_frac": round(missing_frac, 3),
        "rows_with_any_missing": int((missing_arr > 0).sum()),
        "median_ncols": int(np.median(n_cols)),
        "ncols_range": [int(min(n_cols)), int(max(n_cols))],
        "data_type": data_type,
        "mean_numeric_cols": round(mean_numeric, 1),
        "mean_categorical_cols": round(mean_categorical, 1),
        "activation_min": round(float(min(activations)), 3),
        "activation_median": round(float(np.median(activations)), 3),
        "activation_max": round(float(max(activations)), 3),
        "top_dataset": {"name": top_dataset[0], "count": top_dataset[1]},
        "examples": examples,
    }


def main() -> None:
    for model in MODELS:
        model_dir = QUEUE_DIR / model
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            continue

        manifest = json.loads(manifest_path.read_text())
        features = manifest["features"]
        print(f"\n{model}: {len(features)} features")

        summaries: dict[str, dict] = {}
        for feat in features:
            fi = feat["feat_idx"]
            rows_path = model_dir / f"f{fi}_rows.json"
            if not rows_path.exists():
                continue
            rows = json.loads(rows_path.read_text())
            summary = summarize_feature(rows)
            summary["firing_rate"] = feat["firing_rate"]
            summary["ablation_count"] = feat["ablation_count"]
            summary["source"] = feat["source"]
            summaries[str(fi)] = summary

        out_path = model_dir / "evidence_summaries.json"
        out_path.write_text(json.dumps(summaries, indent=2))
        print(f"  Wrote {len(summaries)} summaries to {out_path.name}")

        # Check file size
        size_kb = out_path.stat().st_size / 1024
        print(f"  File size: {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
