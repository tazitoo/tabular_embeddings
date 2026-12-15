#!/usr/bin/env python3
"""Prepare within-dataset contrastive examples for TabPFN band-0 features.

For features f1 and f2, takes each dataset's test rows from the activation
cache, sorts by activation magnitude, and extracts the top-quartile (high
activation) and bottom-quartile (low activation) rows with their raw data.

Each output file gives one agent a single dataset's contrastive examples:
high-activation rows vs low-activation rows, same columns, ready for
direct comparison.

Output:
    output/concept_labeling/band0_investigation/
        f{idx}_{dataset}.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._project_root import PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache" / "tabpfn"
RAW_DIR = PROJECT_ROOT / "data" / "cache" / "tabarena"
OUT_DIR = PROJECT_ROOT / "output" / "concept_labeling" / "band0_investigation"

FEATURES = [1, 2]
MAX_COLS_RAW = 30
QUARTILE_SIZE = 10  # rows per quartile


def prepare_dataset(feat_idx: int, dataset: str) -> dict | None:
    cache_path = CACHE_DIR / f"{dataset}.npz"
    if not cache_path.exists():
        return None

    d = np.load(cache_path, allow_pickle=True)
    acts = d["activations"][:, feat_idx]
    row_indices = d["row_indices"]
    n = len(acts)
    if n < QUARTILE_SIZE * 2:
        return None

    # Sort by activation magnitude
    order = np.argsort(acts)
    low_idx = order[:QUARTILE_SIZE]
    high_idx = order[-QUARTILE_SIZE:]

    # Load raw data
    pq = RAW_DIR / f"{dataset}_v2.parquet"
    yp = RAW_DIR / f"{dataset}_v2_y.npy"
    if not pq.exists() or not yp.exists():
        return None
    df = pd.read_parquet(pq)
    y = np.load(yp, allow_pickle=True)

    def extract_rows(indices):
        rows = []
        for i in indices:
            ri = int(row_indices[i])
            if ri >= len(df):
                continue
            raw_row = df.iloc[ri]
            cols = df.columns[:MAX_COLS_RAW]
            raw_values = {}
            for c in cols:
                v = raw_row[c]
                if pd.isna(v):
                    raw_values[c] = None
                elif isinstance(v, (int, np.integer)):
                    raw_values[c] = int(v)
                elif isinstance(v, (float, np.floating)):
                    raw_values[c] = round(float(v), 4)
                else:
                    raw_values[c] = str(v)[:50]
            rows.append({
                "row_idx": ri,
                "activation": round(float(acts[i]), 3),
                "target": round(float(y[ri]), 4) if ri < len(y) else None,
                "raw_values": raw_values,
            })
        return rows

    high_rows = extract_rows(high_idx)
    low_rows = extract_rows(low_idx)

    return {
        "feature": feat_idx,
        "dataset": dataset,
        "n_rows_total": n,
        "n_cols_total": len(df.columns),
        "n_cols_shown": min(len(df.columns), MAX_COLS_RAW),
        "column_names": list(df.columns[:MAX_COLS_RAW]),
        "activation_range": {
            "min": round(float(acts.min()), 3),
            "median": round(float(np.median(acts)), 3),
            "max": round(float(acts.max()), 3),
        },
        "high_activation_rows": high_rows,
        "low_activation_rows": low_rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = sorted([
        p.stem for p in CACHE_DIR.glob("*.npz")
        if not p.name.startswith("_")
    ])

    for fi in FEATURES:
        count = 0
        for ds in datasets:
            result = prepare_dataset(fi, ds)
            if result is None:
                continue
            out_path = OUT_DIR / f"f{fi}_{ds}.json"
            out_path.write_text(json.dumps(result, indent=2))
            count += 1
        print(f"f{fi}: {count} datasets prepared")


if __name__ == "__main__":
    main()
