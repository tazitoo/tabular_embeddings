#!/usr/bin/env python3
"""Prepare contrastive examples for top-25 band-0 features per model.

Selects the 25 highest-FVE band-0 features per model, then for each
feature × dataset, extracts high-activation vs low-activation rows
with raw data for within-dataset contrastive analysis.

Output:
    output/concept_labeling/band0_team/
        {model}/
            manifest.json              — 25 features with FVE, firing rate
            f{idx}/
                {dataset}.json         — contrastive examples per dataset
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._project_root import PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
RAW_DIR = PROJECT_ROOT / "data" / "cache" / "tabarena"
OUT_DIR = PROJECT_ROOT / "output" / "concept_labeling" / "band0_team"

MODELS = {
    "tabpfn": {"display": "TabPFN", "dims": [48, 96, 192, 384, 768]},
    "tabicl": {"display": "TabICL", "dims": [128, 256, 512, 1024, 2048]},
    "tabicl_v2": {"display": "TabICL-v2", "dims": [128, 256, 512, 1024, 2048]},
    "tabdpt": {"display": "TabDPT", "dims": [192, 384, 768, 1536, 3072]},
    "mitra": {"display": "Mitra", "dims": [128, 256, 512, 1024, 2048]},
    "carte": {"display": "CARTE", "dims": [75, 150, 300, 600, 1200]},
}

TOP_N = 25
QUARTILE_SIZE = 8
MAX_COLS_RAW = 20
# Pick diverse datasets: smallest, medium, largest by n_cols
N_DATASETS_PER_FEATURE = 9


def compute_per_feature_fve(model: str) -> np.ndarray:
    mdir = CACHE_DIR / model
    feat_var = None
    for npz in sorted(mdir.glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        acts = np.load(npz, allow_pickle=True)["activations"]
        v = np.var(acts, axis=0)
        feat_var = v if feat_var is None else feat_var + v
    if feat_var is None:
        return np.array([])
    return feat_var / feat_var.sum()


def select_datasets(model: str) -> list[str]:
    """Pick N diverse datasets by column count."""
    mdir = CACHE_DIR / model
    ds_info = []
    for npz in sorted(mdir.glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        ds = npz.stem
        pq = RAW_DIR / f"{ds}_v2.parquet"
        if not pq.exists():
            continue
        ncols = len(pd.read_parquet(pq).columns)
        ds_info.append((ds, ncols))
    ds_info.sort(key=lambda x: x[1])
    # Pick evenly spaced across the column-count range
    if len(ds_info) <= N_DATASETS_PER_FEATURE:
        return [d[0] for d in ds_info]
    step = len(ds_info) / N_DATASETS_PER_FEATURE
    return [ds_info[int(i * step)][0] for i in range(N_DATASETS_PER_FEATURE)]


def prepare_contrastive(model: str, feat_idx: int, dataset: str) -> dict | None:
    cache_path = CACHE_DIR / model / f"{dataset}.npz"
    if not cache_path.exists():
        return None
    d = np.load(cache_path, allow_pickle=True)
    acts = d["activations"][:, feat_idx]
    row_indices = d["row_indices"]
    n = len(acts)
    if n < QUARTILE_SIZE * 2:
        return None

    order = np.argsort(acts)
    low_idx = order[:QUARTILE_SIZE]
    high_idx = order[-QUARTILE_SIZE:]

    pq = RAW_DIR / f"{dataset}_v2.parquet"
    yp = RAW_DIR / f"{dataset}_v2_y.npy"
    if not pq.exists() or not yp.exists():
        return None
    df = pd.read_parquet(pq)
    y = np.load(yp, allow_pickle=True)

    def extract(indices):
        rows = []
        for i in indices:
            ri = int(row_indices[i])
            if ri >= len(df):
                continue
            raw = df.iloc[ri]
            cols = df.columns[:MAX_COLS_RAW]
            vals = {}
            for c in cols:
                v = raw[c]
                if pd.isna(v):
                    vals[c] = None
                elif isinstance(v, (int, np.integer)):
                    vals[c] = int(v)
                elif isinstance(v, (float, np.floating)):
                    vals[c] = round(float(v), 4)
                else:
                    vals[c] = str(v)[:50]
            rows.append({
                "row_idx": ri,
                "activation": round(float(acts[i]), 3),
                "target": round(float(y[ri]), 4) if ri < len(y) else None,
                "values": vals,
            })
        return rows

    return {
        "feature": feat_idx,
        "dataset": dataset,
        "n_rows": n,
        "n_cols": len(df.columns),
        "columns_shown": list(df.columns[:MAX_COLS_RAW]),
        "act_range": [round(float(acts.min()), 3), round(float(np.median(acts)), 3), round(float(acts.max()), 3)],
        "high": extract(high_idx),
        "low": extract(low_idx),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for model, info in MODELS.items():
        print(f"\n=== {info['display']} ===")
        band0_size = info["dims"][0]
        fve = compute_per_feature_fve(model)
        if len(fve) == 0:
            continue

        # Top-25 band-0 features by FVE
        band0_fve = [(fi, fve[fi]) for fi in range(min(band0_size, len(fve)))]
        band0_fve.sort(key=lambda x: -x[1])
        selected = band0_fve[:TOP_N]

        datasets = select_datasets(model)
        print(f"  Band-0 size: {band0_size}, selected {len(selected)} features")
        print(f"  Datasets: {len(datasets)}")

        model_dir = OUT_DIR / model
        model_dir.mkdir(parents=True, exist_ok=True)

        manifest_feats = []
        for fi, fve_val in selected:
            feat_dir = model_dir / f"f{fi}"
            feat_dir.mkdir(parents=True, exist_ok=True)
            ds_count = 0
            for ds in datasets:
                result = prepare_contrastive(model, fi, ds)
                if result is None:
                    continue
                (feat_dir / f"{ds}.json").write_text(json.dumps(result, indent=2))
                ds_count += 1
            manifest_feats.append({
                "feat_idx": fi,
                "fve": round(float(fve_val) * 100, 3),
                "n_datasets": ds_count,
            })

        manifest = {
            "model": info["display"],
            "n_features": len(manifest_feats),
            "datasets_used": datasets,
            "features": manifest_feats,
        }
        (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"  Wrote {len(manifest_feats)} features × {len(datasets)} datasets")


if __name__ == "__main__":
    main()
