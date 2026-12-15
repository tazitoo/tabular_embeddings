#!/usr/bin/env python3
"""Side-by-side LOO vs ablation-selected LOO decay, per model.

Diagnostic to check whether ablation's greedy combinatorial search
accepts a different subset of features than the pure top-K LOO ranking.

For each model M (treating M as the strong/ablated model in an
ablation_sweep pair):
    a) LOO decay (left panel): for every strong-wins row, sort M's
       firing unmatched features by LOO |Δpred| descending and
       accumulate the rank curve.
    b) Ablation-selected LOO decay (right panel): for the same row,
       use only the features ablation actually accepted (in their
       accepted order) and plot the LOO |Δpred| of the k-th accepted
       feature.

Both panels draw from the same row population so the comparison is
apples-to-apples. If ablation always accepts the top-k LOO features,
the two curves match. If it skips some top-LOO features in favour
of lower-ranked alternatives, the ablation curve lies below the LOO
curve after the skipped positions.

Classification datasets only (38), matching plot_importance_decay.

Usage:
    python -m scripts.figures.4_results.plot_ablation_vs_loo_decay
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.extended_loader import TABARENA_DATASETS
from scripts._project_root import PROJECT_ROOT

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
IMPORTANCE_DIR = PROJECT_ROOT / "output" / "perrow_importance"
MATCHING_FILE = PROJECT_ROOT / "output" / "sae_feature_matching_mnn_floor_p90.json"
OUT_DIR = PROJECT_ROOT / "output" / "figures"

MODELS = ["carte", "mitra", "tabdpt", "tabicl", "tabicl_v2", "tabpfn"]
DISPLAY = {
    "carte": "CARTE", "mitra": "Mitra", "tabdpt": "TabDPT",
    "tabicl": "TabICL", "tabicl_v2": "TabICL-v2", "tabpfn": "TabPFN",
}
EXCLUDED_FROM_MAIN = {"HyperFast", "Tabula-8B"}

MODEL_COLORS = {
    "mitra":     "#0072B2",
    "tabpfn":    "#D55E00",
    "carte":     "#CC79A7",
    "tabdpt":    "#009E73",
    "tabicl":    "#E69F00",
    "tabicl_v2": "#56B4E9",
}
MODEL_LINESTYLE = {
    "mitra":     "-",
    "tabpfn":    "--",
    "carte":     "-.",
    "tabdpt":    ":",
    "tabicl":    (0, (3, 1, 1, 1)),
    "tabicl_v2": (0, (5, 1, 1, 1, 1, 1)),
}

CLS_DATASETS = {
    name for name, meta in TABARENA_DATASETS.items()
    if meta.get("task") == "classification"
}

MAX_RANK = 15  # ablation_sweep's selected_features is padded to 15


def build_matched_sets(matching_path: Path) -> dict[str, set[int]]:
    data = json.loads(matching_path.read_text())
    display_to_code = {v: k for k, v in DISPLAY.items()}
    matched: dict[str, set[int]] = {m: set() for m in MODELS}
    for pair_key, pair_data in data["pairs"].items():
        a, b = pair_key.split("__")
        if a in EXCLUDED_FROM_MAIN or b in EXCLUDED_FROM_MAIN:
            continue
        a_code = display_to_code.get(a)
        b_code = display_to_code.get(b)
        if a_code is None or b_code is None:
            continue
        for m in pair_data.get("matches", []):
            matched[a_code].add(int(m["idx_a"]))
            matched[b_code].add(int(m["idx_b"]))
    return matched


def accumulate_curves(model: str, matched_set: set[int]):
    """Returns (loo_mean, abl_mean) — both 1D arrays up to MAX_RANK."""
    loo_sums = np.zeros(MAX_RANK, dtype=np.float64)
    loo_counts = np.zeros(MAX_RANK, dtype=np.int64)
    abl_sums = np.zeros(MAX_RANK, dtype=np.float64)
    abl_counts = np.zeros(MAX_RANK, dtype=np.int64)

    for pair_dir in sorted(ABLATION_DIR.iterdir()):
        if not pair_dir.is_dir() or model not in pair_dir.name:
            continue

        for npz_path in sorted(pair_dir.glob("*.npz")):
            if npz_path.stem not in CLS_DATASETS:
                continue
            d = np.load(npz_path, allow_pickle=True)
            if "strong_model" not in d or "selected_features" not in d:
                continue
            if str(d["strong_model"]) != model:
                continue

            sw = d["strong_wins"]
            n_wins = int(sw.sum())
            if n_wins == 0:
                continue

            sel = d["selected_features"]              # (n_rows, 15) padded -1

            # LOO for same rows, filtered to unmatched firing features.
            # Need the importance file for the strong model on this dataset.
            imp_path = IMPORTANCE_DIR / model / f"{npz_path.stem}.npz"
            if not imp_path.exists():
                continue
            imp = np.load(imp_path)
            # Keep the signed drops — ablation's candidate set is
            # row_drops > 0 (features whose removal HURTS the strong
            # model), so the LOO curve must use the same filter.
            imp_drops = imp["row_feature_drops"].astype(np.float64)
            imp_feat_idx = imp["feature_indices"]

            # Build feat_idx -> column index map for fast lookup in LOO array.
            fi_to_col = {int(f): i for i, f in enumerate(imp_feat_idx)}
            is_unmatched_col = np.array(
                [int(f) not in matched_set for f in imp_feat_idx], dtype=bool,
            )

            # Row indices in ablation_sweep refer to query positions; match to
            # perrow_importance by row_indices (saved in both).
            abl_row_idx = d["row_indices"]
            imp_row_idx = imp["row_indices"]
            imp_row_lookup = {int(r): i for i, r in enumerate(imp_row_idx)}

            for r in range(len(sw)):
                if not sw[r]:
                    continue
                imp_r = imp_row_lookup.get(int(abl_row_idx[r]))
                if imp_r is None:
                    continue

                # --- LOO curve: sort row's positive-drop unmatched LOO values
                row_loo = imp_drops[imp_r]
                row_unmatched = row_loo[is_unmatched_col]
                row_unmatched = row_unmatched[row_unmatched > 0]
                if row_unmatched.size:
                    sorted_vals = -np.sort(-row_unmatched)[:MAX_RANK]
                    k = sorted_vals.size
                    loo_sums[:k] += sorted_vals
                    loo_counts[:k] += 1

                # --- Ablation curve: signed LOO of the k-th accepted feature
                row_sel = sel[r]
                for k_pos, fi in enumerate(row_sel):
                    if k_pos >= MAX_RANK:
                        break
                    if fi < 0:
                        break
                    col = fi_to_col.get(int(fi))
                    if col is None:
                        continue
                    val = row_loo[col]
                    if val <= 0:
                        continue
                    abl_sums[k_pos] += val
                    abl_counts[k_pos] += 1

    loo_mean = np.where(loo_counts > 0, loo_sums / np.maximum(loo_counts, 1), np.nan)
    abl_mean = np.where(abl_counts > 0, abl_sums / np.maximum(abl_counts, 1), np.nan)
    return loo_mean, abl_mean, int(loo_counts[0]), int(abl_counts[0])


def main() -> None:
    matched_sets = build_matched_sets(MATCHING_FILE)

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for model in MODELS:
        loo, abl, n_loo, n_abl = accumulate_curves(model, matched_sets[model])
        print(f"{DISPLAY[model]:10s}  rows with LOO={n_loo}  rows with ablation={n_abl}  "
              f"top-1 LOO={loo[0]:.3g}  top-1 abl={abl[0]:.3g}")
        curves[model] = (loo, abl)

    # Order by top-1 LOO descending (same convention as plot_importance_decay)
    order = sorted(
        MODELS,
        key=lambda m: curves[m][0][0] if not np.isnan(curves[m][0][0]) else -1,
        reverse=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharey=True)

    for model in order:
        loo, abl = curves[model]
        color = MODEL_COLORS[model]
        ls = MODEL_LINESTYLE[model]
        label = DISPLAY[model]
        x = np.arange(1, MAX_RANK + 1)
        axes[0].plot(x, loo, color=color, linestyle=ls, lw=1.6, label=label)
        axes[1].plot(x, abl, color=color, linestyle=ls, lw=1.6, label=label)

    for ax, title in zip(axes, ["LOO (all unmatched)", "LOO at ablation rank"]):
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_ylim(1e-4, 1.5e0)
        ax.set_xlabel("Rank descending")
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", ls=":", alpha=0.4)
    axes[0].set_ylabel("Mean $|\\Delta\\text{pred}|$ (LOO)")
    axes[0].legend(fontsize=8, loc="upper right", ncol=1, frameon=True)

    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = OUT_DIR / f"ablation_vs_loo_decay.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
