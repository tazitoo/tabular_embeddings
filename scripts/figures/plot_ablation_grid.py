#!/usr/bin/env python3
"""Plot all pairwise ablation comparisons for one dataset on a single page.

Reads ablation_sweep NPZ files for all model pairs and tiles them in a grid
on an 8.5" wide page. Classification: 15 pairs (6 models) → 5×3 grid.
Regression: 10 pairs (5 models) → 4×3 grid (2 empty). Each panel shows
the strong model's predictions (x-axis) vs the weak model's (y-axis), with
ablation arrows showing how removing concepts degrades the strong model toward
the weak.

Usage:
    python -m scripts.figures.plot_ablation_grid --dataset credit-g
    python -m scripts.figures.plot_ablation_grid --dataset credit-g --sweep-dir output/ablation_sweep
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.concept_performance_diagnostic import DISPLAY_NAMES
from scripts.round_paths import FORWARD_ABLATION_DIR

MODELS_CLS = ["tabpfn", "mitra", "tabicl", "tabicl_v2", "tabdpt", "carte"]
MODELS_REG = ["tabpfn", "mitra", "tabicl_v2", "tabdpt", "carte"]
SWEEP_DIR = FORWARD_ABLATION_DIR
OUTPUT_DIR = PROJECT_ROOT / "output" / "figures" / "ablation_sweep"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"


def _draw_panel(ax, npz_path: Path, _is_transfer: bool = False):
    """Draw one intervention scatter panel on the given axes."""
    data = np.load(npz_path, allow_pickle=True)

    # Handle degenerate results (n_strong_wins=0, no predictions saved)
    if "preds_strong" not in data:
        strong_model = str(data["strong_model"]) if "strong_model" in data else "?"
        weak_model = str(data["weak_model"]) if "weak_model" in data else "?"
        disp_s = DISPLAY_NAMES.get(strong_model, strong_model)
        disp_w = DISPLAY_NAMES.get(weak_model, weak_model)
        ax.text(0.5, 0.5, "tied", ha="center", va="center",
                fontsize=6, color="#999999", transform=ax.transAxes)
        ax.set_title(f"{disp_s} vs {disp_w}", fontsize=6, pad=2, color="#999999")
        ax.tick_params(labelsize=4, length=2, pad=1)
        return

    preds_s = data["preds_strong"]
    preds_w = data["preds_weak"]
    preds_i = data["preds_intervened"] if "preds_intervened" in data else data["preds_transferred"]
    y = data["y_query"].astype(int)
    optimal_k = data["optimal_k"]
    strong_wins = data["strong_wins"]

    strong_model = str(data["strong_model"]) if "strong_model" in data else None
    weak_model = str(data["weak_model"]) if "weak_model" in data else None

    # Fall back to parsing dir name if not in NPZ
    if not strong_model:
        pair_name = npz_path.parent.name
        parts = pair_name.split("_vs_")
        strong_model = parts[0]
        weak_model = parts[1] if len(parts) == 2 else "?"

    disp_s = DISPLAY_NAMES.get(strong_model, strong_model)
    disp_w = DISPLAY_NAMES.get(weak_model, weak_model)

    # Scalar scores for axes
    def to_scalar(preds):
        if preds.ndim == 2 and preds.shape[1] > 1:
            return preds[np.arange(len(y)), y]  # P(correct class)
        return preds.ravel()

    p_s = to_scalar(preds_s)
    p_w = to_scalar(preds_w)
    p_i = to_scalar(preds_i)

    n_strong_wins = int(strong_wins.sum())
    modified = optimal_k > 0
    n_intervened = int((strong_wins & modified).sum())
    valid_k = optimal_k[strong_wins & modified]

    # --- Draw layers ---
    is_regression = preds_s.ndim == 1 or (preds_s.ndim == 2 and preds_s.shape[1] == 1)
    if is_regression:
        all_vals = np.concatenate([p_s, p_w, p_i])
        lo = all_vals.min() - 0.05 * (all_vals.max() - all_vals.min())
        hi = all_vals.max() + 0.05 * (all_vals.max() - all_vals.min())
    else:
        lo, hi = 0, 1

    # Event rate lines (base rate for classification)
    if not is_regression:
        event_rate = y.mean()
        ax.axhline(event_rate, color="#cccccc", lw=0.5, ls=":", zorder=1)
        ax.axvline(event_rate, color="#cccccc", lw=0.5, ls=":", zorder=1)

    # All rows: gray with transparency
    # x=strong P(correct), y=weak P(correct)
    ax.scatter(p_s, p_w, c="#aaaaaa", s=10, alpha=0.35, edgecolors="none", zorder=2)

    # Intervened positions: black, smaller
    sw_mod = strong_wins & modified
    if sw_mod.any():
        if _is_transfer:
            # Transfer: x=strong (unchanged), y=intervened weak (moves up)
            ax.scatter(p_s[sw_mod], p_i[sw_mod], c="black", s=6, alpha=0.7,
                       edgecolors="none", zorder=4)
        else:
            # Ablation: x=intervened strong (moves left), y=weak (unchanged)
            ax.scatter(p_i[sw_mod], p_w[sw_mod], c="black", s=6, alpha=0.7,
                       edgecolors="none", zorder=4)

    # y=x line
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.5, alpha=0.4)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")

    # Labels: gap_closed and median k
    gc = data["gap_closed"][strong_wins]
    gc = gc[~np.isnan(gc)] if hasattr(gc, '__len__') else gc
    mean_gc = float(gc.mean()) if len(gc) else 0
    k_str = f"k\u0303={np.median(valid_k):.0f}" if len(valid_k) else "\u2014"
    ax.set_title(f"{disp_s} \u2192 {disp_w}  ({n_intervened}/{n_strong_wins})  "
                 f"{k_str}  gc={mean_gc:.2f}",
                 fontsize=6, pad=2)
    ax.tick_params(labelsize=4, length=2, pad=1)


def _draw_empty_panel(ax, model_a: str, model_b: str):
    """Draw placeholder for missing data."""
    disp_a = DISPLAY_NAMES.get(model_a, model_a)
    disp_b = DISPLAY_NAMES.get(model_b, model_b)
    ax.text(0.5, 0.5, "no data", ha="center", va="center",
            fontsize=6, color="#999999", transform=ax.transAxes)
    ax.set_title(f"{disp_a} vs {disp_b}", fontsize=6, pad=2, color="#999999")
    ax.tick_params(labelsize=4, length=2, pad=1)


def main():
    parser = argparse.ArgumentParser(
        description="Plot all pairwise ablation comparisons for one dataset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sweep-dir", type=Path, default=SWEEP_DIR)
    parser.add_argument("--output", type=Path, default=None,
                        help="Output path (default: output/figures/ablation_sweep/<dataset>.pdf)")
    args = parser.parse_args()

    # Determine task type from splits → pick model set
    import json
    splits = json.loads(SPLITS_PATH.read_text())
    task_type = splits.get(args.dataset, {}).get("task_type", "classification")

    if task_type == "regression":
        model_list = MODELS_REG   # 5 models → C(5,2) = 10 pairs → 4×3 (2 empty)
        ncols = 3
    else:
        model_list = MODELS_CLS   # 6 models → C(6,2) = 15 pairs → 5×3
        ncols = 3

    pairs = list(combinations(model_list, 2))
    n_pairs = len(pairs)
    nrows = (n_pairs + ncols - 1) // ncols

    # 8.5 x 8 for classification (5 rows), 8.5 x 6.5 for regression (4 rows)
    fig_height = 8.0 if task_type != "regression" else 6.5
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.5, fig_height))
    axes = axes.flatten()

    found = 0
    for idx, (a, b) in enumerate(pairs):
        ax = axes[idx]
        # Try sorted pair name (new format)
        pair_sorted = f"{min(a,b)}_vs_{max(a,b)}"
        npz_path = args.sweep_dir / pair_sorted / f"{args.dataset}.npz"

        # Also try both orderings (old format)
        if not npz_path.exists():
            npz_path = args.sweep_dir / f"{a}_vs_{b}" / f"{args.dataset}.npz"
        if not npz_path.exists():
            npz_path = args.sweep_dir / f"{b}_vs_{a}" / f"{args.dataset}.npz"

        is_transfer = "transfer" in str(args.sweep_dir)
        if npz_path.exists():
            _draw_panel(ax, npz_path, _is_transfer=is_transfer)
            found += 1
        else:
            _draw_empty_panel(ax, a, b)

    # Hide unused axes
    for idx in range(n_pairs, len(axes)):
        axes[idx].set_visible(False)

    mode = "transfer" if is_transfer else "ablation"
    fig.suptitle(f"{args.dataset} — pairwise {mode} ({found}/{n_pairs} pairs)",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.99], h_pad=0.8, w_pad=0.5)

    output_path = args.output or OUTPUT_DIR / f"{args.dataset}.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path} ({found}/{n_pairs} pairs)")


if __name__ == "__main__":
    main()
