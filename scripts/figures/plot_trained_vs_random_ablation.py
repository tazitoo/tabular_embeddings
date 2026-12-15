#!/usr/bin/env python3
"""Two-panel scatter: trained vs random SAE ablation results.

Left panel:  gap_closed (trained) vs gap_closed (random)
Right panel: k features selected (trained) vs k (random)

One point per dataset per model pair. Points below the diagonal mean
trained SAE outperforms random baseline.

Usage:
    python -m scripts.figures.plot_trained_vs_random_ablation
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from scripts._project_root import PROJECT_ROOT
from scripts.round_paths import FORWARD_ABLATION_DIR, FORWARD_ABLATION_RANDOM_DIR

TRAINED_DIR = FORWARD_ABLATION_DIR
RANDOM_DIR = FORWARD_ABLATION_RANDOM_DIR
OUTPUT_PATH = PROJECT_ROOT / "output" / "figures" / "trained_vs_random_ablation.pdf"


def collect_results(sweep_dir):
    """Collect per-dataset gc and k from an ablation sweep directory."""
    results = {}  # (pair, dataset) -> (mean_gc, mean_k)
    for pair_dir in sorted(sweep_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        pair = pair_dir.name
        for f in pair_dir.glob("*.npz"):
            d = np.load(f, allow_pickle=True)
            if "strong_wins" not in d.files:
                continue
            sw = d["strong_wins"]
            if sw.sum() == 0:
                continue
            gc = d["gap_closed"][sw]
            gc = gc[~np.isnan(gc)]
            ok = d["optimal_k"][sw]
            if len(gc) == 0:
                continue
            mean_gc = float(gc.mean())
            mean_k = float(ok[ok > 0].mean()) if (ok > 0).any() else 0.0
            results[(pair, f.stem)] = (mean_gc, mean_k)
    return results


def main():
    trained = collect_results(TRAINED_DIR)
    random = collect_results(RANDOM_DIR)

    # Find common keys
    common = sorted(set(trained.keys()) & set(random.keys()))
    print(f"Common (pair, dataset) entries: {len(common)}")

    if not common:
        print("No common results yet — random sweep may still be running.")
        return

    gc_trained = np.array([trained[k][0] for k in common])
    gc_random = np.array([random[k][0] for k in common])
    k_trained = np.array([trained[k][1] for k in common])
    k_random = np.array([random[k][1] for k in common])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5))

    # ── Left panel: gap_closed ──────────────────────────────────────────
    ax1.scatter(gc_trained, gc_random, s=12, alpha=0.4, c="#2c7bb6",
                edgecolors="none")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax1.set_xlabel("Trained SAE — gap closed", fontsize=10)
    ax1.set_ylabel("Random SAE — gap closed", fontsize=10)
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-0.05, 1.05)
    ax1.set_aspect("equal")
    ax1.set_title("Gap Closed", fontsize=11, fontweight="bold")

    # Annotate means
    ax1.text(0.95, 0.08,
             f"Trained: {gc_trained.mean():.2f}\nRandom: {gc_random.mean():.2f}",
             transform=ax1.transAxes, fontsize=8, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # Count how many trained > random
    n_trained_wins = (gc_trained > gc_random).sum()
    pct = n_trained_wins / len(common) * 100
    ax1.text(0.05, 0.95, f"Trained wins: {n_trained_wins}/{len(common)} ({pct:.0f}%)",
             transform=ax1.transAxes, fontsize=8, ha="left", va="top")

    # ── Middle panel: features selected (k) ─────────────────────────────
    max_k = max(k_trained.max(), k_random.max()) * 1.1
    ax2.scatter(k_trained, k_random, s=12, alpha=0.4, c="#d7191c",
                edgecolors="none")
    ax2.plot([0, max_k], [0, max_k], "k--", lw=0.8, alpha=0.5)
    ax2.set_xlabel("Trained SAE — features selected (k)", fontsize=10)
    ax2.set_ylabel("Random SAE — features selected (k)", fontsize=10)
    ax2.set_xlim(0, max_k)
    ax2.set_ylim(0, max_k)
    ax2.set_aspect("equal")
    ax2.set_title("Features Selected", fontsize=11, fontweight="bold")

    ax2.text(0.95, 0.08,
             f"Trained: {k_trained.mean():.1f}\nRandom: {k_random.mean():.1f}",
             transform=ax2.transAxes, fontsize=8, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # ── Right panel: gc per feature (information content) ───────────────
    # gc/k: how much gap each selected feature closes on average
    gc_per_k_trained = np.where(k_trained > 0, gc_trained / k_trained, 0)
    gc_per_k_random = np.where(k_random > 0, gc_random / k_random, 0)

    max_gpk = max(gc_per_k_trained.max(), gc_per_k_random.max()) * 1.1
    ax3.scatter(gc_per_k_trained, gc_per_k_random, s=12, alpha=0.4,
                c="#2ca02c", edgecolors="none")
    ax3.plot([0, max_gpk], [0, max_gpk], "k--", lw=0.8, alpha=0.5)
    ax3.set_xlabel("Trained SAE — gc per feature", fontsize=10)
    ax3.set_ylabel("Random SAE — gc per feature", fontsize=10)
    ax3.set_xlim(0, max_gpk)
    ax3.set_ylim(0, max_gpk)
    ax3.set_aspect("equal")
    ax3.set_title("Information per Feature", fontsize=11, fontweight="bold")

    # Filter to nonzero for stats
    valid = (k_trained > 0) & (k_random > 0)
    if valid.any():
        ax3.text(0.95, 0.08,
                 f"Trained: {gc_per_k_trained[valid].mean():.3f}\n"
                 f"Random: {gc_per_k_random[valid].mean():.3f}\n"
                 f"Ratio: {gc_per_k_trained[valid].mean() / max(gc_per_k_random[valid].mean(), 1e-8):.0f}x",
                 transform=ax3.transAxes, fontsize=8, ha="right", va="bottom",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    fig.suptitle("Trained vs Random SAE: Ablation Comparison\n"
                 f"({len(common)} dataset-pair observations)",
                 fontsize=12, y=1.02)
    fig.tight_layout()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
