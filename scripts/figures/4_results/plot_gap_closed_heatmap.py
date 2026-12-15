#!/usr/bin/env python3
"""
Per-pair gap-closed heatmap (ablation | transfer).

Reads ablation_sweep_tols/ and transfer_global_mnnp90_trained_tols/ per-(pair, dataset)
NPZ files, groups by (strong_model, weak_model), and renders two 6x6 asymmetric matrices
side by side. Cells are annotated with mean gap closed and the dataset count; cells
with n < MIN_N are de-emphasized.
"""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from scripts.paper._paper_repo import PAPER_FIGURES
from scripts.round_paths import FORWARD_ABLATION_DIR, FORWARD_DELTAS_DIR

PAPER_FIGS = PAPER_FIGURES / "4_results"

ABLATION_DIR = FORWARD_ABLATION_DIR
TRANSFER_DIR = FORWARD_DELTAS_DIR

MODELS = ["tabpfn", "mitra", "tabicl", "tabicl_v2", "tabdpt", "carte"]
MODEL_LABELS = ["TabPFN", "Mitra", "TabICL", "TabICL-v2", "TabDPT", "CARTE"]
EXCLUDE = {"hyperfast", "tabula8b"}
MIN_N = 5  # cells with n < this are de-emphasized
CMAP = "coolwarm"
VMIN, VCENTER, VMAX = 0.5, 0.85, 1.0


def collect(sweep_dir: Path) -> dict:
    cells: dict = defaultdict(list)
    for pair_dir in sorted(sweep_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        a, _, b = pair_dir.name.partition("_vs_")
        if not b or a in EXCLUDE or b in EXCLUDE:
            continue
        for npz in pair_dir.glob("*.npz"):
            try:
                d = np.load(npz, allow_pickle=True)
            except Exception:
                continue
            if "strong_model" not in d.files or "mean_gap_closed" not in d.files:
                continue
            sm = str(d["strong_model"])
            if int(d.get("n_strong_wins", 0)) == 0:
                continue
            wm = b if sm == a else a
            cells[(sm, wm)].append(float(d["mean_gap_closed"]))
    return cells


def build_matrices(cells: dict) -> tuple[np.ndarray, np.ndarray]:
    n = len(MODELS)
    mean = np.full((n, n), np.nan)
    counts = np.zeros((n, n), dtype=int)
    for i, r in enumerate(MODELS):
        for j, c in enumerate(MODELS):
            if i == j:
                continue
            v = cells.get((r, c), [])
            if v:
                mean[i, j] = float(np.mean(v))
                counts[i, j] = len(v)
    return mean, counts


def draw_panel(ax, mean: np.ndarray, counts: np.ndarray, title: str) -> None:
    n = mean.shape[0]
    masked = np.ma.masked_invalid(mean)
    norm = TwoSlopeNorm(vmin=VMIN, vcenter=VCENTER, vmax=VMAX)
    im = ax.imshow(masked, norm=norm, cmap=CMAP, aspect="equal")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(MODEL_LABELS, rotation=45, ha="right")
    ax.set_yticklabels(MODEL_LABELS)
    ax.set_xlabel("Weak model")
    ax.set_ylabel("Strong model")
    ax.set_title(title)

    from matplotlib.patches import Rectangle

    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center",
                        color="#666", fontsize=10)
                continue
            if np.isnan(mean[i, j]):
                continue
            v = mean[i, j]
            k = counts[i, j]
            small = k < MIN_N
            color = "white" if abs(v - VCENTER) > 0.12 else "black"
            style = "italic" if small else "normal"
            if small:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fill=False, hatch="///",
                                       edgecolor=color, linewidth=0,
                                       alpha=0.35))
            ax.text(j, i, f"{v:.2f}\n($n$={k})", ha="center", va="center",
                    color=color, fontsize=11, fontstyle=style)

    return im


def main() -> None:
    abl_cells = collect(ABLATION_DIR)
    trn_cells = collect(TRANSFER_DIR)

    abl_mean, abl_n = build_matrices(abl_cells)
    trn_mean, trn_n = build_matrices(trn_cells)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), constrained_layout=True)

    draw_panel(axes[0], abl_mean, abl_n, "Ablation")
    draw_panel(axes[1], trn_mean, trn_n, "Transfer")

    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    out = PAPER_FIGS / "gap_closed_heatmap"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Wrote {out.with_suffix('.pdf')}")
    plt.close(fig)


if __name__ == "__main__":
    main()
