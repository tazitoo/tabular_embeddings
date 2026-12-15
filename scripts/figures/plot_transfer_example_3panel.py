#!/usr/bin/env python3
"""Three-panel transfer example: binary cls, multi-class cls, regression.

Parallel to plot_ablation_example_3panel.py but for cross-model transfer.
Shows one model pair across three task types. Gray dots = baseline; black
dots = weak model prediction after the strong model's unmatched directions
are injected into the weak model's hidden state.

Default pair is carte_vs_tabpfn: TabPFN is consistently the strong model
across binary / multi-class / regression (no strong/weak flipping like
tabdpt_vs_tabpfn), and carte_vs_tabpfn is fully complete in the transfer
re-sweep.

Default datasets are disjoint from plot_ablation_example_3panel so the
two figures complement each other:
    ablation : credit-g, splice, diamonds
    transfer : Bank_Customer_Churn, anneal, concrete_compressive_strength

Usage:
    python -m scripts.figures.plot_transfer_example_3panel
    python -m scripts.figures.plot_transfer_example_3panel --pair mitra_vs_tabpfn
    python -m scripts.figures.plot_transfer_example_3panel --datasets A B C
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.figures.plot_ablation_grid import _draw_panel

SWEEP_DIR = PROJECT_ROOT / "output" / "transfer_global_mnnp90_trained"
OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"

DISPLAY_NAMES = {
    "tabpfn": "TabPFN", "mitra": "Mitra", "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2", "tabdpt": "TabDPT", "carte": "CARTE",
}

DEFAULT_DATASETS = [
    "Bank_Customer_Churn",                          # binary classification
    "students_dropout_and_academic_success",        # multi-class (3 classes)
    "concrete_compressive_strength",                # regression
]

DEFAULT_PAIR = "carte_vs_tabpfn"


def main():
    parser = argparse.ArgumentParser(
        description="Three-panel transfer example across task types")
    parser.add_argument("--pair", default=DEFAULT_PAIR,
                        help="Model pair directory name (default: carte_vs_tabpfn)")
    parser.add_argument("--datasets", nargs=3, default=None,
                        help="Three dataset names")
    parser.add_argument("--sweep-dir", type=Path, default=SWEEP_DIR,
                        help="Transfer sweep output directory")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    datasets = args.datasets or DEFAULT_DATASETS

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    panel_tags = ["(a)", "(b)", "(c)"]

    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        npz_path = args.sweep_dir / args.pair / f"{ds}.npz"

        if not npz_path.exists():
            ax.text(0.5, 0.5, f"no data\n{ds}", ha="center", va="center",
                    fontsize=8, color="#999999", transform=ax.transAxes)
            ax.set_title(ds, fontsize=9)
            continue

        _draw_panel(ax, npz_path, _is_transfer=True)
        ax.set_title(ds, fontsize=9)

        d = np.load(npz_path, allow_pickle=True)
        strong = str(d["strong_model"])
        weak = str(d["weak_model"])
        disp_s = DISPLAY_NAMES.get(strong, strong)
        disp_w = DISPLAY_NAMES.get(weak, weak)

        ax.set_xlabel(disp_s, fontsize=9)
        if idx == 0:
            ax.set_ylabel(disp_w, fontsize=9)

        ax.text(
            0.03, 0.97, panel_tags[idx],
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=11, fontweight="bold",
        )

    fig.tight_layout()

    output = args.output or OUTPUT_DIR / "transfer_example_3panel.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {output} and .png")


if __name__ == "__main__":
    main()
