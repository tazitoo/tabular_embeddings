#!/usr/bin/env python3
"""Three-panel ablation example: binary cls, multi-class cls, regression.

Shows one model pair across three task types to demonstrate the
ablation methodology. Gray dots = baseline, black dots = after
ablating unmatched features from the strong model.

Usage:
    python -m scripts.figures.plot_ablation_example_3panel
    python -m scripts.figures.plot_ablation_example_3panel --pair mitra_vs_tabpfn
    python -m scripts.figures.plot_ablation_example_3panel --datasets credit-g splice diamonds
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.figures.plot_ablation_grid import _draw_panel
from scripts.round_paths import FORWARD_ABLATION_DIR

SWEEP_DIR = FORWARD_ABLATION_DIR
OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"

DISPLAY_NAMES = {
    "tabpfn": "TabPFN", "mitra": "Mitra", "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2", "tabdpt": "TabDPT", "carte": "CARTE",
}

DEFAULT_DATASETS = [
    ("credit-g", "Binary Classification"),
    ("splice", "Multi-class Classification"),
    ("diamonds", "Regression"),
]

DEFAULT_PAIR = "mitra_vs_tabpfn"


def main():
    parser = argparse.ArgumentParser(
        description="Three-panel ablation example across task types")
    parser.add_argument("--pair", default=DEFAULT_PAIR,
                        help="Model pair directory name (default: mitra_vs_tabpfn)")
    parser.add_argument("--datasets", nargs=3, default=None,
                        help="Three dataset names (default: credit-g splice diamonds)")
    parser.add_argument("--labels", nargs=3, default=None,
                        help="Panel labels (default: auto from task type)")
    parser.add_argument("--sweep-dir", type=Path, default=SWEEP_DIR)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.datasets:
        datasets = [(ds, ds) for ds in args.datasets]
        if args.labels:
            datasets = list(zip(args.datasets, args.labels))
    else:
        datasets = DEFAULT_DATASETS

    is_transfer = "transfer" in str(args.sweep_dir)
    mode = "transfer" if is_transfer else "ablation"

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))
    panel_tags = ["(a)", "(b)", "(c)"]

    for idx, (ds, _label) in enumerate(datasets):
        ax = axes[idx]
        npz_path = args.sweep_dir / args.pair / f"{ds}.npz"

        if not npz_path.exists():
            ax.text(0.5, 0.5, f"no data\n{ds}", ha="center", va="center",
                    fontsize=8, color="#999999", transform=ax.transAxes)
            ax.set_title(ds, fontsize=9)
            continue

        _draw_panel(ax, npz_path, _is_transfer=is_transfer)

        # Replace _draw_panel's internal title with just the dataset name.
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

    output = args.output or OUTPUT_DIR / f"{mode}_example_3panel.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {output} and .png")


if __name__ == "__main__":
    main()
