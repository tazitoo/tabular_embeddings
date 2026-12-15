#!/usr/bin/env python3
"""Plot band-level co-firing heatmaps from precomputed analysis.

Reads output/concept_labeling/band_cofiring.json and produces a 2×3 panel
figure with a shared colorbar. Uses matplotlib imshow.

  Color = mean pair FVE (mean of FVE_fi + FVE_fj for co-firing pairs)
  Text  = co-firing % on winning rows

Usage:
    python -m scripts.figures.plot_band_cofiring
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from scripts._project_root import PROJECT_ROOT

DATA_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "band_cofiring.json"
OUT_FIG = PROJECT_ROOT / "output" / "figures" / "band_cofiring.pdf"
PAPER_FIG = Path.home() / "src" / "tabular_embedding_paper" / "figures" / "4_results"


def main() -> None:
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(DATA_JSON.read_text())

    models = data["models"]
    n_bands = data["n_bands"]
    mean_cofiring = data["mean_cofiring_per_strong_task"]
    mean_pair_fve = data["mean_pair_fve_per_strong_task"]
    band_labels = [f"b{i}" for i in range(n_bands)]

    # Find global pair-FVE range for consistent color scale
    all_fve_vals = []
    for m in models:
        key = f"{m}__classification"
        pf = mean_pair_fve.get(key)
        if pf is not None:
            arr = np.array(pf)
            arr = arr[arr >= 0]  # skip -1 (NaN sentinel)
            if len(arr):
                all_fve_vals.extend(arr.tolist())

    global_vmax = max(all_fve_vals) if all_fve_vals else 1.0
    norm = Normalize(vmin=0, vmax=global_vmax)
    cmap = plt.cm.Blues

    print(f"Global pair-FVE color scale: 0 – {global_vmax:.2f}%")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    for idx, strong in enumerate(models):
        ax = axes[idx // 3, idx % 3]
        cf_key = f"{strong}__classification"
        cofire = mean_cofiring.get(cf_key)
        pair_fve = mean_pair_fve.get(cf_key)

        if cofire is None or pair_fve is None:
            ax.set_title(f"{strong}\nno data", fontsize=10)
            ax.axis("off")
            continue

        cofire_arr = np.array(cofire)
        fve_arr = np.array(pair_fve)
        # Replace -1 sentinel with NaN for display
        fve_arr = np.where(fve_arr < 0, np.nan, fve_arr)
        # For imshow, replace NaN with 0 (will be white/lightest)
        fve_display = np.nan_to_num(fve_arr, nan=0.0)

        ax.imshow(fve_display, cmap=cmap, norm=norm, aspect="equal")

        for i in range(n_bands):
            for j in range(n_bands):
                v = cofire_arr[i, j]
                if np.isnan(v) or v < 0:
                    continue
                bg = norm(fve_display[i, j])
                tc = "white" if bg > 0.55 else "black"
                ax.text(j, i, f"{v:.0f}%",
                        ha="center", va="center",
                        fontsize=10, fontweight="bold", color=tc)

        ax.set_xticks(range(n_bands))
        ax.set_xticklabels(band_labels, fontsize=9)
        ax.set_yticks(range(n_bands))
        ax.set_yticklabels(band_labels, fontsize=9)
        ax.set_title(f"{strong}", fontsize=11, fontweight="bold")

        for e in range(n_bands + 1):
            ax.axhline(e - 0.5, color="white", lw=1.5)
            ax.axvline(e - 0.5, color="white", lw=1.5)

    # Shared colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, location="right", shrink=0.8, pad=0.02)
    cbar.set_label("Mean pair FVE (FVE$_i$ + FVE$_j$) %", fontsize=11)

    # No suptitle — caption goes in the LaTeX figure environment

    fig.savefig(OUT_FIG, bbox_inches="tight", dpi=150)
    fig.savefig(OUT_FIG.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(f"Wrote {OUT_FIG}")

    if PAPER_FIG.exists():
        paper_path = PAPER_FIG / "band_cofiring.pdf"
        fig.savefig(paper_path, bbox_inches="tight", dpi=150)
        print(f"Copied to {paper_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
