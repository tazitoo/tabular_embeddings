#!/usr/bin/env python3
"""
Pairwise CKA heatmap for the 8 models in Table 1.

Hardcodes the values from sections/4_results.tex Table~\ref{tab:cka_matrix}
(produced by scripts/tables/table1/table1.py on round9 embeddings).
Generated as a figure replacement for the lower-triangle table.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PAPER_FIGS = Path("/Users/brian/src/tabular_embedding_paper/figures/4_results")

MODEL_LABELS = [
    "TabPFN",
    "Mitra",
    "TabICL",
    "TabICL-v2",
    "TabDPT",
    "CARTE",
    "HyperFast",
    "Tabula-8B",
]

# Lower-triangle CKA values from sections/4_results.tex (current Table 1).
LOWER_TRIANGLE = [
    # row index i, lower-triangle entries j<i
    [],                                                  # TabPFN
    [0.55],                                              # Mitra
    [0.54, 0.76],                                        # TabICL
    [0.45, 0.79, 0.78],                                  # TabICL-v2
    [0.56, 0.78, 0.82, 0.78],                            # TabDPT
    [0.35, 0.54, 0.51, 0.54, 0.51],                      # CARTE
    [0.43, 0.37, 0.38, 0.28, 0.42, 0.23],                # HyperFast
    [0.32, 0.27, 0.31, 0.23, 0.32, 0.19, 0.32],          # Tabula-8B
]


def build_matrix() -> np.ndarray:
    n = len(MODEL_LABELS)
    m = np.eye(n, dtype=float)
    for i, row in enumerate(LOWER_TRIANGLE):
        for j, v in enumerate(row):
            m[i, j] = v
            m[j, i] = v
    return m


def plot(matrix: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    im = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="cividis", aspect="equal")

    n = matrix.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(MODEL_LABELS, rotation=45, ha="right")
    ax.set_yticklabels(MODEL_LABELS)

    for i in range(n):
        for j in range(n):
            v = matrix[i, j]
            text_color = "white" if v < 0.55 else "black"
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color=text_color, fontsize=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("CKA")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path.with_suffix('.pdf')}")


def main() -> None:
    matrix = build_matrix()
    plot(matrix, PAPER_FIGS / "cka_heatmap")


if __name__ == "__main__":
    main()
