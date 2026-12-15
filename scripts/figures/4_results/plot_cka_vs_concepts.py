#!/usr/bin/env python3
"""Does representational similarity predict how many concepts close the gap?

One point per model pair. x is the pair's linear CKA (the published table,
scripts/tables/table1/cka_table.tex). y is the median number of concepts the
greedy search needed on that pair: per (pair, dataset) cell, the median of the
per-row concept count over the rows where the search accepted at least one
concept; then the median of those cell medians across datasets, so each dataset
counts once. Error bars span the inter-quartile range across datasets.

Rows with a concept count of zero are not part of "concepts needed to close the
gap" and are left out of y: either the two models already agree on the row
(the sweep skips it and records gap closed = 1) or the search accepted nothing
(gap closed = 0). Both counts are printed per panel.

Two panels, one per intervention:
  a) ablation  concepts removed from the strong model
  b) transfer  concepts injected into the weak model

A pair is unordered: its cells mix both directions (which model is strong
varies by dataset). The directed breakdown is printed, not plotted.

Usage:
    python -m scripts.figures.4_results.plot_cka_vs_concepts
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from scripts._project_root import PROJECT_ROOT
from scripts.paper._paper_repo import paper_figure_path
from scripts.round_paths import FORWARD_ABLATION_DIR, FORWARD_DELTAS_DIR

CKA_TABLE = PROJECT_ROOT / "scripts" / "tables" / "table1" / "cka_table.tex"
OUT_DIR = PROJECT_ROOT / "output" / "figures"
OUT_NAME = "cka_vs_concepts.pdf"

DISPLAY = {
    "tabpfn": "TabPFN", "mitra": "Mitra", "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2", "tabdpt": "TabDPT", "carte": "CARTE",
}
KEY_OF = {v: k for k, v in DISPLAY.items()}

# Pair families (Okabe-Ito colour + marker, so the plot reads without colour).
FAMILIES = [
    # (label, colour, marker)
    ("both in transformer cluster", "#0072B2", "o"),   # blue
    ("pair includes TabPFN",        "#D55E00", "s"),   # vermillion
    ("pair includes CARTE",         "#CC79A7", "^"),   # reddish purple
]
# (title, sweep dir, y label, y scale, y ticks)
PANELS = [("a) ablation", FORWARD_ABLATION_DIR, "concepts ablated", "linear", [0, 1, 2, 3, 4]),
          ("b) transfer", FORWARD_DELTAS_DIR, "concepts transferred", "log", [2, 3, 5, 10, 20, 40])]


def family(a: str, b: str) -> int:
    """Index into FAMILIES for an unordered pair."""
    if "carte" in (a, b):
        return 2
    if "tabpfn" in (a, b):
        return 1
    return 0


def load_cka(path: Path) -> dict:
    """{(model_a, model_b) sorted: mean CKA} parsed from the lower-triangle table."""
    lines = path.read_text().splitlines()
    header = next(ln for ln in lines if r"\rotatebox" in ln)
    cols = re.findall(r"\\rotatebox\{45\}\{([^}]+)\}", header)
    cka = {}
    for ln in lines:
        cells = [c.strip() for c in ln.rstrip("\\ ").split("&")]
        if cells[0] not in cols:
            continue
        for col, cell in zip(cols, cells[1:]):
            m = re.match(r"(\d\.\d+)\\scriptsize", cell)
            if m and cells[0] in KEY_OF and col in KEY_OF:
                cka[tuple(sorted((KEY_OF[cells[0]], KEY_OF[col])))] = float(m.group(1))
    return cka


def load_cells(sweep_dir: Path) -> dict:
    """({pair: [(dataset, strong_model, per-row concept counts > 0)]}, zero-count tally).

    The tally counts the strong-win rows left out because no concept was used,
    split by whether the sweep recorded the gap as closed (models agree) or not.
    """
    out, zeros = {}, {"strong_win_rows": 0, "agree": 0, "none_accepted": 0}
    for pair_dir in sorted(p for p in sweep_dir.iterdir() if p.is_dir()):
        pair = tuple(sorted(pair_dir.name.split("_vs_")))
        cells = []
        for f in sorted(pair_dir.glob("*.npz")):
            z = np.load(f, allow_pickle=True)
            wins = np.asarray(z["strong_wins"], dtype=bool)
            k = np.asarray(z["optimal_k"])[wins]
            gc = np.asarray(z["gap_closed"])[wins]
            zeros["strong_win_rows"] += int(k.size)
            zeros["agree"] += int(((k == 0) & (gc >= 1.0)).sum())
            zeros["none_accepted"] += int(((k == 0) & (gc < 1.0)).sum())
            if (k > 0).any():
                cells.append((f.stem, str(z["strong_model"]), k[k > 0]))
        out[pair] = cells
    return out, zeros


def summarize(cells: list) -> dict:
    """Per-dataset medians -> pair median and IQR; pooled-row median alongside."""
    med = np.array([np.median(k) for _, _, k in cells])
    pooled = np.concatenate([k for _, _, k in cells])
    return {"median": float(np.median(med)),
            "median_of_means": float(np.median([k.mean() for _, _, k in cells])),
            "q25": float(np.percentile(med, 25)), "q75": float(np.percentile(med, 75)),
            "pooled_median": float(np.median(pooled)),
            "n_datasets": len(cells), "n_rows": int(pooled.size)}


def report(title: str, cka: dict, cells_by_pair: dict, stats: dict) -> None:
    print(f"\n{title}")
    print(f"{'pair':24s} {'CKA':>5s} {'median K':>9s} {'IQR':>11s} {'pooled-row':>10s} "
          f"{'med(mean K)':>11s} {'datasets':>8s} {'rows':>6s}   directed (strong: n, median K)")
    for pair in sorted(stats, key=lambda p: cka[p]):
        s = stats[pair]
        directed = []
        for strong in pair:
            ks = [np.median(k) for _, sm, k in cells_by_pair[pair] if sm == strong]
            if ks:
                directed.append(f"{strong}: {len(ks)}, {np.median(ks):.1f}")
        print(f"{'-'.join(pair):24s} {cka[pair]:5.2f} {s['median']:9.1f} "
              f"{s['q25']:5.1f}-{s['q75']:<5.1f} {s['pooled_median']:10.1f} "
              f"{s['median_of_means']:11.2f} "
              f"{s['n_datasets']:8d} {s['n_rows']:6d}   {'; '.join(directed)}")
    x = [cka[p] for p in stats]
    for name, key in (("median K", "median"), ("median of dataset-mean K", "median_of_means")):
        rho, pval = spearmanr(x, [stats[p][key] for p in stats])
        print(f"Spearman rho(CKA, {name}) = {rho:+.2f} (p = {pval:.3f}, n = {len(x)} pairs)")


def main():
    cka = load_cka(CKA_TABLE)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharex=True)

    for ax, (title, sweep_dir, ylabel, yscale, yticks) in zip(axes, PANELS):
        cells_by_pair, zeros = load_cells(sweep_dir)
        stats = {p: summarize(c) for p, c in cells_by_pair.items() if c}
        report(f"{title}  ({sweep_dir.relative_to(PROJECT_ROOT)})", cka, cells_by_pair, stats)
        print(f"strong-win rows {zeros['strong_win_rows']}: left out {zeros['agree']} "
              f"(models agree, no search) + {zeros['none_accepted']} (nothing accepted)")

        for pair, s in stats.items():
            _, colour, marker = FAMILIES[family(*pair)]
            ax.errorbar(cka[pair], s["median"],
                        yerr=[[s["median"] - s["q25"]], [s["q75"] - s["median"]]],
                        fmt=marker, color=colour, markersize=5.5,
                        markeredgecolor="white", markeredgewidth=0.5,
                        ecolor=colour, elinewidth=0.8, capsize=0, alpha=0.9, zorder=3)
        ax.set_yscale(yscale)
        ax.set_yticks(yticks)
        ax.set_yticklabels([str(t) for t in yticks])
        ax.minorticks_off()
        ax.set_ylim(yticks[0] if yscale == "linear" else yticks[0] * 0.85, yticks[-1] * 1.25)
        ax.set_xlabel("linear CKA between the pair", fontsize=9)
        ax.set_ylabel(f"median {ylabel}", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, which="major", ls=":", alpha=0.4)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")

    handles = [Line2D([0], [0], marker=m, color=c, linestyle="none", markersize=5.5,
                      markeredgecolor="white", markeredgewidth=0.5, label=lab)
               for lab, c, m in FAMILIES]
    fig.legend(handles=handles, fontsize=7.5, loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in (OUT_DIR / OUT_NAME, paper_figure_path("4_results", OUT_NAME)):
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"Wrote {path}")
    fig.savefig((OUT_DIR / OUT_NAME).with_suffix(".png"), bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main()
