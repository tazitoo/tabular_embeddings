#!/usr/bin/env python3
"""Per-dataset view: representational similarity vs concepts used.

One point per (model pair, dataset, intervention). x is the linear CKA of the
two models' embeddings on that dataset (output/cka_per_dataset.csv, written by
scripts/tables/table1/table1.py). y is the value the sweep stored for that
pair and dataset, computed over the rows where an intervention took place (see
load_sweep; rows the sweep skips because the two models already agree are left
out, unlike the stored per-file means the summary tables average). Two figures:
  cka_vs_concepts_per_dataset.pdf    mean concepts used, main text
  cka_vs_gap_closed_per_dataset.pdf  mean gap closed, appendix
Trained-SAE and random-SAE results are overlaid.

Trend lines are Theil-Sen fits of y on CKA, one per series (median of the
slopes between all pairs of points; log10 y for concepts used, so the line is
straight on the log axis; points with y = 0 cannot enter that fit and are
counted). The shaded band is the 95%
range of the fitted line over N_BOOT resamples of whole datasets, since points
from one dataset are not independent. The slope of the same fit after
subtracting each dataset's mean from x and y (within-dataset slope) is printed.

Panels: a) ablation (concepts removed from the strong model),
        b) transfer (concepts injected into the weak model).

CKA exists for the 38 datasets common to all models in the CKA table; sweep
results on other datasets are counted and left out.

Printed: pooled Spearman rho, and the within-dataset Spearman rho (across the
pairs available on that dataset) for every dataset, which is not affected by
some datasets needing more concepts for every pair.

Usage:
    python -m scripts.figures.4_results.plot_cka_vs_concepts_per_dataset
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import binomtest, spearmanr, theilslopes

from scripts._project_root import PROJECT_ROOT
from scripts.paper._paper_repo import paper_figure_path
from scripts.round_paths import (
    FORWARD_ABLATION_DIR,
    FORWARD_ABLATION_RANDOM_DIR,
    FORWARD_DELTAS_DIR,
    FORWARD_DELTAS_RANDOM_DIR,
)

CKA_FILE = PROJECT_ROOT / "output" / "cka_per_dataset.csv"
OUT_DIR = PROJECT_ROOT / "output" / "figures"

KEY_OF = {"TabPFN": "tabpfn", "Mitra": "mitra", "TabICL": "tabicl",
          "TabICL-v2": "tabicl_v2", "TabDPT": "tabdpt", "CARTE": "carte"}

# (label, colour, marker, linestyle). The random series is grey so the trained
# one carries the eye; marker and linestyle also differ.
SAES = [("trained SAE", "#0072B2", "o", "-"),
        ("random SAE", "#7F7F7F", "x", "--")]
INTERVENTIONS = [("a) ablation", FORWARD_ABLATION_DIR, FORWARD_ABLATION_RANDOM_DIR),
                 ("b) transfer", FORWARD_DELTAS_DIR, FORWARD_DELTAS_RANDOM_DIR)]
# (npz key, y label, y scale, legend location in panel a, paper figure directory, file name)
METRICS = [("mean_optimal_k", "SAE concepts used per row", "log", "upper right",
            "4_results", "cka_vs_concepts_per_dataset.pdf"),
           ("mean_gap_closed", "mean gap closed", "linear", "lower right",
            "F_appendix", "cka_vs_gap_closed_per_dataset.pdf"),
           ("k_at_threshold", "required concepts", "log", "upper right",
            "4_results", "cka_vs_concepts_gc80.pdf")]
# Which model each intervention changes: its loss starts the gap, the other's ends it.
INTERVENED = {"a) ablation": "strong", "b) transfer": "weak"}
GC_THRESHOLD = 0.8
N_BOOT = 2000
SEED = 0


def load_cka(path: Path) -> dict:
    """{(dataset, sorted pair): CKA} for pairs among the six sweep models."""
    cka = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["model_a"] in KEY_OF and r["model_b"] in KEY_OF:
                pair = tuple(sorted((KEY_OF[r["model_a"]], KEY_OF[r["model_b"]])))
                cka[(r["dataset"], pair)] = float(r["cka"])
    return cka


def concepts_to_threshold(z, rows: np.ndarray, intervened: str) -> tuple:
    """Concepts accepted up to the first step that closes GC_THRESHOLD of the gap.

    Gap closed after a step is (start loss - loss after the step) / (start loss
    - target loss) on the row's true class, where the start loss is the
    intervened model's and the target loss the other model's. Returns, for the
    rows in `rows` (classification only): the concept count at the first
    recorded step at or above the threshold (NaN if no recorded step reaches
    it), and the largest gap closed over the recorded steps.
    """
    target = "weak" if intervened == "strong" else "strong"
    y = z["y_query"].astype(int)[rows]
    p = np.take_along_axis(z["step_preds"][rows], y[:, None, None], axis=2)[..., 0]
    loss = -np.log(np.clip(p, 1e-7, 1 - 1e-7))
    start = z[f"baseline_loss_{intervened}"].astype(float)[rows]
    gap = start - z[f"baseline_loss_{target}"].astype(float)[rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        gc = (start[:, None] - loss) / gap[:, None]
    hit = np.nan_to_num(gc, nan=-np.inf) >= GC_THRESHOLD
    cum = np.cumsum(z["step_sizes"][rows].astype(int), axis=1)
    first = hit.argmax(axis=1)
    k_at = np.where(hit.any(axis=1), cum[np.arange(len(first)), first], np.nan)
    best = np.nanmax(np.where(np.isnan(gc), -np.inf, gc), axis=1) if gc.shape[1] else np.full(len(y), -np.inf)
    return k_at, best


def load_sweep(sweep_dir: Path, intervened: str) -> tuple:
    """({(dataset, sorted pair): {metric: value}}, row tally) over intervened rows.

    Of the rows where the strong model wins, the sweep skips those where the two
    models already agree (recorded as zero concepts, gap closed = 1): nothing was
    ablated or transferred, so they are left out of both metrics.
      mean_optimal_k   mean concept count over rows where at least one concept
                       was accepted
      mean_gap_closed  mean gap closed over rows where the search ran, including
                       rows where it accepted nothing (gap closed = 0)
      k_at_threshold   mean, over the rows whose recorded steps reach
                       GC_THRESHOLD, of the concepts accepted by the first step
                       that reaches it (classification files only)
    A metric is NaN when a file has no qualifying row. The tally also splits the
    searched classification rows into: reached the threshold within the recorded
    steps, reached it only after the recorded steps (final gap closed is above
    the threshold but the step record was cut off, count unknown), and never
    reached it.
    """
    out = {}
    tally = {"strong_win": 0, "agree": 0, "none_accepted": 0, "intervened": 0,
             "thr_searched": 0, "thr_reached": 0, "thr_unrecorded": 0, "thr_never": 0}
    for f in sorted(sweep_dir.glob("*/*.npz")):
        z = np.load(f, allow_pickle=True)
        wins = np.asarray(z["strong_wins"], dtype=bool)
        k = np.asarray(z["optimal_k"])[wins]
        gc = np.asarray(z["gap_closed"], dtype=float)[wins]
        agree = (k == 0) & (gc >= 1.0)
        tally["strong_win"] += int(k.size)
        tally["agree"] += int(agree.sum())
        tally["none_accepted"] += int(((k == 0) & ~agree).sum())
        tally["intervened"] += int((k > 0).sum())
        k_thr = np.nan
        searched = np.flatnonzero(wins)[~agree]
        if z["preds_strong"].ndim == 2 and len(searched):
            k_at, _ = concepts_to_threshold(z, searched, intervened)
            reached = ~np.isnan(k_at)
            final = np.asarray(z["gap_closed"], dtype=float)[searched]
            tally["thr_searched"] += len(searched)
            tally["thr_reached"] += int(reached.sum())
            tally["thr_unrecorded"] += int((~reached & (final >= GC_THRESHOLD)).sum())
            tally["thr_never"] += int((~reached & (final < GC_THRESHOLD)).sum())
            if reached.any():
                k_thr = float(k_at[reached].mean())
        pair = tuple(sorted(f.parent.name.split("_vs_")))
        out[(f.stem, pair)] = {
            "mean_optimal_k": float(k[k > 0].mean()) if (k > 0).any() else np.nan,
            "mean_gap_closed": float(gc[~agree].mean()) if (~agree).any() else np.nan,
            "k_at_threshold": k_thr,
        }
    return out, tally


def fit_line(x: np.ndarray, y: np.ndarray, datasets: np.ndarray, grid: np.ndarray) -> dict:
    """Theil-Sen line of y on x with a dataset-resampling band on `grid`.

    The slope is the median of the slopes between all pairs of points and the
    intercept the median of y - slope * x, so no threshold is chosen and a
    cluster of extreme points does not pull the line.

    Returns slope, intercept, the 95% bootstrap interval of the slope, the
    2.5/97.5 percentiles of the fitted line on `grid`, and the slope after
    removing each dataset's mean from x and y.
    """
    slope, intercept = theilslopes(y, x)[:2]
    rng = np.random.default_rng(SEED)
    names = np.unique(datasets)
    members = [np.flatnonzero(datasets == d) for d in names]
    slopes, lines = [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[i] for i in rng.integers(len(names), size=len(names))])
        b1, b0 = theilslopes(y[idx], x[idx])[:2]
        slopes.append(b1)
        lines.append(b0 + b1 * grid)
    xc, yc = x.copy(), y.copy()
    for m in members:
        xc[m] -= x[m].mean()
        yc[m] -= y[m].mean()
    return {"slope": slope, "intercept": intercept,
            "slope_ci": np.percentile(slopes, [2.5, 97.5]),
            "band": np.percentile(lines, [2.5, 97.5], axis=0),
            "within_slope": theilslopes(yc, xc)[0]}


def within_dataset_rho(keys: list, x: np.ndarray, y: np.ndarray) -> dict:
    """{dataset: (rho, n pairs)} Spearman of y against x across pairs."""
    out = {}
    for ds in sorted({k[0] for k in keys}):
        idx = [i for i, k in enumerate(keys) if k[0] == ds]
        rho = spearmanr(x[idx], y[idx])[0] if len(idx) >= 3 else np.nan
        out[ds] = (rho, len(idx))
    return out


def main():
    cka = load_cka(CKA_FILE)
    n_cka_datasets = len({ds for ds, _ in cka})
    print(f"CKA: {len(cka)} (dataset, pair) values over {n_cka_datasets} datasets")

    figs = [plt.subplots(1, 2, figsize=(7.0, 2.5)) for _ in METRICS]
    per_dataset = {}  # (intervention, sae, metric) -> {dataset: (rho, n)}

    for col, (title, trained_dir, random_dir) in enumerate(INTERVENTIONS):
        for (sae, colour, marker, ls), sweep_dir in zip(SAES, (trained_dir, random_dir)):
            sweep, tally = load_sweep(sweep_dir, INTERVENED[title])
            keys = sorted(k for k in sweep if k in cka)
            x = np.array([cka[k] for k in keys])
            ds_names = np.array([k[0] for k in keys])
            print(f"\n{title} / {sae}: {len(keys)}/{len(sweep)} sweep results have CKA "
                  f"({len({k[0] for k in keys})} datasets, {len({k[1] for k in keys})} pairs)")
            print(f"  strong-win rows {tally['strong_win']}: {tally['intervened']} with at "
                  f"least one concept accepted, {tally['none_accepted']} searched but nothing "
                  f"accepted, {tally['agree']} skipped because the models agree (left out)")
            n = max(tally["thr_searched"], 1)
            print(f"  {GC_THRESHOLD:.0%} of the gap, {tally['thr_searched']} searched classification "
                  f"rows: {tally['thr_reached']} ({tally['thr_reached'] / n:.1%}) reach it within "
                  f"the recorded steps, {tally['thr_unrecorded']} ({tally['thr_unrecorded'] / n:.1%}) "
                  f"reach it after the record was cut off (count unknown, left out), "
                  f"{tally['thr_never']} ({tally['thr_never'] / n:.1%}) never reach it")
            all_keys, all_x, all_ds = keys, x, ds_names
            for row, (metric, ylabel, yscale, _, _, _) in enumerate(METRICS):
                y = np.array([sweep[k][metric] for k in all_keys])
                has = ~np.isnan(y)
                print(f"  {metric}: {int(has.sum())}/{len(y)} results have a qualifying row")
                keys = [k for k, h in zip(all_keys, has) if h]
                x, ds_names, y = all_x[has], all_ds[has], y[has]
                ax = figs[row][1][col]
                plot_ok = y > 0 if yscale == "log" else np.ones_like(y, dtype=bool)
                ax.scatter(x[plot_ok], y[plot_ok], s=5, marker=marker, color=colour,
                           alpha=0.35, linewidths=0.5, zorder=2)
                log = yscale == "log"
                grid = np.linspace(x.min(), x.max(), 50)
                fit = fit_line(x[plot_ok], np.log10(y[plot_ok]) if log else y[plot_ok],
                               ds_names[plot_ok], grid)
                line = fit["intercept"] + fit["slope"] * grid
                unlog = (lambda v: 10 ** v) if log else (lambda v: v)
                ax.fill_between(grid, unlog(fit["band"][0]), unlog(fit["band"][1]),
                                color=colour, alpha=0.18, linewidth=0, zorder=3)
                ax.plot(grid, unlog(line), ls, color=colour, lw=1.6, zorder=4)

                rho, pval = spearmanr(x, y)
                wd = within_dataset_rho(keys, x, y)
                per_dataset[(title, sae, metric)] = wd
                rhos = np.array([r for r, _ in wd.values() if not np.isnan(r)])
                n_neg = int((rhos < 0).sum())
                sign_p = binomtest(n_neg, len(rhos), 0.5).pvalue
                print(f"  {metric:16s} pooled rho = {rho:+.2f} (p = {pval:.1e}, n = {len(x)}); "
                      f"within-dataset rho: median {np.median(rhos):+.2f}, "
                      f"negative in {n_neg}/{len(rhos)} datasets (sign test p = {sign_p:.1e}); "
                      f"not drawn on log axis (y = 0): {int((~plot_ok).sum())}/{len(y)}")
                unit = "log10 y" if log else "y"
                ends = unlog(fit["intercept"] + fit["slope"] * np.array([0.0, 1.0]))
                print(f"  {'':16s} Theil-Sen fit ({unit} on CKA, n = {int(plot_ok.sum())}): "
                      f"slope {fit['slope']:+.3f} [95% {fit['slope_ci'][0]:+.3f}, "
                      f"{fit['slope_ci'][1]:+.3f}], within-dataset slope "
                      f"{fit['within_slope']:+.3f}; fitted y at CKA 0 -> 1: "
                      f"{ends[0]:.2f} -> {ends[1]:.2f}")

                ax.set_yscale(yscale)
                ax.set_ylabel(ylabel if col == 0 else "", fontsize=9)
                ax.tick_params(labelsize=8)
                ax.grid(True, which="major", ls=":", alpha=0.4)
                ax.text(0.03, 0.95, title[:2], transform=ax.transAxes, va="top", ha="left",
                        fontsize=10, fontweight="bold", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
                ax.set_xlabel("geometric similarity (CKA)", fontsize=9)
                if yscale == "linear":
                    ax.set_ylim(-0.05, 1.3)

    print("\nWithin-dataset Spearman rho(CKA, mean concepts used) across pairs")
    cols = [(t, s) for t, _, _ in INTERVENTIONS for s, *_ in SAES]
    print(f"{'dataset':42s}" + "".join(f"{t[3:]+'/'+s.split()[0]:>19s}" for t, s in cols))
    for ds in sorted({d for v in per_dataset.values() for d in v}):
        cells = []
        for t, s in cols:
            rho, n = per_dataset[(t, s, "mean_optimal_k")].get(ds, (np.nan, 0))
            cells.append(f"{rho:+.2f} (n={n:2d})".rjust(19))
        print(f"{ds:42s}" + "".join(cells))

    handles = [Line2D([0], [0], marker=m, color=c, linestyle=ls, markersize=4, lw=1.6,
                      label=lab.removesuffix(" SAE"))
               for lab, c, m, ls in SAES]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for (fig, axes), (_, _, yscale, legend_loc, paper_dir, name) in zip(figs, METRICS):
        if yscale == "log":
            # Both count panels start just below one concept (set once every
            # series is drawn, so the upper limit still fits all points).
            for ax in axes:
                ax.set_ylim(bottom=0.85)
        axes[0].legend(handles=handles, fontsize=7, loc=legend_loc, framealpha=0.8,
                       edgecolor="none", handlelength=2.2, borderpad=0.3, labelspacing=0.3)
        fig.tight_layout()
        for path in (OUT_DIR / name, paper_figure_path(paper_dir, name)):
            fig.savefig(path, bbox_inches="tight", dpi=300)
            print(f"Wrote {path}")
        fig.savefig((OUT_DIR / name).with_suffix(".png"), bbox_inches="tight", dpi=200)


if __name__ == "__main__":
    main()
