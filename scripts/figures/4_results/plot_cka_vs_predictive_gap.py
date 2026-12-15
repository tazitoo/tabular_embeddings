#!/usr/bin/env python3
"""Is the CKA-vs-concepts trend explained by how far apart the models predict?

One point per (model pair, dataset), classification datasets with a CKA value.
Two measures of predictive difference, both read from the sweep files:
  delta AUC      AUC of the strong model minus AUC of the weak model on the
                 query rows (the difference that decides which model is strong)
  log-loss diff  mean over the rows where the strong model wins (lower log
                 loss on the row, whether or not a concept was accepted) of
                 the weak model's loss minus the strong model's loss

Panels, all against CKA: a) delta AUC, b) log-loss diff, c) mean concepts
used in ablation, d) mean concepts used in transfer (trained SAE; mean over
rows where at least one concept was accepted). Both gap measures are right-skewed,
so they are drawn on log axes and enter the regressions as log10; points with
tied AUC (difference below AUC_TIE) cannot be logged and are counted and
left out.

Printed: for each intervention and SAE, the slope of log10(mean concepts used)
on CKA alone, then with each predictive-difference measure added as a second
regressor. Every variable has its dataset mean removed first; intervals are
the 95% range over resamples of whole datasets.

Usage:
    python -m scripts.figures.4_results.plot_cka_vs_predictive_gap
"""
from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from scripts._project_root import PROJECT_ROOT

per_dataset = import_module("scripts.figures.4_results.plot_cka_vs_concepts_per_dataset")

OUT_DIR = PROJECT_ROOT / "output" / "figures"
OUT_NAME = "cka_vs_predictive_gap.pdf"
COLOUR = "#0072B2"
N_BOOT = 2000
SEED = 0
# AUC differences at floating-point rounding level are ties.
AUC_TIE = 1e-12


def load_gaps(sweep_dir: Path) -> dict:
    """{(dataset, sorted pair): {delta_auc, row_gap, k}} for AUC-scored files.

    row_gap is the mean log-loss difference over strong-win rows; k is the
    mean concept count over rows where at least one concept was accepted;
    files with no such row, or scored by a metric other than AUC, are skipped
    and counted in the returned tally.
    """
    out, tally = {}, {"files": 0, "not_auc": 0, "no_intervened_row": 0}
    for f in sorted(sweep_dir.glob("*/*.npz")):
        z = np.load(f, allow_pickle=True)
        tally["files"] += 1
        if str(z["metric_name"]) != "auc":
            tally["not_auc"] += 1
            continue
        wins = np.asarray(z["strong_wins"], dtype=bool)
        used = wins & (np.asarray(z["optimal_k"]) > 0)
        if not used.any():
            tally["no_intervened_row"] += 1
            continue
        gap = (np.asarray(z["baseline_loss_weak"], dtype=float)
               - np.asarray(z["baseline_loss_strong"], dtype=float))[wins]
        pair = tuple(sorted(f.parent.name.split("_vs_")))
        out[(f.stem, pair)] = {
            "delta_auc": float(z["metric_strong"]) - float(z["metric_weak"]),
            "row_gap": float(gap.mean()),
            "k": float(np.asarray(z["optimal_k"])[used].mean()),
            "k_median": float(np.median(np.asarray(z["optimal_k"])[used])),
        }
    return out, tally


def demean(v: np.ndarray, members: list) -> np.ndarray:
    out = v.astype(float).copy()
    for m in members:
        out[m] -= v[m].mean()
    return out


def cka_slope(y: np.ndarray, regressors: list, datasets: np.ndarray) -> tuple:
    """Coefficient on the first regressor (CKA) and its dataset-bootstrap 95% range."""
    names = np.unique(datasets)
    members = [np.flatnonzero(datasets == d) for d in names]
    yc = demean(y, members)
    X = np.column_stack([demean(r, members) for r in regressors])
    coef = np.linalg.lstsq(X, yc, rcond=None)[0]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([members[i] for i in rng.integers(len(names), size=len(names))])
        boot.append(np.linalg.lstsq(X[idx], yc[idx], rcond=None)[0][0])
    return coef, np.percentile(boot, [2.5, 97.5])


def main():
    cka = per_dataset.load_cka(per_dataset.CKA_FILE)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9))
    n_drawn = 0

    for title, trained_dir, random_dir in per_dataset.INTERVENTIONS:
        for sae, sweep_dir in (("trained SAE", trained_dir), ("random SAE", random_dir)):
            gaps, tally = load_gaps(sweep_dir)
            with_cka = [k for k in gaps if k in cka]
            keys = sorted(k for k in with_cka if gaps[k]["delta_auc"] > AUC_TIE)
            n_zero_auc = len(with_cka) - len(keys)
            ds = np.array([k[0] for k in keys])
            x = np.array([cka[k] for k in keys])
            dauc = np.log10([gaps[k]["delta_auc"] for k in keys])
            rgap = np.log10([gaps[k]["row_gap"] for k in keys])
            logk = np.log10([gaps[k]["k"] for k in keys])
            print(f"\n{title} / {sae}: {len(keys)} points with CKA and untied AUC "
                  f"({n_zero_auc} AUC ties left out) "
                  f"(of {tally['files']} files: {tally['not_auc']} not AUC-scored, "
                  f"{tally['no_intervened_row']} with no intervened row)")
            print(f"  Spearman rho: CKA vs delta AUC {spearmanr(x, dauc)[0]:+.2f}, "
                  f"CKA vs log-loss diff {spearmanr(x, rgap)[0]:+.2f}, "
                  f"delta AUC vs log-loss diff {spearmanr(dauc, rgap)[0]:+.2f}, "
                  f"K vs delta AUC {spearmanr(dauc, logk)[0]:+.2f}, "
                  f"K vs log-loss diff {spearmanr(rgap, logk)[0]:+.2f}")
            models = [("CKA only", [x]),
                      ("CKA + delta AUC", [x, dauc]),
                      ("CKA + log-loss diff", [x, rgap]),
                      ("CKA + delta AUC + log-loss diff", [x, dauc, rgap])]
            for name, regs in models:
                coef, ci = cka_slope(logk, regs, ds)
                rest = ", ".join(f"{c:+.3f}" for c in coef[1:])
                print(f"  {name:32s} CKA slope {coef[0]:+.3f} [95% {ci[0]:+.3f}, {ci[1]:+.3f}]"
                      + (f"; other coefficients {rest}" if rest else ""))

            kmed = np.array([gaps[k]["k_median"] for k in keys])
            for name, kv in (("mean", logk), ("median", kmed)):
                wd = per_dataset.within_dataset_rho(keys, x, kv)
                rhos = np.array([r for r, _ in wd.values() if not np.isnan(r)])
                print(f"  Spearman rho, CKA vs {name} concepts used: pooled "
                      f"{spearmanr(x, kv)[0]:+.2f} (n = {len(x)}); within-dataset median "
                      f"{np.median(rhos):+.2f}, negative in {int((rhos < 0).sum())}/{len(rhos)}"
                      f"; distinct values {len(np.unique(kv))}")

            if sae != "trained SAE":
                continue
            # (y values, y label); the two predictive-difference panels are
            # drawn once, from the ablation files (identical in transfer files).
            panels = [(10 ** logk, f"mean concepts used, {title[3:]}")]
            if title.startswith("a)"):
                panels = [(10 ** dauc, r"$\Delta$AUC (strong $-$ weak)"),
                          (10 ** rgap, "log-loss diff, winning rows")] + panels
            for py, yl in panels:
                ax = axes[n_drawn]
                ax.scatter(x, py, s=9, color=COLOUR, alpha=0.4, linewidths=0)
                ax.set_yscale("log")
                ax.set_xlabel("linear CKA on the dataset", fontsize=9)
                ax.set_ylabel(yl, fontsize=9)
                ax.tick_params(labelsize=8)
                ax.grid(True, ls=":", alpha=0.4)
                ax.set_title(f"{'abcd'[n_drawn]})  Spearman $\\rho$ = {spearmanr(x, py)[0]:+.2f}",
                             loc="left", fontsize=9, fontweight="bold")
                n_drawn += 1

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / OUT_NAME, bbox_inches="tight", dpi=300)
    fig.savefig((OUT_DIR / OUT_NAME).with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"\nWrote {OUT_DIR / OUT_NAME}")


if __name__ == "__main__":
    main()
