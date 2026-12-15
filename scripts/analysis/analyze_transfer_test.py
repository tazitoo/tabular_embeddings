"""Analyze the 4-condition transfer test to answer: does map-family direction
quality (R²) translate to downstream trained-vs-random gap_closed separation?

Reads mean_gap_closed from
  output/transfer_test_{variant}_{sae}/{pair}/*.npz
for variant in {global, pqcv_k10}, sae in {trained, random}.

For each (pair, variant) computes Δ = gc_trained − gc_random, then compares
global vs pqcv_k10 on the Δ distribution. Whichever has the bigger trained
− random gap wins as the paper's recommended map family.

Run: python -m scripts.analysis.analyze_transfer_test
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

ROOTS = {
    ("global", "trained"):   PROJECT_ROOT / "output" / "transfer_test_global_trained",
    ("global", "random"):    PROJECT_ROOT / "output" / "transfer_test_global_random",
    ("pqcv_k10", "trained"): PROJECT_ROOT / "output" / "transfer_test_pqcv_k10_trained",
    ("pqcv_k10", "random"):  PROJECT_ROOT / "output" / "transfer_test_pqcv_k10_random",
}


def load_condition(root: Path) -> dict:
    """Return {pair_name: {dataset: mean_gc}} for all npz files under root."""
    out: dict = {}
    if not root.exists():
        return out
    for pair_dir in sorted(root.iterdir()):
        if not pair_dir.is_dir():
            continue
        pair_data: dict = {}
        for f in sorted(pair_dir.glob("*.npz")):
            try:
                d = np.load(f, allow_pickle=True)
                if "mean_gap_closed" in d.files and int(d.get("n_strong_wins", 0)) > 0:
                    pair_data[f.stem] = float(d["mean_gap_closed"])
            except Exception:
                pass
        if pair_data:
            out[pair_dir.name] = pair_data
    return out


def pair_mean_gc(pair_data: dict) -> tuple[float, int]:
    """Return (mean gc across datasets, n_datasets)."""
    if not pair_data:
        return float("nan"), 0
    v = np.array(list(pair_data.values()))
    return float(v.mean()), len(v)


def main():
    conditions = {k: load_condition(r) for k, r in ROOTS.items()}

    # Coverage check
    print("Coverage (pairs × datasets per condition):")
    for (variant, sae), data in conditions.items():
        total = sum(len(d) for d in data.values())
        print(f"  {variant:<10} {sae:<8}: {len(data):>2} pairs, {total:>3} datasets")
    print()

    # Per-pair table
    all_pairs = sorted(set().union(*[d.keys() for d in conditions.values()]))
    print(f"{'pair':<24} {'Gt':>6} {'Gr':>6} {'Pt':>6} {'Pr':>6} "
          f"{'Δ_G':>7} {'Δ_P':>7} {'Δdiff':>7}")
    print("-" * 78)

    rows = []
    for pair in all_pairs:
        gt = pair_mean_gc(conditions[("global", "trained")].get(pair, {}))[0]
        gr = pair_mean_gc(conditions[("global", "random")].get(pair, {}))[0]
        pt = pair_mean_gc(conditions[("pqcv_k10", "trained")].get(pair, {}))[0]
        pr = pair_mean_gc(conditions[("pqcv_k10", "random")].get(pair, {}))[0]
        delta_g = gt - gr
        delta_p = pt - pr
        delta_diff = delta_p - delta_g
        rows.append((pair, gt, gr, pt, pr, delta_g, delta_p, delta_diff))
        fmt = lambda x: f"{x:>+6.3f}" if np.isfinite(x) else "   n/a"
        flag = ""
        if np.isfinite(delta_diff):
            flag = " ✓pqcv" if delta_diff > 0 else " ✓glob"
        print(f"{pair:<24} {fmt(gt)} {fmt(gr)} {fmt(pt)} {fmt(pr)} "
              f"{fmt(delta_g)} {fmt(delta_p)} {fmt(delta_diff)}{flag}")

    # Aggregate
    valid = [r for r in rows if all(np.isfinite(v) for v in r[1:])]
    if not valid:
        print("\nNo complete pairs — aggregate skipped.")
        return

    gt_all = np.array([r[1] for r in valid])
    gr_all = np.array([r[2] for r in valid])
    pt_all = np.array([r[3] for r in valid])
    pr_all = np.array([r[4] for r in valid])
    dg_all = np.array([r[5] for r in valid])
    dp_all = np.array([r[6] for r in valid])

    print()
    print(f"Aggregate across {len(valid)} pairs:")
    print(f"  global    trained mean gc = {gt_all.mean():+.4f}")
    print(f"  global    random  mean gc = {gr_all.mean():+.4f}")
    print(f"  global    Δ (t−r)         = {dg_all.mean():+.4f}   "
          f"median={np.median(dg_all):+.4f}   "
          f"min={dg_all.min():+.4f}   max={dg_all.max():+.4f}")
    print()
    print(f"  pqcv_k10  trained mean gc = {pt_all.mean():+.4f}")
    print(f"  pqcv_k10  random  mean gc = {pr_all.mean():+.4f}")
    print(f"  pqcv_k10  Δ (t−r)         = {dp_all.mean():+.4f}   "
          f"median={np.median(dp_all):+.4f}   "
          f"min={dp_all.min():+.4f}   max={dp_all.max():+.4f}")
    print()

    diff = dp_all - dg_all
    print(f"  Δ_pqcv − Δ_global         = {diff.mean():+.4f}   "
          f"median={np.median(diff):+.4f}")
    wins_pqcv = int((diff > 0).sum())
    print(f"  Per-pair: pqcv wins {wins_pqcv}/{len(valid)} pairs on trained-random gap")

    print()
    if diff.mean() > 0.005:
        print("→ pqcv_k10 has a MEANINGFULLY LARGER trained−random gap than global.")
    elif diff.mean() < -0.005:
        print("→ global has a MEANINGFULLY LARGER trained−random gap than pqcv_k10.")
    else:
        print("→ global and pqcv_k10 are EFFECTIVELY TIED on trained−random gap "
              "(|Δdiff| < 0.005).")


if __name__ == "__main__":
    main()
