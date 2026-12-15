#!/usr/bin/env python3
"""REBUTTAL validity check: does the functional decomposition's gc_full reproduce
the transfer sweep's OWN reported gap-closure?

If re-injecting the full deployed delta (what functional_decomposition does to get
gc_full) does NOT reproduce the sweep's stored `gap_closed`, then the on/off-manifold
split is decomposing something other than the reported effect, and the R2 answer is
built on sand. This is the check ofnL (and we) care about, especially on the RANDOM
arm where gc_full must reconcile with the paper's gcR.

Two comparisons, per row, over strong-wins rows (nonzero delta):
  (A) DEFINITION match: our _gc(preds_weak, preds_intervened, preds_strong, y) from
      the sweep's STORED preds_intervened vs the sweep's stored `gap_closed`. Tests
      that functional_decomposition._gc computes the same quantity the sweep reports.
  (B) RE-INJECTION match: functional's gc_full_rows (from actually re-running the
      recipient with the full delta) vs the sweep's `gap_closed`. Tests that the
      re-injection reproduces the deployed effect.

Aggregates per recipient and overall; prints mean gc_full vs mean sweep gap_closed
so the reconciliation with the headline gc/gcR is explicit.

Usage:
    python -m scripts.rebuttal.validate_gc_reproduction              # both arms
    python -m scripts.rebuttal.validate_gc_reproduction --arm random
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.rebuttal.functional_decomposition import _gc

ARMS = {
    "trained": ("output/rebuttal/forward_deltas", "output/rebuttal/functional_decomposition"),
    "random":  ("output/rebuttal/forward_deltas_random", "output/rebuttal/functional_decomposition_random"),
}


def _sweep_gc_from_preds(d, rows):
    """Recompute gc with functional's _gc from the sweep's STORED preds (definition check)."""
    pw, pi, ps = d["preds_weak"], d["preds_intervened"], d["preds_strong"]
    y = np.asarray(d["y_query"])
    y = y.astype(int) if pw.ndim == 2 else y
    return np.array([_gc(pw[r], pi[r], ps[r], int(y[r])) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS) + ["both"], default="both")
    args = ap.parse_args()
    arms = list(ARMS) if args.arm == "both" else [args.arm]

    for arm in arms:
        dd_dir, fn_dir = (PROJECT_ROOT / p for p in ARMS[arm])
        if not fn_dir.exists():
            print(f"\n[{arm}] no functional dir yet ({fn_dir})"); continue
        per = defaultdict(lambda: {"reinj": [], "sweep": [], "defn_ours": [], "defn_sweep": []})
        n_ds = 0
        for jf in sorted(glob.glob(f"{fn_dir}/*.json")):
            pair = os.path.basename(jf)[:-5]
            for rec in json.load(open(jf)):
                ds, recip = rec["dataset"], rec["recipient"]
                npz = dd_dir / pair / f"{ds}.npz"
                if not npz.exists():
                    continue
                d = np.load(npz, allow_pickle=True)
                gap = np.asarray(d["gap_closed"], float)
                ridx = np.asarray(rec["row_idx"], int)
                keep = ridx < len(gap)
                ridx, gcf = ridx[keep], np.asarray(rec["gc_full_rows"], float)[keep]
                b = per[recip]
                b["reinj"].extend(gcf.tolist())                 # (B) functional re-injection
                b["sweep"].extend(gap[ridx].tolist())           # sweep's reported gc
                b["defn_ours"].extend(_sweep_gc_from_preds(d, ridx).tolist())  # (A) our _gc on stored preds
                b["defn_sweep"].extend(gap[ridx].tolist())
                n_ds += 1

        print(f"\n{'='*94}\n[{arm}] gc reproduction — {n_ds} (pair,dataset) units\n{'='*94}")
        print(f"  {'recipient':11}{'N':>7}"
              f"{'reinj_gc_full':>14}{'sweep_gc':>11}{'|Δ|reinj':>10}"
              f"{'defn_ours':>11}{'defn_sweep':>12}{'|Δ|defn':>9}{'corr':>7}")
        allb = {"reinj": [], "sweep": [], "defn_ours": [], "defn_sweep": []}
        for recip in sorted(per):
            b = per[recip]
            for k in allb:
                allb[k].extend(b[k])
            re, sw = np.array(b["reinj"]), np.array(b["sweep"])
            do, ds_ = np.array(b["defn_ours"]), np.array(b["defn_sweep"])
            corr = np.corrcoef(re, sw)[0, 1] if len(re) > 2 else float("nan")
            print(f"  {recip:11}{len(re):>7}{re.mean():>14.3f}{sw.mean():>11.3f}"
                  f"{np.abs(re-sw).mean():>10.3f}{do.mean():>11.3f}{ds_.mean():>12.3f}"
                  f"{np.abs(do-ds_).mean():>9.3f}{corr:>7.2f}")
        re, sw = np.array(allb["reinj"]), np.array(allb["sweep"])
        do, ds_ = np.array(allb["defn_ours"]), np.array(allb["defn_sweep"])
        corr = np.corrcoef(re, sw)[0, 1] if len(re) > 2 else float("nan")
        print(f"  {'OVERALL':11}{len(re):>7}{re.mean():>14.3f}{sw.mean():>11.3f}"
              f"{np.abs(re-sw).mean():>10.3f}{do.mean():>11.3f}{ds_.mean():>12.3f}"
              f"{np.abs(do-ds_).mean():>9.3f}{corr:>7.2f}")
        print(f"\n  (A) defn_ours vs defn_sweep: does functional._gc == the sweep's gap_closed formula?")
        print(f"  (B) reinj_gc_full vs sweep_gc: does re-injecting the full delta reproduce the deployed effect?")

        # (C) POPULATION reconciliation: functional runs only on nonzero-delta rows;
        # the headline gc/gcR is over ALL strong-wins rows (incl. zero-delta = gap 0).
        # Show both, per-row and per-(pair,dataset)-unit, over EVERY delta npz.
        allsw_rows, nz_rows, u_allsw, u_nz = [], [], [], []
        for npz in sorted(glob.glob(f"{dd_dir}/*/*.npz")):
            d = np.load(npz, allow_pickle=True)
            if "gap_closed" not in d.files:
                continue
            sw = np.asarray(d["strong_wins"], bool)
            gap = np.asarray(d["gap_closed"], float)
            dd = np.asarray(d["deployed_delta"], float)
            nz = np.linalg.norm(dd, axis=1) > 1e-12
            a = gap[sw]                       # all strong-wins rows
            z = gap[sw & nz]                  # strong-wins rows with a deployed delta
            if len(a):
                allsw_rows.extend(a.tolist()); u_allsw.append(a.mean())
            if len(z):
                nz_rows.extend(z.tolist()); u_nz.append(z.mean())
        ar, zr = np.array(allsw_rows), np.array(nz_rows)
        print(f"\n  (C) POPULATION reconciliation (sweep gap_closed, all {len(u_allsw)} units):")
        print(f"      all strong-wins rows      : row-mean={ar.mean():.3f} (N={len(ar)}), unit-mean={np.mean(u_allsw):.3f}")
        print(f"      nonzero-delta rows (P2)   : row-mean={zr.mean():.3f} (N={len(zr)}), unit-mean={np.mean(u_nz):.3f}")
        print(f"      -> functional gc_full lives on the nonzero-delta population; the headline")
        print(f"         gc/gcR is the all-strong-wins number. Name P2 accordingly.")


if __name__ == "__main__":
    main()
