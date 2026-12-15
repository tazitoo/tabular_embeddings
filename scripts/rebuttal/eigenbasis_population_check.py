#!/usr/bin/env python3
"""Does the on/off-manifold split depend on WHICH POPULATION the eigenbasis is fit on?

`functional_decomposition.py` fits the recipient's active subspace E on ALL query
rows of a dataset (line: emb_cache[recipient][dataset], n=200), but measures gap
closure on the STRONG-WINS population. If E were fit on the strong-wins rows
instead, would the split move?

This compares, per (pair, dataset) cell, the basis fit on all rows (E_all) against
the basis fit on the strong-wins rows (E_sw), and reports the effect where it
actually matters -- on the deployed deltas:

  on_frac   = ||E E^T d||^2 / ||d||^2   (the delta's on-manifold ENERGY share)
  cos_on    = cos(E_all E_all^T d, E_sw E_sw^T d)

on_frac is what drives rel_on/rel_off, so a small |on_frac_all - on_frac_sw| means
the reported split is insensitive to the population choice. cos_on says whether the
on-manifold component points the same way, not just that it has the same length.

Also reports rank headroom: a covariance fit on n rows has rank <= n-1, so if
k_e approaches that ceiling the basis is being read out of the noise-dominated
tail of the sample spectrum rather than out of real structure.

Usage:
    python -m scripts.rebuttal.eigenbasis_population_check
    python -m scripts.rebuttal.eigenbasis_population_check --var-threshold 0.90
"""
import argparse
import glob
import os

import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.intervene_lib import load_test_embeddings
from scripts.matching.utils import load_norm_stats as load_norm_stats_matching
from scripts.rebuttal.subspace_analysis import _eig_cov, _k_for_variance

FWD_DIR = PROJECT_ROOT / "output" / "rebuttal" / "forward_deltas"


def _basis(X, var_threshold):
    """Top-k_e eigenvector basis capturing var_threshold of X's variance."""
    _, lam, V = _eig_cov(X, center=True)
    ke = max(1, min(_k_for_variance(lam, var_threshold), V.shape[1]))
    return V[:, :ke], ke


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--var-threshold", type=float, default=0.99)
    args = ap.parse_args()

    emb_cache, norm_cache, out = {}, {}, {}
    for pair_dir in sorted(glob.glob(str(FWD_DIR / "*"))):
        for npz_path in sorted(glob.glob(os.path.join(pair_dir, "*.npz"))):
            dataset = os.path.basename(npz_path)[:-4]
            z = np.load(npz_path, allow_pickle=True)
            if "deployed_delta" not in z.files:
                continue
            recipient = str(z["weak_model"])
            dd = np.asarray(z["deployed_delta"], dtype=np.float64)
            sw = np.asarray(z["strong_wins"]).astype(bool)
            rows = np.where(np.linalg.norm(dd, axis=1) > 1e-12)[0]
            if len(rows) < 5 or sw.sum() < 5:
                continue

            if recipient not in emb_cache:
                emb_cache[recipient] = load_test_embeddings(recipient)
                norm_cache[recipient] = load_norm_stats_matching(recipient)
            Xn = np.asarray(emb_cache[recipient][dataset], dtype=np.float64)
            mean, std = norm_cache[recipient][dataset]
            Xraw = Xn * np.asarray(std) + np.asarray(mean)

            E_all, ke_all = _basis(Xraw, args.var_threshold)
            E_sw, ke_sw = _basis(Xraw[sw], args.var_threshold)

            D = dd[rows]                                   # (n_delta, d)
            nrm = (D ** 2).sum(1)
            on_a = E_all @ (E_all.T @ D.T)                 # (d, n_delta)
            on_s = E_sw @ (E_sw.T @ D.T)
            fa = (on_a ** 2).sum(0) / nrm
            fs = (on_s ** 2).sum(0) / nrm
            denom = np.linalg.norm(on_a, axis=0) * np.linalg.norm(on_s, axis=0)
            cos = (on_a * on_s).sum(0) / np.maximum(denom, 1e-30)

            out.setdefault(recipient, []).append(
                (int(sw.sum()), Xraw.shape[1], ke_all, ke_sw,
                 float(fa.mean()), float(fs.mean()), float(np.median(cos))))

    print(f"Eigenbasis population check @ {args.var_threshold:.0%} variance")
    print("  E_all = fit on all query rows (what functional_decomposition.py does)")
    print("  E_sw  = fit on the strong-wins rows (the population gc is measured on)\n")
    print(f"{'recipient':<12}{'cells':>6}{'n_sw med':>10}{'dim':>6}{'ke_all':>8}"
          f"{'ke_sw':>7}{'on_frac_all':>13}{'on_frac_sw':>12}{'cos_on med':>12}")
    for k, v in sorted(out.items()):
        a = np.array(v, dtype=float)
        print(f"{k:<12}{len(v):>6}{np.median(a[:,0]):>10.0f}{a[0,1]:>6.0f}"
              f"{np.median(a[:,2]):>8.0f}{np.median(a[:,3]):>7.0f}"
              f"{a[:,4].mean():>13.3f}{a[:,5].mean():>12.3f}{np.median(a[:,6]):>12.3f}")

    a = np.concatenate([np.array(v, dtype=float) for v in out.values()])
    print(f"\n{'POOLED':<12}{len(a):>6}{np.median(a[:,0]):>10.0f}{'':>6}"
          f"{np.median(a[:,2]):>8.0f}{np.median(a[:,3]):>7.0f}"
          f"{a[:,4].mean():>13.3f}{a[:,5].mean():>12.3f}{np.median(a[:,6]):>12.3f}")
    print(f"\nmean |on_frac_all - on_frac_sw| = {np.abs(a[:,4]-a[:,5]).mean():.3f}"
          f"   (max {np.abs(a[:,4]-a[:,5]).max():.3f})")
    print(f"cells where ke_all exceeds the strong-wins rank ceiling (n_sw-1): "
          f"{int((a[:,2] > a[:,0]-1).sum())}/{len(a)}")


if __name__ == "__main__":
    main()
