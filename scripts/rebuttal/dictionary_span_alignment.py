#!/usr/bin/env python3
"""REBUTTAL (ofnL Q2): measure transfer-delta orthogonality against the
recipient's DICTIONARY-BASES subspace, not the row-specific hidden state.

ofnL asks whether the reported orthogonality holds against "the entire hidden
subspace spanned by the dictionary bases of the weaker model." The submission
measured cos(Δ, x) per row (transfer_direction.py) — orthogonality to the
row-specific hidden state. This computes the complementary quantity: the fraction
of each deployed delta's energy that lies WITHIN the span of the recipient SAE's
decoder atoms (the dictionary), vs orthogonal to it.

Key check first: is the dictionary span even a proper subspace (rank < d)? The
SAE is over-complete (N atoms > d dims). If the atoms are full-rank they span all
of R^d and "orthogonal to the dictionary" is vacuous (in-span ≡ 1). If archetypal
(convex combos of few data centroids) the span is low-rank and the question is
meaningful — and should coincide with the active variance subspace.

Space: decoder atoms live in per-dataset-normalized embedding space; the deployed
delta is raw, so we normalize dd_norm = dd / ds_std before projecting.

Usage:
    python -m scripts.rebuttal.dictionary_span_alignment
"""
import glob
import os
from collections import defaultdict

import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.intervene_lib import load_sae
from scripts.intervention.transfer_virtual_nodes import extract_decoder_atoms
from scripts.matching.utils import load_norm_stats as load_norm_stats_matching

FWD = PROJECT_ROOT / "output/rebuttal/forward_deltas"


def basis_and_rank(atoms, tol=1e-6):
    """Orthonormal basis (r,d) of the row-space of `atoms` (N,d) + numerical rank
    + participation-ratio effective rank."""
    # center? no — dictionary span is about directions, use raw atom rows.
    U, s, Vt = np.linalg.svd(atoms, full_matrices=False)
    r = int((s > tol * s.max()).sum())
    eff = float((s.sum() ** 2) / ((s ** 2).sum() + 1e-12))
    return Vt[:r], r, eff


def main():
    sae_cache, basis_cache, norm_cache = {}, {}, {}
    per = defaultdict(lambda: {"inspan": [], "d": None, "rank": None, "eff": None})

    for pd in sorted(FWD.glob("*_vs_*")):
        for npz in sorted(pd.glob("*.npz")):
            d = np.load(npz, allow_pickle=True)
            if "deployed_delta" not in d.files:
                continue
            recip = str(d["weak_model"])
            ds = npz.stem
            dd = np.asarray(d["deployed_delta"], np.float64)
            rows = np.where(np.linalg.norm(dd, axis=1) > 1e-12)[0]
            if len(rows) < 5:
                continue
            if recip not in basis_cache:
                sae, _ = load_sae(recip, device="cpu"); sae.eval()
                A = extract_decoder_atoms(sae).numpy().astype(np.float64)
                B, r, eff = basis_and_rank(A)
                basis_cache[recip] = B
                norm_cache[recip] = load_norm_stats_matching(recip)
                per[recip]["d"] = A.shape[1]; per[recip]["rank"] = r; per[recip]["eff"] = eff
            if ds not in norm_cache[recip]:
                continue
            _, std = norm_cache[recip][ds]
            B = basis_cache[recip]
            dn = dd[rows] / (np.asarray(std) + 1e-12)          # normalized-space delta
            num = ((dn @ B.T) ** 2).sum(1)
            den = (dn ** 2).sum(1) + 1e-12
            per[recip]["inspan"].extend((num / den).tolist())

    print(f"\nDeployed-delta energy WITHIN the recipient dictionary-bases span")
    print(f"{'recipient':11}{'d':>5}{'dict_rank':>10}{'rank/d':>8}{'effRank':>9}"
          f"{'in-span frac':>14}{'n_rows':>8}")
    for r in sorted(per):
        x = per[r]
        ins = np.asarray(x["inspan"])
        print(f"  {r:9}{x['d']:>5}{x['rank']:>10}{x['rank']/x['d']:>8.2f}{x['eff']:>9.1f}"
              f"{ins.mean():>13.3f}{'':1}{len(ins):>8}")
    print("\n  in-span ~1.0 with rank≈d  => dictionary is full-rank; 'orthogonal to the")
    print("  dictionary span' is vacuous, and the row-specific/variance-subspace measures apply.")
    print("  in-span < 1 with rank<<d  => low-rank archetypal dictionary; meaningful split.")


if __name__ == "__main__":
    main()
