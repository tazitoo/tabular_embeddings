"""Subspace-conditioned R^2 diagnostic for the cross-model concept map.

Why this exists
---------------
The transfer concept map (``transfer_sweep_v2``) fits a ridge map M from a
source model's SAE decoder atoms to a target model's atoms. Its global,
full-target-space CV R^2 is low enough that reviewers will be skeptical.

The thesis this script tests: the map is *accurate where it is used*. Transfer
only ever pushes the map's output along the directions of the *unmatched*
source features (the "transfer footprint"). Most of the target embedding's
variance is model-private (intrinsic-dim finding: ~7/192, ~17/512) and is
unpredictable by construction, dragging the full-space R^2 down. Restricting
R^2 to the footprint subspace is a legitimate (non-circular) re-scoring iff the
subspace is defined by *what transfer injects*, not by *where the map does
well* -- which is exactly how the footprint is built here.

A higher conditioned R^2 is only meaningful relative to controls, so every
pair is scored three ways at matched subspace rank r:

  * trained          -- real SAE atoms, footprint = span(M . unmatched atoms).
  * random_subspace   -- conditioning subspace replaced by a random orthonormal
                          r-subspace of the target space. Tests "is *any*
                          low-rank subspace this predictable" (the circularity
                          objection).
  * untrained_sae     -- the entire landmark + map + footprint pipeline rerun
                          with decoder atoms replaced by random vectors matched
                          to the trained per-atom norm distribution. Tests "is
                          *learned* concept geometry special vs an untrained
                          extractor".

The deliverable is R^2 as a function of r (a scalar swept over rank, so the
single operative number -- conditioned R^2 at the footprint's effective rank --
is defensible against "why that r" and "low r trivially inflates R^2"). All
three are reported on one identical 5-fold CV protocol that also reproduces the
full-space global R^2, so every number is apples-to-apples.

Granularity: the map and its inputs (global SAE atoms, pair-keyed MNN matching)
are per *directed model pair*, NOT per dataset -- so this is a ~30-cell sweep,
not pairs x datasets. Plotting is intentionally NOT done here; emit JSON and
build figures via a scripts/figures/ script per project convention.

Run (no args = canonical full in-scope sweep):
    python -m scripts.analysis.transfer_subspace_r2
"""

import argparse
import json
import logging
from itertools import permutations
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.intervene_lib import load_sae
from scripts.intervention.transfer_sweep_v2 import (
    get_matched_pairs,
    get_unmatched_features,
)
from scripts.intervention.transfer_virtual_nodes import (
    extract_decoder_atoms,
    filter_landmarks,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "output" / "transfer_subspace_r2"
# HyperFast / Tabula-8B are excluded from the main sweep (separate experiments,
# see ablation_model_scope): they are not a fair part of the geometry claim.
IN_SCOPE_MODELS = ["tabpfn", "tabicl", "tabicl_v2", "mitra", "tabdpt", "carte"]

ALPHA = 1.0          # matches transfer_sweep_v2 fit_concept_map / Ridge alpha
N_FOLDS = 5          # matches fit_concept_map's cross_val_score cv
MIN_COSINE = 0.0     # matches transfer_sweep_v2 default landmark filter
ENERGY_FRAC = 0.95   # effective-rank threshold for the footprint subspace
SEED = 0


def _ortho_basis(mat: np.ndarray, k: int) -> np.ndarray:
    """Top-k right-singular (orthonormal, target-space) basis of ``mat``,
    columns ordered by singular value. ``mat`` is (n_dirs, d_target)."""
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    k = min(k, vt.shape[0])
    return vt[:k].T, s  # (d_target, k), singular values


def _effective_rank(s: np.ndarray, frac: float) -> int:
    """Smallest #components capturing ``frac`` of squared-singular energy."""
    energy = np.cumsum(s ** 2)
    if energy[-1] <= 0:
        return 1
    return int(np.searchsorted(energy / energy[-1], frac) + 1)


def _cv_subspace_r2(src, tgt, basis_by_r):
    """5-fold CV R^2 of the ridge map, scored after projecting both prediction
    and truth onto a conditioning basis. ``basis_by_r`` maps r -> (d_target, r)
    orthonormal basis. Returns {r: mean_cv_r2}. The same fold structure scores
    every r and every control, so all numbers are directly comparable.
    """
    kf = KFold(n_splits=min(N_FOLDS, len(src)), shuffle=True, random_state=SEED)
    per_r = {r: [] for r in basis_by_r}
    for tr, te in kf.split(src):
        reg = Ridge(alpha=ALPHA, fit_intercept=False)
        reg.fit(src[tr], tgt[tr])
        pred, true = reg.predict(src[te]), tgt[te]
        for r, basis in basis_by_r.items():
            # uniform_average over the r projected coords == sklearn's r2
            # scorer default, matching fit_concept_map's global number.
            per_r[r].append(
                r2_score(true @ basis, pred @ basis,
                         multioutput="uniform_average")
            )
    return {r: float(np.mean(v)) for r, v in per_r.items()}


def _random_atoms(ref: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random decoder atoms matched to ``ref``'s per-atom norm distribution
    (an untrained-extractor stand-in that is robust across SAE variants)."""
    g = rng.standard_normal(size=ref.shape)
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return g * np.linalg.norm(ref, axis=1, keepdims=True)


def _r_grid(r_max: int) -> list:
    """Rank grid: dense at low r (where the action is), sparse after."""
    grid = list(range(1, min(16, r_max) + 1))
    grid += list(range(20, r_max + 1, 8))
    if r_max not in grid:
        grid.append(r_max)
    return sorted(set(g for g in grid if 1 <= g <= r_max))


def analyse_pair(source: str, target: str, atoms_cache: dict,
                 matching_file) -> dict | None:
    """Trained + two null R^2(r) curves for one directed pair, or None if the
    pair has no usable matched/unmatched concepts."""
    m_pairs = get_matched_pairs(source, target, matching_file=matching_file)
    unmatched = get_unmatched_features(source, target,
                                       matching_file=matching_file)
    if len(m_pairs) < 2 * N_FOLDS or not unmatched:
        logger.info(f"  SKIP {source}->{target} "
                    f"({len(m_pairs)} matched, {len(unmatched)} unmatched)")
        return None

    a_src, a_tgt = atoms_cache[source], atoms_cache[target]
    d_target = a_tgt.shape[1]
    rng = np.random.default_rng(SEED)
    untr_src = _random_atoms(a_src, rng)
    untr_tgt = _random_atoms(a_tgt, rng)

    def footprint_curve(asrc, atgt, label):
        s_idx = [s for s, _ in m_pairs]
        t_idx = [t for _, t in m_pairs]
        fs, ft, fp, q = filter_landmarks(
            asrc[s_idx], atgt[t_idx], m_pairs,
            min_cosine=MIN_COSINE, alpha=ALPHA)
        if len(fp) < 2 * N_FOLDS:
            return None
        # Map fit on ALL filtered landmarks defines the footprint geometry;
        # scoring below is independent CV, so this is not a leak.
        M = Ridge(alpha=ALPHA, fit_intercept=False).fit(fs, ft).coef_
        mapped = asrc[unmatched] @ M.T            # (n_unmatched, d_target)
        U, sv = _ortho_basis(mapped, d_target)
        r_eff = _effective_rank(sv, ENERGY_FRAC)
        grid = _r_grid(U.shape[1])
        basis_by_r = {r: U[:, :r] for r in grid}
        basis_by_r[d_target] = np.eye(d_target)  # full-space == global R^2
        curve = _cv_subspace_r2(fs, ft, basis_by_r)
        logger.info(f"  {label} {source}->{target}: "
                    f"n_landmarks={len(fp)} r_eff={r_eff} "
                    f"R2(r_eff)={curve[min(grid, key=lambda r: abs(r-r_eff))]:.3f} "
                    f"global={curve[d_target]:.3f}")
        return dict(fs=fs, ft=ft, U=U, r_eff=r_eff, grid=grid,
                    curve=curve, n_landmarks=len(fp))

    trained = footprint_curve(a_src, a_tgt, "trained ")
    if trained is None:
        logger.info(f"  SKIP {source}->{target} (too few landmarks post-filter)")
        return None
    untrained = footprint_curve(untr_src, untr_tgt, "untrain ")

    # Random-subspace null: identical CV preds/truths as trained, but the
    # conditioning subspace is a random orthonormal r-subspace of target space.
    rng_sub = np.random.default_rng(SEED + 1)
    rand_by_r = {}
    for r in trained["grid"]:
        q, _ = np.linalg.qr(rng_sub.standard_normal((d_target, r)))
        rand_by_r[r] = q[:, :r]
    random_curve = _cv_subspace_r2(trained["fs"], trained["ft"], rand_by_r)

    # Footprint vs target-atom principal subspace (does transfer live in the
    # high-variance shared subspace?). Overlap in [0,1]; 1 == U inside top PCs.
    r_eff = trained["r_eff"]
    ac = a_tgt - a_tgt.mean(0, keepdims=True)
    _, _, pvt = np.linalg.svd(ac, full_matrices=False)
    P = pvt[:r_eff].T
    Ue = trained["U"][:, :r_eff]
    pca_overlap = float(np.linalg.norm(P.T @ Ue, "fro") ** 2 / r_eff)

    return {
        "source": source,
        "target": target,
        "d_target": int(d_target),
        "r_eff": int(r_eff),
        "r_eff_frac": round(r_eff / d_target, 4),
        "n_landmarks": trained["n_landmarks"],
        "global_r2": round(trained["curve"][d_target], 4),
        "r2_at_r_eff": round(
            trained["curve"][min(trained["grid"],
                                 key=lambda r: abs(r - r_eff))], 4),
        "footprint_vs_target_pca_overlap": round(pca_overlap, 4),
        "grid": trained["grid"],
        "curve_trained": [round(trained["curve"][r], 4)
                          for r in trained["grid"]],
        "curve_random_subspace": [round(random_curve[r], 4)
                                  for r in trained["grid"]],
        "curve_untrained_sae": (
            None if untrained is None else
            [round(untrained["curve"][min(untrained["grid"],
                    key=lambda x: abs(x - r))], 4) for r in trained["grid"]]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=IN_SCOPE_MODELS,
                    help="Models to sweep all directed pairs of.")
    ap.add_argument(
        "--matching-file", type=Path,
        default=PROJECT_ROOT / "output" / "sae_feature_matching_mnn_floor_p90.json",
        help="MNN matching JSON. Output is written to a per-file subdir so "
             "sensitivity arms (p90_floor vs no-floor) do not collide.")
    # cpu is correct here: this only READS decoder weight matrices and runs
    # sklearn ridge -- there is no torch training or model forward pass, so the
    # never-default-to-CPU rule (a throughput rule for training) does not apply.
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out_dir = OUTPUT_DIR / args.matching_file.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    atoms_cache = {}
    for m in args.models:
        sae, _ = load_sae(m, device=args.device)
        atoms_cache[m] = extract_decoder_atoms(sae).numpy().astype(np.float64)
        logger.info(f"Loaded {m} atoms: {atoms_cache[m].shape}")

    results = []
    for source, target in permutations(args.models, 2):
        logger.info(f"\n[{source} -> {target}]")
        r = analyse_pair(source, target, atoms_cache, args.matching_file)
        if r is None:
            continue
        (out_dir / f"{source}_to_{target}.json").write_text(
            json.dumps(r, indent=2))
        results.append(r)

    summary = out_dir / "summary.json"
    summary.write_text(json.dumps({
        "n_pairs": len(results),
        "pairs": [{
            "pair": f'{r["source"]}->{r["target"]}',
            "global_r2": r["global_r2"],
            "r2_at_r_eff": r["r2_at_r_eff"],
            "r_eff": r["r_eff"],
            "r_eff_frac": r["r_eff_frac"],
            "footprint_vs_target_pca_overlap":
                r["footprint_vs_target_pca_overlap"],
        } for r in results],
    }, indent=2))
    logger.info(f"\nWrote {len(results)} pairs -> {out_dir}")
    logger.info(f"Summary: {summary}")


if __name__ == "__main__":
    main()
