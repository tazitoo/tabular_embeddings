#!/usr/bin/env python3
"""One-off: compute concept_map_r2 per pair from MNN landmarks + SAE decoders,
patch into every existing transfer NPZ.

The transfer sweep (transfer_sweep_v2.py) zeroes concept_map_r2 when it loads
virtual atoms from the per-pair cache instead of fitting the global ridge map
inline (see L345/L401/L454 of that file). Every NPZ in
output/transfer_global_mnnp90_trained_tols/ therefore has concept_map_r2=0.0.

The map is fit per pair (one ridge map per ordered (source, target)), so
R² is constant across all (pair, dataset) NPZs in a given direction. We
recompute it once per (pair, direction) using the same logic the live
sweep uses (filter_landmarks → fit_concept_map with 5-fold CV) and
patch every NPZ with the value matching its strong→weak direction.

Usage:
    python -m scripts.intervention.patch_concept_map_r2
    python -m scripts.intervention.patch_concept_map_r2 --dry-run
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.intervene_lib import MODEL_KEY_TO_LABEL_KEY, load_sae
from scripts.intervention.transfer_virtual_nodes import (
    extract_decoder_atoms,
    filter_landmarks,
    fit_concept_map,
)

TRANSFER_DIR = PROJECT_ROOT / "output" / "transfer_global_mnnp90_trained_tols"
MNN_PATH = PROJECT_ROOT / "output" / "sae_feature_matching_mnn_floor_p90.json"
SUMMARY_OUT = PROJECT_ROOT / "output" / "transfer_concept_map_r2.json"
DEVICE = "cpu"


def display_pair_key(pair_dir_name: str) -> tuple[str, str, str]:
    """('mitra_vs_tabpfn',) -> ('Mitra__TabPFN', 'Mitra', 'TabPFN').

    The MNN file keys pairs alphabetically by display name (CARTE before
    HyperFast before Mitra ...). Transfer directories follow the same
    alphabetical convention on lowercase keys, but the display-name order
    can differ (e.g. tabicl_v2_vs_tabpfn → TabICL-v2__TabPFN).
    """
    a, b = pair_dir_name.split("_vs_")
    da = MODEL_KEY_TO_LABEL_KEY[a]
    db = MODEL_KEY_TO_LABEL_KEY[b]
    if da > db:
        da, db = db, da
    return f"{da}__{db}", da, db


def fit_directional_r2(src_atoms, tgt_atoms, pairs):
    """Apply LOO landmark filter then 5-fold CV ridge → (r2, n_kept)."""
    fs, ft, fp, _ = filter_landmarks(
        src_atoms, tgt_atoms, pairs, min_cosine=0.0, alpha=1.0
    )
    if fs.shape[0] < 5:
        return float("nan"), int(fs.shape[0])
    _, r2 = fit_concept_map(fs, ft, alpha=1.0)
    return float(r2), int(fs.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Compute and print R² but do not patch NPZs")
    args = ap.parse_args()

    mnn = json.loads(MNN_PATH.read_text())
    label_to_key = {v: k for k, v in MODEL_KEY_TO_LABEL_KEY.items()}

    pair_dirs = sorted(p.name for p in TRANSFER_DIR.iterdir() if p.is_dir())
    needed_models = sorted({p.split("_vs_")[i] for p in pair_dirs for i in (0, 1)})
    print(f"Loading {len(needed_models)} SAEs on {DEVICE}…")
    sae_cache: dict[str, np.ndarray] = {}
    for mk in needed_models:
        sae, _ = load_sae(mk, device=DEVICE)
        sae_cache[mk] = extract_decoder_atoms(sae).numpy()
        print(f"  {mk}: decoder atoms shape={sae_cache[mk].shape}")

    summary: dict[str, dict] = {}
    n_patched_total = 0
    for pair_dir_name in pair_dirs:
        try:
            mkey, da, db = display_pair_key(pair_dir_name)
        except KeyError as e:
            print(f"SKIP {pair_dir_name}: unknown model {e}")
            continue
        if mkey not in mnn["pairs"]:
            print(f"SKIP {pair_dir_name}: no MNN entry for {mkey}")
            continue
        matches = mnn["pairs"][mkey]["matches"]
        if not matches:
            print(f"SKIP {pair_dir_name}: no MNN matches for {mkey}")
            continue

        # display-name → underscore key; atoms_da is for the alphabetically
        # earlier model. For each direction we re-pick which is source.
        key_da = label_to_key[da]
        key_db = label_to_key[db]
        atoms_da = sae_cache[key_da]
        atoms_db = sae_cache[key_db]
        idx_da = np.array([m["idx_a"] for m in matches])
        idx_db = np.array([m["idx_b"] for m in matches])

        src_da = atoms_da[idx_da]
        tgt_db = atoms_db[idx_db]
        pairs_da_to_db = [(int(a), int(b)) for a, b in zip(idx_da, idx_db)]
        r2_da_to_db, n_da_to_db = fit_directional_r2(src_da, tgt_db, pairs_da_to_db)

        src_db = atoms_db[idx_db]
        tgt_da = atoms_da[idx_da]
        pairs_db_to_da = [(int(b), int(a)) for a, b in zip(idx_da, idx_db)]
        r2_db_to_da, n_db_to_da = fit_directional_r2(src_db, tgt_da, pairs_db_to_da)

        # Map model_key (lowercase) → R² when that model is the source/strong
        r2_by_strong = {key_da: r2_db_to_da, key_db: r2_da_to_db}
        # NB: when da is strong, the ridge map is (da → db), so R² is r2_da_to_db.
        # Above I wrote it backwards — correcting:
        r2_by_strong = {key_da: r2_da_to_db, key_db: r2_db_to_da}

        summary[pair_dir_name] = {
            "models": [da, db],
            f"{key_da}_to_{key_db}_r2": r2_da_to_db,
            f"{key_da}_to_{key_db}_n_landmarks": n_da_to_db,
            f"{key_db}_to_{key_da}_r2": r2_db_to_da,
            f"{key_db}_to_{key_da}_n_landmarks": n_db_to_da,
            "n_matches": len(matches),
        }

        # Patch NPZs in this pair dir
        n_patched = 0
        for npz_path in sorted((TRANSFER_DIR / pair_dir_name).glob("*.npz")):
            with np.load(npz_path, allow_pickle=True) as d:
                strong = str(d["strong_model"])
                if strong not in r2_by_strong:
                    continue
                r2 = r2_by_strong[strong]
                if np.isnan(r2):
                    continue
                contents = {k: d[k] for k in d.files}
            contents["concept_map_r2"] = np.array(r2, dtype=np.float64)
            if not args.dry_run:
                np.savez(npz_path, **contents)
            n_patched += 1
        n_patched_total += n_patched
        print(
            f"{pair_dir_name:30s} "
            f"{key_da}->{key_db}: R²={r2_da_to_db:+.4f} (n={n_da_to_db})  |  "
            f"{key_db}->{key_da}: R²={r2_db_to_da:+.4f} (n={n_db_to_da})  "
            f"patched {n_patched} NPZs{' (dry-run)' if args.dry_run else ''}"
        )

    # Summary stats: per-direction R² across the 15 pair-directions actually
    # used in the sweep (i.e. one direction per (pair, dataset), determined
    # by which model was strong on that dataset).
    direction_r2_used = []
    direction_r2_all = []
    for pair_dir_name in pair_dirs:
        if pair_dir_name not in summary:
            continue
        # Both directions exist as facts about the pair. We list both for the
        # summary statistic (matches the previous "12 of 15" claim).
        for npz_path in sorted((TRANSFER_DIR / pair_dir_name).glob("*.npz")):
            with np.load(npz_path, allow_pickle=True) as d:
                strong = str(d["strong_model"])
            entry = summary[pair_dir_name]
            for key, val in entry.items():
                if key.endswith("_r2") and key.startswith(strong + "_to_"):
                    direction_r2_used.append(val)
                    break
        for key, val in summary[pair_dir_name].items():
            if key.endswith("_r2"):
                direction_r2_all.append(val)

    used = np.array([v for v in direction_r2_used if not np.isnan(v)])
    all_dirs = np.array([v for v in direction_r2_all if not np.isnan(v)])
    summary_stats = {
        "n_pairs_directions": int(len(all_dirs)),
        "mean_r2_directions": float(all_dirs.mean()) if all_dirs.size else None,
        "median_r2_directions": float(np.median(all_dirs)) if all_dirs.size else None,
        "max_r2_directions": float(all_dirs.max()) if all_dirs.size else None,
        "min_r2_directions": float(all_dirs.min()) if all_dirs.size else None,
        "n_negative_directions": int((all_dirs < 0).sum()) if all_dirs.size else 0,
        "n_pair_dataset_used": int(len(used)),
        "mean_r2_pair_dataset": float(used.mean()) if used.size else None,
        "median_r2_pair_dataset": float(np.median(used)) if used.size else None,
    }
    print()
    print("=== Summary ===")
    for k, v in summary_stats.items():
        print(f"  {k}: {v}")

    out = {"per_pair": summary, "stats": summary_stats}
    if not args.dry_run:
        SUMMARY_OUT.write_text(json.dumps(out, indent=2))
        print(f"\nWrote summary → {SUMMARY_OUT}")
        print(f"Patched {n_patched_total} NPZs total")
    else:
        print(f"\n(dry-run) would have patched {n_patched_total} NPZs")


if __name__ == "__main__":
    main()
