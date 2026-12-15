#!/usr/bin/env python3
"""Band-level co-firing analysis: aggregate pairwise co-firing by matryoshka band.

For each (strong, weak, task) bucket, maps every unmatched feature to its
matryoshka band, then computes the mean co-firing rate for each band×band
combination on winning rows. Also computes per-band %FVE (activation
variance fraction) and random-SAE noise floor.

Output:
    output/concept_labeling/band_cofiring.json   (all matrices, FVE, noise floor)
    output/concept_labeling/band_cofiring.txt    (readable tables)
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scripts._project_root import PROJECT_ROOT
from scripts.sae.analyze_sae_concepts_deep import load_sae_checkpoint

MATCHING_JSON = PROJECT_ROOT / "output" / "sae_feature_matching_mnn_floor_p90.json"
ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "band_cofiring.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "band_cofiring.txt"

MODEL_NORM = {
    "carte": "CARTE", "mitra": "Mitra", "tabdpt": "TabDPT",
    "tabicl": "TabICL", "tabicl_v2": "TabICL-v2", "tabpfn": "TabPFN",
}
CACHE_KEY = {v: k for k, v in MODEL_NORM.items()}
MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]

MATRYOSHKA_DIMS = {
    "TabPFN":    [48, 96, 192, 384, 768],
    "TabICL":    [128, 256, 512, 1024, 2048],
    "TabICL-v2": [128, 256, 512, 1024, 2048],
    "TabDPT":    [192, 384, 768, 1536, 3072],
    "Mitra":     [128, 256, 512, 1024, 2048],
    "CARTE":     [75, 150, 300, 600, 1200],
}
N_BANDS = 5


def feat_to_band(feat_idx: int, model: str) -> int:
    dims = MATRYOSHKA_DIMS[model]
    for b, boundary in enumerate(dims):
        if feat_idx < boundary:
            return b
    return len(dims) - 1


def load_task_types() -> dict[str, str]:
    return {
        name: info["task_type"]
        for name, info in json.loads(SPLITS_PATH.read_text()).items()
    }


def get_winning_rows(strong: str, weak: str, dataset: str) -> set[int]:
    winners: set[int] = set()
    for pair_dir in ABLATION_DIR.iterdir():
        if not pair_dir.is_dir():
            continue
        npz = pair_dir / f"{dataset}.npz"
        if not npz.exists():
            continue
        try:
            d = np.load(npz, allow_pickle=True)
        except Exception:
            continue
        sm = MODEL_NORM.get(str(d["strong_model"]), str(d["strong_model"]))
        wm = MODEL_NORM.get(str(d["weak_model"]), str(d["weak_model"]))
        if sm != strong or wm != weak:
            continue
        if "strong_wins" not in d or "row_indices" not in d:
            continue
        sw = d["strong_wins"]
        ri = d["row_indices"]
        for r in range(len(sw)):
            if sw[r]:
                winners.add(int(ri[r]))
    return winners


def compute_band_cofiring(
    strong: str, weak: str, task: str,
    unmatched: set[int], task_types: dict[str, str],
    feat_fve: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute band×band co-firing and mean pair FVE matrices.

    Returns:
        cofiring_mat: (N_BANDS, N_BANDS) mean co-firing % on winning rows
        pair_fve_mat: (N_BANDS, N_BANDS) mean (FVE_fi + FVE_fj) for co-firing pairs
    """
    strong_ck = CACHE_KEY[strong]
    datasets = [d for d, t in task_types.items() if t == task]

    band_feats: dict[int, list[int]] = defaultdict(list)
    for fi in unmatched:
        band_feats[feat_to_band(fi, strong)].append(fi)

    feat_fires: dict[int, list[int]] = defaultdict(list)
    n_rows = 0

    for ds in datasets:
        cache_path = CACHE_DIR / strong_ck / f"{ds}.npz"
        if not cache_path.exists():
            continue
        cache = np.load(cache_path, allow_pickle=True)
        acts = cache["activations"]
        cache_ri = cache["row_indices"]
        ri_to_pos = {int(cache_ri[i]): i for i in range(len(cache_ri))}

        win_rows = get_winning_rows(strong, weak, ds)
        if not win_rows:
            continue

        for row_idx in sorted(win_rows):
            pos = ri_to_pos.get(row_idx)
            if pos is None:
                continue
            n_rows += 1
            row_act = acts[pos]
            for fi in unmatched:
                if fi < len(row_act):
                    feat_fires[fi].append(1 if row_act[fi] > 0 else 0)
                else:
                    feat_fires[fi].append(0)

    if n_rows < 20:
        return None, None

    MAX_SAMPLE = 200
    rng = np.random.RandomState(42)
    cofire_mat = np.full((N_BANDS, N_BANDS), np.nan)
    pair_fve_mat = np.full((N_BANDS, N_BANDS), np.nan)

    for bi in range(N_BANDS):
        feats_i = [fi for fi in band_feats.get(bi, []) if fi in feat_fires]
        if not feats_i:
            continue
        for bj in range(bi, N_BANDS):
            feats_j = [fj for fj in band_feats.get(bj, []) if fj in feat_fires]
            if not feats_j:
                continue
            if bi == bj:
                all_pairs = [
                    (feats_i[a], feats_i[b])
                    for a in range(len(feats_i))
                    for b in range(a + 1, len(feats_i))
                ]
            else:
                all_pairs = [(fi, fj) for fi in feats_i for fj in feats_j]

            if not all_pairs:
                continue
            if len(all_pairs) > MAX_SAMPLE:
                idx = rng.choice(len(all_pairs), MAX_SAMPLE, replace=False)
                sampled = [all_pairs[i] for i in idx]
            else:
                sampled = all_pairs

            cofiring_rates = []
            pair_fves = []
            for fi, fj in sampled:
                arr_i = np.array(feat_fires[fi])
                arr_j = np.array(feat_fires[fj])
                both = ((arr_i > 0) & (arr_j > 0)).mean()
                cofiring_rates.append(both * 100)
                if feat_fve is not None and fi < len(feat_fve) and fj < len(feat_fve):
                    pair_fves.append((feat_fve[fi] + feat_fve[fj]) * 100)

            cofire_mat[bi, bj] = float(np.mean(cofiring_rates))
            cofire_mat[bj, bi] = cofire_mat[bi, bj]

            if pair_fves:
                pair_fve_mat[bi, bj] = float(np.mean(pair_fves))
                pair_fve_mat[bj, bi] = pair_fve_mat[bi, bj]

    return cofire_mat, pair_fve_mat


def compute_per_feature_fve() -> dict[str, np.ndarray]:
    """Per-feature FVE = var(activation_f) / sum_all(var(activation_f)).

    Returns model -> array of shape (n_hidden,) with per-feature FVE fractions.
    """
    result = {}
    for model in MODELS:
        ck = CACHE_KEY[model]
        cache_dir = CACHE_DIR / ck

        # Accumulate per-feature variance across all datasets
        feat_var = None
        for npz in sorted(cache_dir.glob("*.npz")):
            if npz.name.startswith("_"):
                continue
            acts = np.load(npz, allow_pickle=True)["activations"]
            v = np.var(acts, axis=0)
            if feat_var is None:
                feat_var = v
            else:
                feat_var += v

        if feat_var is None or feat_var.sum() == 0:
            result[model] = np.zeros(1)
            continue

        fve = feat_var / feat_var.sum()
        result[model] = fve

        # Print per-band summary
        dims = MATRYOSHKA_DIMS[model]
        for b in range(N_BANDS):
            lo = 0 if b == 0 else dims[b - 1]
            hi = min(dims[b] if b < len(dims) else len(fve), len(fve))
            band_sum = fve[lo:hi].sum() * 100 if lo < hi else 0.0
            print(f"  {model} b{b}: {hi-lo} features, band FVE={band_sum:.1f}%,"
                  f" mean per-feature={band_sum/(hi-lo):.3f}%" if hi > lo else "")

    return result


def compute_noise_floor() -> dict[str, list[list[float]]]:
    """Random-SAE co-firing noise floor per model."""
    result = {}
    for model in MODELS:
        ck = CACHE_KEY[model]
        # Try round-10 random baseline, then fallback
        ckpt_path = PROJECT_ROOT / "output" / "sae_tabarena_sweep_round10" / ck / "sae_matryoshka_archetypal_random_baseline.pt"
        if not ckpt_path.exists():
            ckpt_path = PROJECT_ROOT / "output" / "sae_random_baseline" / ck / "sae_matryoshka_archetypal_validated.pt"
        test_path = PROJECT_ROOT / "output" / "sae_training_round10" / f"{ck}_taskaware_sae_test.npz"

        if not ckpt_path.exists() or not test_path.exists():
            print(f"  {model}: missing checkpoint or test data")
            result[model] = [[0.0] * N_BANDS for _ in range(N_BANDS)]
            continue

        sae, _, _ = load_sae_checkpoint(ckpt_path)
        sae.eval()
        emb = np.load(test_path, allow_pickle=True)["embeddings"].astype(np.float32)
        with torch.no_grad():
            codes = sae.encode(torch.tensor(emb)).numpy()

        dims = MATRYOSHKA_DIMS[model]
        band_rates = np.zeros(N_BANDS)
        for b in range(N_BANDS):
            lo = 0 if b == 0 else dims[b - 1]
            hi = min(dims[b] if b < len(dims) else codes.shape[1], codes.shape[1])
            if lo >= hi:
                continue
            band_rates[b] = (codes[:, lo:hi] > 0).mean()

        nf = (np.outer(band_rates, band_rates) * 100).tolist()
        result[model] = nf
        print(f"  {model}: " + " ".join(f"b{i}={band_rates[i]:.1%}" for i in range(N_BANDS)))
    return result


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    task_types = load_task_types()
    matching = json.loads(MATCHING_JSON.read_text())

    # Compute per-feature FVE first (needed for pair FVE in co-firing)
    print("\nComputing per-feature FVE...")
    feat_fve = compute_per_feature_fve()

    # Compute band×band co-firing + pair FVE per (strong, weak, task)
    cofiring: dict[str, list[list[float]]] = {}
    pair_fve_data: dict[str, list[list[float]]] = {}
    per_strong_cofire: dict[str, list[list[list[float]]]] = defaultdict(list)
    per_strong_pairfve: dict[str, list[list[list[float]]]] = defaultdict(list)

    lines: list[str] = []
    lines.append("# Band-level co-firing: mean % of winning rows where both fire")
    lines.append("# + mean pair FVE (FVE_fi + FVE_fj) for co-firing pairs")
    lines.append("")

    for weak in MODELS:
        for strong in MODELS:
            if strong == weak:
                continue
            for task in ("classification", "regression"):
                a, b = sorted([strong, weak])
                pair_key = f"{a}__{b}"
                pair = matching["pairs"].get(pair_key)
                if pair is None:
                    continue
                unmatched = set(
                    pair["unmatched_a"] if strong == a else pair["unmatched_b"]
                )
                print(f"  {strong}→{weak} ({task[:3]})...", end=" ", flush=True)
                cofire_mat, pf_mat = compute_band_cofiring(
                    strong, weak, task, unmatched, task_types,
                    feat_fve=feat_fve.get(strong),
                )
                if cofire_mat is None:
                    print("skip")
                    continue
                print("done")

                bucket_key = f"{strong}__vs__{weak}__{task}"
                cofiring[bucket_key] = np.where(np.isnan(cofire_mat), -1, cofire_mat).tolist()
                per_strong_cofire[f"{strong}__{task}"].append(cofire_mat.tolist())

                if pf_mat is not None:
                    pair_fve_data[bucket_key] = np.where(np.isnan(pf_mat), -1, pf_mat).tolist()
                    per_strong_pairfve[f"{strong}__{task}"].append(pf_mat.tolist())

                lines.append(f"{strong} → {weak} ({task[:3]})")
                lines.append(f"{'':>6}" + "".join(f"{'b'+str(j):>8}" for j in range(N_BANDS)))
                for i in range(N_BANDS):
                    row_cf = f"{'b'+str(i):>6}"
                    for j in range(N_BANDS):
                        v = cofire_mat[i, j]
                        row_cf += f"{'--':>8}" if np.isnan(v) else f"{v:>7.1f}%"
                    lines.append(row_cf)
                if pf_mat is not None:
                    lines.append("  pair FVE:")
                    for i in range(N_BANDS):
                        row_fve = f"{'':>6}"
                        for j in range(N_BANDS):
                            v = pf_mat[i, j]
                            row_fve += f"{'--':>8}" if np.isnan(v) else f"{v:>7.2f}%"
                        lines.append(row_fve)
                lines.append("")

    OUT_TXT.write_text("\n".join(lines))
    print(f"\nWrote {OUT_TXT.relative_to(PROJECT_ROOT)}")

    # Compute averaged matrices per (strong, task)
    mean_cofiring: dict[str, list[list[float]]] = {}
    for key, mats in per_strong_cofire.items():
        mean_cofiring[key] = np.nanmean(np.array(mats), axis=0).tolist()

    mean_pair_fve: dict[str, list[list[float]]] = {}
    for key, mats in per_strong_pairfve.items():
        mean_pair_fve[key] = np.nanmean(np.array(mats), axis=0).tolist()

    # Per-band FVE summary (for reference)
    band_fve_summary: dict[str, list[float]] = {}
    for model, fve_arr in feat_fve.items():
        dims = MATRYOSHKA_DIMS[model]
        band_fve_summary[model] = []
        for b_idx in range(N_BANDS):
            lo = 0 if b_idx == 0 else dims[b_idx - 1]
            hi = min(dims[b_idx] if b_idx < len(dims) else len(fve_arr), len(fve_arr))
            band_fve_summary[model].append(float(fve_arr[lo:hi].sum()) if lo < hi else 0.0)

    print("\nComputing random-SAE noise floor...")
    noise_floor = compute_noise_floor()

    output = {
        "cofiring_per_bucket": cofiring,
        "pair_fve_per_bucket": pair_fve_data,
        "mean_cofiring_per_strong_task": mean_cofiring,
        "mean_pair_fve_per_strong_task": mean_pair_fve,
        "band_fve": band_fve_summary,
        "noise_floor": noise_floor,
        "models": MODELS,
        "n_bands": N_BANDS,
    }
    OUT_JSON.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {OUT_JSON.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
