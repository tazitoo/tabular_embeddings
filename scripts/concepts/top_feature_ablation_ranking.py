#!/usr/bin/env python3
"""Rank SAE features per model by ablation-set membership.

For each model that appears as 'strong' in the ablation sweep, counts how
often each of its SAE features was selected into the minimal ablation set
(the greedy combo that closes the strong-vs-weak gap for a winning row).
Every feature in that set is, by construction, pair-unmatched against the
specific weak model for that pair — so this ranking aggregates "features
the strong model uses to differentiate itself from some weak model."

For each top feature, cross-references:
  - Cross-model concept group membership (globally matched vs unmatched)
  - Firing-rate stats from the concept activation cache
  - Datasets where the feature is silent (<5% firing rate)

Outputs:
    output/concept_labeling/top_features_per_model.json
    output/concept_labeling/top_features_per_model.txt
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep_tols"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
GROUPS_PATH = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
OUT_DIR = PROJECT_ROOT / "output" / "concept_labeling"
OUT_JSON = OUT_DIR / "top_features_per_model.json"
OUT_TXT = OUT_DIR / "top_features_per_model.txt"

# Short model-name aliases → canonical concept-group member names
MODEL_NORM = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
    "hyperfast": "HyperFast",
}
CACHE_KEY = {v: k for k, v in MODEL_NORM.items()}
MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]
TOP_K = 15


def load_concept_groups() -> tuple[dict, dict]:
    """Return (groups, feat_to_gid) where feat_to_gid maps (display_name, fidx) → gid."""
    groups = json.loads(GROUPS_PATH.read_text())["concept_groups"]
    feat_to_gid = {}
    for gid, g in groups.items():
        for m, fi in g["members"]:
            feat_to_gid[(m, int(fi))] = gid
    return groups, feat_to_gid


def aggregate_ablation_counts() -> tuple[dict, dict]:
    """Count ablation-set membership across all sweep pairs per model.

    Returns:
        counts: model_display_name -> {feat_idx: n_rows_selected}
        totals: model_display_name -> total winning rows (sum across pairs)
    """
    counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)

    for pair_dir in sorted(ABLATION_DIR.iterdir()):
        if not pair_dir.is_dir():
            continue
        for npz_path in pair_dir.glob("*.npz"):
            try:
                d = np.load(npz_path, allow_pickle=True)
            except Exception:
                continue
            if "selected_features" not in d:
                continue
            sm_raw = str(d["strong_model"])
            sm = MODEL_NORM.get(sm_raw, sm_raw)
            sel = d["selected_features"]
            fi_map = d["feature_indices"]
            sw = d["strong_wins"]

            for ri in range(sel.shape[0]):
                if not sw[ri]:
                    continue
                totals[sm] += 1
                seen_in_row: set[int] = set()
                for k in range(sel.shape[1]):
                    local_idx = int(sel[ri, k])
                    if local_idx < 0:
                        break
                    feat_idx = int(fi_map[local_idx]) if local_idx < len(fi_map) else local_idx
                    if feat_idx in seen_in_row:
                        continue
                    seen_in_row.add(feat_idx)
                    counts[sm][feat_idx] += 1

    return counts, totals


def load_firing_stats(model_display: str, feat_idx: int) -> dict:
    """Pull activation-cache firing stats for a single feature."""
    cache_key = CACHE_KEY.get(model_display)
    if cache_key is None:
        return {}
    mdir = CACHE_DIR / cache_key
    if not mdir.exists():
        return {}

    ds_rates: dict[str, float] = {}
    all_vals: list[np.ndarray] = []
    for npz in sorted(mdir.glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        d = np.load(npz, allow_pickle=True)
        a = d["activations"][:, feat_idx]
        all_vals.append(a)
        ds_rates[npz.stem] = float((a > 0).mean())

    acts = np.concatenate(all_vals)
    nz = acts > 0
    nonzero = acts[nz] if nz.any() else np.array([0.0])
    return {
        "n_rows_cache": int(len(acts)),
        "fire_rate": float(nz.mean()),
        "activation_median_nz": float(np.median(nonzero)),
        "activation_mean_nz": float(nonzero.mean()),
        "activation_max": float(acts.max()),
        "n_silent_datasets": int(sum(1 for r in ds_rates.values() if r < 0.05)),
        "n_datasets_cached": len(ds_rates),
    }


def build_ranking() -> dict:
    groups, feat_to_gid = load_concept_groups()
    counts, totals = aggregate_ablation_counts()

    result: dict[str, dict] = {}
    for model in MODELS:
        if totals.get(model, 0) == 0:
            continue
        feats = sorted(counts[model].items(), key=lambda x: -x[1])[:TOP_K]
        total_rows = totals[model]

        rows = []
        for feat_idx, n_sel in feats:
            gid = feat_to_gid.get((model, feat_idx))
            group_info = None
            if gid is not None:
                g = groups[gid]
                members = g["members"]
                n_members_same_model = sum(1 for m, _ in members if m == model)
                n_members_other_models = len(members) - n_members_same_model
                n_distinct_models = len({m for m, _ in members})
                group_info = {
                    "gid": gid,
                    "group_size": len(members),
                    "n_models_in_group": n_distinct_models,
                    "n_members_same_model": n_members_same_model,
                    "n_members_other_models": n_members_other_models,
                }

            fire = load_firing_stats(model, feat_idx)

            rows.append({
                "feat_idx": feat_idx,
                "n_rows_in_ablation_set": n_sel,
                "pct_of_winning_rows": n_sel / total_rows * 100,
                "globally_matched": gid is not None,
                "group": group_info,
                "firing": fire,
            })

        result[model] = {
            "total_winning_rows": total_rows,
            "top_features": rows,
        }

    return result


def format_txt(ranking: dict) -> str:
    lines: list[str] = []
    lines.append("# Top features per model, ranked by ablation-set membership count")
    lines.append("# (any-pick count: features appearing in the minimal ablation set)")
    lines.append("")

    for model, info in ranking.items():
        tot = info["total_winning_rows"]
        lines.append(f"=== {model}  (total winning rows: {tot}) ===")
        lines.append(
            f"{'feat':>5} {'n_sel':>7} {'%sel':>6}  {'match':<7} {'gid':>6} "
            f"{'grp_sz':>6} {'n_mod':>5}  "
            f"{'fire%':>6} {'med_nz':>7} {'max':>7} {'silent_ds':>9}"
        )
        for r in info["top_features"]:
            g = r["group"] or {}
            fire = r["firing"] or {}
            match = "matched" if r["globally_matched"] else "unique"
            gid = g.get("gid", "-") or "-"
            grp_sz = g.get("group_size", "-")
            n_mod = g.get("n_models_in_group", "-")
            fire_pct = fire.get("fire_rate", 0.0) * 100
            med_nz = fire.get("activation_median_nz", 0.0)
            mx = fire.get("activation_max", 0.0)
            n_silent = fire.get("n_silent_datasets", "-")
            n_ds = fire.get("n_datasets_cached", "-")
            silent_str = f"{n_silent}/{n_ds}" if isinstance(n_silent, int) else "-"

            lines.append(
                f"{r['feat_idx']:>5} {r['n_rows_in_ablation_set']:>7} "
                f"{r['pct_of_winning_rows']:>5.1f}%  "
                f"{match:<7} {str(gid):>6} {str(grp_sz):>6} {str(n_mod):>5}  "
                f"{fire_pct:>5.1f}% {med_nz:>7.2f} {mx:>7.1f} {silent_str:>9}"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading concept groups...")
    groups, _ = load_concept_groups()
    print(f"  {len(groups)} groups")

    print("Aggregating ablation counts across pair directories...")
    ranking = build_ranking()
    n_models = len(ranking)
    print(f"  {n_models} models with ablation data")

    OUT_JSON.write_text(json.dumps(ranking, indent=2))
    print(f"Wrote {OUT_JSON.relative_to(PROJECT_ROOT)}")

    txt = format_txt(ranking)
    OUT_TXT.write_text(txt)
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")

    print()
    print(txt)


if __name__ == "__main__":
    main()
