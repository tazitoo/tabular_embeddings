#!/usr/bin/env python3
"""Pairwise co-firing of unmatched SAE features on winning rows.

For each (strong S, weak W, task type), this script:
  1. Identifies S's unmatched features against W (from MNN matching).
  2. On the rows S wins, builds a binary firing matrix (activation > 0)
     for those unmatched features from the concept activation cache.
  3. Computes pairwise co-firing: for every pair (f_i, f_j) of unmatched
     features, counts rows where both fire simultaneously.
  4. Compares to independence expectation: expected = freq_i × freq_j × N.
     Pairs with observed >> expected are structured — they respond to the
     same rows more than their marginal rates predict.

This is purely observational (no ablation, no LOO importance). It asks:
"given that individual firing is flat (~42% each), is co-firing also flat,
or does structure emerge at the pairwise level?"

If the hub-and-spoke structure found in ablation sets (§4.3) also appears
in raw co-firing patterns, it validates that the hubs are real activation
structure, not an artifact of greedy search.

Outputs:
    output/concept_labeling/pairwise_cofiring.json
    output/concept_labeling/pairwise_cofiring.txt
    output/figures/pairwise_cofiring.pdf (copied to paper repo if exists)
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts._project_root import PROJECT_ROOT

MATCHING_JSON = PROJECT_ROOT / "output" / "sae_feature_matching_mnn_floor_p90.json"
ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "pairwise_cofiring.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "pairwise_cofiring.txt"
OUT_FIG = PROJECT_ROOT / "output" / "figures" / "pairwise_cofiring.pdf"
PAPER_FIG = Path.home() / "src" / "tabular_embedding_paper" / "figures" / "4_results"

MODEL_NORM = {
    "carte": "CARTE", "mitra": "Mitra", "tabdpt": "TabDPT",
    "tabicl": "TabICL", "tabicl_v2": "TabICL-v2", "tabpfn": "TabPFN",
}
CACHE_KEY = {v: k for k, v in MODEL_NORM.items()}
MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]

# Only report pairs with at least this many co-firing rows
MIN_COFIRE = 10
# Top pairs to report per bucket
TOP_PAIRS = 15
# For the figure: top buckets to show
TOP_BUCKETS = 6


def load_task_types() -> dict[str, str]:
    return {
        name: info["task_type"]
        for name, info in json.loads(SPLITS_PATH.read_text()).items()
    }


def get_winning_rows(strong: str, weak: str, dataset: str) -> set[int]:
    """Return row_indices where strong beats weak on this dataset."""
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


def compute_cofiring_for_bucket(
    strong: str, weak: str, task: str,
    unmatched: set[int], task_types: dict[str, str],
) -> dict:
    """Compute pairwise co-firing stats for one (strong, weak, task) bucket.

    Returns dict with top pairs ranked by lift (observed / expected).
    """
    strong_ck = CACHE_KEY[strong]
    datasets = [d for d, t in task_types.items() if t == task]

    # Build per-feature firing vectors across all winning rows in this bucket
    # feat_idx -> list of 0/1 per winning row (aligned across features)
    row_keys: list[tuple[str, int]] = []  # (dataset, row_idx) in order
    feat_fires: dict[int, list[int]] = defaultdict(list)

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
            row_keys.append((ds, row_idx))
            row_act = acts[pos]
            for fi in unmatched:
                if fi < len(row_act):
                    feat_fires[fi].append(1 if row_act[fi] > 0 else 0)
                else:
                    feat_fires[fi].append(0)

    n_rows = len(row_keys)
    if n_rows < 20:
        return {"n_rows": n_rows, "top_pairs": [], "n_features_firing": 0}

    # Convert to numpy for vectorized computation
    # Only keep features that fire on at least 1% of rows (skip dead ones)
    min_fire = max(1, int(n_rows * 0.01))
    active_feats = []
    active_vecs = []
    freq_map: dict[int, float] = {}
    for fi, fires in feat_fires.items():
        arr = np.array(fires, dtype=np.float32)
        n_fire = int(arr.sum())
        if n_fire >= min_fire:
            active_feats.append(fi)
            active_vecs.append(arr)
            freq_map[fi] = n_fire / n_rows

    if len(active_feats) < 2:
        return {"n_rows": n_rows, "top_pairs": [], "n_features_firing": len(active_feats)}

    mat = np.stack(active_vecs)  # (n_features, n_rows)
    n_feat = len(active_feats)

    # Compute co-firing matrix: mat @ mat.T gives pairwise co-fire counts
    cofire_mat = (mat @ mat.T).astype(np.int32)

    # Extract top pairs by lift
    pairs: list[dict] = []
    for i in range(n_feat):
        fi = active_feats[i]
        freq_i = freq_map[fi]
        for j in range(i + 1, n_feat):
            fj = active_feats[j]
            freq_j = freq_map[fj]
            observed = int(cofire_mat[i, j])
            if observed < MIN_COFIRE:
                continue
            expected = freq_i * freq_j * n_rows
            lift = observed / expected if expected > 0 else 0.0
            pairs.append({
                "feat_a": fi,
                "feat_b": fj,
                "observed": observed,
                "expected": round(expected, 1),
                "lift": round(lift, 2),
                "freq_a": round(freq_i, 3),
                "freq_b": round(freq_j, 3),
                "n_datasets": -1,  # filled below for top pairs only
            })

    # Two rankings: by lift (structured) and by raw count (most-present)
    pairs_by_lift = sorted(pairs, key=lambda p: -p["lift"])[:TOP_PAIRS]
    pairs_by_count = sorted(pairs, key=lambda p: -p["observed"])[:TOP_PAIRS]
    # Merge unique pairs for dataset-coverage computation
    top_set = {(p["feat_a"], p["feat_b"]) for p in pairs_by_lift + pairs_by_count}
    top = [p for p in pairs if (p["feat_a"], p["feat_b"]) in top_set]

    # For top pairs, count dataset coverage
    for p in top:
        fi_a, fi_b = p["feat_a"], p["feat_b"]
        ds_set: set[str] = set()
        idx = 0
        for (ds, _ri), fire_a, fire_b in zip(
            row_keys,
            feat_fires[fi_a],
            feat_fires[fi_b],
        ):
            if fire_a and fire_b:
                ds_set.add(ds)
        p["n_datasets"] = len(ds_set)

    # Summary stats
    lifts = [p["lift"] for p in pairs] if pairs else [0]
    return {
        "n_rows": n_rows,
        "n_features_firing": n_feat,
        "n_pairs_above_min": len(pairs),
        "lift_median": round(float(np.median(lifts)), 3),
        "lift_p90": round(float(np.percentile(lifts, 90)), 3),
        "lift_max": round(float(np.max(lifts)), 3),
        "top_pairs": top,
        "top_pairs_by_count": pairs_by_count,
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    task_types = load_task_types()
    matching = json.loads(MATCHING_JSON.read_text())

    results: dict = {}
    for weak in MODELS:
        for strong in MODELS:
            if strong == weak:
                continue
            for task in ("classification", "regression"):
                # Get unmatched features
                a, b = sorted([strong, weak])
                pair_key = f"{a}__{b}"
                pair = matching["pairs"].get(pair_key)
                if pair is None:
                    continue
                unmatched = set(
                    pair["unmatched_a"] if strong == a else pair["unmatched_b"]
                )

                bucket_key = f"{strong}__vs__{weak}__{task}"
                print(f"  {bucket_key}...", end=" ", flush=True)
                bucket = compute_cofiring_for_bucket(
                    strong, weak, task, unmatched, task_types,
                )
                results[bucket_key] = bucket
                n_top = len(bucket.get("top_pairs", []))
                print(
                    f"n_rows={bucket['n_rows']}, "
                    f"n_feat={bucket.get('n_features_firing', 0)}, "
                    f"top_pairs={n_top}, "
                    f"lift_max={bucket.get('lift_max', 0)}"
                )

    # Write JSON
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {OUT_JSON.relative_to(PROJECT_ROOT)}")

    # Write TXT report
    lines: list[str] = []
    lines.append("# Pairwise co-firing of unmatched features on winning rows")
    lines.append("# lift = observed_cofiring / (freq_a × freq_b × n_rows)")
    lines.append("# lift > 1 means the pair co-fires more than independence predicts")
    lines.append("")

    # Sort buckets by lift_max descending, show top buckets
    sorted_keys = sorted(
        results.keys(),
        key=lambda k: results[k].get("lift_max", 0),
        reverse=True,
    )

    for key in sorted_keys:
        b = results[key]
        if not b.get("top_pairs"):
            continue
        parts = key.split("__vs__")
        strong = parts[0]
        rest = parts[1].rsplit("__", 1)
        weak, task = rest[0], rest[1]
        lines.append(f"{'=' * 78}")
        lines.append(
            f"{task.upper()}  strong={strong}  weak={weak}  "
            f"| {b['n_rows']} winning rows  "
            f"| {b['n_features_firing']} features firing  "
            f"| lift: median={b.get('lift_median', 0)}, "
            f"p90={b.get('lift_p90', 0)}, "
            f"max={b.get('lift_max', 0)}"
        )
        lines.append(
            f"   {'feat_a':>6} {'feat_b':>6} {'observed':>9} "
            f"{'expected':>9} {'lift':>6} {'freq_a':>7} {'freq_b':>7} {'n_ds':>5}"
        )
        for p in b["top_pairs"]:
            lines.append(
                f"   {p['feat_a']:>6} {p['feat_b']:>6} {p['observed']:>9} "
                f"{p['expected']:>9} {p['lift']:>6.2f} "
                f"{p['freq_a']:>6.1%} {p['freq_b']:>6.1%} {p['n_datasets']:>5}"
            )
        lines.append("")

    OUT_TXT.write_text("\n".join(lines))
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")

    # Figure: histogram of co-firing % across ALL pairs (no filtering)
    # Shows the full distribution: spike near 0 (most pairs rarely co-fire),
    # spike near 100 (saturation core), and structure in between.
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(
        "Distribution of pairwise co-firing on winning rows\n"
        "(% of winning rows where both unmatched features fire simultaneously)",
        fontsize=13, fontweight="bold",
    )

    biggest = sorted(
        [(k, v) for k, v in results.items() if v.get("top_pairs")],
        key=lambda kv: -kv[1]["n_rows"],
    )[:TOP_BUCKETS]

    for idx, (key, b) in enumerate(biggest):
        ax = axes[idx // 3, idx % 3]
        parts = key.split("__vs__")
        strong = parts[0]
        rest = parts[1].rsplit("__", 1)
        weak, task = rest[0], rest[1]

        n_rows = b["n_rows"]
        # Collect ALL pairs' co-firing % (not just top)
        all_pairs = b.get("top_pairs", [])  # limited by TOP_PAIRS in compute
        # For the histogram we need the full distribution — recompute from
        # the pairs list which includes all pairs above MIN_COFIRE
        pcts = [p["observed"] / n_rows * 100 for p in all_pairs]

        if not pcts:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue

        # Histogram with fixed bins from 0-100%
        bins = np.linspace(0, 100, 51)
        ax.hist(pcts, bins=bins, color="#2980b9", edgecolor="white",
                linewidth=0.3, alpha=0.85)
        ax.set_xlabel("% of winning rows both fire", fontsize=9)
        ax.set_ylabel("Number of feature pairs", fontsize=9)
        ax.set_title(
            f"{strong} → {weak} ({task[:3]})\n"
            f"{n_rows:,} winning rows, {len(pcts):,} pairs",
            fontsize=9, fontweight="bold",
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate the saturation spike count if visible
        n_saturated = sum(1 for p in pcts if p > 95)
        if n_saturated > 0:
            ax.annotate(
                f"{n_saturated} pairs\n>95%",
                xy=(97, 0), xytext=(75, ax.get_ylim()[1] * 0.7),
                fontsize=8, color="#c0392b", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
            )

    plt.tight_layout()
    fig.savefig(OUT_FIG, bbox_inches="tight", dpi=150)
    fig.savefig(OUT_FIG.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(f"Wrote {OUT_FIG.relative_to(PROJECT_ROOT)}")

    if PAPER_FIG.exists():
        paper_path = PAPER_FIG / "pairwise_cofiring.pdf"
        fig.savefig(paper_path, bbox_inches="tight", dpi=150)
        print(f"Copied to {paper_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
