#!/usr/bin/env python3
"""Cross-model overlap of top unmatched SAE features at the row level.

Tests whether each model's top unmatched features carry the same row-level
information as other models' top unmatched features. Pure distributional
test — no labels, no hypotheses about what the features "mean."

For every pair of (model_a, model_b):
  1. Row-level Spearman correlation between each of model_a's top-K
     unmatched features and each of model_b's top-K unmatched features,
     evaluated on the intersection of row keys (dataset, row_idx) that
     both models cache.
  2. Top-1% Jaccard: how often do the two features light up the same
     rows in their extreme tails?
  3. Best-pair summary: for each (a,b), the maximum absolute Spearman
     among a's top-K × b's top-K, and the maximum Jaccard. If even the
     best pairing is near zero, the two models encode mutually
     uninformative top features.

Notes on row alignment:
  Every model's concept activation cache uses the same canonical test
  row_indices per dataset (verified directly on the round-10 test files).
  TabICL covers 38 classification datasets; other models cover 51. The
  6-way intersection is TabICL's 6721 rows.

Outputs:
    output/concept_labeling/top_feature_overlap.txt   (readable matrices)
    output/concept_labeling/top_feature_overlap.json  (full results)
"""

import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts._project_root import PROJECT_ROOT

RANKING_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "top_features_per_model.json"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "top_feature_overlap.txt"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "top_feature_overlap.json"

MODEL_CACHE_KEY = {
    "TabPFN": "tabpfn",
    "TabICL": "tabicl",
    "TabICL-v2": "tabicl_v2",
    "TabDPT": "tabdpt",
    "Mitra": "mitra",
    "CARTE": "carte",
}

MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]

# Top-K unmatched features per model to include in the pairwise search.
TOP_K = 5
# Tail fraction for Jaccard overlap (1 = top-1% of each feature's nonzero rows)
JACCARD_PCT = 0.01


# ── Loading ──────────────────────────────────────────────────────────────


def load_feature_activations(model_cache: str, feat_idx: int) -> dict[tuple[str, int], float]:
    """Return {(dataset, row_idx): activation} for a single feature."""
    out: dict[tuple[str, int], float] = {}
    mdir = CACHE_DIR / model_cache
    for npz in sorted(mdir.glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        d = np.load(npz, allow_pickle=True)
        acts = d["activations"][:, feat_idx]
        ris = d["row_indices"]
        ds = str(d["dataset"])
        for i in range(len(acts)):
            out[(ds, int(ris[i]))] = float(acts[i])
    return out


def pick_top_unmatched(ranking: dict, k: int) -> dict[str, list[int]]:
    """For each model, return top-k globally-unmatched feature indices.

    Falls back to the #1 feature (matched or not) when a model has no
    unmatched features in the top-15 pool (Mitra, TabICL).
    """
    picks: dict[str, list[int]] = {}
    for model, info in ranking.items():
        unmatched = [f for f in info["top_features"] if not f["globally_matched"]]
        if unmatched:
            picks[model] = [f["feat_idx"] for f in unmatched[:k]]
        else:
            picks[model] = [info["top_features"][0]["feat_idx"]]
    return picks


# ── Overlap computations ─────────────────────────────────────────────────


def aligned_vectors(
    feat_a: dict[tuple[str, int], float],
    feat_b: dict[tuple[str, int], float],
) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(set(feat_a.keys()) & set(feat_b.keys()))
    a = np.array([feat_a[k] for k in keys], dtype=np.float64)
    b = np.array([feat_b[k] for k in keys], dtype=np.float64)
    return a, b


def top_pct_jaccard(a: np.ndarray, b: np.ndarray, pct: float) -> float:
    n = len(a)
    k = max(1, int(n * pct))
    top_a = set(np.argsort(-a)[:k])
    top_b = set(np.argsort(-b)[:k])
    inter = len(top_a & top_b)
    union = len(top_a | top_b)
    return inter / union if union else 0.0


def best_pair_stats(
    feats_a: dict[int, dict[tuple[str, int], float]],
    feats_b: dict[int, dict[tuple[str, int], float]],
) -> tuple[dict, list[dict]]:
    """Compute per-feature-pair Spearman + Jaccard, return best pairs + all.

    Returns:
        best: {
            "max_abs_spearman": float,
            "max_abs_spearman_pair": (feat_a, feat_b),
            "max_jaccard": float,
            "max_jaccard_pair": (feat_a, feat_b),
            "n_aligned_rows": int,
        }
        all_pairs: [
            {"feat_a": int, "feat_b": int, "n": int,
             "spearman": float, "jaccard": float}, ...
        ]
    """
    all_pairs: list[dict] = []
    max_abs_spear = 0.0
    max_spear_pair = None
    max_jac = 0.0
    max_jac_pair = None
    n_aligned_representative = 0

    for fa, a_map in feats_a.items():
        for fb, b_map in feats_b.items():
            a, b = aligned_vectors(a_map, b_map)
            if len(a) == 0:
                continue
            n_aligned_representative = len(a)
            if a.std() < 1e-12 or b.std() < 1e-12:
                s = 0.0
            else:
                s, _ = spearmanr(a, b)
                if s is None or np.isnan(s):
                    s = 0.0
            j = top_pct_jaccard(a, b, JACCARD_PCT)
            all_pairs.append({
                "feat_a": fa,
                "feat_b": fb,
                "n_aligned_rows": len(a),
                "spearman": float(s),
                "jaccard": float(j),
            })
            if abs(s) > abs(max_abs_spear):
                max_abs_spear = s
                max_spear_pair = (fa, fb)
            if j > max_jac:
                max_jac = j
                max_jac_pair = (fa, fb)

    best = {
        "max_abs_spearman": float(max_abs_spear),
        "max_abs_spearman_pair": list(max_spear_pair) if max_spear_pair else None,
        "max_jaccard": float(max_jac),
        "max_jaccard_pair": list(max_jac_pair) if max_jac_pair else None,
        "n_aligned_rows": int(n_aligned_representative),
    }
    return best, all_pairs


# ── Reporting ────────────────────────────────────────────────────────────


def format_report(
    picks: dict[str, list[int]],
    best_by_pair: dict[tuple[str, str], dict],
) -> str:
    lines: list[str] = []
    lines.append("# Cross-model overlap of top unmatched SAE features")
    lines.append(f"# top-K per model = {TOP_K}  |  tail for Jaccard = top-{JACCARD_PCT*100:.0f}%")
    lines.append(
        "# Best-pair search across all top-K × top-K combinations between "
        "each pair of models."
    )
    lines.append("")

    lines.append("## Feature picks per model")
    for m in MODELS:
        if m in picks:
            lines.append(f"  {m:<12} {picks[m]}")
    lines.append("")

    def fmt_matrix(label: str, key: str, val_key: str, pair_key: str) -> list[str]:
        header = f"{'':<12} " + " ".join(f"{m:>14}" for m in MODELS)
        rows = [f"## {label}", header]
        for m1 in MODELS:
            cells = [f"{m1:<12}"]
            for m2 in MODELS:
                if m1 == m2:
                    cells.append(f"{'1.000':>14}")
                    continue
                stats = best_by_pair.get((m1, m2)) or best_by_pair.get((m2, m1))
                if stats is None:
                    cells.append(f"{'n/a':>14}")
                    continue
                v = stats[val_key]
                pair = stats.get(pair_key)
                tag = f"{v:+.3f}" if key == "spearman" else f"{v:.3f}"
                if pair is not None:
                    tag = f"{tag}[{pair[0]}×{pair[1]}]"
                cells.append(f"{tag:>14}")
            rows.append(" ".join(cells))
        rows.append("")
        return rows

    lines.extend(fmt_matrix(
        "Best (signed-max-|r|) Spearman across top-K × top-K",
        key="spearman", val_key="max_abs_spearman",
        pair_key="max_abs_spearman_pair",
    ))
    lines.extend(fmt_matrix(
        f"Best top-{JACCARD_PCT*100:.0f}% Jaccard across top-K × top-K",
        key="jaccard", val_key="max_jaccard",
        pair_key="max_jaccard_pair",
    ))

    # Per-pair aligned row count
    lines.append("## Aligned row counts per model pair")
    for m1 in MODELS:
        for m2 in MODELS:
            if m1 >= m2:
                continue
            stats = best_by_pair.get((m1, m2)) or best_by_pair.get((m2, m1))
            if stats is None:
                continue
            lines.append(f"  {m1} × {m2}: {stats['n_aligned_rows']} rows")
    lines.append("")

    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────


def main() -> None:
    OUT_TXT.parent.mkdir(parents=True, exist_ok=True)

    ranking = json.loads(RANKING_JSON.read_text())
    picks = pick_top_unmatched(ranking, TOP_K)

    # Load per-model, per-feature activation maps
    print("Loading activation caches for top features...")
    loaded: dict[str, dict[int, dict[tuple[str, int], float]]] = {}
    for model, feats in picks.items():
        cache_key = MODEL_CACHE_KEY[model]
        loaded[model] = {
            fi: load_feature_activations(cache_key, fi) for fi in feats
        }
        total = sum(len(v) for v in loaded[model].values())
        print(f"  {model}: {len(feats)} features, {total} total row entries")

    # Compute overlap for every unordered pair (including self for sanity,
    # but we skip self in the final matrix)
    print("\nComputing pairwise overlap stats...")
    best_by_pair: dict[tuple[str, str], dict] = {}
    all_pair_details: dict[str, list[dict]] = {}
    for m1, m2 in combinations_with_replacement(MODELS, 2):
        if m1 == m2:
            continue
        best, all_pairs = best_pair_stats(loaded[m1], loaded[m2])
        best_by_pair[(m1, m2)] = best
        all_pair_details[f"{m1}__{m2}"] = all_pairs
        print(
            f"  {m1:<12} × {m2:<12}  "
            f"n={best['n_aligned_rows']:>5}  "
            f"max|r|={best['max_abs_spearman']:+.3f}  "
            f"maxJ={best['max_jaccard']:.3f}"
        )

    # Serialize
    full = {
        "picks": picks,
        "best_by_pair": {f"{a}__{b}": v for (a, b), v in best_by_pair.items()},
        "all_pair_details": all_pair_details,
        "config": {
            "top_k": TOP_K,
            "jaccard_tail_pct": JACCARD_PCT,
        },
    }
    OUT_JSON.write_text(json.dumps(full, indent=2))

    report = format_report(picks, best_by_pair)
    OUT_TXT.write_text(report)
    print(f"\nWrote {OUT_TXT.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print()
    print(report)


if __name__ == "__main__":
    main()
