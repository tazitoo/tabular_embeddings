#!/usr/bin/env python3
"""Firing frequency of unmatched SAE features on winning rows.

For each (strong S, weak W, dataset D), this script:
  1. Determines which rows S wins on (from ablation sweep ``strong_wins``).
  2. Looks up S's unmatched features against W (from MNN matching).
  3. Counts how many of those unmatched features fire (activation > 0)
     on each winning row, using the concept activation cache.

No greedy search, no LOO importance, no ranking. Just: "this unmatched
feature is PRESENT on X% of the rows this model wins."

Aggregated per (weak model, task type), this gives a qualitative view of
what concepts are structurally missing from a weak model's predictions —
before any causal quantification.

Outputs:
    output/concept_labeling/unmatched_firing_frequency.json
    output/concept_labeling/unmatched_firing_frequency.txt

Figures:
    output/figures/unmatched_firing_frequency.pdf
    Copied to ~/src/tabular_embedding_paper/figures/4_results/ if present.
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
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "unmatched_firing_frequency.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "unmatched_firing_frequency.txt"
OUT_FIG = PROJECT_ROOT / "output" / "figures" / "unmatched_firing_frequency.pdf"
PAPER_FIG = Path.home() / "src" / "tabular_embedding_paper" / "figures" / "4_results"

MODEL_NORM = {
    "carte": "CARTE", "mitra": "Mitra", "tabdpt": "TabDPT",
    "tabicl": "TabICL", "tabicl_v2": "TabICL-v2", "tabpfn": "TabPFN",
}
CACHE_KEY = {v: k for k, v in MODEL_NORM.items()}
MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]

TOP_PER_BUCKET = 20


# ── Data loading ─────────────────────────────────────────────────────────


def load_task_types() -> dict[str, str]:
    return {
        name: info["task_type"]
        for name, info in json.loads(SPLITS_PATH.read_text()).items()
    }


def load_unmatched(strong: str, weak: str) -> set[int]:
    """Return the set of strong-model feature indices unmatched to weak."""
    matching = json.loads(MATCHING_JSON.read_text())
    # Pairs are stored alphabetical; determine which side is "a" vs "b"
    a, b = sorted([strong, weak])
    pair_key = f"{a}__{b}"
    pair = matching["pairs"].get(pair_key)
    if pair is None:
        return set()
    if strong == a:
        return set(pair["unmatched_a"])
    else:
        return set(pair["unmatched_b"])


def load_activations_for_dataset(
    model_cache: str, dataset: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load (activations, row_indices) for one model × dataset from cache."""
    path = CACHE_DIR / model_cache / f"{dataset}.npz"
    if not path.exists():
        return None
    d = np.load(path, allow_pickle=True)
    return d["activations"], d["row_indices"]


def load_winning_rows(strong: str, weak: str, dataset: str) -> set[int]:
    """Return original row_indices where strong beat weak on this dataset."""
    strong_ck = CACHE_KEY[strong]
    weak_ck = CACHE_KEY[weak]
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


# ── Main analysis ────────────────────────────────────────────────────────


def compute_firing_frequencies(task_types: dict[str, str]) -> dict:
    """For each (strong, weak, task), compute per-feature firing frequency
    on winning rows.

    Returns nested dict:
        {weak: {task: {
            "total_winning_rows": int,
            "n_datasets": int,
            "features": [
                {"strong": str, "feat_idx": int,
                 "n_firing": int, "freq": float, "n_datasets_present": int},
                ...
            ]
        }}}
    """
    # Pre-load matching data once
    matching = json.loads(MATCHING_JSON.read_text())

    # Collect all datasets per task
    datasets_by_task: dict[str, list[str]] = defaultdict(list)
    for ds, task in task_types.items():
        datasets_by_task[task].append(ds)

    result: dict = {}
    for weak in MODELS:
        result[weak] = {}
        for task in ("classification", "regression"):
            datasets = datasets_by_task[task]
            # Accumulate per (strong, feat_idx)
            feat_fire: dict[tuple[str, int], int] = defaultdict(int)
            feat_datasets: dict[tuple[str, int], set] = defaultdict(set)
            total_win_rows = 0
            ds_count = 0

            for strong in MODELS:
                if strong == weak:
                    continue

                # Get unmatched features for this pair
                a, b = sorted([strong, weak])
                pair_key = f"{a}__{b}"
                pair = matching["pairs"].get(pair_key)
                if pair is None:
                    continue
                if strong == a:
                    unmatched = set(pair["unmatched_a"])
                else:
                    unmatched = set(pair["unmatched_b"])

                strong_ck = CACHE_KEY[strong]

                for ds in datasets:
                    # Load activations from cache
                    cache_data = load_activations_for_dataset(strong_ck, ds)
                    if cache_data is None:
                        continue
                    acts, cache_ri = cache_data

                    # Build row_idx -> cache_position map
                    ri_to_pos = {int(cache_ri[i]): i for i in range(len(cache_ri))}

                    # Get winning rows
                    win_rows = load_winning_rows(strong, weak, ds)
                    if not win_rows:
                        continue

                    ds_count += 1

                    for row_idx in win_rows:
                        pos = ri_to_pos.get(row_idx)
                        if pos is None:
                            continue
                        total_win_rows += 1
                        row_acts = acts[pos]
                        for fi in unmatched:
                            if fi < len(row_acts) and row_acts[fi] > 0:
                                feat_fire[(strong, fi)] += 1
                                feat_datasets[(strong, fi)].add(ds)

            # Sort by firing count
            ranked = sorted(feat_fire.items(), key=lambda kv: -kv[1])[:TOP_PER_BUCKET]
            features = []
            for (s, fi), n in ranked:
                features.append({
                    "strong": s,
                    "feat_idx": fi,
                    "n_firing": n,
                    "freq": n / total_win_rows if total_win_rows else 0.0,
                    "n_datasets_present": len(feat_datasets[(s, fi)]),
                })

            result[weak][task] = {
                "total_winning_rows": total_win_rows,
                "n_datasets": ds_count,
                "features": features,
            }
            print(
                f"  weak={weak} {task}: {total_win_rows} winning rows "
                f"across {ds_count} (strong, dataset) combos, "
                f"{len(feat_fire)} distinct unmatched features firing"
            )

    return result


# ── Reporting ────────────────────────────────────────────────────────────


def format_report(result: dict) -> str:
    lines: list[str] = []
    lines.append("# Unmatched feature firing frequency on winning rows")
    lines.append("# For each weak model W and task type, the top-20 unmatched")
    lines.append("# features (from any strong model) ranked by how often they")
    lines.append("# fire (activation > 0) on rows where the strong model wins.")
    lines.append("# No ablation selection, no importance ranking — just presence.")
    lines.append("#")
    lines.append("# freq = n_firing / total_winning_rows_against_W_for_this_task")
    lines.append("# n_ds = distinct datasets where this feature fires on winning rows")
    lines.append("")

    for weak in MODELS:
        lines.append(f"{'=' * 78}")
        lines.append(f"WEAK = {weak}")
        lines.append(f"{'=' * 78}")
        for task in ("classification", "regression"):
            b = result[weak].get(task)
            if not b:
                continue
            lines.append("")
            lines.append(
                f"-- {task.upper()}  ({weak} lost {b['total_winning_rows']} rows total)")
            lines.append(
                f"   {'strong':<12} {'feat':>5} {'n_fire':>7} {'freq':>7} {'n_ds':>5}")
            for f in b["features"]:
                lines.append(
                    f"   {f['strong']:<12} {f['feat_idx']:>5} "
                    f"{f['n_firing']:>7} {f['freq']*100:>6.1f}% "
                    f"{f['n_datasets_present']:>5}")
        lines.append("")
    return "\n".join(lines)


# ── Figure ───────────────────────────────────────────────────────────────


def plot_firing_frequency(result: dict) -> plt.Figure:
    """Heatmap: for each weak model (rows) × task type (columns),
    show the top-5 most-frequently-firing unmatched features with
    their owning strong model and frequency."""

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    fig.suptitle(
        "Unmatched feature presence on winning rows\n"
        "(firing frequency, no ablation ranking)",
        fontsize=13, fontweight="bold",
    )

    for ax_idx, task in enumerate(("classification", "regression")):
        ax = axes[ax_idx]
        ax.set_title(task.capitalize(), fontsize=12, fontweight="bold")

        y_labels = []
        x_data = []  # list of lists of (label, freq)
        max_n = 5

        for weak in MODELS:
            b = result[weak].get(task)
            if not b or not b["features"]:
                continue
            y_labels.append(weak)
            top = b["features"][:max_n]
            SHORT = {"TabPFN": "PFN", "TabICL": "ICL", "TabICL-v2": "ICLv2",
                     "TabDPT": "DPT", "Mitra": "Mit", "CARTE": "CRT"}
            x_data.append([
                (f"{SHORT.get(f['strong'], f['strong'][:5])} f{f['feat_idx']}", f["freq"]) for f in top
            ])

        n_weak = len(y_labels)
        if n_weak == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            continue

        # Build matrix
        mat = np.zeros((n_weak, max_n))
        labels = [["" for _ in range(max_n)] for _ in range(n_weak)]
        for i, row in enumerate(x_data):
            for j, (lbl, freq) in enumerate(row):
                mat[i, j] = freq * 100
                labels[i][j] = lbl

        im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0,
                        vmax=min(100, mat.max() * 1.2))
        ax.set_yticks(range(n_weak))
        ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")
        ax.set_xticks(range(max_n))
        ax.set_xticklabels([f"#{k+1}" for k in range(max_n)], fontsize=9)
        ax.set_xlabel("Rank (by firing frequency)", fontsize=10)

        for i in range(n_weak):
            for j in range(max_n):
                v = mat[i, j]
                if v > 0:
                    lbl = labels[i][j]
                    color = "white" if v > mat.max() * 0.6 else "black"
                    ax.text(j, i, f"{lbl}\n{v:.0f}%", ha="center", va="center",
                            fontsize=7, color=color, fontweight="bold")

        for i in range(n_weak + 1):
            ax.axhline(i - 0.5, color="white", linewidth=1.5)
        for j in range(max_n + 1):
            ax.axvline(j - 0.5, color="white", linewidth=1.5)

    plt.tight_layout()
    return fig


# ── Main ─────────────────────────────────────────────────────────────────


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    task_types = load_task_types()
    print(f"Loaded {len(task_types)} datasets")

    print("Computing firing frequencies...")
    result = compute_firing_frequencies(task_types)

    OUT_JSON.write_text(json.dumps(result, indent=2))
    print(f"\nWrote {OUT_JSON.relative_to(PROJECT_ROOT)}")

    report = format_report(result)
    OUT_TXT.write_text(report)
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")

    print("Plotting...")
    fig = plot_firing_frequency(result)
    fig.savefig(OUT_FIG, bbox_inches="tight", dpi=150)
    fig.savefig(OUT_FIG.with_suffix(".png"), bbox_inches="tight", dpi=150)
    print(f"Wrote {OUT_FIG.relative_to(PROJECT_ROOT)}")

    if PAPER_FIG.exists():
        paper_path = PAPER_FIG / "unmatched_firing_frequency.pdf"
        fig.savefig(paper_path, bbox_inches="tight", dpi=150)
        print(f"Copied to {paper_path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
