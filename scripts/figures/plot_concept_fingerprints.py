#!/usr/bin/env python3
"""
Concept fingerprint figure: shows how each model's strength is distributed
across SAE concepts during ablation.

Panel A: Grouped bars — % of all winning rows attributed to each concept rank
         tier (#1, #2-5, #6-10, #11-20, #21+). Shows both model strength
         (total bar mass) and concentration (how dominant #1 is).

Panel B: Heatmap — per-model % of ablation selections for the top 15 globally
         most-ablated concept groups. Reveals architecture-specific fingerprints.

Usage:
    python -m scripts.figures.plot_concept_fingerprints
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import defaultdict
from pathlib import Path

from scripts._project_root import PROJECT_ROOT

# ── Config ───────────────────────────────────────────────────────────────

MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]

MODEL_NORM = {
    "carte": "CARTE", "hyperfast": "HyperFast", "mitra": "Mitra",
    "tabdpt": "TabDPT", "tabicl": "TabICL", "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
}

OUTPUT_DIR = PROJECT_ROOT / "output" / "figures"
PAPER_FIGURES_DIR = Path.home() / "src" / "tabular_embedding_paper" / "figures" / "4_results"


def shorten_label(full_label: str, max_len: int = 55) -> str:
    """Reduce a long concept label to a compact heatmap-friendly phrase.

    Takes the first clause or two, strips boilerplate, and caps length.
    """
    if not full_label:
        return "?"
    # Drop trailing descriptive clauses after em-dashes, periods, "Fires on"
    for sep in [" — ", ". Fires", ". Non-activating", ". Detects"]:
        if sep in full_label:
            full_label = full_label.split(sep)[0]
            break
    # Strip leading "Rows " for compactness
    label = full_label.strip()
    if label.lower().startswith("rows "):
        label = label[5:]
    if len(label) > max_len:
        label = label[:max_len].rsplit(" ", 1)[0] + "…"
    return label


# ── Data loading ─────────────────────────────────────────────────────────


def load_concept_groups():
    """Load concept groups and build (model, feat_idx) -> group_id index."""
    path = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
    with open(path) as f:
        groups = json.load(f)["concept_groups"]

    feat_to_group = {}
    for gid, g in groups.items():
        for model, fidx in g["members"]:
            feat_to_group[(model, fidx)] = gid

    return groups, feat_to_group


def load_ablation_data(feat_to_group):
    """Load ablation sweep and compute per-model concept usage.

    Returns:
        strong_first_concept: model -> {gid: n_rows} (first concept per row)
        strong_rows_total: model -> total winning rows
        strong_concepts: model -> {gid: total_selections} (all K concepts per row)
        strong_total: model -> total selections
    """
    strong_first_concept = defaultdict(lambda: defaultdict(int))
    strong_rows_total = defaultdict(int)
    strong_concepts = defaultdict(lambda: defaultdict(int))
    strong_total = defaultdict(int)

    abl_dir = PROJECT_ROOT / "output" / "ablation_sweep"
    for pair_dir in sorted(abl_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        for npz_path in pair_dir.glob("*.npz"):
            try:
                d = np.load(npz_path, allow_pickle=True)
                if "selected_features" not in d:
                    continue
                sm = MODEL_NORM.get(str(d["strong_model"]), str(d["strong_model"]))
                sel = d["selected_features"]
                fi = d["feature_indices"]
                sw = d["strong_wins"]
            except Exception:
                continue

            for ri in range(sel.shape[0]):
                if not sw[ri]:
                    continue
                strong_rows_total[sm] += 1

                # First concept for this row (Panel A)
                found_first = False
                for k in range(sel.shape[1]):
                    fidx = int(sel[ri, k])
                    if fidx < 0:
                        break
                    af = int(fi[fidx]) if fidx < len(fi) else fidx
                    gid = feat_to_group.get((sm, af))
                    if gid and gid != "0":
                        if not found_first:
                            strong_first_concept[sm][gid] += 1
                            found_first = True
                        strong_concepts[sm][gid] += 1
                        strong_total[sm] += 1

    return strong_first_concept, strong_rows_total, strong_concepts, strong_total


# ── Figure ───────────────────────────────────────────────────────────────


def plot_concept_fingerprints(
    groups, strong_first_concept, strong_rows_total,
    strong_concepts, strong_total,
):
    total_all_rows = sum(strong_rows_total[m] for m in MODELS)

    # ── Panel A data: row-based tiers as % of all rows ──
    conc_rows = {}
    for m in MODELS:
        counts = sorted(strong_first_concept[m].values(), reverse=True)
        conc_rows[m] = {
            "tier1": counts[0] / total_all_rows * 100 if counts else 0,
            "tier2_5": sum(counts[1:5]) / total_all_rows * 100,
            "tier6_10": sum(counts[5:10]) / total_all_rows * 100,
            "tier11_20": sum(counts[10:20]) / total_all_rows * 100,
            "rest": sum(counts[20:]) / total_all_rows * 100,
            "total_pct": strong_rows_total[m] / total_all_rows * 100,
            "n": len(counts),
        }

    # ── Panel B data: heatmap of top 15 global concepts ──
    global_counts = defaultdict(int)
    for m in MODELS:
        for gid, c in strong_concepts[m].items():
            global_counts[gid] += c
    top_gids = sorted(global_counts, key=global_counts.get, reverse=True)[:15]

    mat = np.zeros((len(top_gids), len(MODELS)))
    for i, gid in enumerate(top_gids):
        for j, m in enumerate(MODELS):
            t = strong_total[m]
            c = strong_concepts[m].get(gid, 0)
            mat[i, j] = c / t * 100 if t > 0 else 0

    # ── Figure layout ──
    # Use two separate gridspecs so Panel A and B have independent margins
    fig = plt.figure(figsize=(14, 9.5))
    gs_a = fig.add_gridspec(
        1, 1, left=0.06, right=0.95, top=0.95, bottom=0.68,
    )
    gs_b = fig.add_gridspec(
        1, 1, left=0.22, right=0.95, top=0.62, bottom=0.03,
    )

    # ── Panel A: Grouped bars ──
    ax_a = fig.add_subplot(gs_a[0])
    x = np.arange(len(MODELS))
    n_tiers = 5
    width = 0.15

    tiers = ["tier1", "tier2_5", "tier6_10", "tier11_20", "rest"]
    tier_labels = ["#1", "#2\u20135", "#6\u201310", "#11\u201320", "#21+"]
    tier_colors = ["#1a5276", "#2980b9", "#7fb3d8", "#bdd7ee", "#eaf2f8"]

    for t_i, (tier, label, color) in enumerate(
        zip(tiers, tier_labels, tier_colors)
    ):
        vals = [conc_rows[m][tier] for m in MODELS]
        offset = (t_i - (n_tiers - 1) / 2) * width
        ax_a.bar(
            x + offset, vals, width, label=label, color=color,
            edgecolor="white", linewidth=0.5,
        )
        for i, v in enumerate(vals):
            if v > 0:
                ax_a.text(
                    i + offset, v + 0.12, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold" if tier == "tier1" else "normal",
                    color="#333",
                )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(MODELS, fontsize=11, fontweight="bold")
    ax_a.set_ylabel("% of all winning rows", fontsize=10)
    ax_a.set_title(
        "A.  Rows Won by Primary Concept Rank "
        "(% of all winning rows across all pairs)",
        fontsize=12, fontweight="bold", loc="left",
    )
    ax_a.legend(
        loc="upper right", fontsize=8, ncol=1,
        title="Concept rank", title_fontsize=8.5,
        bbox_to_anchor=(1.0, 1.0),
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    for i, m in enumerate(MODELS):
        ax_a.annotate(
            f'{conc_rows[m]["total_pct"]:.0f}% total',
            xy=(i, max(conc_rows[m].values()) + 1.2),
            fontsize=8, ha="center", color="gray", style="italic",
        )

    # ── Panel B: Heatmap ──
    ax_b = fig.add_subplot(gs_b[0])

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "usage",
        ["#ffffff", "#e8f0fe", "#a4c8e8", "#4a90d9", "#1a5276"],
        N=256,
    )

    mat_sqrt = np.sqrt(mat)
    vmax_sqrt = np.sqrt(15)

    im = ax_b.imshow(
        mat_sqrt, cmap=cmap, aspect="auto", vmin=0, vmax=vmax_sqrt,
        interpolation="nearest",
    )

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if val >= 0.1:
                text = f"{val:.1f}" if val < 10 else f"{val:.0f}"
                color = (
                    "white" if val > 4
                    else ("black" if val > 0.3 else "#999999")
                )
                fontweight = "bold" if val > 5 else "normal"
                fontsize = 10 if val > 5 else 8
                ax_b.text(
                    j, i, text, ha="center", va="center",
                    color=color, fontsize=fontsize, fontweight=fontweight,
                )

    y_labels = [shorten_label(groups[gid].get("label", "")) for gid in top_gids]
    ax_b.set_yticks(range(len(top_gids)))
    ax_b.set_yticklabels(y_labels, fontsize=8.5)
    ax_b.set_xticks(range(len(MODELS)))
    ax_b.set_xticklabels(MODELS, fontsize=11, fontweight="bold")
    ax_b.set_title(
        "B.  Concept Fingerprint: % of ablation selections "
        "per concept (when strong)",
        fontsize=12, fontweight="bold", loc="left",
    )

    for i in range(mat.shape[0] + 1):
        ax_b.axhline(i - 0.5, color="white", linewidth=1.5)
    for j in range(mat.shape[1] + 1):
        ax_b.axvline(j - 0.5, color="white", linewidth=1.5)

    return fig


# ── Main ─────────────────────────────────────────────────────────────────


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if PAPER_FIGURES_DIR.exists():
        PAPER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading concept groups...")
    groups, feat_to_group = load_concept_groups()

    print("Loading ablation data...")
    (strong_first_concept, strong_rows_total,
     strong_concepts, strong_total) = load_ablation_data(feat_to_group)

    total = sum(strong_rows_total[m] for m in MODELS)
    print(f"Total winning rows: {total}")
    for m in MODELS:
        n = strong_rows_total[m]
        print(f"  {m}: {n} rows ({n/total*100:.1f}%)")

    print("Plotting...")
    fig = plot_concept_fingerprints(
        groups, strong_first_concept, strong_rows_total,
        strong_concepts, strong_total,
    )

    save_dirs = [OUTPUT_DIR]
    if PAPER_FIGURES_DIR.exists():
        save_dirs.append(PAPER_FIGURES_DIR)

    for d in save_dirs:
        for ext in ("pdf", "png"):
            path = d / f"concept_fingerprints.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=150)
            print(f"  Saved {path}")

    plt.close(fig)


if __name__ == "__main__":
    main()
