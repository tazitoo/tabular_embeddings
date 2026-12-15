#!/usr/bin/env python3
"""
Concept ablation analysis: which labeled concept groups are most frequently
selected during ablation (i.e., what makes strong models strong)?

Usage:
    python -m scripts.concepts.concept_ablation_analysis
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

SWEEP_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
CONCEPT_LABELS_FILE = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
OUTPUT_MD = PROJECT_ROOT / "docs" / "analysis" / "2026-04-09-concept-ablation-analysis.md"

EXCLUDE = {"hyperfast", "tabula8b"}

DISPLAY = {
    "tabpfn": "TabPFN",
    "mitra": "Mitra",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabdpt": "TabDPT",
    "carte": "CARTE",
}

# Thematic categories for concept labels (regex patterns to bucket them)
CATEGORIES = [
    ("magnitude / scale", re.compile(
        r"magnitude|scale|absolute|large value|elevated|high.*value|low.*value|"
        r"broad.*elevation|compress|narrow.*range|overall.*level|amplitude", re.I)),
    ("sparsity / zeros", re.compile(
        r"spar|zero|binary|indicator|count.*zero|zero.*count|inactive|dormant", re.I)),
    ("within-row spread / range", re.compile(
        r"within.row|spread|range|variability|variance|heterogeneous|dynamic range|"
        r"narrow.*spread|wide.*spread|intra.row|peak.*value|outlier.*peak", re.I)),
    ("outlier / anomaly", re.compile(
        r"outlier|anomaly|extreme|unusual|rare|atypical|tail|far from", re.I)),
    ("distribution shape", re.compile(
        r"distribution|skew|asymmetr|bimodal|peaked|symmetric|shape", re.I)),
    ("PCA / principal component", re.compile(
        r"pca|principal component|first pc|dominant axis|orthogon|projection", re.I)),
    ("decision boundary / class", re.compile(
        r"decision boundary|class|near.boundary|majority class|minority|borderline|"
        r"informative|mutual information|prediction", re.I)),
    ("categorical / mixed type", re.compile(
        r"categorical|category|categor|mixed.type|ordinal|mixed type", re.I)),
    ("density / neighborhood", re.compile(
        r"density|neighborhood|cluster|local|similar|nearest|dense|centroid", re.I)),
    ("low-magnitude / baseline", re.compile(
        r"low.*magnitude|baseline|typical|prototypical|common|average|near.*center|"
        r"below.average|center of", re.I)),
]


def categorize_label(label: str) -> str:
    if not label:
        return "uncategorized"
    for cat_name, pattern in CATEGORIES:
        if pattern.search(label):
            return cat_name
    return "other"


def build_feature_to_group(concept_groups: dict) -> dict[tuple[str, int], str]:
    """Build a mapping (model_key, feat_idx) -> group_id."""
    feat_to_group: dict[tuple[str, int], str] = {}
    # Normalize model names: concept labels may use display names
    model_name_map = {v: k for k, v in DISPLAY.items()}
    # Also accept lowercase pass-through
    for gid, group in concept_groups.items():
        for member in group["members"]:
            model_raw, feat_idx = member[0], int(member[1])
            # Normalize to lowercase snake_case key
            model_key = model_name_map.get(model_raw, model_raw.lower().replace("-", "_"))
            feat_to_group[(model_key, feat_idx)] = gid
    return feat_to_group


def load_ablation_sweep(sweep_dir: Path, feat_to_group: dict) -> list[dict]:
    """Load all ablation NPZ files, mapping features to concept groups."""
    records = []
    for pair_dir in sorted(sweep_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        parts = pair_dir.name.split("_vs_")
        if len(parts) != 2:
            continue
        model_a, model_b = parts
        if model_a in EXCLUDE or model_b in EXCLUDE:
            continue

        for npz_path in sorted(pair_dir.glob("*.npz")):
            try:
                data = np.load(npz_path, allow_pickle=True)
            except Exception:
                continue

            if "strong_model" not in data or "selected_features" not in data:
                continue

            strong = str(data["strong_model"])
            weak = str(data["weak_model"])
            if strong in EXCLUDE or weak in EXCLUDE:
                continue

            n_strong_wins = int(data.get("n_strong_wins", 0))
            if n_strong_wins == 0:
                continue

            selected = data["selected_features"]  # shape (n_rows, max_k)
            optimal_k = data["optimal_k"]         # shape (n_rows,)
            strong_wins = data["strong_wins"]      # shape (n_rows,) bool
            gap_closed = data["gap_closed"]        # shape (n_rows,)

            dataset = npz_path.stem

            # Collect per-row group selections (only for rows where strong wins)
            matched_groups: list[str] = []
            unmatched_count = 0

            for row_i in range(len(optimal_k)):
                if not strong_wins[row_i]:
                    continue
                k = int(optimal_k[row_i])
                feats = selected[row_i, :k]
                for f in feats:
                    key = (strong, int(f))
                    gid = feat_to_group.get(key)
                    if gid is not None:
                        matched_groups.append(gid)
                    else:
                        unmatched_count += 1

            records.append({
                "pair": pair_dir.name,
                "strong": strong,
                "weak": weak,
                "dataset": dataset,
                "matched_groups": matched_groups,
                "unmatched_count": unmatched_count,
                "mean_gap_closed": float(data.get("mean_gap_closed", np.nan)),
                "n_rows": n_strong_wins,
            })

    return records


def top_groups(
    counter: dict[str, int],
    concept_groups: dict,
    n: int = 30,
) -> list[tuple[str, int, str]]:
    """Return top-n (group_id, count, label) sorted by count."""
    sorted_items = sorted(counter.items(), key=lambda x: -x[1])
    result = []
    for gid, cnt in sorted_items[:n]:
        label = concept_groups.get(gid, {}).get("label", "UNLABELED")
        result.append((gid, cnt, label))
    return result


def main():
    print("Loading concept labels...")
    with open(CONCEPT_LABELS_FILE) as f:
        concept_data = json.load(f)
    concept_groups = concept_data["concept_groups"]
    print(f"  {len(concept_groups)} concept groups loaded")

    feat_to_group = build_feature_to_group(concept_groups)
    print(f"  {len(feat_to_group)} (model, feat_idx) -> group mappings")

    print("Loading ablation sweep data...")
    records = load_ablation_sweep(SWEEP_DIR, feat_to_group)
    print(f"  {len(records)} (pair, dataset) entries loaded")

    # ── Global aggregation ──────────────────────────────────────────────────
    global_counter: dict[str, int] = defaultdict(int)
    # Counters for when each model is STRONG and WEAK
    strong_counters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    weak_counters: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    total_matched = 0
    total_unmatched = 0

    for rec in records:
        strong = rec["strong"]
        weak = rec["weak"]
        for gid in rec["matched_groups"]:
            global_counter[gid] += 1
            strong_counters[strong][gid] += 1
            weak_counters[weak][gid] += 1
            total_matched += 1
        total_unmatched += rec["unmatched_count"]

    print(f"  Total matched feature selections: {total_matched:,}")
    print(f"  Total unmatched (no concept group): {total_unmatched:,}")
    print(f"  Match rate: {100*total_matched/(total_matched+total_unmatched):.1f}%")

    # ── Thematic category breakdown of top 100 ──────────────────────────────
    top100 = top_groups(global_counter, concept_groups, n=100)
    category_counts: dict[str, int] = defaultdict(int)
    for gid, cnt, label in top100:
        cat = categorize_label(label)
        category_counts[cat] += cnt

    # ── Build markdown ───────────────────────────────────────────────────────
    lines = []
    lines.append("# Concept Ablation Analysis: What Makes Strong Models Strong")
    lines.append("")
    lines.append("**Date:** 2026-04-09  ")
    lines.append("**Ablation sweep:** all 16 model pairs, ~50 datasets each  ")
    lines.append(f"**Concept groups:** {len(concept_groups)} labeled groups  ")
    lines.append(f"**Total ablated feature selections (matched):** {total_matched:,}  ")
    lines.append(f"**Unmatched (feature not in any cross-model group):** {total_unmatched:,}  ")
    lines.append(f"**Match rate:** {100*total_matched/(total_matched+total_unmatched):.1f}%")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ── Section 1: Top 30 globally ──────────────────────────────────────────
    lines.append("## 1. Top 30 Most-Ablated Concept Groups (Global)")
    lines.append("")
    lines.append("These are the concepts most frequently zeroed out across all model pairs "
                 "and datasets to close the strong→weak prediction gap.")
    lines.append("")
    lines.append("| Rank | Group ID | Count | Category | Label (truncated to 120 chars) |")
    lines.append("|------|----------|-------|----------|-------------------------------|")

    top30 = top_groups(global_counter, concept_groups, n=30)
    for rank, (gid, cnt, label) in enumerate(top30, 1):
        cat = categorize_label(label)
        label_short = label[:120] + "…" if len(label) > 120 else label
        lines.append(f"| {rank} | {gid} | {cnt:,} | {cat} | {label_short} |")

    lines.append("")

    # ── Section 2: Per-model STRONG breakdown ──────────────────────────────
    lines.append("## 2. Per-Model: Top 15 Concepts When Model is STRONG")
    lines.append("")
    lines.append("When a model is the strong model and we ablate it, what concept groups "
                 "are most frequently targeted?")
    lines.append("")

    for model in sorted(strong_counters.keys()):
        counter = strong_counters[model]
        if not counter:
            continue
        display = DISPLAY.get(model, model)
        total = sum(counter.values())
        lines.append(f"### {display} as strong model ({total:,} total selections)")
        lines.append("")
        lines.append("| Rank | Count | % | Category | Label |")
        lines.append("|------|-------|---|----------|-------|")
        for rank, (gid, cnt, label) in enumerate(top_groups(counter, concept_groups, n=15), 1):
            cat = categorize_label(label)
            pct = 100 * cnt / total
            label_short = label[:100] + "…" if len(label) > 100 else label
            lines.append(f"| {rank} | {cnt:,} | {pct:.1f}% | {cat} | {label_short} |")
        lines.append("")

    # ── Section 3: Per-model WEAK breakdown ───────────────────────────────
    lines.append("## 3. Per-Model: Top 15 Concepts When Model is WEAK (concepts it LACKS)")
    lines.append("")
    lines.append("When a model is the weak model, the ablated features belong to the "
                 "strong model — these are the concepts the weak model lacks.")
    lines.append("")

    for model in sorted(weak_counters.keys()):
        counter = weak_counters[model]
        if not counter:
            continue
        display = DISPLAY.get(model, model)
        total = sum(counter.values())
        lines.append(f"### {display} as weak model ({total:,} total lacks)")
        lines.append("")
        lines.append("| Rank | Count | % | Category | Label |")
        lines.append("|------|-------|---|----------|-------|")
        for rank, (gid, cnt, label) in enumerate(top_groups(counter, concept_groups, n=15), 1):
            cat = categorize_label(label)
            pct = 100 * cnt / total
            label_short = label[:100] + "…" if len(label) > 100 else label
            lines.append(f"| {rank} | {cnt:,} | {pct:.1f}% | {cat} | {label_short} |")
        lines.append("")

    # ── Section 4: Thematic category breakdown ────────────────────────────
    lines.append("## 4. Thematic Category Breakdown (Top 100 Concepts)")
    lines.append("")
    lines.append("Grouping the top-100 most-ablated concepts into thematic clusters:")
    lines.append("")
    lines.append("| Category | Total Selections | % of Top-100 |")
    lines.append("|----------|------------------|--------------|")
    top100_total = sum(cnt for _, cnt, _ in top100)
    for cat, cnt in sorted(category_counts.items(), key=lambda x: -x[1]):
        pct = 100 * cnt / top100_total if top100_total > 0 else 0
        lines.append(f"| {cat} | {cnt:,} | {pct:.1f}% |")
    lines.append("")

    # ── Section 5: CARTE (weak most of the time) ─────────────────────────
    lines.append("## 5. What Makes CARTE Weak")
    lines.append("")
    lines.append("CARTE is the weak model in most pairings. When it loses, the stronger "
                 "model's ablated features reveal what CARTE lacks.")
    lines.append("")
    carte_weak = weak_counters.get("carte", {})
    if carte_weak:
        total = sum(carte_weak.values())
        lines.append(f"Total concept selections where CARTE is weak: {total:,}")
        lines.append("")
        lines.append("| Rank | Count | % | Category | Label |")
        lines.append("|------|-------|---|----------|-------|")
        for rank, (gid, cnt, label) in enumerate(top_groups(carte_weak, concept_groups, n=20), 1):
            cat = categorize_label(label)
            pct = 100 * cnt / total
            label_short = label[:110] + "…" if len(label) > 110 else label
            lines.append(f"| {rank} | {cnt:,} | {pct:.1f}% | {cat} | {label_short} |")
    else:
        lines.append("No data found for CARTE as weak model.")
    lines.append("")

    # Category breakdown for CARTE weak
    if carte_weak:
        carte_weak_top = top_groups(carte_weak, concept_groups, n=50)
        carte_cat: dict[str, int] = defaultdict(int)
        for _, cnt, label in carte_weak_top:
            carte_cat[categorize_label(label)] += cnt
        lines.append("**Category summary (top 50 concepts CARTE lacks):**")
        lines.append("")
        lines.append("| Category | Count |")
        lines.append("|----------|-------|")
        for cat, cnt in sorted(carte_cat.items(), key=lambda x: -x[1]):
            lines.append(f"| {cat} | {cnt:,} |")
        lines.append("")

    # ── Section 6: TabICL-v2 (strong most of the time) ───────────────────
    lines.append("## 6. What Makes TabICL-v2 Strong")
    lines.append("")
    lines.append("TabICL-v2 is strong most often. When it wins, these are the concepts "
                 "it relies on (most frequently ablated from it).")
    lines.append("")
    tabicl_v2_strong = strong_counters.get("tabicl_v2", {})
    if tabicl_v2_strong:
        total = sum(tabicl_v2_strong.values())
        lines.append(f"Total concept selections where TabICL-v2 is strong: {total:,}")
        lines.append("")
        lines.append("| Rank | Count | % | Category | Label |")
        lines.append("|------|-------|---|----------|-------|")
        for rank, (gid, cnt, label) in enumerate(
            top_groups(tabicl_v2_strong, concept_groups, n=20), 1
        ):
            cat = categorize_label(label)
            pct = 100 * cnt / total
            label_short = label[:110] + "…" if len(label) > 110 else label
            lines.append(f"| {rank} | {cnt:,} | {pct:.1f}% | {cat} | {label_short} |")
    else:
        lines.append("No data found for TabICL-v2 as strong model.")
    lines.append("")

    if tabicl_v2_strong:
        tabicl_top = top_groups(tabicl_v2_strong, concept_groups, n=50)
        tabicl_cat: dict[str, int] = defaultdict(int)
        for _, cnt, label in tabicl_top:
            tabicl_cat[categorize_label(label)] += cnt
        lines.append("**Category summary (top 50 concepts TabICL-v2 uses):**")
        lines.append("")
        lines.append("| Category | Count |")
        lines.append("|----------|-------|")
        for cat, cnt in sorted(tabicl_cat.items(), key=lambda x: -x[1]):
            lines.append(f"| {cat} | {cnt:,} |")
        lines.append("")

    # ── Footer ───────────────────────────────────────────────────────────
    lines.append("---")
    lines.append("")
    lines.append(f"*Generated by `scripts/concepts/concept_ablation_analysis.py`*")

    md_text = "\n".join(lines)
    OUTPUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MD.write_text(md_text + "\n")
    print(f"\nSaved to {OUTPUT_MD}")

    # Also print a brief console summary
    print(f"\n=== Top 10 globally ===")
    for rank, (gid, cnt, label) in enumerate(top30[:10], 1):
        cat = categorize_label(label)
        print(f"  {rank:2d}. [{cnt:5d}] ({cat}) {label[:80]}")


if __name__ == "__main__":
    main()
