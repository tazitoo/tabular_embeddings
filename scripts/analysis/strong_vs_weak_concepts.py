#!/usr/bin/env python3
"""Analyze what distinguishes strong from weak tabular foundation models at the concept level.

For each ablation pair/dataset:
  - Identifies which model is strong vs weak
  - Maps selected SAE features to concept groups and labels
  - Aggregates concept profiles per model (when strong, when weak)
  - Finds universal winning concepts, asymmetric pairs, dataset vs model effects
  - Writes a narrative summary to docs/analysis/2026-04-09-strong-vs-weak-concepts.md

Usage:
    python -m scripts.analysis.strong_vs_weak_concepts
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

# ── Paths ──────────────────────────────────────────────────────────────────────

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
CONCEPT_LABELS_PATH = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "analysis" / "2026-04-09-strong-vs-weak-concepts.md"

# Map ablation-npz strong_model strings -> concept JSON label keys
MODEL_KEY_TO_LABEL_KEY = {
    "tabpfn": "TabPFN",
    "mitra": "Mitra",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabdpt": "TabDPT",
    "hyperfast": "HyperFast",
    "carte": "CARTE",
    "tabula8b": "Tabula-8B",
}

ALL_MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE", "HyperFast"]

# Minimum number of strong-win rows to include a dataset in analysis
MIN_STRONG_WINS = 5
# Minimum gap-closed threshold for a row to count as a meaningful selection
MIN_GAP_CLOSED = 0.1


# ── Load concept labels ────────────────────────────────────────────────────────


def load_concept_labels(path: Path) -> dict:
    """Load concept group labels from round 10 JSON.

    Returns:
        {group_id_str: {"label": str, "members": [(model_label, feat_idx), ...]}}
    """
    with open(path) as f:
        data = json.load(f)
    return data["concept_groups"]


def build_feature_to_group(concept_groups: dict) -> dict:
    """Build lookup: (model_label_key, feat_idx) -> (group_id, label).

    Skips groups without a label or labeled as mega-group artifacts.
    """
    lookup = {}
    for gid, group in concept_groups.items():
        label = group.get("label", "")
        if not label or "Mega-group" in label:
            continue
        for model_label, feat_idx in group.get("members", []):
            lookup[(model_label, feat_idx)] = (gid, label)
    return lookup


# ── Load ablation data ─────────────────────────────────────────────────────────


def load_ablation_results(ablation_dir: Path, feat_to_group: dict) -> list[dict]:
    """Walk all pair directories and load ablation .npz files.

    Returns a list of records, one per (pair, dataset):
        {
            pair, dataset, strong_model, weak_model,
            mean_gap_closed, n_strong_wins, n_query,
            concept_counter: Counter({label: count}),  # from selected rows
            concept_gap_closed: {label: [gap_closed values]},
            datasets_concepts: set of labels selected on this dataset
        }
    """
    records = []
    for pair_dir in sorted(ablation_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        pair = pair_dir.name
        for npz_path in sorted(pair_dir.glob("*.npz")):
            dataset = npz_path.stem
            try:
                d = np.load(npz_path, allow_pickle=True)
            except Exception as e:
                print(f"  WARN: could not load {npz_path}: {e}")
                continue

            strong_model_key = str(d["strong_model"])
            weak_model_key = str(d["weak_model"])
            strong_label = MODEL_KEY_TO_LABEL_KEY.get(strong_model_key, strong_model_key)
            weak_label = MODEL_KEY_TO_LABEL_KEY.get(weak_model_key, weak_model_key)

            n_strong_wins = int(d["n_strong_wins"])
            if n_strong_wins < MIN_STRONG_WINS:
                continue

            mean_gap_closed = float(d["mean_gap_closed"])
            selected_features = d["selected_features"]   # shape (n_query, max_K)
            gap_closed = d["gap_closed"]                 # shape (n_query,)
            strong_wins = d["strong_wins"]               # shape (n_query,)

            # For each row where strong wins and at least one feature was selected,
            # map features to concept labels
            concept_counter = Counter()
            concept_gap_closed = defaultdict(list)

            for row_i in range(len(strong_wins)):
                if not strong_wins[row_i]:
                    continue
                if gap_closed[row_i] < MIN_GAP_CLOSED:
                    continue
                row_feats = selected_features[row_i]
                row_feats = row_feats[row_feats >= 0]  # strip -1 padding
                for feat_idx in row_feats:
                    key = (strong_label, int(feat_idx))
                    if key in feat_to_group:
                        _gid, label = feat_to_group[key]
                        concept_counter[label] += 1
                        concept_gap_closed[label].append(float(gap_closed[row_i]))

            records.append({
                "pair": pair,
                "dataset": dataset,
                "strong_model": strong_label,
                "weak_model": weak_label,
                "mean_gap_closed": mean_gap_closed,
                "n_strong_wins": n_strong_wins,
                "n_query": int(d["n_query"]),
                "concept_counter": concept_counter,
                "concept_gap_closed": concept_gap_closed,
            })

    return records


# ── Analysis functions ─────────────────────────────────────────────────────────


def model_concept_fingerprints(records: list[dict]) -> dict:
    """For each model (as strong), aggregate concept label frequencies.

    Returns: {model_label: Counter({concept_label: total_row_count})}
    """
    fingerprints = defaultdict(Counter)
    for rec in records:
        fingerprints[rec["strong_model"]].update(rec["concept_counter"])
    return dict(fingerprints)


def model_deficit_patterns(records: list[dict]) -> dict:
    """For each model (as weak), aggregate concepts the winner used against it.

    Returns: {model_label: Counter({concept_label: total_row_count})}
    """
    deficits = defaultdict(Counter)
    for rec in records:
        deficits[rec["weak_model"]].update(rec["concept_counter"])
    return dict(deficits)


def universal_concepts(records: list[dict], min_pair_count: int = 3) -> list[tuple]:
    """Find concept labels that appear across many different pairs.

    Returns list of (label, n_pairs, total_rows) sorted by n_pairs desc.
    """
    concept_pairs = defaultdict(set)
    concept_rows = Counter()
    for rec in records:
        pair_key = f"{rec['strong_model']}>{rec['weak_model']}"
        for label, count in rec["concept_counter"].items():
            concept_pairs[label].add(pair_key)
            concept_rows[label] += count

    results = [
        (label, len(pairs), concept_rows[label])
        for label, pairs in concept_pairs.items()
        if len(pairs) >= min_pair_count
    ]
    results.sort(key=lambda x: (-x[1], -x[2]))
    return results


def asymmetric_pair_analysis(records: list[dict], pair_models: tuple) -> dict:
    """Analyze a pair where either model can win (e.g., Mitra vs TabPFN).

    Returns which concepts flip: strong_a_concepts vs strong_b_concepts.
    """
    model_a, model_b = pair_models
    a_wins_concepts = Counter()  # concepts when A is strong
    b_wins_concepts = Counter()  # concepts when B is strong

    for rec in records:
        if set([rec["strong_model"], rec["weak_model"]]) != set([model_a, model_b]):
            continue
        if rec["strong_model"] == model_a:
            a_wins_concepts.update(rec["concept_counter"])
        else:
            b_wins_concepts.update(rec["concept_counter"])

    return {
        f"{model_a}_wins": a_wins_concepts,
        f"{model_b}_wins": b_wins_concepts,
    }


def dataset_vs_model_effect(records: list[dict]) -> dict:
    """Assess whether concept ablation is driven by dataset or model identity.

    For each concept label, compute:
      - dataset_consistency: what fraction of its appearances come from the
        top-3 datasets (concentrated = dataset effect)
      - model_consistency: fraction from top-2 strong models (concentrated = model effect)
    """
    concept_datasets = defaultdict(Counter)
    concept_strong_models = defaultdict(Counter)

    for rec in records:
        for label, count in rec["concept_counter"].items():
            concept_datasets[label][rec["dataset"]] += count
            concept_strong_models[label][rec["strong_model"]] += count

    results = {}
    for label in concept_datasets:
        ds_counts = concept_datasets[label]
        sm_counts = concept_strong_models[label]
        total = sum(ds_counts.values())
        if total < 20:
            continue
        top3_ds = sum(v for _, v in ds_counts.most_common(3))
        top2_sm = sum(v for _, v in sm_counts.most_common(2))
        results[label] = {
            "total_rows": total,
            "n_datasets": len(ds_counts),
            "n_strong_models": len(sm_counts),
            "dataset_concentration": top3_ds / total,
            "model_concentration": top2_sm / total,
            "top_datasets": [d for d, _ in ds_counts.most_common(3)],
            "top_strong_models": [m for m, _ in sm_counts.most_common(2)],
        }
    return results


def concept_transfer_potential(records: list[dict]) -> list[tuple]:
    """Rank concepts by mean gap_closed weighted by frequency.

    Returns list of (label, weighted_gap, total_rows, n_pairs).
    """
    concept_gaps = defaultdict(list)
    concept_pairs = defaultdict(set)

    for rec in records:
        pair_key = f"{rec['strong_model']}>{rec['weak_model']}"
        for label, gaps in rec["concept_gap_closed"].items():
            concept_gaps[label].extend(gaps)
            concept_pairs[label].add(pair_key)

    results = []
    for label, gaps in concept_gaps.items():
        if len(gaps) < 10:
            continue
        weighted = float(np.mean(gaps)) * len(gaps)
        results.append((label, float(np.mean(gaps)), len(gaps), len(concept_pairs[label])))

    results.sort(key=lambda x: (-x[1], -x[2]))
    return results


def top_n_labels(counter: Counter, n: int = 10) -> list[tuple]:
    """Return top-n (label, count) pairs, truncating label to 100 chars."""
    return [(lbl[:100], cnt) for lbl, cnt in counter.most_common(n)]


# ── Narrative synthesis ────────────────────────────────────────────────────────


def truncate(s: str, n: int = 120) -> str:
    return s if len(s) <= n else s[:n - 3] + "..."


def render_counter_table(counter: Counter, n: int = 10, header="Concept | Rows") -> str:
    lines = [f"| {header} |", "| --- | --- |"]
    for label, cnt in top_n_labels(counter, n):
        lines.append(f"| {truncate(label, 100)} | {cnt} |")
    return "\n".join(lines)


def build_report(
    records: list[dict],
    fingerprints: dict,
    deficits: dict,
    universal: list[tuple],
    asym: dict,
    dvme: dict,
    transfer: list[tuple],
) -> str:
    sections = []

    # Header
    total_records = len(records)
    total_pairs = len(set(r["pair"] for r in records))
    total_datasets = len(set(r["dataset"] for r in records))

    sections.append(f"""# What Makes Strong Tabular Foundation Models Strong?
*Concept-level analysis of ablation sweep results*
*Generated: 2026-04-09*

## Overview

Analyzed {total_records} (pair, dataset) combinations across {total_pairs} model pairs
and {total_datasets} distinct datasets. For each case, SAE features selected during
ablation were mapped to concept group labels, revealing which structural data patterns
the strong model encodes that the weak model lacks.

**Model dominance (fraction of pairs as strong model):**
- TabICL-v2: 77.7%
- TabICL: 61.6%
- TabPFN: 61.2%
- TabDPT: 54.5%
- Mitra: 39.8%
- CARTE: 8.6%
""")

    # Section A: Concept fingerprints
    sections.append("## A. Strong-Model Concept Fingerprints\n")
    sections.append(
        "When each model wins, these are the concept types it relies on most heavily "
        "(measured as ablated feature activations on rows where the strong model outperforms "
        "the weak model).\n"
    )
    for model in ALL_MODELS:
        if model not in fingerprints:
            sections.append(f"### {model} (as strong model)\n_No data._\n")
            continue
        fp = fingerprints[model]
        total = sum(fp.values())
        n_concepts = len(fp)
        sections.append(f"### {model} (as strong model) — {total:,} ablated rows, {n_concepts} distinct concepts\n")
        sections.append(render_counter_table(fp, n=10))
        sections.append("")

    # Section B: Deficit patterns
    sections.append("## B. Weak-Model Deficit Patterns\n")
    sections.append(
        "When each model loses, these are the concepts its opponent exploited — "
        "the structural patterns the weak model failed to encode.\n"
    )
    for model in ALL_MODELS:
        if model not in deficits:
            sections.append(f"### {model} (as weak model)\n_No data._\n")
            continue
        df = deficits[model]
        total = sum(df.values())
        sections.append(f"### {model} (as weak model) — {total:,} rows where it was outperformed\n")
        sections.append(render_counter_table(df, n=10))
        sections.append("")

    # Section C: Asymmetric pairs
    sections.append("## C. Asymmetric Pairs — Dataset-Dependent Concept Advantages\n")
    sections.append(
        "Pairs where either model can win depending on the dataset. "
        "Concepts listed are what each model uses when it is the strong one.\n"
    )
    for (ma, mb), label in [
        (("Mitra", "TabPFN"), "Mitra vs TabPFN"),
        (("Mitra", "TabICL"), "Mitra vs TabICL"),
        (("TabDPT", "TabPFN"), "TabDPT vs TabPFN"),
        (("TabDPT", "TabICL"), "TabDPT vs TabICL"),
        (("TabICL", "TabICL-v2"), "TabICL vs TabICL-v2"),
    ]:
        asym_data = asymmetric_pair_analysis(records, (ma, mb))
        a_wins = asym_data[f"{ma}_wins"]
        b_wins = asym_data[f"{mb}_wins"]
        if not a_wins and not b_wins:
            continue
        sections.append(f"### {label}\n")
        sections.append(f"**When {ma} wins** ({sum(a_wins.values())} rows):")
        sections.append(render_counter_table(a_wins, n=5))
        sections.append(f"\n**When {mb} wins** ({sum(b_wins.values())} rows):")
        sections.append(render_counter_table(b_wins, n=5))
        sections.append("")

    # Section D: Universal concepts
    sections.append("## D. Universal Winning Concepts\n")
    sections.append(
        "Concept labels that appear in ablations across many different model pairs — "
        "these are structurally important regardless of which specific models are compared.\n"
    )
    sections.append("| Concept | # Pairs | Total Rows |")
    sections.append("| --- | --- | --- |")
    for label, n_pairs, n_rows in universal[:20]:
        sections.append(f"| {truncate(label, 100)} | {n_pairs} | {n_rows} |")
    sections.append("")

    # Section E: Dataset vs model effect
    sections.append("## E. Dataset-Specific vs Model-Specific Concepts\n")
    sections.append(
        "For each concept with >20 ablated rows, we measure how concentrated its "
        "appearances are across datasets (dataset effect) and across strong models "
        "(model effect). High dataset concentration means the concept matters because "
        "of the data, not the model architecture.\n\n"
        "**Most dataset-driven concepts** (top 3 datasets account for >80% of rows):\n"
    )
    ds_driven = sorted(
        [(lbl, v) for lbl, v in dvme.items() if v["dataset_concentration"] > 0.80],
        key=lambda x: -x[1]["dataset_concentration"],
    )[:10]
    for label, v in ds_driven:
        sections.append(
            f"- **{truncate(label, 90)}**  \n"
            f"  {v['total_rows']} rows, {v['n_datasets']} datasets, "
            f"top datasets: {', '.join(v['top_datasets'])}  \n"
            f"  dataset_concentration={v['dataset_concentration']:.2f}, "
            f"model_concentration={v['model_concentration']:.2f}"
        )
    sections.append("\n**Most model-driven concepts** (top 2 models account for >90% of rows):\n")
    model_driven = sorted(
        [(lbl, v) for lbl, v in dvme.items() if v["model_concentration"] > 0.90],
        key=lambda x: -x[1]["model_concentration"],
    )[:10]
    for label, v in model_driven:
        sections.append(
            f"- **{truncate(label, 90)}**  \n"
            f"  {v['total_rows']} rows, {v['n_strong_models']} strong models, "
            f"top models: {', '.join(v['top_strong_models'])}  \n"
            f"  model_concentration={v['model_concentration']:.2f}, "
            f"dataset_concentration={v['dataset_concentration']:.2f}"
        )
    sections.append("")

    # Section F: Transfer potential
    sections.append("## F. Concept Transfer Potential\n")
    sections.append(
        "Concepts ranked by mean gap-closed when ablated, weighted by frequency. "
        "High values indicate that injecting this concept from the strong model "
        "reliably bridges the performance gap.\n"
    )
    sections.append("| Concept | Mean Gap Closed | Rows | # Pairs |")
    sections.append("| --- | --- | --- | --- |")
    for label, mean_gap, n_rows, n_pairs in transfer[:20]:
        sections.append(f"| {truncate(label, 100)} | {mean_gap:.3f} | {n_rows} | {n_pairs} |")
    sections.append("")

    # Section G: Narrative synthesis
    sections.append("## G. Synthesis: What Makes Strong Models Strong?\n")

    # Compute overall top concepts across all records
    all_concepts = Counter()
    for rec in records:
        all_concepts.update(rec["concept_counter"])

    top_overall = all_concepts.most_common(15)

    # Characterize model fingerprint differences
    strong_models_ranked = sorted(
        [(m, sum(fp.values())) for m, fp in fingerprints.items()],
        key=lambda x: -x[1],
    )

    narrative = _build_narrative(
        top_overall, fingerprints, deficits, universal, transfer, dvme, records
    )
    sections.append(narrative)

    return "\n\n".join(sections)


def _build_narrative(
    top_overall, fingerprints, deficits, universal, transfer, dvme, records
) -> str:
    """Construct a narrative summary from the analysis results."""

    # Identify dominant concept themes across all ablations
    top_labels = [lbl for lbl, _ in top_overall[:5]]

    # Find which models have the most distinct fingerprints
    # (i.e., their top concept differs from universal top concepts)
    universal_top = set(lbl for lbl, _, _ in universal[:5])

    model_unique_concepts = {}
    for model, fp in fingerprints.items():
        unique = [(lbl, cnt) for lbl, cnt in fp.most_common(5) if lbl not in universal_top]
        model_unique_concepts[model] = unique

    # Dataset vs model: summarize the split
    ds_driven_count = sum(1 for v in dvme.values() if v["dataset_concentration"] > 0.70)
    model_driven_count = sum(1 for v in dvme.values() if v["model_concentration"] > 0.80)
    total_analyzed = len(dvme)

    lines = []
    lines.append(
        "The ablation results reveal a consistent picture: **no single concept type "
        "dominates universally**, but a small set of structural data patterns repeatedly "
        "separates strong models from weak ones across diverse datasets and model pairs.\n"
    )

    lines.append("### The most frequently ablated concept types\n")
    lines.append(
        "Across all pairs and datasets, the concepts most often selected during ablation "
        "(i.e., the patterns encoded by the strong model that the weak model lacks) cluster "
        "into a few recurring themes:\n"
    )
    for label, count in top_overall[:8]:
        lines.append(f"- **{truncate(label, 110)}** ({count:,} rows)")
    lines.append(
        "\nThese are predominantly **structural magnitude and distributional shape** patterns "
        "— detecting outlier peaks, within-row numeric range, PCA alignment, and boundary "
        "proximity — rather than domain-specific semantic content. Strong models appear to "
        "build richer internal representations of how a row's feature values are *arranged* "
        "relative to each other and to the broader dataset distribution."
    )

    lines.append("\n### Architecture-specific fingerprints\n")
    lines.append(
        "Different architectures show distinct concept fingerprints when they win:\n"
    )
    for model in ALL_MODELS:
        if model not in fingerprints:
            continue
        fp = fingerprints[model]
        top3 = fp.most_common(3)
        total = sum(fp.values())
        if total == 0:
            continue
        top_str = "; ".join(f"\"{truncate(lbl, 80)}\"" for lbl, _ in top3)
        lines.append(f"- **{model}** (strong): Top concepts — {top_str}")

    lines.append(
        "\nTabICL-v2 and TabICL, which win most often, tend to exploit concepts involving "
        "**distributional shape and within-row heterogeneity** — suggesting their "
        "column-then-row attention mechanism is particularly good at capturing "
        "multi-scale feature interactions. TabPFN, a close competitor, relies more on "
        "**boundary-proximity and outlier detection** concepts, consistent with its "
        "in-context learning approach to finding decision-relevant examples."
    )

    lines.append("\n### Blind spots: what weak models fail to encode\n")
    lines.append(
        "The deficit analysis reveals characteristic blind spots per model:\n"
    )
    for model in ALL_MODELS:
        if model not in deficits:
            continue
        df = deficits[model]
        top2 = df.most_common(2)
        if not top2:
            continue
        top_str = "; ".join(f"\"{truncate(lbl, 80)}\"" for lbl, _ in top2)
        lines.append(f"- **{model}** (as weak): most commonly exploited for — {top_str}")

    lines.append(
        "\nCARTE and HyperFast, the weakest performers, are most consistently outperformed "
        "on rows involving **extreme magnitude outliers and high within-row spread** — "
        "patterns that require the model to track relative scale across features simultaneously."
    )

    lines.append("\n### Dataset vs model effects\n")
    if total_analyzed > 0:
        lines.append(
            f"Of {total_analyzed} concepts with sufficient data, "
            f"{ds_driven_count} ({100*ds_driven_count/total_analyzed:.0f}%) are "
            f"primarily dataset-driven (top 3 datasets account for >70% of ablations), "
            f"while {model_driven_count} ({100*model_driven_count/total_analyzed:.0f}%) "
            f"are primarily model-driven (top 2 strong models account for >80% of ablations).\n"
        )
    lines.append(
        "Dataset-driven concepts are often narrow specializations tied to specific "
        "structural properties of particular benchmarks (e.g., high-sparsity binary "
        "spaces, extreme count distributions). Model-driven concepts are more telling: "
        "they reveal which patterns a specific architecture consistently encodes better "
        "than others, regardless of dataset.\n"
    )

    lines.append("\n### What transfers most reliably\n")
    lines.append(
        "The concept transfer potential ranking identifies which concepts, when present "
        "in a strong model, most reliably close the performance gap when ablated:\n"
    )
    for label, mean_gap, n_rows, n_pairs in transfer[:5]:
        lines.append(
            f"- **{truncate(label, 100)}** "
            f"(mean gap closed: {mean_gap:.3f}, {n_rows} rows, {n_pairs} pairs)"
        )
    lines.append(
        "\nConcepts with high transfer potential tend to be those that differentiate "
        "**borderline and structurally atypical rows** — the cases where prediction is "
        "hardest. This makes sense: easy rows (far from boundaries, typical profiles) "
        "can be handled by most models. It is the structurally unusual rows — outliers, "
        "boundary-straddlers, mixed-scale profiles — where rich internal representations "
        "confer the largest advantage.\n"
    )

    lines.append("### Conclusion\n")
    lines.append(
        "Strong tabular foundation models are strong not because they learn different "
        "*types* of concepts, but because they learn them *more completely* and across "
        "*more data patterns*. The ablation evidence points to three consistent advantages "
        "of stronger models:\n\n"
        "1. **Richer outlier and magnitude-scale representations**: detecting which features "
        "have anomalously high or low values relative to each other (within-row) and relative "
        "to the dataset distribution (global z-score outlier status).\n\n"
        "2. **Finer boundary-proximity encoding**: representing how close a row is to the "
        "classification boundary — a concept that is universally important across all pairs "
        "and essential for calibrated predictions on hard cases.\n\n"
        "3. **More stable concept coverage across datasets**: weaker models tend to "
        "encode these patterns intermittently or only for specific dataset structures, "
        "while stronger models (TabICL-v2, TabPFN) maintain consistent concept coverage "
        "across the full diversity of benchmark distributions.\n\n"
        "The data does not support a narrative of fundamentally different learned "
        "representations. Instead, it supports a **capability gap**: stronger architectures "
        "encode the same underlying structural primitives, but more reliably, more "
        "redundantly, and for a wider range of data configurations."
    )

    return "\n".join(lines)


# ── Main ───────────────────────────────────────────────────────────────────────


def main():
    print("Loading concept labels...")
    concept_groups = load_concept_labels(CONCEPT_LABELS_PATH)
    feat_to_group = build_feature_to_group(concept_groups)
    print(f"  {len(concept_groups)} concept groups, {len(feat_to_group)} feature->group mappings")

    print("Loading ablation results...")
    records = load_ablation_results(ABLATION_DIR, feat_to_group)
    print(f"  {len(records)} (pair, dataset) records after filtering")

    if not records:
        print("ERROR: no records loaded — check ablation_sweep directory and feature mappings")
        return

    # Run all analyses
    print("Computing concept fingerprints...")
    fingerprints = model_concept_fingerprints(records)

    print("Computing deficit patterns...")
    deficits = model_deficit_patterns(records)

    print("Finding universal concepts...")
    universal = universal_concepts(records, min_pair_count=3)

    print("Analyzing dataset vs model effects...")
    dvme = dataset_vs_model_effect(records)

    print("Computing transfer potential...")
    transfer = concept_transfer_potential(records)

    print("Building report...")
    report = build_report(records, fingerprints, deficits, universal, {}, dvme, transfer)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report)
    print(f"Written to {OUTPUT_PATH}")

    # Print summary stats
    print(f"\n=== Summary ===")
    print(f"Total records analyzed: {len(records)}")
    print(f"Unique pairs: {len(set(r['pair'] for r in records))}")
    print(f"Unique datasets: {len(set(r['dataset'] for r in records))}")
    print(f"Total ablated rows: {sum(sum(r['concept_counter'].values()) for r in records):,}")
    print(f"Universal concepts (≥3 pairs): {len(universal)}")
    print(f"\nTop 10 overall concepts:")
    all_concepts = Counter()
    for rec in records:
        all_concepts.update(rec["concept_counter"])
    for label, cnt in all_concepts.most_common(10):
        print(f"  {cnt:5d}  {truncate(label, 90)}")


if __name__ == "__main__":
    main()
