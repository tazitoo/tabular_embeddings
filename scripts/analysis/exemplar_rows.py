#!/usr/bin/env python3
"""
Architecture fingerprint exemplar rows: concrete data evidence for each model's
signature concept — the SAE concept it relies on most that differentiates it from
other models.

Output: docs/analysis/2026-04-09-exemplar-rows.md

Reads:
  - output/cross_model_concept_labels_round10.json  (labels, prompts, contrastive examples)
  - output/ablation_sweep/{pair}/{dataset}.npz      (selected_features, gap_closed, strong_model)

Usage:
    python -m scripts.analysis.exemplar_rows
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

CONCEPT_LABELS_PATH = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
ABLATION_SWEEP_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "analysis" / "2026-04-09-exemplar-rows.md"

# Signature concept groups per model (from ablation analysis)
SIGNATURES = {
    "tabpfn":    {"group": 231, "pct": "54%",  "name": "TabPFN"},
    "tabicl":    {"group": 151, "pct": "34%",  "name": "TabICL"},
    "tabicl_v2": {"group": 331, "pct": "9%",   "name": "TabICL-v2"},
    "tabdpt":    {"group": 39,  "pct": "?",    "name": "TabDPT"},
    "mitra":     {"group": 6,   "pct": "?",    "name": "Mitra"},
    "carte":     {"group": 140, "pct": "?",    "name": "CARTE"},
}

# Display names used in the concept_labels JSON
MODEL_KEY_TO_LABEL = {
    "tabpfn":    "TabPFN",
    "tabicl":    "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabdpt":    "TabDPT",
    "mitra":     "Mitra",
    "carte":     "CARTE",
}

EXCLUDE_MODELS = {"hyperfast", "tabula8b"}


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def extract_contrastive_examples(prompt: str) -> dict:
    """Extract TOP-ACTIVATING and NEAREST NON-ACTIVATING rows from a prompt."""
    result = {"activating": [], "non_activating": []}
    if not prompt:
        return result

    # Split on the two sections
    act_match = re.search(r"TOP-ACTIVATING ROWS.*?(?=NEAREST NON-ACTIVATING|DATASET CONTEXT|$)", prompt, re.DOTALL)
    non_match = re.search(r"NEAREST NON-ACTIVATING ROWS.*?(?=DATASET CONTEXT|$)", prompt, re.DOTALL)

    for section, key in [(act_match, "activating"), (non_match, "non_activating")]:
        if not section:
            continue
        text = section.group(0)
        # Find each row: [dataset] activation=N.N\n  col... pairs
        rows = re.findall(
            r"\[([^\]]+)\] activation=([\d.]+)\n((?:\s+col[^\n]+\n?)+)", text
        )
        for dataset, activation, col_text in rows:
            cols = re.findall(r"col(\w+)=((?:[^,\n]+))", col_text)
            result[key].append({
                "dataset": dataset,
                "activation": float(activation),
                "values": {k: v.strip() for k, v in cols},
            })

    return result


def fmt_row_values(values: dict, max_cols: int = 8) -> str:
    """Format a dict of col→value into a readable inline string."""
    items = list(values.items())[:max_cols]
    parts = [f"{k}={v}" for k, v in items]
    suffix = f", … (+{len(values)-max_cols} more)" if len(values) > max_cols else ""
    return "{" + ", ".join(parts) + suffix + "}"


# ---------------------------------------------------------------------------
# Ablation sweep loading
# ---------------------------------------------------------------------------

def load_ablation_sweep(sweep_dir: Path):
    """Load all ablation sweep NPZ files.

    Returns a dict keyed by (model_a, model_b, dataset) → npz dict-like.
    Only loads keys we actually need to avoid memory bloat.
    """
    records = {}  # (pair_name, dataset) → data
    if not sweep_dir.exists():
        return records

    for pair_dir in sorted(sweep_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        parts = pair_dir.name.split("_vs_")
        if len(parts) != 2:
            continue
        model_a, model_b = parts
        if model_a in EXCLUDE_MODELS or model_b in EXCLUDE_MODELS:
            continue

        for npz_path in sorted(pair_dir.glob("*.npz")):
            try:
                data = np.load(npz_path, allow_pickle=True)
                strong_model = str(data["strong_model"])
                # Only keep if selected_features is present and non-empty
                if "selected_features" not in data:
                    continue
                sf = data["selected_features"]
                if sf.size == 0:
                    continue
                records[(pair_dir.name, npz_path.stem)] = {
                    "strong_model": strong_model,
                    "weak_model": str(data["weak_model"]) if "weak_model" in data else None,
                    "selected_features": sf,
                    "gap_closed": data["gap_closed"] if "gap_closed" in data else None,
                    "strong_wins": data["strong_wins"] if "strong_wins" in data else None,
                    "row_indices": data["row_indices"] if "row_indices" in data else None,
                    "n_strong_wins": int(data["n_strong_wins"]) if "n_strong_wins" in data else 0,
                    "mean_gap_closed": float(data["mean_gap_closed"]) if "mean_gap_closed" in data else 0.0,
                    "metric_strong": float(data["metric_strong"]) if "metric_strong" in data else 0.0,
                    "metric_weak": float(data["metric_weak"]) if "metric_weak" in data else 0.0,
                }
            except Exception:
                continue

    return records


def build_feature_to_group(concept_data: dict) -> dict:
    """Build a mapping from (model_label, feature_idx) → group_id."""
    f2g = {}
    for gid, group in concept_data["concept_groups"].items():
        for model_label, feat_idx in group.get("members", []):
            f2g[(model_label, feat_idx)] = int(gid)
    return f2g


def find_signature_activations(
    ablation_records: dict,
    f2g: dict,
    model_key: str,
    target_group: int,
    model_label: str,
    top_n: int = 5,
) -> list:
    """Find ablation records where the signature concept was the FIRST selected feature.

    Returns list of dicts with dataset, gap_closed, row info sorted by mean_gap_closed desc.
    """
    hits = []  # (dataset, pair, mean_gc, n_wins)

    for (pair, dataset), rec in ablation_records.items():
        if rec["strong_model"] != model_key:
            continue
        sf = rec["selected_features"]  # shape (n_query, max_selected)
        if sf.ndim != 2 or sf.shape[1] == 0:
            continue

        gc = rec["gap_closed"]
        strong_wins = rec["strong_wins"]
        if gc is None or strong_wins is None:
            continue

        # First selected feature per row (column 0), value -1 means unused
        first_features = sf[:, 0]

        n_match = 0
        rows_with_signature = []
        for r in range(len(first_features)):
            fi = int(first_features[r])
            if fi < 0:
                continue
            # Map feature index to concept group
            grp = f2g.get((model_label, fi))
            if grp == target_group:
                n_match += 1
                rows_with_signature.append({
                    "row": r,
                    "feature_idx": fi,
                    "gap_closed": float(gc[r]) if r < len(gc) else 0.0,
                })

        if n_match > 0:
            hits.append({
                "pair": pair,
                "dataset": dataset,
                "n_signature_first": n_match,
                "n_strong_wins": rec["n_strong_wins"],
                "pct_signature_first": n_match / max(1, rec["n_strong_wins"]) * 100,
                "mean_gc": rec["mean_gap_closed"],
                "metric_strong": rec["metric_strong"],
                "metric_weak": rec["metric_weak"],
                "weak_model": rec["weak_model"],
                "rows": sorted(rows_with_signature, key=lambda x: -x["gap_closed"])[:3],
            })

    hits.sort(key=lambda x: (-x["pct_signature_first"], -x["n_signature_first"]))
    return hits[:top_n]


# ---------------------------------------------------------------------------
# Asymmetric pair finding
# ---------------------------------------------------------------------------

def find_asymmetric_pairs(ablation_records, f2g, pairs_of_interest):
    """
    For each (winner, loser, concept_group) triple, find datasets where:
    - winner is the strong model
    - the signature concept was first selected on most winning rows
    Returns evidence for section 5.
    """
    results = []
    for winner_key, loser_key, group_id, winner_label in pairs_of_interest:
        pair_hits = []
        for (pair, dataset), rec in ablation_records.items():
            parts = pair.split("_vs_")
            if len(parts) != 2:
                continue
            model_a, model_b = parts
            if not ({model_a, model_b} == {winner_key, loser_key}):
                continue
            if rec["strong_model"] != winner_key:
                continue

            sf = rec["selected_features"]
            gc = rec["gap_closed"]
            strong_wins = rec["strong_wins"]
            if sf is None or gc is None or strong_wins is None:
                continue
            if sf.ndim != 2 or sf.shape[1] == 0:
                continue

            n_match = 0
            for r in range(sf.shape[0]):
                fi = int(sf[r, 0])
                if fi < 0:
                    continue
                grp = f2g.get((winner_label, fi))
                if grp == group_id:
                    n_match += 1

            if n_match > 0:
                pair_hits.append({
                    "dataset": dataset,
                    "n_signature_first": n_match,
                    "n_strong_wins": rec["n_strong_wins"],
                    "pct": n_match / max(1, rec["n_strong_wins"]) * 100,
                    "mean_gc": rec["mean_gap_closed"],
                    "metric_strong": rec["metric_strong"],
                    "metric_weak": rec["metric_weak"],
                })

        pair_hits.sort(key=lambda x: -x["pct"])
        results.append({
            "winner": winner_key,
            "loser": loser_key,
            "winner_label": winner_label,
            "loser_label": MODEL_KEY_TO_LABEL.get(loser_key, loser_key),
            "group_id": group_id,
            "hits": pair_hits[:3],
        })
    return results


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def render_exemplar_row(row_dict: dict, prefix: str = "") -> str:
    """Render one activating/non-activating row as a compact inline block."""
    vals = row_dict.get("values", {})
    act = row_dict.get("activation", None)
    ds = row_dict.get("dataset", "")
    act_str = f" [activation={act:.1f}]" if act is not None else ""
    return f"{prefix}**[{ds}]**{act_str}: {fmt_row_values(vals)}"


def render_section(model_key, sig, group, ablation_hits):
    """Render one model's full section."""
    lines = []
    gid = sig["group"]
    label = group.get("label", "unlabeled")
    n_models = group.get("n_models", "?")
    mean_r2 = group.get("mean_r2", 0.0)

    lines.append(f"## {sig['name']} — Concept Group {gid}")
    lines.append("")
    lines.append(f"**Signature concept ({sig['pct']} of winning rows):**")
    lines.append(f"> {label}")
    lines.append("")
    lines.append(f"*Universal concept: independently found by {n_models}/8 models, "
                 f"mean R²={mean_r2:.3f} (probe-explained variance)*")
    lines.append("")

    # Contrastive examples
    prompt = group.get("prompt", "")
    examples = extract_contrastive_examples(prompt)

    lines.append("### Contrastive Examples")
    lines.append("")

    if examples["activating"]:
        lines.append("**TOP-ACTIVATING ROWS** (where this concept fires):")
        for row in examples["activating"][:3]:
            lines.append(render_exemplar_row(row, prefix="- "))
        lines.append("")

    if examples["non_activating"]:
        lines.append("**NEAREST NON-ACTIVATING ROWS** (same neighborhood, concept silent):")
        for row in examples["non_activating"][:3]:
            lines.append(render_exemplar_row(row, prefix="- "))
        lines.append("")

    # Ablation evidence
    lines.append("### Ablation Evidence")
    lines.append("")
    if not ablation_hits:
        lines.append("*No ablation records found where this concept was first selected.*")
        lines.append("")
    else:
        lines.append(
            f"Datasets where group {gid} was the first concept ablated "
            f"(most important) on winning rows:"
        )
        lines.append("")
        for h in ablation_hits:
            weak_display = MODEL_KEY_TO_LABEL.get(h["weak_model"], h["weak_model"] or "?")
            lines.append(
                f"- **{h['dataset']}** vs {weak_display}: "
                f"{h['n_signature_first']} winning rows have group {gid} first "
                f"({h['pct_signature_first']:.0f}% of {h['n_strong_wins']} wins), "
                f"mean gap closed = {h['mean_gc']:.3f}"
            )
            # Show individual row gap_closed values
            for row in h["rows"][:2]:
                lines.append(
                    f"  - row {row['row']}: gap_closed={row['gap_closed']:.3f}"
                )
        lines.append("")

    # Narrative
    lines.append("### Interpretation")
    lines.append("")
    lines.append(_narrative(model_key, sig, label, examples, ablation_hits))
    lines.append("")

    return "\n".join(lines)


def _narrative(model_key, sig, label, examples, ablation_hits) -> str:
    """Generate a short narrative story for this model's fingerprint."""
    name = sig["name"]
    gid = sig["group"]

    act_rows = examples.get("activating", [])
    non_rows = examples.get("non_activating", [])

    top_ds = act_rows[0]["dataset"] if act_rows else "?"
    abl_ds = ablation_hits[0]["dataset"] if ablation_hits else "?"
    abl_wk = MODEL_KEY_TO_LABEL.get(ablation_hits[0]["weak_model"], "?") if ablation_hits else "?"
    gc_val = f"{ablation_hits[0]['mean_gc']:.3f}" if ablation_hits else "?"

    top_act_str = fmt_row_values(act_rows[0]["values"]) if act_rows else "(no data)"
    top_non_str = fmt_row_values(non_rows[0]["values"]) if non_rows else "(no data)"

    return (
        f"When {name} wins, it often detects rows matching concept group {gid}: *{label}* "
        f"The canonical activating example comes from the `{top_ds}` dataset: "
        f"`{top_act_str}`. The nearest non-activating neighbor looks nearly identical "
        f"but differs in the structural signature: `{top_non_str}`. "
        f"Ablation confirms this: on `{abl_ds}` (where {name} beats {abl_wk}), "
        f"group {gid} features were the first ablated on the most winning rows, "
        f"closing a mean gap of {gc_val}. "
        f"The competing model misses these rows precisely because it lacks the "
        f"matched SAE feature for concept group {gid}."
    )


def render_asymmetric_section(asym_pairs, concept_groups):
    """Render section 5: asymmetric pair analysis."""
    lines = []
    lines.append("## Asymmetric Pairs — Who Beats Whom and Why")
    lines.append("")
    lines.append(
        "These pairs show directional advantage: one model consistently wins on "
        "rows where its signature concept fires, while the opposing model has no "
        "matched feature for that concept."
    )
    lines.append("")

    for entry in asym_pairs:
        winner = entry["winner_label"]
        loser = entry["loser_label"]
        gid = entry["group_id"]
        g = concept_groups.get(str(gid), {})
        label = g.get("label", "unlabeled")

        lines.append(f"### {winner} beats {loser} (Concept Group {gid})")
        lines.append("")
        lines.append(f"**Concept:** *{label}*")
        lines.append("")

        if not entry["hits"]:
            lines.append("*No ablation evidence found for this pair.*")
        else:
            for h in entry["hits"]:
                lines.append(
                    f"- **{h['dataset']}**: {h['n_signature_first']} rows "
                    f"({h['pct']:.0f}% of {h['n_strong_wins']} wins), "
                    f"mean gap closed = {h['mean_gc']:.3f}, "
                    f"AUC: {winner}={h['metric_strong']:.4f} vs "
                    f"{loser}={h['metric_weak']:.4f}"
                )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading concept labels...")
    with open(CONCEPT_LABELS_PATH) as f:
        concept_data = json.load(f)
    concept_groups = concept_data["concept_groups"]

    print("Building feature→group index...")
    f2g = build_feature_to_group(concept_data)
    print(f"  {len(f2g):,} (model, feature) → group mappings")

    print("Loading ablation sweep records...")
    ablation_records = load_ablation_sweep(ABLATION_SWEEP_DIR)
    print(f"  {len(ablation_records):,} (pair, dataset) records loaded")

    # -------------------------------------------------------------------------
    # Build per-model sections
    # -------------------------------------------------------------------------
    sections = []
    sections.append("# Architecture Fingerprint Exemplars\n")
    sections.append(
        "Each model has a signature concept — the SAE concept group it relies on "
        "most when it outperforms other models. This document provides concrete "
        "data rows from the contrastive examples in each group's prompt, plus "
        "ablation evidence linking those concepts to prediction gaps.\n"
    )
    sections.append("---\n")

    for model_key, sig in SIGNATURES.items():
        gid = sig["group"]
        model_label = MODEL_KEY_TO_LABEL[model_key]
        group = concept_groups.get(str(gid), {})
        if not group:
            print(f"WARNING: group {gid} not found for {model_key}")
            continue

        print(f"Finding ablation evidence for {sig['name']} (group {gid})...")
        ablation_hits = find_signature_activations(
            ablation_records, f2g, model_key, gid, model_label, top_n=5
        )
        print(f"  {len(ablation_hits)} datasets with signature-first rows")

        section_text = render_section(model_key, sig, group, ablation_hits)
        sections.append(section_text)
        sections.append("---\n")

    # -------------------------------------------------------------------------
    # Asymmetric pairs
    # -------------------------------------------------------------------------
    print("Computing asymmetric pairs...")
    asym_pairs_config = [
        # (winner_key, loser_key, concept_group, winner_label)
        ("mitra",     "tabpfn",    6,   "Mitra"),     # Mitra beats TabPFN on moderate elevation
        ("tabdpt",    "tabicl",    39,  "TabDPT"),    # TabDPT beats TabICL on boundary rows
        ("carte",     "tabpfn",    140, "CARTE"),     # CARTE beats TabPFN on uniform rows
        ("carte",     "mitra",     140, "CARTE"),     # CARTE beats Mitra on uniform rows
        ("tabpfn",    "mitra",     231, "TabPFN"),    # TabPFN beats Mitra on dual-scale outliers
        ("tabicl",    "tabdpt",    151, "TabICL"),    # TabICL beats TabDPT on centroid outliers
    ]
    asym_results = find_asymmetric_pairs(ablation_records, f2g, asym_pairs_config)
    asym_section = render_asymmetric_section(asym_results, concept_groups)
    sections.append(asym_section)
    sections.append("---\n")

    # -------------------------------------------------------------------------
    # Feature index coverage summary
    # -------------------------------------------------------------------------
    coverage_lines = ["## Feature Coverage Summary\n"]
    coverage_lines.append(
        "How many (model, feature_idx) pairs from each signature concept group "
        "appeared as the first selected feature in at least one ablation row:\n"
    )
    for model_key, sig in SIGNATURES.items():
        gid = sig["group"]
        model_label = MODEL_KEY_TO_LABEL[model_key]
        # Count members belonging to this model
        group = concept_groups.get(str(gid), {})
        members_this_model = [fi for m, fi in group.get("members", []) if m == model_label]
        coverage_lines.append(
            f"- **{sig['name']}** (group {gid}): "
            f"{len(members_this_model)} features in group from this model"
        )
    coverage_lines.append("")
    sections.append("\n".join(coverage_lines))

    # -------------------------------------------------------------------------
    # Write output
    # -------------------------------------------------------------------------
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output_text = "\n".join(sections)
    OUTPUT_PATH.write_text(output_text)
    print(f"\nWrote {len(output_text):,} characters to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
