#!/usr/bin/env python3
"""Analyze which SAE concepts transfer well vs. fail across model pairs.

Loads all transfer_sweep_v2 results, maps feature_acceptance arrays to
concept group labels, and produces a detailed analysis of:
  - What transfers well (high acceptance rate, high gap_closed)
  - What fails to transfer (high n_tried, low acceptance = blind spots)
  - Per-model blind spots (which concepts each weak model consistently rejects)
  - Transfer effectiveness vs. map quality

Output: docs/analysis/2026-04-09-transfer-concept-analysis.md
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

TRANSFER_DIR = PROJECT_ROOT / "output" / "transfer_sweep_v2"
CONCEPT_LABELS_PATH = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
OUTPUT_PATH = PROJECT_ROOT / "docs" / "analysis" / "2026-04-09-transfer-concept-analysis.md"

# Map from folder name fragment to canonical label key
FOLDER_NAME_TO_LABEL_KEY = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl_v2": "TabICL-v2",
    "tabicl": "TabICL",
    "tabpfn": "TabPFN",
}

MODEL_DISPLAY = {
    "CARTE": "CARTE",
    "Mitra": "Mitra",
    "TabDPT": "TabDPT",
    "TabICL-v2": "TabICL-v2",
    "TabICL": "TabICL",
    "TabPFN": "TabPFN",
}


def parse_model_key(raw: str) -> str:
    """Convert npz 'strong_model' / 'weak_model' raw value to label key."""
    mapping = {
        "carte": "CARTE",
        "mitra": "Mitra",
        "tabdpt": "TabDPT",
        "tabicl_v2": "TabICL-v2",
        "tabicl": "TabICL",
        "tabpfn": "TabPFN",
    }
    return mapping.get(raw.lower(), raw)


def build_feature_to_group(concept_groups: dict) -> dict:
    """Return {(label_key, feat_idx): group_id} mapping."""
    feat_to_group = {}
    for gid, group in concept_groups.items():
        for model_key, feat_idx in group["members"]:
            feat_to_group[(model_key, int(feat_idx))] = gid
    return feat_to_group


def load_all_transfer_data():
    """Load all transfer sweep npz files, return list of dicts."""
    records = []
    for pair_dir in sorted(TRANSFER_DIR.iterdir()):
        if not pair_dir.is_dir():
            continue
        for npz_path in sorted(pair_dir.glob("*.npz")):
            try:
                d = np.load(npz_path, allow_pickle=True)
                records.append({
                    "pair": pair_dir.name,
                    "dataset": npz_path.stem,
                    "strong_model": parse_model_key(str(d["strong_model"])),
                    "weak_model": parse_model_key(str(d["weak_model"])),
                    "gap_closed": float(d["mean_gap_closed"]),
                    "acceptance_rate": float(d["acceptance_rate"]),
                    "concept_map_r2": float(d["concept_map_r2"]),
                    "feature_acceptance": d["feature_acceptance"],  # (N, 3): feat_idx, n_tried, n_accepted
                    "n_strong_wins": int(d["n_strong_wins"]),
                    "n_query": int(d["n_query"]),
                })
            except Exception as e:
                print(f"  WARN: failed to load {npz_path}: {e}")
    return records


def truncate(s: str, maxlen: int = 110) -> str:
    return s[:maxlen] + "…" if len(s) > maxlen else s


def main():
    # ── Load concept groups ──────────────────────────────────────────────────
    with open(CONCEPT_LABELS_PATH) as f:
        concept_data = json.load(f)
    concept_groups = concept_data["concept_groups"]
    feat_to_group = build_feature_to_group(concept_groups)

    group_labels = {gid: g.get("label", "") for gid, g in concept_groups.items()}

    # ── Load all transfer results ─────────────────────────────────────────────
    records = load_all_transfer_data()
    print(f"Loaded {len(records)} (pair, dataset) records from {TRANSFER_DIR}")

    # Count pairs and datasets
    pairs = set(r["pair"] for r in records)
    datasets = set(r["dataset"] for r in records)
    print(f"  {len(pairs)} pairs, {len(datasets)} distinct datasets")

    # ── Build feature-level aggregations ──────────────────────────────────────
    # Global: per concept group
    group_tried = defaultdict(int)   # total n_tried
    group_accepted = defaultdict(int)  # total n_accepted
    unmatched_tried = 0
    unmatched_accepted = 0

    # Per strong model: what concepts does it inject?
    strong_group_tried = defaultdict(lambda: defaultdict(int))
    strong_group_accepted = defaultdict(lambda: defaultdict(int))

    # Per weak model: what concepts does it reject?
    weak_group_tried = defaultdict(lambda: defaultdict(int))
    weak_group_accepted = defaultdict(lambda: defaultdict(int))

    # Dataset-level stats for effectiveness analysis
    dataset_stats = []

    # Concept sets per dataset (for gap_closed analysis)
    dataset_concept_accepted = defaultdict(lambda: defaultdict(int))  # (pair,dataset) -> group -> n_accepted
    dataset_concept_tried = defaultdict(lambda: defaultdict(int))

    total_features_seen = 0
    total_features_matched = 0

    for rec in records:
        strong = rec["strong_model"]
        weak = rec["weak_model"]
        fa = rec["feature_acceptance"]  # shape (N, 3)
        key = (rec["pair"], rec["dataset"])

        accepted_groups = []
        tried_groups = []

        for row in fa:
            feat_idx = int(row[0])
            n_tried = int(row[1])
            n_accepted = int(row[2])
            total_features_seen += 1

            gid = feat_to_group.get((strong, feat_idx))
            if gid is None:
                unmatched_tried += n_tried
                unmatched_accepted += n_accepted
                continue

            total_features_matched += 1
            group_tried[gid] += n_tried
            group_accepted[gid] += n_accepted

            strong_group_tried[strong][gid] += n_tried
            strong_group_accepted[strong][gid] += n_accepted

            weak_group_tried[weak][gid] += n_tried
            weak_group_accepted[weak][gid] += n_accepted

            dataset_concept_tried[key][gid] += n_tried
            dataset_concept_accepted[key][gid] += n_accepted

        dataset_stats.append({
            **rec,
            "key": key,
        })

    match_rate = total_features_matched / max(total_features_seen, 1)
    print(f"Feature match rate: {total_features_matched}/{total_features_seen} = {match_rate:.1%}")

    # ── Correlation: acceptance_rate vs gap_closed ───────────────────────────
    gc_arr = np.array([r["gap_closed"] for r in records])
    ar_arr = np.array([r["acceptance_rate"] for r in records])
    r2_arr = np.array([r["concept_map_r2"] for r in records])

    # Clip NaN/inf
    valid = np.isfinite(gc_arr) & np.isfinite(ar_arr) & np.isfinite(r2_arr)
    gc_v, ar_v, r2_v = gc_arr[valid], ar_arr[valid], r2_arr[valid]

    corr_ar_gc = np.corrcoef(ar_v, gc_v)[0, 1] if len(gc_v) > 1 else float("nan")
    corr_r2_gc = np.corrcoef(r2_v, gc_v)[0, 1] if len(gc_v) > 1 else float("nan")

    # ── High vs low gap_closed datasets ─────────────────────────────────────
    high_thresh, low_thresh = 0.9, 0.5
    high_gc = [r for r in records if np.isfinite(r["gap_closed"]) and r["gap_closed"] > high_thresh]
    low_gc = [r for r in records if np.isfinite(r["gap_closed"]) and r["gap_closed"] < low_thresh]

    # For high gap_closed: which concepts were accepted?
    high_gc_accepted = defaultdict(int)
    for r in high_gc:
        key = (r["pair"], r["dataset"])
        for gid, cnt in dataset_concept_accepted[key].items():
            high_gc_accepted[gid] += cnt

    # For low gap_closed: which concepts were tried but rejected?
    low_gc_rejected = defaultdict(int)
    low_gc_tried = defaultdict(int)
    for r in low_gc:
        key = (r["pair"], r["dataset"])
        for gid in dataset_concept_tried[key]:
            tried = dataset_concept_tried[key][gid]
            accepted = dataset_concept_accepted[key].get(gid, 0)
            low_gc_rejected[gid] += tried - accepted
            low_gc_tried[gid] += tried

    # Breakdown low gap_closed: poor map vs. poor acceptance
    low_poor_map = [r for r in low_gc if r["concept_map_r2"] < 0]
    low_good_map = [r for r in low_gc if r["concept_map_r2"] >= 0]

    # ── Global top concepts ───────────────────────────────────────────────────
    # Top by n_accepted
    sorted_by_accepted = sorted(group_accepted.items(), key=lambda x: x[1], reverse=True)
    # Top by rejection count
    group_rejected = {gid: group_tried[gid] - group_accepted[gid] for gid in group_tried}
    sorted_by_rejected = sorted(group_rejected.items(), key=lambda x: x[1], reverse=True)
    # Top by low acceptance rate (with meaningful volume: n_tried > 50)
    sorted_by_low_rate = sorted(
        [(gid, group_accepted[gid] / group_tried[gid], group_tried[gid])
         for gid in group_tried if group_tried[gid] > 50],
        key=lambda x: x[1]
    )

    # ── Per-model: top concepts as strong ────────────────────────────────────
    strong_top = {}
    for model in strong_group_tried:
        model_tried = strong_group_tried[model]
        model_accepted = strong_group_accepted[model]
        total_accepted = sum(model_accepted.values())
        top = sorted(model_accepted.items(), key=lambda x: x[1], reverse=True)[:15]
        strong_top[model] = (total_accepted, top)

    # ── Per-model: blind spots as weak ────────────────────────────────────────
    weak_blind = {}
    for model in weak_group_tried:
        model_tried = weak_group_tried[model]
        model_accepted = weak_group_accepted[model]
        rejected = {gid: model_tried[gid] - model_accepted.get(gid, 0)
                    for gid in model_tried}
        total_tried = sum(model_tried.values())
        total_rejected = sum(rejected.values())
        top_rejected = sorted(rejected.items(), key=lambda x: x[1], reverse=True)[:15]
        weak_blind[model] = (total_tried, total_rejected, top_rejected)

    # ── Write markdown ─────────────────────────────────────────────────────────
    lines = []
    A = lines.append

    A("# Transfer Concept Analysis: What Transfers vs. What Fails")
    A("")
    A(f"**Date:** 2026-04-09")
    A(f"**Transfer sweep:** {len(pairs)} model pairs, {len(datasets)} datasets")
    A(f"**Total (pair, dataset) records:** {len(records)}")
    A(f"**Feature match rate:** {total_features_matched:,}/{total_features_seen:,} = {match_rate:.1%}")
    A(f"**Unmatched feature volume (tried/accepted):** {unmatched_tried:,} / {unmatched_accepted:,}")
    A("")
    A("---")
    A("")

    # ── Section 1: Dataset-level summary ──────────────────────────────────────
    A("## 1. Dataset-Level Transfer Summary")
    A("")
    A("### Gap closed distribution")
    A("")
    gc_finite = gc_arr[np.isfinite(gc_arr)]
    A(f"- Mean gap closed: {gc_finite.mean():.3f}")
    A(f"- Median gap closed: {np.median(gc_finite):.3f}")
    A(f"- Fraction > 0.9 (high): {(gc_finite > high_thresh).mean():.1%}  (n={int((gc_finite > high_thresh).sum())})")
    A(f"- Fraction < 0.5 (low): {(gc_finite < low_thresh).mean():.1%}  (n={int((gc_finite < low_thresh).sum())})")
    A("")
    A("### Correlations")
    A("")
    A(f"| Predictor | Pearson r with gap_closed |")
    A(f"|-----------|--------------------------|")
    A(f"| acceptance_rate | {corr_ar_gc:+.3f} |")
    A(f"| concept_map_r2  | {corr_r2_gc:+.3f} |")
    A("")
    A(("Interpretation: `acceptance_rate` measures how often the weak model's embedding space "
       "can absorb the transferred concept delta. `concept_map_r2` measures cross-model map quality. "
       "If r2 is the stronger predictor, poor maps are the bottleneck; if acceptance_rate is stronger, "
       "the weak model's representational capacity is the bottleneck."))
    A("")

    # ── Section 2: Global top transferred concepts ──────────────────────────
    A("## 2. Top 20 Most-Transferred Concepts (by n_accepted)")
    A("")
    A("These concepts transferred successfully most often across all pairs and datasets.")
    A("")
    A("| Rank | Group ID | n_accepted | n_tried | Accept% | Label |")
    A("|------|----------|-----------|---------|---------|-------|")
    for rank, (gid, n_acc) in enumerate(sorted_by_accepted[:20], 1):
        n_try = group_tried[gid]
        rate = n_acc / n_try if n_try > 0 else 0
        label = truncate(group_labels.get(gid, ""), 100)
        A(f"| {rank} | {gid} | {n_acc:,} | {n_try:,} | {rate:.1%} | {label} |")
    A("")

    # ── Section 3: Top rejected concepts (blind spots) ─────────────────────
    A("## 3. Top 20 Most-Rejected Concepts (Blind Spots)")
    A("")
    A(("These concepts had high n_tried but low acceptance: the strong model has them, "
       "tries to inject them, but the weak model's embedding space cannot accommodate them."))
    A("")
    A("| Rank | Group ID | n_rejected | n_tried | Accept% | Label |")
    A("|------|----------|-----------|---------|---------|-------|")
    for rank, (gid, n_rej) in enumerate(sorted_by_rejected[:20], 1):
        n_try = group_tried[gid]
        n_acc = group_accepted.get(gid, 0)
        rate = n_acc / n_try if n_try > 0 else 0
        label = truncate(group_labels.get(gid, ""), 100)
        A(f"| {rank} | {gid} | {n_rej:,} | {n_try:,} | {rate:.1%} | {label} |")
    A("")

    # ── Section 4: Concepts with high try-volume but lowest acceptance rate ──
    A("## 4. Concepts with High Volume but Low Acceptance Rate")
    A("")
    A(("Concepts where the strong model persistently tries to inject a concept "
       "that the weak model's geometry is almost never able to absorb."))
    A("")
    A("| Rank | Group ID | Accept% | n_tried | n_rejected | Label |")
    A("|------|----------|---------|---------|-----------|-------|")
    for rank, (gid, rate, n_try) in enumerate(sorted_by_low_rate[:20], 1):
        n_acc = group_accepted.get(gid, 0)
        n_rej = n_try - n_acc
        label = truncate(group_labels.get(gid, ""), 100)
        A(f"| {rank} | {gid} | {rate:.1%} | {n_try:,} | {n_rej:,} | {label} |")
    A("")

    # ── Section 5: Per strong model ─────────────────────────────────────────
    A("## 5. Per Strong Model: Top Concepts Successfully Transferred")
    A("")
    A(("When each model acts as the donor (strong), what concepts does it most "
       "successfully inject into weaker models?"))
    A("")
    for model in sorted(strong_top.keys()):
        total_acc, top = strong_top[model]
        A(f"### {model} as strong model ({total_acc:,} total accepted transfers)")
        A("")
        A("| Rank | n_accepted | % | Label |")
        A("|------|-----------|---|-------|")
        for rank, (gid, n_acc) in enumerate(top, 1):
            pct = 100 * n_acc / total_acc if total_acc > 0 else 0
            label = truncate(group_labels.get(gid, ""), 100)
            A(f"| {rank} | {n_acc:,} | {pct:.1f}% | {label} |")
        A("")

    # ── Section 6: Per weak model blind spots ──────────────────────────────
    A("## 6. Per Weak Model: Blind Spots (Most-Rejected Concepts)")
    A("")
    A(("When each model acts as the recipient (weak), what concepts does it most "
       "consistently reject? These are the representational gaps — concepts that "
       "the model's embedding space literally cannot accommodate."))
    A("")
    for model in sorted(weak_blind.keys()):
        total_tried, total_rejected, top_rejected = weak_blind[model]
        global_reject_rate = total_rejected / total_tried if total_tried > 0 else 0
        A(f"### {model} as weak model (tried {total_tried:,}, rejected {total_rejected:,} = {global_reject_rate:.1%})")
        A("")
        A("| Rank | n_rejected | n_tried | Accept% | Label |")
        A("|------|-----------|---------|---------|-------|")
        for rank, (gid, n_rej) in enumerate(top_rejected, 1):
            n_try = weak_group_tried[model][gid]
            n_acc = weak_group_accepted[model].get(gid, 0)
            rate = n_acc / n_try if n_try > 0 else 0
            label = truncate(group_labels.get(gid, ""), 100)
            A(f"| {rank} | {n_rej:,} | {n_try:,} | {rate:.1%} | {label} |")
        A("")

    # ── Section 7: Transfer effectiveness breakdown ──────────────────────────
    A("## 7. Transfer Effectiveness Analysis")
    A("")
    A(f"### High gap_closed (> {high_thresh}) — {len(high_gc)} records")
    A("")
    A("When transfer succeeds, these concepts are being injected most often:")
    A("")
    top_high = sorted(high_gc_accepted.items(), key=lambda x: x[1], reverse=True)[:15]
    A("| Rank | Group ID | n_accepted | Label |")
    A("|------|----------|-----------|-------|")
    for rank, (gid, n_acc) in enumerate(top_high, 1):
        label = truncate(group_labels.get(gid, ""), 110)
        A(f"| {rank} | {gid} | {n_acc:,} | {label} |")
    A("")

    A(f"### Low gap_closed (< {low_thresh}) — {len(low_gc)} records")
    A("")
    A(f"- Poor map (concept_map_r2 < 0): **{len(low_poor_map)}** records ({100*len(low_poor_map)/max(len(low_gc),1):.0f}%)")
    A(f"- Reasonable map (concept_map_r2 ≥ 0): **{len(low_good_map)}** records ({100*len(low_good_map)/max(len(low_gc),1):.0f}%)")
    A("")
    A("When transfer fails, these concepts had the most rejections:")
    A("")
    top_low = sorted(low_gc_rejected.items(), key=lambda x: x[1], reverse=True)[:15]
    A("| Rank | Group ID | n_rejected | n_tried | Accept% | Label |")
    A("|------|----------|-----------|---------|---------|-------|")
    for rank, (gid, n_rej) in enumerate(top_low, 1):
        n_try = low_gc_tried[gid]
        n_acc = n_try - n_rej
        rate = n_acc / n_try if n_try > 0 else 0
        label = truncate(group_labels.get(gid, ""), 100)
        A(f"| {rank} | {gid} | {n_rej:,} | {n_try:,} | {rate:.1%} | {label} |")
    A("")

    # ── Section 8: Cross-reference with ablation ─────────────────────────────
    A("## 8. Cross-Reference: Transfer Blind Spots vs. Ablation Findings")
    A("")
    A(("The ablation analysis (`2026-04-09-concept-ablation-analysis.md`) identified which concepts "
       "strong models rely on. Here we compare: are the concepts that weak models *reject in transfer* "
       "the same as the concepts identified as critical by ablation?"))
    A("")
    A("### Top ablation concepts (from prior analysis):")
    A("")
    ablation_top_groups = ["231", "151", "331", "524", "1013", "1022", "515", "6", "1030", "44"]
    A("| Group ID | Ablation rank | Transfer: n_accepted | Transfer: n_rejected | Transfer Accept% | Label |")
    A("|----------|--------------|---------------------|---------------------|-----------------|-------|")
    for rank, gid in enumerate(ablation_top_groups, 1):
        n_acc = group_accepted.get(gid, 0)
        n_try = group_tried.get(gid, 0)
        n_rej = n_try - n_acc
        rate = n_acc / n_try if n_try > 0 else float("nan")
        label = truncate(group_labels.get(gid, ""), 90)
        rate_str = f"{rate:.1%}" if n_try > 0 else "n/a"
        A(f"| {gid} | {rank} | {n_acc:,} | {n_rej:,} | {rate_str} | {label} |")
    A("")
    A(("**Interpretation:** Concepts that score high in ablation (critical for strong models) but have "
       "low transfer acceptance are the most problematic — the strong model needs them, the weak model "
       "can't receive them, and there's no way to close the gap via transfer."))
    A("")

    # ── Summary table: per pair ──────────────────────────────────────────────
    A("## 9. Per-Pair Summary Table")
    A("")
    A("| Pair | Datasets | Mean gap_closed | Mean acceptance_rate | Mean map_r2 |")
    A("|------|---------|----------------|---------------------|-------------|")
    pair_stats = defaultdict(list)
    for r in records:
        pair_stats[r["pair"]].append(r)
    for pair in sorted(pair_stats.keys()):
        recs = pair_stats[pair]
        gc = np.nanmean([r["gap_closed"] for r in recs])
        ar = np.nanmean([r["acceptance_rate"] for r in recs])
        r2 = np.nanmean([r["concept_map_r2"] for r in recs])
        A(f"| {pair} | {len(recs)} | {gc:.3f} | {ar:.3f} | {r2:.3f} |")
    A("")

    # Write output
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nWrote: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
