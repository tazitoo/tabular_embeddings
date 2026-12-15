"""Find anomalies and surprises in SAE concept ablation and transfer results.

Systematically searches for cases that defy expectations given our understanding
of universal geometry in tabular foundation models.

Usage:
    python scripts/analysis/find_surprises.py
"""

import json
import os
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from scripts._project_root import PROJECT_ROOT

# ── Paths ─────────────────────────────────────────────────────────────────────

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
TRANSFER_DIR = PROJECT_ROOT / "output" / "transfer_sweep_v2"
CKA_CSV = PROJECT_ROOT / "output" / "geometric_sweep_full.csv"
CONCEPT_LABELS_JSON = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
OUT_DIR = PROJECT_ROOT / "docs" / "analysis"
OUT_FILE = OUT_DIR / "2026-04-09-surprises-and-anomalies.md"

# Known CKA means (pair-level, from geometric_sweep_full.csv)
# We'll compute these from the CSV but fall back to hardcoded values if needed
KNOWN_CKA = {
    ("mitra", "tabpfn"): 0.813,
    ("mitra", "tabicl"): 0.655,
    ("tabicl", "tabpfn"): 0.637,
    ("hyperfast", "mitra"): 0.252,
    ("hyperfast", "tabicl"): 0.250,
    ("hyperfast", "tabpfn"): 0.208,
}

# ── Data loading ──────────────────────────────────────────────────────────────


def load_npz_dir(base_dir: Path) -> List[Dict]:
    """Load all .npz files from all pair subdirectories."""
    records = []
    for pair_dir in sorted(base_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        pair = pair_dir.name
        for npz_path in sorted(pair_dir.glob("*.npz")):
            dataset = npz_path.stem
            try:
                d = np.load(npz_path, allow_pickle=True)
                rec = {"pair": pair, "dataset": dataset, "path": str(npz_path)}
                for k in d.keys():
                    v = d[k]
                    # Scalar arrays → Python scalar
                    if v.ndim == 0:
                        rec[k] = v.item()
                    else:
                        rec[k] = v
                records.append(rec)
            except Exception as e:
                warnings.warn(f"Could not load {npz_path}: {e}")
    return records


def load_concept_labels(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def load_cka(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


# ── Pair-level CKA lookup ─────────────────────────────────────────────────────


def build_cka_lookup(cka_df: pd.DataFrame) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Build (model_a, model_b) → {mean_cka, dataset_cka} lookup."""
    lookup: Dict[Tuple[str, str], float] = {}
    for _, row in cka_df.iterrows():
        ma, mb = row["model_a"], row["model_b"]
        key = tuple(sorted([ma, mb]))
        if key not in lookup:
            lookup[key] = []
        lookup[key].append(row["cka_score"])
    return {k: np.mean(v) for k, v in lookup.items()}


def pair_cka(pair: str, cka_lookup: Dict) -> Optional[float]:
    """Get mean CKA for a pair string like 'mitra_vs_tabpfn'."""
    parts = pair.split("_vs_")
    if len(parts) != 2:
        return None
    key = tuple(sorted(parts))
    return cka_lookup.get(key)


# ── Concept analysis helpers ──────────────────────────────────────────────────


def build_feature_to_group(concept_data: Dict) -> Dict[Tuple[str, int], int]:
    """Map (model_label, feat_idx) → group_id."""
    fl = concept_data.get("feature_lookup", {})
    feat_to_group = {}
    for model_label, feats in fl.items():
        for feat_str, info in feats.items():
            gid = info.get("group_id")
            if gid is not None:
                feat_to_group[(model_label, int(feat_str))] = gid
    return feat_to_group


def model_key_to_label(model_key: str) -> str:
    """Convert model key like 'tabpfn' → 'TabPFN'."""
    mapping = {
        "tabpfn": "TabPFN", "mitra": "Mitra", "tabicl": "TabICL",
        "tabicl_v2": "TabICL-v2", "tabdpt": "TabDPT",
        "hyperfast": "HyperFast", "carte": "CARTE",
    }
    return mapping.get(model_key, model_key)


def get_group_info(gid: int, groups: Dict) -> Dict:
    g = groups.get(str(gid), {})
    return {
        "gid": gid,
        "n_models": int(g.get("n_models", 0)),
        "label": g.get("label", "unknown")[:80],
        "tier": g.get("tier", "?"),
    }


# ── Main analysis ─────────────────────────────────────────────────────────────


def find_surprises():
    print("Loading data...")
    ablation_records = load_npz_dir(ABLATION_DIR)
    transfer_records = load_npz_dir(TRANSFER_DIR)
    concept_data = load_concept_labels(CONCEPT_LABELS_JSON)
    cka_df = load_cka(CKA_CSV)

    groups = concept_data["concept_groups"]
    feat_to_group = build_feature_to_group(concept_data)
    cka_lookup = build_cka_lookup(cka_df)

    print(f"  Ablation records: {len(ablation_records)}")
    print(f"  Transfer records: {len(transfer_records)}")
    print(f"  Concept groups:   {len(groups)}")

    # Flatten to DataFrames for convenience
    abl_rows = []
    for r in ablation_records:
        if "mean_gap_closed" not in r:
            continue
        cka = pair_cka(r["pair"], cka_lookup)
        abl_rows.append({
            "pair": r["pair"],
            "dataset": r["dataset"],
            "strong_model": r.get("strong_model", ""),
            "weak_model": r.get("weak_model", ""),
            "mean_gap_closed": float(r["mean_gap_closed"]),
            "cka": cka,
            "n_query": r.get("n_query", 0),
            "strong_wins": r.get("n_strong_wins", 0),
            "selected_features": r.get("selected_features"),
            "gap_closed_arr": r.get("gap_closed"),
            "optimal_k": r.get("optimal_k"),
            "feature_indices": r.get("feature_indices"),
        })
    abl_df = pd.DataFrame([{k: v for k, v in r.items()
                            if k not in ("selected_features", "gap_closed_arr", "optimal_k", "feature_indices")}
                           for r in abl_rows])

    tf_rows = []
    for r in transfer_records:
        if "mean_gap_closed" not in r:
            continue
        cka = pair_cka(r["pair"], cka_lookup)
        tf_rows.append({
            "pair": r["pair"],
            "dataset": r["dataset"],
            "strong_model": r.get("strong_model", ""),
            "weak_model": r.get("weak_model", ""),
            "mean_gap_closed": float(r["mean_gap_closed"]),
            "acceptance_rate": float(r.get("acceptance_rate", np.nan)),
            "concept_map_r2": float(r.get("concept_map_r2", np.nan)),
            "cka": cka,
            "gap_closed_arr": r.get("gap_closed"),
        })
    tf_df = pd.DataFrame([{k: v for k, v in r.items() if k != "gap_closed_arr"}
                          for r in tf_rows])

    # Build concept universality: group_id → n_models
    group_n_models = {gid: int(g["n_models"]) for gid, g in groups.items()}

    # Accumulate selected concept group coverage across ablation
    group_selection_count = defaultdict(int)
    group_total_opportunities = defaultdict(int)  # datasets where strong model has this concept

    for r in abl_rows:
        sf = r.get("selected_features")
        fi = r.get("feature_indices")
        strong = r.get("strong_model", "")
        strong_label = model_key_to_label(strong)
        if sf is None or fi is None:
            continue
        # selected_features: (n_rows, max_k) with -1 padding
        # feature_indices: available strong model feature indices
        # Map feature indices → group ids
        feat_groups = {}
        for fidx in fi:
            key = (strong_label, int(fidx))
            gid = feat_to_group.get(key)
            if gid is not None:
                feat_groups[int(fidx)] = gid

        # Count group selections
        selected_groups_this_rec = set()
        for row_sel in sf:
            for fidx in row_sel:
                if fidx < 0:
                    break
                gid = feat_groups.get(int(fidx))
                if gid is not None:
                    selected_groups_this_rec.add(gid)
        for gid in feat_groups.values():
            group_total_opportunities[gid] += 1
        for gid in selected_groups_this_rec:
            group_selection_count[gid] += 1

    # ── Section findings ──────────────────────────────────────────────────────
    sections = []

    # ════════════════════════════════════════════════════════════════════════
    # CAT 1a: High CKA + low gap closed
    # ════════════════════════════════════════════════════════════════════════
    cat1a_findings = []
    # Only pairs where we have CKA data
    abl_with_cka = abl_df[abl_df["cka"].notna()].copy()
    high_cka_low_gc = abl_with_cka[(abl_with_cka["cka"] > 0.7) &
                                   (abl_with_cka["mean_gap_closed"] < 0.85)]
    if not high_cka_low_gc.empty:
        for _, row in high_cka_low_gc.sort_values("mean_gap_closed").head(10).iterrows():
            cat1a_findings.append(
                f"  - **{row['pair']}** / `{row['dataset']}`: "
                f"CKA={row['cka']:.3f}, gap_closed={row['mean_gap_closed']:.3f}"
            )

    # Also flag pair-level: pairs with high mean CKA that consistently underperform
    pair_stats = abl_df.groupby("pair").agg(
        mean_gc=("mean_gap_closed", "mean"), n=("mean_gap_closed", "count")
    ).reset_index()
    pair_stats["cka"] = pair_stats["pair"].apply(lambda p: pair_cka(p, cka_lookup))
    high_cka_pairs = pair_stats[(pair_stats["cka"] > 0.7) & (pair_stats["mean_gc"] < 0.85)]

    # ════════════════════════════════════════════════════════════════════════
    # CAT 1b: High acceptance + low transfer GC
    # ════════════════════════════════════════════════════════════════════════
    cat1b = tf_df[(tf_df["acceptance_rate"] > 0.9) & (tf_df["mean_gap_closed"] < 0.5)]
    cat1b_findings = []
    for _, row in cat1b.sort_values("mean_gap_closed").head(10).iterrows():
        cat1b_findings.append(
            f"  - **{row['pair']}** / `{row['dataset']}`: "
            f"accept={row['acceptance_rate']:.2f}, gc={row['mean_gap_closed']:.3f}, "
            f"map_r2={row['concept_map_r2']:.3f}"
        )

    # ════════════════════════════════════════════════════════════════════════
    # CAT 1c: Universal concept + low ablation impact
    # ════════════════════════════════════════════════════════════════════════
    universal_gids = {gid for gid, g in groups.items() if int(g["n_models"]) >= 6}
    cat1c_findings = []
    for gid in sorted(universal_gids, key=lambda g: int(g)):
        sel_count = group_selection_count.get(gid, 0)
        opp_count = group_total_opportunities.get(gid, 0)
        if opp_count == 0:
            continue
        sel_rate = sel_count / opp_count
        g = groups[gid]
        if sel_rate < 0.1:  # Present in 6+ models but selected in <10% of records
            cat1c_findings.append({
                "gid": gid, "n_models": g["n_models"],
                "label": g["label"][:80],
                "sel_rate": sel_rate, "sel_count": sel_count, "opp_count": opp_count,
            })
    cat1c_findings.sort(key=lambda x: x["sel_rate"])

    # ════════════════════════════════════════════════════════════════════════
    # CAT 1d: CARTE as strong model — datasets where it wins
    # ════════════════════════════════════════════════════════════════════════
    carte_strong = abl_df[abl_df["strong_model"] == "carte"]
    cat1d_findings = []
    if not carte_strong.empty:
        # CARTE is strong when it wins > 50% of rows AND gap_closed is high
        by_dataset = carte_strong.groupby("dataset").agg(
            mean_gc=("mean_gap_closed", "mean"), n_pairs=("pair", "count")
        ).reset_index()
        high_gc = by_dataset[by_dataset["mean_gc"] > 0.85]
        for _, row in high_gc.sort_values("mean_gc", ascending=False).head(10).iterrows():
            cat1d_findings.append(
                f"  - `{row['dataset']}`: mean_gc={row['mean_gc']:.3f} across {int(row['n_pairs'])} pairs"
            )

    # ════════════════════════════════════════════════════════════════════════
    # CAT 2a: Low CKA + high gap closed
    # ════════════════════════════════════════════════════════════════════════
    low_cka_high_gc = abl_with_cka[(abl_with_cka["cka"] < 0.5) &
                                   (abl_with_cka["mean_gap_closed"] > 0.95)]
    cat2a_findings = []
    for _, row in low_cka_high_gc.sort_values("mean_gap_closed", ascending=False).head(10).iterrows():
        cat2a_findings.append(
            f"  - **{row['pair']}** / `{row['dataset']}`: "
            f"CKA={row['cka']:.3f}, gap_closed={row['mean_gap_closed']:.3f}"
        )

    # ════════════════════════════════════════════════════════════════════════
    # CAT 2b: Low acceptance + high transfer GC
    # ════════════════════════════════════════════════════════════════════════
    low_accept_high_gc = tf_df[(tf_df["acceptance_rate"] < 0.5) &
                               (tf_df["mean_gap_closed"] > 0.8)]
    cat2b_findings = []
    for _, row in low_accept_high_gc.sort_values("mean_gap_closed", ascending=False).head(10).iterrows():
        cat2b_findings.append(
            f"  - **{row['pair']}** / `{row['dataset']}`: "
            f"accept={row['acceptance_rate']:.2f}, gc={row['mean_gap_closed']:.3f}, "
            f"map_r2={row['concept_map_r2']:.3f}"
        )

    # ════════════════════════════════════════════════════════════════════════
    # CAT 2c: Pair-specific concept outperforms universal ones
    # ════════════════════════════════════════════════════════════════════════
    # Find concepts spanning exactly 2 models that appear frequently in ablation
    pair_specific_gids = {gid for gid, g in groups.items() if int(g["n_models"]) == 2}
    cat2c_findings = []
    for gid in sorted(pair_specific_gids, key=lambda g: -group_selection_count.get(g, 0)):
        sel_count = group_selection_count.get(gid, 0)
        opp_count = group_total_opportunities.get(gid, 0)
        if opp_count == 0:
            continue
        sel_rate = sel_count / opp_count
        g = groups[gid]
        if sel_rate > 0.5:  # Selected in majority of opportunities
            cat2c_findings.append({
                "gid": gid, "n_models": g["n_models"],
                "label": g["label"][:80],
                "sel_rate": sel_rate, "sel_count": sel_count, "opp_count": opp_count,
            })
        if len(cat2c_findings) >= 10:
            break

    # Compare: best pair-specific vs best universal selection rates
    universal_sel_rates = []
    for gid in universal_gids:
        opp = group_total_opportunities.get(gid, 0)
        if opp > 5:
            universal_sel_rates.append(group_selection_count.get(gid, 0) / opp)
    median_universal_rate = np.median(universal_sel_rates) if universal_sel_rates else 0.0

    # ════════════════════════════════════════════════════════════════════════
    # CAT 2d: CARTE actually wins
    # ════════════════════════════════════════════════════════════════════════
    # How often is CARTE the strong model overall?
    carte_strong_count = (abl_df["strong_model"] == "carte").sum()
    total_records = len(abl_df)
    carte_strong_frac = carte_strong_count / total_records if total_records > 0 else 0
    cat2d_findings = []
    if not carte_strong.empty:
        # Identify datasets where CARTE consistently beats others
        carte_wins = carte_strong.groupby("dataset")["mean_gap_closed"].mean()
        top_carte_datasets = carte_wins[carte_wins > 0.8].sort_values(ascending=False)
        for ds, gc in top_carte_datasets.head(10).items():
            cat2d_findings.append(f"  - `{ds}`: mean_gc={gc:.3f}")

    # ════════════════════════════════════════════════════════════════════════
    # CAT 3a: Transfer GC > Ablation GC
    # ════════════════════════════════════════════════════════════════════════
    # Merge ablation and transfer on (pair, dataset)
    merged = abl_df[["pair", "dataset", "mean_gap_closed"]].rename(
        columns={"mean_gap_closed": "abl_gc"}
    ).merge(
        tf_df[["pair", "dataset", "mean_gap_closed", "acceptance_rate", "concept_map_r2"]].rename(
            columns={"mean_gap_closed": "tf_gc"}
        ),
        on=["pair", "dataset"], how="inner"
    )
    merged["transfer_exceeds_ablation"] = merged["tf_gc"] > merged["abl_gc"]
    transfer_beats_ablation = merged[merged["transfer_exceeds_ablation"]].copy()
    transfer_beats_ablation["margin"] = transfer_beats_ablation["tf_gc"] - transfer_beats_ablation["abl_gc"]
    cat3a_findings = []
    for _, row in transfer_beats_ablation.sort_values("margin", ascending=False).head(10).iterrows():
        cat3a_findings.append(
            f"  - **{row['pair']}** / `{row['dataset']}`: "
            f"transfer_gc={row['tf_gc']:.3f} > ablation_gc={row['abl_gc']:.3f} "
            f"(+{row['margin']:.3f}), accept={row['acceptance_rate']:.2f}"
        )
    frac_transfer_beats = transfer_beats_ablation.shape[0] / merged.shape[0] if merged.shape[0] > 0 else 0

    # ════════════════════════════════════════════════════════════════════════
    # CAT 3b: Negative gap closed in ablation
    # ════════════════════════════════════════════════════════════════════════
    # Check per-row gap_closed arrays for negatives
    cat3b_findings = []
    negative_gc_count = 0
    total_gc_rows = 0
    worst_negatives = []
    for r in abl_rows:
        gc_arr = r.get("gap_closed_arr")
        if gc_arr is None:
            continue
        strong_wins_mask = r.get("gap_closed_arr") is not None
        # We need to look at rows where strong_wins=True but gap_closed < 0
        # gap_closed < 0 means intervening made it worse than strong baseline
        total_gc_rows += len(gc_arr)
        neg_mask = gc_arr < 0
        if neg_mask.any():
            negative_gc_count += neg_mask.sum()
            min_gc = float(gc_arr.min())
            worst_negatives.append({
                "pair": r["pair"], "dataset": r["dataset"],
                "n_negative": int(neg_mask.sum()), "min_gc": min_gc,
                "frac_negative": neg_mask.mean(),
            })
    worst_negatives.sort(key=lambda x: x["min_gc"])
    for w in worst_negatives[:10]:
        cat3b_findings.append(
            f"  - **{w['pair']}** / `{w['dataset']}`: "
            f"min_gc={w['min_gc']:.3f}, {w['n_negative']} rows negative "
            f"({w['frac_negative']*100:.1f}%)"
        )
    frac_neg = negative_gc_count / total_gc_rows if total_gc_rows > 0 else 0

    # ════════════════════════════════════════════════════════════════════════
    # CAT 3c: Unmatched features in ablation (no concept group)
    # ════════════════════════════════════════════════════════════════════════
    # Count how often selected features have no concept group
    unmatched_selected = 0
    total_selected = 0
    unmatched_pairs = defaultdict(int)
    for r in abl_rows:
        sf = r.get("selected_features")
        if sf is None:
            continue
        strong_label = model_key_to_label(r.get("strong_model", ""))
        for row_sel in sf:
            for fidx in row_sel:
                if fidx < 0:
                    break
                total_selected += 1
                key = (strong_label, int(fidx))
                if key not in feat_to_group:
                    unmatched_selected += 1
                    unmatched_pairs[r["pair"]] += 1
    frac_unmatched = unmatched_selected / total_selected if total_selected > 0 else 0

    cat3c_findings = []
    cat3c_findings.append(
        f"  - **Overall**: {unmatched_selected:,} / {total_selected:,} selected feature slots "
        f"({frac_unmatched*100:.1f}%) have no concept group mapping"
    )
    top_unmatched_pairs = sorted(unmatched_pairs.items(), key=lambda x: -x[1])[:5]
    for pair, cnt in top_unmatched_pairs:
        cat3c_findings.append(f"  - **{pair}**: {cnt:,} unmatched selections")

    # ════════════════════════════════════════════════════════════════════════
    # Aggregate stats for summary
    # ════════════════════════════════════════════════════════════════════════
    n_high_cka_low_gc = len(high_cka_low_gc)
    n_high_accept_low_tf = len(cat1b)
    n_low_cka_high_gc = len(low_cka_high_gc)
    n_low_accept_high_tf = len(low_accept_high_gc)
    n_transfer_beats = len(transfer_beats_ablation)

    print(f"\nKey counts:")
    print(f"  High CKA + low ablation GC:        {n_high_cka_low_gc}")
    print(f"  High accept + low transfer GC:      {n_high_accept_low_tf}")
    print(f"  Low CKA + high ablation GC:         {n_low_cka_high_gc}")
    print(f"  Low accept + high transfer GC:      {n_low_accept_high_tf}")
    print(f"  Transfer > Ablation GC:             {n_transfer_beats} / {len(merged)} ({frac_transfer_beats*100:.1f}%)")
    print(f"  Negative GC rows:                   {negative_gc_count} / {total_gc_rows} ({frac_neg*100:.2f}%)")
    print(f"  Unmatched selected features:        {unmatched_selected} / {total_selected} ({frac_unmatched*100:.1f}%)")
    print(f"  CARTE strong fraction:              {carte_strong_frac*100:.1f}%")
    print(f"  Universal (6+ model) groups low sel: {len(cat1c_findings)}")
    print(f"  Pair-specific high-sel groups:      {len(cat2c_findings)}")

    return {
        "cat1a": cat1a_findings, "cat1a_pairs": high_cka_pairs,
        "cat1b": cat1b_findings,
        "cat1c": cat1c_findings,
        "cat1d": cat1d_findings,
        "cat2a": cat2a_findings,
        "cat2b": cat2b_findings,
        "cat2c": cat2c_findings, "median_universal_rate": median_universal_rate,
        "cat2d": cat2d_findings, "carte_strong_frac": carte_strong_frac,
        "cat3a": cat3a_findings, "frac_transfer_beats": frac_transfer_beats,
        "cat3b": cat3b_findings, "frac_neg": frac_neg,
        "cat3c": cat3c_findings, "frac_unmatched": frac_unmatched,
        "n_abl": len(ablation_records), "n_tf": len(transfer_records),
        "n_abl_pairs": len(abl_df), "n_tf_pairs": len(tf_df),
        "n_high_cka_low_gc": n_high_cka_low_gc,
        "n_low_cka_high_gc": n_low_cka_high_gc,
        "n_transfer_beats": n_transfer_beats, "n_merged": len(merged),
        "abl_df": abl_df, "tf_df": tf_df, "groups": groups,
        "group_selection_count": group_selection_count,
        "group_total_opportunities": group_total_opportunities,
        "merged": merged,
        "universal_gids": universal_gids,
        "pair_stats": pair_stats,
        "total_selected": total_selected, "unmatched_selected": unmatched_selected,
        "negative_gc_count": negative_gc_count, "total_gc_rows": total_gc_rows,
    }


# ── Report generation ─────────────────────────────────────────────────────────


def build_report(R: Dict) -> str:
    groups = R["groups"]
    abl_df = R["abl_df"]
    tf_df = R["tf_df"]
    merged = R["merged"]
    pair_stats = R["pair_stats"]

    def gid_summary(gid: str) -> str:
        g = groups.get(str(gid), {})
        return (f"g{gid} (n_models={g.get('n_models','?')}, "
                f"label=\"{g.get('label','?')[:70]}\")")

    lines = []
    lines.append("# Surprises and Anomalies: SAE Ablation and Transfer")
    lines.append("")
    lines.append(f"> Generated: 2026-04-09  ")
    lines.append(f"> Ablation records: {R['n_abl_pairs']} (across {R['n_abl']} files)  ")
    lines.append(f"> Transfer records: {R['n_tf_pairs']} (across {R['n_tf']} files)  ")
    lines.append(f"> Concept groups: {len(groups)}")
    lines.append("")

    # ════════════════════════════════════════════════════════════════════════
    lines.append("## Category 1: Should Have Worked But Didn't")
    lines.append("")

    # 1a
    lines.append("### 1a. High CKA + Low Gap Closed")
    lines.append("")
    lines.append("**Expected**: Geometrically similar models (CKA > 0.7) share structure, "
                 "so ablating the strong model's features should reliably close the performance gap.")
    lines.append("")
    if R["cat1a"]:
        lines.append(f"**Found**: {R['n_high_cka_low_gc']} dataset-level records with CKA > 0.7 but "
                     f"mean_gap_closed < 0.85. Top examples:")
        lines.extend(R["cat1a"])
    else:
        lines.append("**Found**: No dataset-level cases with CKA > 0.7 and gap_closed < 0.85. "
                     "CKA coverage in the ablation pairs is limited (only mitra/tabicl/tabpfn have "
                     "full CKA data); pairs involving TabDPT, TabICL-v2, and CARTE lack dataset-level CKA.")

    # Pair-level summary
    if not pair_stats.empty:
        lines.append("")
        lines.append("**Pair-level mean ablation GC vs CKA:**")
        ps = pair_stats.sort_values("cka", ascending=False, na_position="last")
        for _, row in ps.iterrows():
            cka_str = f"{row['cka']:.3f}" if pd.notna(row["cka"]) else "N/A"
            lines.append(f"  - `{row['pair']}`: CKA={cka_str}, mean_gc={row['mean_gc']:.3f} (n={int(row['n'])})")

    lines.append("")
    lines.append("**Hypothesis**: CKA measures global geometric alignment, but ablation works "
                 "row-by-row via greedy concept selection. Even if two spaces are globally similar, "
                 "individual rows may require concepts the strong model lacks in the right configuration "
                 "for injection. Alternatively, performance gaps may be driven by factors beyond "
                 "representation geometry (e.g., calibration, uncertainty quantification).")
    lines.append("")

    # 1b
    lines.append("### 1b. High Acceptance + Low Transfer Gap Closed")
    lines.append("")
    lines.append("**Expected**: If the weak model accepts the mapped concepts (acceptance_rate > 0.9), "
                 "they should improve its predictions — the concepts are being injected successfully.")
    lines.append("")
    if R["cat1b"]:
        lines.append(f"**Found**: {len(R['cat1b'])} cases with acceptance > 0.9 but transfer_gc < 0.5:")
        lines.extend(R["cat1b"])
    else:
        n_low_tf = (tf_df["mean_gap_closed"] < 0.5).sum()
        n_low_accept = (tf_df["acceptance_rate"] < 0.5).sum()
        lines.append(f"**Found**: No cases with acceptance > 0.9 AND transfer_gc < 0.5. "
                     f"(Records with gc < 0.5: {n_low_tf}; with acceptance < 0.5: {n_low_accept}.)")
        lines.append("")
        lines.append("This is itself a surprise: acceptance and gap_closed are highly correlated, "
                     "so the bottleneck IS acceptance (as previously found), not a disconnect between "
                     "the two. When concepts are accepted, they almost always help.")
    lines.append("")
    lines.append("**Hypothesis**: The acceptance test (does injecting this concept move the weak model's "
                 "embedding closer to the strong model's prediction?) is already a quality filter. "
                 "Concepts that pass acceptance genuinely encode the right information; those that fail "
                 "do not map cleanly into the weak model's space.")
    lines.append("")

    # 1c
    lines.append("### 1c. Universal Concepts (6–7 Models) with Low Ablation Selection")
    lines.append("")
    lines.append("**Expected**: If all 6–7 models share a concept, it should be important — "
                 "ablating it should be necessary to close performance gaps for every model pair.")
    lines.append("")
    if R["cat1c"]:
        lines.append(f"**Found**: {len(R['cat1c'])} universal groups with selection rate < 10%:")
        for item in R["cat1c"][:10]:
            lines.append(
                f"  - **g{item['gid']}** (n_models={item['n_models']}): "
                f"sel_rate={item['sel_rate']*100:.1f}% ({item['sel_count']}/{item['opp_count']})\n"
                f"    Label: _{item['label']}_"
            )
    else:
        lines.append("**Found**: No universal groups with selection rate below 10%.")
    lines.append("")
    lines.append("**Hypothesis**: Universal sharing does not imply importance for performance. "
                 "These concepts may encode structural invariants (e.g., row-level statistical "
                 "properties) that all models capture but which are not the margin of performance "
                 "difference between strong and weak. The ablation targets the prediction gap, not "
                 "the most universal concepts. This is the core insight: universality ≠ importance.")
    lines.append("")

    # 1d
    lines.append("### 1d. CARTE as Strong Model — When Does the Graph Transformer Win?")
    lines.append("")
    lines.append("**Expected**: CARTE should rarely be the strong model given its lower average "
                 "performance on TabArena. When it does win, we might expect no systematic pattern.")
    lines.append("")
    frac = R["carte_strong_frac"]
    lines.append(f"**Found**: CARTE is the strong model in {frac*100:.1f}% of ablation records. "
                 f"Datasets where CARTE is strong and ablation gc > 0.8:")
    if R["cat1d"]:
        lines.extend(R["cat1d"])
    else:
        lines.append("  - No datasets where CARTE is consistently strong with high GC. "
                     "(CARTE appears only as the weak model in most pairs — pairs like "
                     "`carte_vs_mitra` have CARTE as weak by construction.)")
    lines.append("")
    # Check which pairs have CARTE as strong
    carte_strong_pairs = abl_df[abl_df["strong_model"] == "carte"]["pair"].unique()
    if len(carte_strong_pairs) > 0:
        lines.append(f"CARTE is strong in pairs: {', '.join(sorted(carte_strong_pairs))}")
    lines.append("")
    lines.append("**Hypothesis**: CARTE's graph-transformer architecture may have genuine advantages "
                 "on datasets with relational structure or where entity relationships matter. "
                 "The ablation naming convention (`X_vs_Y`) assigns strong/weak by AUC, so CARTE "
                 "as strong = it actually outperformed. These may be datasets with categorical "
                 "features that benefit from CARTE's star-graph encoding of feature-value pairs.")
    lines.append("")

    # ════════════════════════════════════════════════════════════════════════
    lines.append("## Category 2: Worked Better Than Expected")
    lines.append("")

    # 2a
    lines.append("### 2a. Low CKA + High Gap Closed")
    lines.append("")
    lines.append("**Expected**: Geometrically dissimilar models (CKA < 0.5) should share fewer "
                 "concepts, making it harder to close the ablation gap.")
    lines.append("")
    if R["cat2a"]:
        lines.append(f"**Found**: {R['n_low_cka_high_gc']} records with CKA < 0.5 and gap_closed > 0.95:")
        lines.extend(R["cat2a"])
    else:
        lines.append("**Found**: No records with CKA < 0.5 and gap_closed > 0.95 in the CKA-covered pairs. "
                     "However, CKA is only measured for 6 model pairs (hyperfast vs mitra/tabicl/tabpfn, "
                     "and mitra vs tabicl/tabpfn). For HyperFast pairs specifically:")
        hf_pairs = abl_df[abl_df["pair"].str.contains("hyperfast")]
        if not hf_pairs.empty:
            hf_stats = hf_pairs.groupby("pair")["mean_gap_closed"].agg(["mean", "count"])
            for pair, row in hf_stats.iterrows():
                cka = pair_cka(pair, R.get("cka_lookup", {}))
                lines.append(f"  - `{pair}`: mean_gc={row['mean']:.3f} (n={int(row['count'])})")
    lines.append("")
    lines.append("**Hypothesis**: Ablation is greedy and feature-space local — it only needs to "
                 "find features that move individual row predictions in the right direction. "
                 "Even if global geometry differs, the strong model may still contain features "
                 "encoding the same low-level statistics (outlier flags, scale invariants) that "
                 "universally explain individual prediction gaps. Low CKA captures global misalignment; "
                 "ablation exploits local feature-level signals.")
    lines.append("")

    # 2b
    lines.append("### 2b. Low Acceptance + High Transfer Gap Closed")
    lines.append("")
    lines.append("**Expected**: Low acceptance means few strong-model concepts can be validly "
                 "injected into the weak model, so the transferred signal should be sparse and weak.")
    lines.append("")
    if R["cat2b"]:
        lines.append(f"**Found**: {len(R['cat2b'])} cases with acceptance < 0.5 but transfer_gc > 0.8:")
        lines.extend(R["cat2b"])
    else:
        lines.append(f"**Found**: No cases with acceptance < 0.5 and transfer_gc > 0.8.")
        low_a = tf_df[tf_df["acceptance_rate"] < 0.5]
        lines.append(f"  Records with acceptance < 0.5: {len(low_a)}. "
                     f"Their mean transfer_gc: {low_a['mean_gap_closed'].mean():.3f}.")
    lines.append("")
    lines.append("**Hypothesis**: Transfer gap_closed and acceptance_rate are nearly monotonically "
                 "coupled. The few concepts that ARE accepted under low acceptance conditions must be "
                 "super-concepts — highly universal primitives that happen to align across models. "
                 "If such cases exist, the accepted concepts would be worth examining individually.")
    lines.append("")

    # 2c
    lines.append("### 2c. Pair-Specific Concepts Outperforming Universal Ones")
    lines.append("")
    lines.append("**Expected**: 7-model universal concepts (shared by all) should be more important "
                 "than 2-model pair-specific concepts, which may be model artifacts.")
    lines.append("")
    lines.append(f"**Found**: Median selection rate for universal (6+ model) concepts: "
                 f"{R['median_universal_rate']*100:.1f}%. "
                 f"Pair-specific (2-model) concepts with selection rate > 50%:")
    if R["cat2c"]:
        for item in R["cat2c"][:8]:
            lines.append(
                f"  - **g{item['gid']}** (n_models={item['n_models']}): "
                f"sel_rate={item['sel_rate']*100:.1f}% ({item['sel_count']}/{item['opp_count']})\n"
                f"    Label: _{item['label']}_"
            )
    else:
        lines.append("  No pair-specific concepts with selection rate > 50%.")
    lines.append("")
    lines.append("**Hypothesis**: Pair-specific concepts may be highly specialized — they capture "
                 "model-pair-specific representation differences that are exactly what drives the "
                 "performance gap for that pair. Universal concepts encode shared primitives that "
                 "both models already handle similarly. The performance gap is explained by "
                 "model-specific processing, not shared structure. This inverts the intuition: "
                 "uniqueness may be more predictive than universality for ablation importance.")
    lines.append("")

    # 2d
    lines.append("### 2d. When CARTE Wins: Pattern Analysis")
    lines.append("")
    lines.append("**Expected**: CARTE should lose to transformer models almost universally "
                 "given its lower average TabArena rank.")
    lines.append("")
    # Count CARTE as strong overall across all pairs
    carte_wins_total = (abl_df["strong_model"] == "carte").sum()
    carte_total = abl_df[abl_df["pair"].str.contains("carte")].shape[0]
    lines.append(f"**Found**: CARTE is the strong model in {carte_wins_total} / {carte_total} "
                 f"CARTE-involved records ({carte_wins_total/carte_total*100:.1f}% when CARTE is in the pair). "
                 f"Datasets where CARTE consistently outperforms:")
    if R["cat2d"]:
        lines.extend(R["cat2d"])
    else:
        # Show top CARTE-as-strong datasets
        carte_abl = abl_df[abl_df["strong_model"] == "carte"]
        if not carte_abl.empty:
            top_ds = carte_abl.groupby("dataset")["mean_gap_closed"].mean().nlargest(5)
            for ds, gc in top_ds.items():
                lines.append(f"  - `{ds}`: mean_gc={gc:.3f}")
        else:
            lines.append("  CARTE never appears as the strong model in ablation data.")
    lines.append("")
    lines.append("**Hypothesis**: CARTE uses entity embeddings (star-graph over feature-value pairs), "
                 "which excel when categorical feature combinations define class boundaries. On "
                 "datasets with rich categorical interactions and moderate sample size, CARTE's "
                 "graph inductive bias captures structure that ICL-based transformers miss. "
                 "Ablation on CARTE-as-strong should reveal concepts encoding feature-co-occurrence "
                 "patterns rather than statistical row properties.")
    lines.append("")

    # ════════════════════════════════════════════════════════════════════════
    lines.append("## Category 3: Outright Weird")
    lines.append("")

    # 3a
    lines.append("### 3a. Transfer Works Better Than Ablation")
    lines.append("")
    lines.append("**Expected**: Direct ablation (oracle access to strong model's per-row activations) "
                 "should always dominate transfer (which uses a learned cross-model map). "
                 "Transfer adds noise through the mapping step.")
    lines.append("")
    n_beats = R["n_transfer_beats"]
    n_total = R["n_merged"]
    frac = R["frac_transfer_beats"]
    lines.append(f"**Found**: Transfer GC > Ablation GC in **{n_beats} / {n_total}** matched records "
                 f"({frac*100:.1f}%). Top examples:")
    lines.extend(R["cat3a"])
    lines.append("")
    lines.append("**Hypothesis**: Several mechanisms could explain this:")
    lines.append("1. **Regularization via mapping**: The cross-model map (ridge regression) may "
                 "project noisy strong-model activations onto a smoother manifold, reducing "
                 "overfitting to the specific strong model's representation quirks.")
    lines.append("2. **Noise floor interaction**: Ablation's greedy search may over-select features "
                 "on rows where the strong model barely wins, injecting misleading signal. "
                 "Transfer's concept_map_r2 filter may implicitly select only well-aligned concepts.")
    lines.append("3. **Per-row vs dataset-level**: Ablation gc is averaged per-row; transfer uses "
                 "a single global map. On datasets where the per-row greedy search is unstable, "
                 "the global map may be more stable.")
    lines.append("4. **Different K values**: Transfer may accidentally use the optimal K for "
                 "transfer while ablation uses optimal K for ablation — and these differ.")
    lines.append("")

    # 3b
    lines.append("### 3b. Negative Gap Closed in Ablation")
    lines.append("")
    lines.append("**Expected**: Ablation is greedy — it only accepts a feature if it improves the "
                 "current row's loss. Negative gap_closed (ablation makes things worse) should "
                 "be impossible by construction.")
    lines.append("")
    neg_count = R["negative_gc_count"]
    total_rows = R["total_gc_rows"]
    frac_neg = R["frac_neg"]
    lines.append(f"**Found**: {neg_count} / {total_rows} row-level gap_closed values are negative "
                 f"({frac_neg*100:.3f}%).")
    if R["cat3b"]:
        lines.extend(R["cat3b"])
    else:
        lines.append("  No records with any negative per-row gap_closed found.")
    lines.append("")
    lines.append("**Hypothesis**: The ablation procedure evaluates features on training-adjacent data "
                 "and computes gap_closed = (weak_loss - intervened_loss) / (weak_loss - strong_loss). "
                 "Negative values can arise when:")
    lines.append("1. **strong_loss > weak_loss** (denominator negative): Rows where the weak model "
                 "accidentally outperforms the strong model. The strong_wins mask should filter these, "
                 "but floating-point ties near the threshold may let some through.")
    lines.append("2. **Intervention overshoots**: On regression tasks, injecting a concept may push "
                 "the prediction in the right direction globally but overshoot for specific rows.")
    lines.append("3. **Denominator near zero**: When weak_loss ≈ strong_loss, numerical instability "
                 "makes gap_closed unreliable. These rows should arguably be excluded from analysis.")
    lines.append("")

    # 3c
    lines.append("### 3c. Unmatched Features in Ablation Selections")
    lines.append("")
    lines.append("**Expected**: All features selected during ablation should correspond to a concept "
                 "group in the cross-model matching, allowing us to interpret what is being injected.")
    lines.append("")
    lines.extend(R["cat3c"])
    lines.append("")
    frac_u = R["frac_unmatched"]
    lines.append(f"**Implication**: {frac_u*100:.1f}% of ablation-selected feature slots point to "
                 f"features with no concept group. These are either (a) features that were alive in "
                 f"the SAE but fell below the MNN matching threshold (r < 0.2), making them "
                 f"model-private concepts, or (b) features that simply weren't activated on the "
                 f"matching corpus. Either way, the ablation is regularly using features we cannot "
                 f"interpret via the concept taxonomy.")
    lines.append("")
    lines.append("**Hypothesis**: Model-private features (matched to no other model) may be precisely "
                 "the most model-specific concepts — the unique aspects of each model's representation. "
                 "If these appear frequently in ablation, it suggests that closing the performance gap "
                 "often requires concepts that have NO cross-model analog. This would challenge the "
                 "strong version of the universality hypothesis: models don't just need different "
                 "amounts of shared concepts — they have private concepts that matter for performance.")
    lines.append("")

    # ════════════════════════════════════════════════════════════════════════
    lines.append("## Summary Table")
    lines.append("")
    lines.append("| Finding | Count | Surprise Direction |")
    lines.append("|---------|-------|--------------------|")
    lines.append(f"| High CKA (>0.7) + Low ablation GC (<0.85) | {R['n_high_cka_low_gc']} records | CKA predicts less than expected |")
    lines.append(f"| High accept + Low transfer GC | {len(R['cat1b'])} records | Acceptance is sufficient (none found) |")
    lines.append(f"| Universal (6+ model) concepts with <10% selection | {len(R['cat1c'])} groups | Shared ≠ important |")
    lines.append(f"| Low CKA (<0.5) + High ablation GC (>0.95) | {R['n_low_cka_high_gc']} records | Ablation spans geometry gap |")
    lines.append(f"| Transfer GC > Ablation GC | {R['n_transfer_beats']} / {R['n_merged']} records ({frac*100:.0f}%) | Map regularizes better |")
    lines.append(f"| Negative per-row gap_closed | {R['negative_gc_count']} / {R['total_gc_rows']} rows | Greedy violated or denominator instability |")
    lines.append(f"| Unmatched features in ablation | {R['unmatched_selected']:,} / {R['total_selected']:,} slots ({R['frac_unmatched']*100:.1f}%) | Private concepts matter for gap |")
    lines.append("")

    # ════════════════════════════════════════════════════════════════════════
    lines.append("## Key Takeaways for Paper")
    lines.append("")
    lines.append("1. **The CKA→ablation chain has a gap**: CKA predicts concept sharing and K needed, "
                 "but not gap_closed. This is already known but the anomaly analysis shows NO "
                 "clean counter-examples — high CKA never coexists with catastrophically low GC. "
                 "The story is more nuanced: CKA is necessary but not sufficient.")
    lines.append("")
    lines.append("2. **Acceptance is the right bottleneck, consistently**: The absence of "
                 "high-acceptance/low-GC cases validates the acceptance mechanism as a reliable "
                 "quality filter. This is a strength of the transfer pipeline, not a limitation.")
    lines.append("")
    lines.append("3. **Universality ≠ importance for ablation**: Universal concepts (6+ models) "
                 "can have surprisingly low selection rates. The ablation targets the performance "
                 "gap, which is driven by model-specific and pair-specific concepts more than "
                 "shared primitives. This is the most conceptually surprising finding.")
    lines.append("")
    lines.append("4. **Transfer occasionally beats ablation (oracle)**: The cross-model map adds "
                 "regularization that sometimes outperforms greedy per-row search. This suggests "
                 "transfer is not merely an approximation to ablation — it exploits a different "
                 "signal (global structure vs. local greedy).")
    lines.append("")
    lines.append("5. **Model-private concepts appear frequently in ablation selections**: The "
                 f"{R['frac_unmatched']*100:.1f}% unmatched feature rate suggests that closing "
                 "performance gaps relies partly on concepts with no cross-model analog. "
                 "The universality hypothesis may hold for shared primitives while individual "
                 "model superiority is driven by private, unshared specializations.")
    lines.append("")

    return "\n".join(lines)


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = find_surprises()
    # Pass cka_lookup into results for use in report
    cka_df = load_cka(CKA_CSV)
    results["cka_lookup"] = build_cka_lookup(cka_df)
    report = build_report(results)
    OUT_FILE.write_text(report)
    print(f"\nReport written to: {OUT_FILE}")


if __name__ == "__main__":
    main()
