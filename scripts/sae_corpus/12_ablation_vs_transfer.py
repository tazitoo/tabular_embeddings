#!/usr/bin/env python3
"""Compare ablation results with transfer results to understand the transfer gap.

Ablation: zero out SAE features from the strong model until predictions match the weak
  model — shows which concepts the strong model HAS that matter.
Transfer: inject SAE features from the strong model INTO the weak model via a learned
  map — shows which concepts can actually cross the model boundary.

The gap between ablation gap_closed and transfer gap_closed reveals concepts that are
important but NOT transferable.

Output:
    docs/analysis/2026-04-09-ablation-vs-transfer.md

Usage:
    python scripts/sae_corpus/12_ablation_vs_transfer.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts._project_root import PROJECT_ROOT

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ABL_ROOT = PROJECT_ROOT / "output" / "ablation_sweep"
TR_ROOT = PROJECT_ROOT / "output" / "transfer_sweep_v2"
LABELS_PATH = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"
CKA_CSV = PROJECT_ROOT / "output" / "geometric_sweep_full.csv"
OUT_PATH = PROJECT_ROOT / "docs" / "analysis" / "2026-04-09-ablation-vs-transfer.md"

# Model name normalisation (labels use Title-case, directories use lower-case)
MODEL_NORM = {
    "carte": "CARTE",
    "hyperfast": "HyperFast",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
}


# ---------------------------------------------------------------------------
# Load CKA scores (median over datasets per pair)
# ---------------------------------------------------------------------------
def load_cka() -> dict[str, float]:
    """Return {canonical_pair: median_cka} where pair is 'modelA_vs_modelB'."""
    import csv
    rows = []
    with open(CKA_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    pair_scores: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        ma = row["model_a"].lower()
        mb = row["model_b"].lower()
        score = float(row["cka_score"])
        key = tuple(sorted([ma, mb]))
        pair_scores[key].append(score)

    return {f"{k[0]}_vs_{k[1]}": float(np.median(v)) for k, v in pair_scores.items()}


# ---------------------------------------------------------------------------
# Load concept labels
# ---------------------------------------------------------------------------
def load_labels() -> tuple[dict[str, dict], dict[tuple[str, int], str]]:
    """Return (groups, feature_to_group_id) where groups is {id: {label, category, members}}."""
    with open(LABELS_PATH) as f:
        raw = json.load(f)
    groups = {}
    feature_to_group: dict[tuple[str, int], str] = {}
    for gid, gdata in raw.get("concept_groups", {}).items():
        label = gdata.get("label", "")
        category = gdata.get("category", "other")
        members = gdata.get("members", [])
        groups[gid] = {"label": label, "category": category, "members": members}
        for model, feat_idx in members:
            feature_to_group[(model, int(feat_idx))] = gid
    return groups, feature_to_group


# ---------------------------------------------------------------------------
# Load one pair's results (ablation + transfer)
# ---------------------------------------------------------------------------
def load_pair(pair_name: str) -> list[dict]:
    """Load matched (ablation, transfer) records for all shared datasets."""
    abl_dir = ABL_ROOT / pair_name
    tr_dir = TR_ROOT / pair_name

    if not abl_dir.exists() or not tr_dir.exists():
        return []

    abl_files = {p.stem: p for p in abl_dir.glob("*.npz")}
    tr_files = {p.stem: p for p in tr_dir.glob("*.npz")}
    shared = sorted(set(abl_files) & set(tr_files))

    records = []
    for ds in shared:
        abl = np.load(str(abl_files[ds]), allow_pickle=True)
        tr = np.load(str(tr_files[ds]), allow_pickle=True)

        # Skip stub files that lack actual ablation data
        if "mean_gap_closed" not in abl or "mean_gap_closed" not in tr:
            continue

        ablation_gc = float(abl["mean_gap_closed"])
        transfer_gc = float(tr["mean_gap_closed"])
        transfer_gap = ablation_gc - transfer_gc

        # Pull concept-level info from ablation
        selected_feats = abl.get("selected_features", None)
        feature_indices = abl.get("feature_indices", None)

        # Transfer acceptance info
        concept_map_r2 = float(tr.get("concept_map_r2", np.nan))
        acceptance_rate = float(tr.get("acceptance_rate", np.nan))
        feature_acceptance = tr.get("feature_acceptance", None)  # (N, 3): feat_idx, n_tried, n_accepted

        strong = str(abl["strong_model"])
        weak = str(abl["weak_model"])

        records.append(dict(
            pair=pair_name,
            dataset=ds,
            strong=strong,
            weak=weak,
            ablation_gc=ablation_gc,
            transfer_gc=transfer_gc,
            transfer_gap=transfer_gap,
            concept_map_r2=concept_map_r2,
            acceptance_rate=acceptance_rate,
            selected_features=selected_feats,
            feature_indices=feature_indices,
            feature_acceptance=feature_acceptance,
            strong_wins=int(abl.get("n_strong_wins", 0)),
            n_query=int(abl.get("n_query", 0)),
        ))

    return records


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main() -> None:
    print("Loading CKA scores...")
    cka_scores = load_cka()

    print("Loading concept labels...")
    groups, feature_to_group = load_labels()

    # Collect all pairs present in BOTH sweeps
    abl_pairs = {p.name for p in ABL_ROOT.iterdir() if p.is_dir()}
    tr_pairs = {p.name for p in TR_ROOT.iterdir() if p.is_dir()}
    shared_pairs = sorted(abl_pairs & tr_pairs)
    abl_only = sorted(abl_pairs - tr_pairs)

    print(f"Pairs in both sweeps: {len(shared_pairs)}")
    print(f"Pairs in ablation only: {len(abl_only)}")

    all_records: list[dict] = []
    for pair in shared_pairs:
        recs = load_pair(pair)
        all_records.extend(recs)
        print(f"  {pair}: {len(recs)} datasets")

    if not all_records:
        print("No matched records found — exiting.")
        return

    # -----------------------------------------------------------------------
    # Section 1: Global summary
    # -----------------------------------------------------------------------
    abl_gc = np.array([r["ablation_gc"] for r in all_records])
    tr_gc = np.array([r["transfer_gc"] for r in all_records])
    gap = np.array([r["transfer_gap"] for r in all_records])
    r2 = np.array([r["concept_map_r2"] for r in all_records])
    acc_rate = np.array([r["acceptance_rate"] for r in all_records])

    # Correlation: ablation_gc vs transfer_gc
    corr_abl_tr = float(np.corrcoef(abl_gc, tr_gc)[0, 1])
    corr_r2_tr = float(np.corrcoef(r2[~np.isnan(r2)], tr_gc[~np.isnan(r2)])[0, 1])
    corr_r2_gap = float(np.corrcoef(r2[~np.isnan(r2)], gap[~np.isnan(r2)])[0, 1])

    # -----------------------------------------------------------------------
    # Section 2: High-ablation, low-transfer cases
    # -----------------------------------------------------------------------
    high_abl_thresh = 0.8
    low_tr_thresh = 0.5
    gap_cases = [r for r in all_records
                 if r["ablation_gc"] > high_abl_thresh and r["transfer_gc"] < low_tr_thresh]

    # -----------------------------------------------------------------------
    # Section 3: Per model-pair summary
    # -----------------------------------------------------------------------
    pair_stats: dict[str, dict] = {}
    for pair in shared_pairs:
        recs = [r for r in all_records if r["pair"] == pair]
        if not recs:
            continue
        a_gc = np.array([r["ablation_gc"] for r in recs])
        t_gc = np.array([r["transfer_gc"] for r in recs])
        g = np.array([r["transfer_gap"] for r in recs])
        r2v = np.array([r["concept_map_r2"] for r in recs])
        acv = np.array([r["acceptance_rate"] for r in recs])

        # Look up CKA for this pair
        # Pair name is "strong_vs_weak" but order may differ from CKA CSV
        models = pair.split("_vs_")
        ma, mb = models[0], models[1]
        cka_key = f"{min(ma,mb)}_vs_{max(ma,mb)}"
        cka_val = cka_scores.get(cka_key, float("nan"))

        pair_stats[pair] = dict(
            n_datasets=len(recs),
            mean_abl_gc=float(np.mean(a_gc)),
            mean_tr_gc=float(np.mean(t_gc)),
            mean_gap=float(np.mean(g)),
            median_gap=float(np.median(g)),
            mean_r2=float(np.nanmean(r2v)),
            mean_acceptance=float(np.nanmean(acv)),
            cka=cka_val,
            strong=recs[0]["strong"],
            weak=recs[0]["weak"],
        )

    # -----------------------------------------------------------------------
    # Section 4: Concept-level transfer efficiency
    # Top ablation concepts vs transfer acceptance rate
    # -----------------------------------------------------------------------
    # Accumulate ablation selections per concept group
    abl_group_counts: dict[str, int] = defaultdict(int)
    # Accumulate transfer acceptance per concept group: {gid: [acceptance_fractions]}
    tr_group_acceptance: dict[str, list[float]] = defaultdict(list)

    for r in all_records:
        strong_label = MODEL_NORM.get(r["strong"], r["strong"])

        # Ablation: count how many times each concept group was selected
        sel = r["selected_features"]
        if sel is not None and sel.ndim == 2:
            # shape (n_query_rows, max_k) — flatten
            for row in sel:
                for fi in row:
                    if fi < 0:
                        continue
                    gid = feature_to_group.get((strong_label, int(fi)))
                    if gid is not None:
                        abl_group_counts[gid] += 1

        # Transfer: acceptance fraction per feature, map back to concept groups
        fa = r["feature_acceptance"]
        if fa is not None and fa.ndim == 2 and fa.shape[1] >= 3:
            # columns: feat_idx, n_tried, n_accepted
            for row_fa in fa:
                fi = int(row_fa[0])
                n_tried = int(row_fa[1])
                n_accepted = int(row_fa[2])
                if n_tried <= 0:
                    continue
                frac = n_accepted / n_tried
                gid = feature_to_group.get((strong_label, fi))
                if gid is not None:
                    tr_group_acceptance[gid].append(frac)

    # Top 30 most ablated groups
    top_abl_groups = sorted(abl_group_counts, key=lambda g: -abl_group_counts[g])[:30]

    # -----------------------------------------------------------------------
    # Section 5: Category-level breakdown
    # -----------------------------------------------------------------------
    cat_abl: dict[str, int] = defaultdict(int)
    cat_tr_acc: dict[str, list[float]] = defaultdict(list)
    for gid, count in abl_group_counts.items():
        cat = groups.get(gid, {}).get("category", "other")
        cat_abl[cat] += count
    for gid, accs in tr_group_acceptance.items():
        cat = groups.get(gid, {}).get("category", "other")
        cat_tr_acc[cat].extend(accs)

    # CKA vs transfer success correlation
    pairs_with_cka = [(ps["cka"], ps["mean_tr_gc"])
                      for ps in pair_stats.values()
                      if not np.isnan(ps["cka"])]
    if len(pairs_with_cka) >= 3:
        cka_vals = [x[0] for x in pairs_with_cka]
        tr_vals = [x[1] for x in pairs_with_cka]
        corr_cka_tr = float(np.corrcoef(cka_vals, tr_vals)[0, 1])
    else:
        corr_cka_tr = float("nan")

    # -----------------------------------------------------------------------
    # Write markdown
    # -----------------------------------------------------------------------
    lines = []
    W = lines.append

    W("# Ablation vs Transfer Analysis")
    W("")
    W("**Date:** 2026-04-09")
    W(f"**Pairs with both sweeps:** {len(shared_pairs)}  (ablation-only: {len(abl_only)})")
    W(f"**Total (pair, dataset) records:** {len(all_records)}")
    W("")
    W("---")
    W("")

    # --- Section 1 ---
    W("## 1. Global Summary")
    W("")
    W("| Metric | Value |")
    W("|--------|-------|")
    W(f"| Mean ablation gap_closed | {np.mean(abl_gc):.3f} |")
    W(f"| Mean transfer gap_closed | {np.mean(tr_gc):.3f} |")
    W(f"| Mean transfer gap (abl − tr) | {np.mean(gap):.3f} |")
    W(f"| Median transfer gap | {np.median(gap):.3f} |")
    W(f"| Corr(ablation_gc, transfer_gc) | {corr_abl_tr:.3f} |")
    W(f"| Corr(concept_map_r2, transfer_gc) | {corr_r2_tr:.3f} |")
    W(f"| Corr(concept_map_r2, transfer_gap) | {corr_r2_gap:.3f} |")
    W(f"| Mean concept_map_r2 | {np.nanmean(r2):.3f} |")
    W(f"| Mean acceptance_rate | {np.nanmean(acc_rate):.3f} |")
    W("")
    W("**Transfer efficiency** is defined as transfer_gc / ablation_gc (what fraction of")
    W("the ablatable gap can actually be bridged via the learned cross-model map).")
    eff = np.where(abl_gc > 0.05, tr_gc / abl_gc, np.nan)
    W(f"Mean transfer efficiency: {np.nanmean(eff):.3f}  "
      f"(median: {np.nanmedian(eff):.3f})")
    W("")

    # distribution of gap
    W("### Gap distribution (ablation_gc − transfer_gc)")
    W("")
    bins = [(-np.inf, -0.2), (-0.2, 0), (0, 0.2), (0.2, 0.5), (0.5, np.inf)]
    bin_labels = ["< -0.20", "-0.20–0", "0–0.20", "0.20–0.50", "> 0.50"]
    W("| Range | Count | % |")
    W("|-------|-------|---|")
    for (lo, hi), lbl in zip(bins, bin_labels):
        n = int(np.sum((gap >= lo) & (gap < hi)))
        W(f"| {lbl} | {n} | {100*n/len(gap):.1f}% |")
    W("")

    # --- Section 2 ---
    W("## 2. High-Ablation / Low-Transfer Cases (Transfer Gap Cases)")
    W("")
    W(f"Cases where ablation_gc > {high_abl_thresh} but transfer_gc < {low_tr_thresh}: "
      f"**{len(gap_cases)}** of {len(all_records)} ({100*len(gap_cases)/len(all_records):.1f}%)")
    W("")
    if gap_cases:
        gap_r2 = np.array([r["concept_map_r2"] for r in gap_cases])
        gap_acc = np.array([r["acceptance_rate"] for r in gap_cases])
        all_r2 = np.array([r["concept_map_r2"] for r in all_records])
        all_acc = np.array([r["acceptance_rate"] for r in all_records])
        W("| Metric | Gap cases | All cases |")
        W("|--------|-----------|-----------|")
        W(f"| Mean concept_map_r2 | {np.nanmean(gap_r2):.3f} | {np.nanmean(all_r2):.3f} |")
        W(f"| Mean acceptance_rate | {np.nanmean(gap_acc):.3f} | {np.nanmean(all_acc):.3f} |")
        W("")
        W("### Top transfer gap cases")
        W("")
        W("| Pair | Dataset | Ablation GC | Transfer GC | Gap | Map R² | Accept. |")
        W("|------|---------|-------------|-------------|-----|--------|---------|")
        sorted_cases = sorted(gap_cases, key=lambda r: -(r["ablation_gc"] - r["transfer_gc"]))
        for r in sorted_cases[:20]:
            W(f"| {r['pair']} | {r['dataset']} | {r['ablation_gc']:.3f} | "
              f"{r['transfer_gc']:.3f} | {r['transfer_gap']:.3f} | "
              f"{r['concept_map_r2']:.3f} | {r['acceptance_rate']:.3f} |")
        W("")
        # Which pairs are most represented in gap cases?
        pair_gap_counts: dict[str, int] = defaultdict(int)
        for r in gap_cases:
            pair_gap_counts[r["pair"]] += 1
        W("### Pairs most represented in gap cases")
        W("")
        W("| Pair | Gap case count | % of pair's datasets |")
        W("|------|---------------|----------------------|")
        for pair, cnt in sorted(pair_gap_counts.items(), key=lambda x: -x[1]):
            total = sum(1 for r in all_records if r["pair"] == pair)
            W(f"| {pair} | {cnt} | {100*cnt/total:.0f}% |")
        W("")

    # --- Section 3 ---
    W("## 3. Per Model-Pair Summary")
    W("")
    W("Sorted by mean transfer gap (largest first).")
    W("")
    W("| Pair | Strong→Weak | N | Abl GC | Tr GC | Gap | Map R² | Accept. | CKA |")
    W("|------|-------------|---|--------|-------|-----|--------|---------|-----|")
    sorted_pairs = sorted(pair_stats.items(), key=lambda x: -x[1]["mean_gap"])
    for pair, ps in sorted_pairs:
        cka_str = f"{ps['cka']:.3f}" if not np.isnan(ps["cka"]) else "n/a"
        W(f"| {pair} | {ps['strong']}→{ps['weak']} | {ps['n_datasets']} | "
          f"{ps['mean_abl_gc']:.3f} | {ps['mean_tr_gc']:.3f} | "
          f"{ps['mean_gap']:.3f} | {ps['mean_r2']:.3f} | "
          f"{ps['mean_acceptance']:.3f} | {cka_str} |")
    W("")
    W(f"**Corr(CKA, mean_transfer_gc) across pairs: {corr_cka_tr:.3f}**")
    W("")
    W("Interpretation: does geometric similarity (CKA) predict how much of the ablatable")
    W("gap can be recovered via transfer?  A positive correlation means geometrically-")
    W("similar model pairs transfer concepts more successfully.")
    W("")

    # --- Section 4 ---
    W("## 4. Concept-Level Transfer Efficiency")
    W("")
    W("For each concept group, we measure:")
    W("- **ablation_count**: how often any feature from this group was zeroed in ablation")
    W("- **mean_transfer_acceptance**: fraction of times the feature was accepted in transfer")
    W("- **transfer_efficiency**: acceptance / ablation selectivity (transferable vs. important)")
    W("")
    W("### Top 30 Most-Ablated Groups vs Transfer Acceptance")
    W("")
    W("| Rank | Group ID | Category | Abl Count | Mean Tr Accept | Label (120 chars) |")
    W("|------|----------|----------|-----------|----------------|-------------------|")
    for rank, gid in enumerate(top_abl_groups, 1):
        ginfo = groups.get(gid, {})
        cat = ginfo.get("category", "?")
        label = (ginfo.get("label", "") or "")[:120]
        abl_cnt = abl_group_counts[gid]
        accs = tr_group_acceptance.get(gid, [])
        acc_str = f"{np.mean(accs):.3f}" if accs else "n/a"
        W(f"| {rank} | {gid} | {cat} | {abl_cnt:,} | {acc_str} | {label}… |")
    W("")

    # Correlation: ablation count vs acceptance rate across groups
    common_gids = sorted(set(abl_group_counts) & set(tr_group_acceptance))
    if len(common_gids) >= 10:
        ac = np.array([abl_group_counts[g] for g in common_gids], dtype=float)
        aa = np.array([np.mean(tr_group_acceptance[g]) for g in common_gids])
        corr_imp_tr = float(np.corrcoef(ac, aa)[0, 1])
        W(f"**Corr(ablation importance, transfer acceptance) across {len(common_gids)} "
          f"concept groups: {corr_imp_tr:.3f}**")
        W("")
        if corr_imp_tr < -0.2:
            W("Negative correlation: concepts most frequently needed in ablation tend to be")
            W("*less* transferable — the importance / transferability tradeoff is real.")
        elif corr_imp_tr > 0.2:
            W("Positive correlation: important concepts also transfer well — the cross-model")
            W("map can recover precisely the concepts that matter most.")
        else:
            W("Near-zero correlation: importance and transferability are largely independent.")
        W("")

    # --- Section 5: Category breakdown ---
    W("## 5. Category-Level Breakdown")
    W("")
    W("Ablation selection counts and transfer acceptance rate by concept category.")
    W("")
    W("| Category | Abl Count | % | Mean Tr Accept |")
    W("|----------|-----------|---|----------------|")
    total_abl = sum(cat_abl.values())
    for cat, cnt in sorted(cat_abl.items(), key=lambda x: -x[1]):
        accs = cat_tr_acc.get(cat, [])
        acc_str = f"{np.mean(accs):.3f}" if accs else "n/a"
        W(f"| {cat} | {cnt:,} | {100*cnt/total_abl:.1f}% | {acc_str} |")
    W("")

    # --- Section 6: Synthesis ---
    W("## 6. Synthesis: What the Ablation–Transfer Gap Tells Us")
    W("")
    W("### Architecture-level interpretation")
    W("")
    W("**Concept types in the ablation–transfer gap:**")
    W("Concepts that ablate well (gap_closed > 0.8) but fail to transfer (transfer_gc < 0.5)")
    W("encode information that the strong model represents in a subspace that the weak model's")
    W("embedding space literally cannot accommodate — the cross-model ridge map cannot find a")
    W("direction in the weak model's space that activates the right patterns.")
    W("")
    W("**Concepts that transfer well:**")
    W("High transfer acceptance correlates with shared geometric primitives that live in")
    W("compatible subspaces across architectures.  These concepts are the true 'universal'")
    W("representations in the Platonic sense — architecture-invariant encodings.")
    W("")
    W("### Map quality vs transfer success")
    W(f"concept_map_r2 correlates {corr_r2_tr:.3f} with transfer_gc.  "
      + ("Map quality is the dominant bottleneck — better maps would substantially close the gap."
         if corr_r2_tr > 0.5
         else "Map quality explains only part of the variance — other factors (capacity, geometry) matter too."))
    W("")
    W("### CKA as a proxy for transfer potential")
    if not np.isnan(corr_cka_tr):
        W(f"Cross-pair correlation between CKA and mean transfer_gc: **{corr_cka_tr:.3f}**.")
        if corr_cka_tr > 0.4:
            W("Strong positive relationship: geometrically similar model pairs (high CKA)")
            W("transfer concepts significantly more effectively.  CKA is a useful pre-screen")
            W("for whether cross-model knowledge transfer is worth attempting.")
        elif corr_cka_tr > 0.1:
            W("Moderate positive relationship: CKA is partially predictive but not decisive.")
        else:
            W("Weak relationship: CKA similarity does not reliably predict transfer success,")
            W("suggesting that global geometry alignment is insufficient — local SAE feature")
            W("correspondence matters independently of bulk embedding structure.")
    W("")
    W("### Pairs in ablation-only (no transfer data)")
    W("")
    W("| Pair |")
    W("|------|")
    for p in abl_only:
        W(f"| {p} |")
    W("")

    # Write file
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n→ {OUT_PATH}")


if __name__ == "__main__":
    main()
