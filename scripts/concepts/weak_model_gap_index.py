#!/usr/bin/env python3
"""Weak-model gap index: which concepts repeatedly separate a weak model
from the frontier across all strong competitors.

For every ablation sweep run (strong S, weak W) and every winning row
(where S beats W), the recorded ``selected_features`` array contains the
indices of S's SAE features that, when ablated, move S's prediction toward
W's. By construction those features are pair-unmatched against W — they
represent the concepts S encodes that W does not.

This script aggregates those (strong_model, feat_idx) tuples per weak
model W and per task type (classification / regression):

  - Raw count: how many W-loss rows recruited this tuple in their
    minimal ablation set.
  - Strong-normalized rate: count divided by the total W-loss rows
    S captured against W for that task type — scales against S's
    dominance over W so that a heavy strong model doesn't drown out
    lighter ones.
  - Datasets: how many distinct datasets contributed occurrences.

Concepts are indexed at the per-model dictionary level (each model's
SAE has its own feature indices). Nothing is re-mapped to cross-model
concept groups — "concept" here means "a specific SAE feature of a
specific strong model."

Outputs:
    output/concept_labeling/weak_gap_index.json
    output/concept_labeling/weak_gap_index.txt
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep_tols"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "weak_gap_index.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "weak_gap_index.txt"

MODEL_NORM = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
    "hyperfast": "HyperFast",
}

TOP_PER_TASK = 25  # rows to display per (weak_model, task_type)


def load_task_types() -> dict[str, str]:
    """dataset_name -> 'classification' | 'regression'"""
    splits = json.loads(SPLITS_PATH.read_text())
    return {name: info["task_type"] for name, info in splits.items()}


def aggregate_gaps(task_types: dict[str, str]) -> dict:
    """Walk ablation_sweep, aggregate gap tuples per weak model per task type.

    Structure returned:
        {
            weak_model: {
                task_type: {
                    "losses_by_strong": {strong_model: n_loss_rows},
                    "total_losses": int,
                    "n_datasets": int,
                    "datasets": set[str],
                    "tuple_counts": {(strong, feat): n_rows_recruited},
                    "tuple_datasets": {(strong, feat): set[dataset]},
                }
            }
        }
    """
    gaps: dict = defaultdict(lambda: defaultdict(lambda: {
        "losses_by_strong": defaultdict(int),
        "total_losses": 0,
        "datasets": set(),
        "tuple_counts": defaultdict(int),
        "tuple_datasets": defaultdict(set),
    }))

    for pair_dir in sorted(ABLATION_DIR.iterdir()):
        if not pair_dir.is_dir():
            continue
        for npz_path in sorted(pair_dir.glob("*.npz")):
            try:
                d = np.load(npz_path, allow_pickle=True)
            except Exception:
                continue
            if "selected_features" not in d:
                continue

            sm_raw = str(d["strong_model"])
            wm_raw = str(d["weak_model"])
            sm = MODEL_NORM.get(sm_raw, sm_raw)
            wm = MODEL_NORM.get(wm_raw, wm_raw)

            ds_name = npz_path.stem
            task = task_types.get(ds_name)
            if task is None:
                continue

            sel = d["selected_features"]
            fi_map = d["feature_indices"]
            sw = d["strong_wins"]

            bucket = gaps[wm][task]
            for r in range(sel.shape[0]):
                if not sw[r]:
                    continue
                bucket["total_losses"] += 1
                bucket["losses_by_strong"][sm] += 1
                bucket["datasets"].add(ds_name)
                seen: set[int] = set()
                for k in range(sel.shape[1]):
                    local_idx = int(sel[r, k])
                    if local_idx < 0:
                        break
                    feat_idx = int(fi_map[local_idx]) if local_idx < len(fi_map) else local_idx
                    if feat_idx in seen:
                        continue
                    seen.add(feat_idx)
                    key = (sm, feat_idx)
                    bucket["tuple_counts"][key] += 1
                    bucket["tuple_datasets"][key].add(ds_name)

    return gaps


def summarize_for_weak(weak: str, by_task: dict) -> dict:
    """Render a per-weak-model summary for JSON output."""
    out: dict = {}
    for task, bucket in by_task.items():
        total_losses = bucket["total_losses"]
        rows = []
        for (sm, fi), n in bucket["tuple_counts"].items():
            sm_losses = bucket["losses_by_strong"][sm]
            rows.append({
                "strong_model": sm,
                "feat_idx": fi,
                "count": n,
                "pct_of_all_weak_losses": n / total_losses * 100 if total_losses else 0,
                "pct_of_losses_to_this_strong": n / sm_losses * 100 if sm_losses else 0,
                "n_datasets": len(bucket["tuple_datasets"][(sm, fi)]),
            })
        rows.sort(key=lambda r: -r["count"])
        # Guarantee the top-1 entry for every strong model is present,
        # even if it falls outside the global top-N cutoff.
        top_n = rows[:TOP_PER_TASK]
        covered = {r["strong_model"] for r in top_n}
        for sm in bucket["losses_by_strong"]:
            if sm not in covered:
                best = next((r for r in rows if r["strong_model"] == sm), None)
                if best is not None:
                    top_n.append(best)
        out[task] = {
            "total_loss_rows": total_losses,
            "losses_by_strong": dict(bucket["losses_by_strong"]),
            "n_datasets": len(bucket["datasets"]),
            "datasets": sorted(bucket["datasets"]),
            "top_gaps": top_n,
            "total_distinct_concepts_used": len(bucket["tuple_counts"]),
        }
    return out


def format_report(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Weak-model gap index")
    lines.append("# For each weak model W, ranked (strong_model, feat_idx) tuples that")
    lines.append("# appeared in ablation sets on rows W lost to a stronger model.")
    lines.append("# Split by task type (classification / regression).")
    lines.append("#")
    lines.append("# count       = # W-loss rows where this strong-model feature was recruited")
    lines.append("# %all_losses = count / total rows W lost (dominated by heavy strong models)")
    lines.append("# %S_losses   = count / rows W lost specifically to this strong model")
    lines.append("# n_ds        = # distinct datasets where the tuple appeared")
    lines.append("")

    for weak in sorted(summary.keys()):
        by_task = summary[weak]
        lines.append(f"{'=' * 78}")
        lines.append(f"WEAK = {weak}")
        lines.append(f"{'=' * 78}")

        for task in ("classification", "regression"):
            if task not in by_task:
                continue
            b = by_task[task]
            tot = b["total_loss_rows"]
            lines.append("")
            lines.append(
                f"-- {task.upper()}  "
                f"({weak} lost {tot} rows total, "
                f"datasets: {b['n_datasets']}, "
                f"distinct concepts: {b['total_distinct_concepts_used']})"
            )
            losses = b["losses_by_strong"]
            losses_str = ", ".join(
                f"{s}={n}" for s, n in sorted(losses.items(), key=lambda kv: -kv[1])
            )
            lines.append(f"   losses_by_strong: {losses_str}")
            lines.append("")
            lines.append(
                f"   {'strong':<12} {'feat':>5} {'count':>6} "
                f"{'%all_losses':>12} {'%S_losses':>11} {'n_ds':>5}"
            )
            for row in b["top_gaps"]:
                lines.append(
                    f"   {row['strong_model']:<12} {row['feat_idx']:>5} "
                    f"{row['count']:>6} "
                    f"{row['pct_of_all_weak_losses']:>11.1f}% "
                    f"{row['pct_of_losses_to_this_strong']:>10.1f}% "
                    f"{row['n_datasets']:>5}"
                )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    task_types = load_task_types()
    print(f"Loaded task types for {len(task_types)} datasets")

    print("Aggregating across ablation sweep pair directories...")
    gaps = aggregate_gaps(task_types)
    print(f"  weak models with data: {sorted(gaps.keys())}")

    summary = {weak: summarize_for_weak(weak, by_task) for weak, by_task in gaps.items()}

    # JSON-safe (convert sets already handled, tuple keys already handled in summarize)
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    report = format_report(summary)
    OUT_TXT.write_text(report)
    print(f"\nWrote {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
