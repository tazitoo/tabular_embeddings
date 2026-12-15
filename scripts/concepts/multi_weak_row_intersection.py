#!/usr/bin/env python3
"""Multi-weak intersection / weak-specific diff of ablation selected features.

The ablation sweep produces, per (strong S, weak W, dataset, row), a set of
S's SAE features whose removal closes the S-vs-W gap. Previously we
aggregated those sets per weak model. This script exploits coincidence: on
rows where strong S beat MULTIPLE weaks, the same row gives us a family of
ablation sets, one per weak. Two derivations follow:

  - intersection_S(row) = features in every (S, Wi) set for this row:
      concepts S had that every losing weak lacked the same way.
      Aggregated per strong gives "S's robust concept advantages."

  - diff_{S,W}(row) = features only in (S, W) set and in no other
      (S, Wj) set for the same row:
      concepts W alone needed S to remove; other weaks had an analogue.
      Aggregated per (S, W) gives "concepts that are a W-specific deficit
      relative to S, distinct from the rest of the field."

Rows where S beat fewer than 2 weaks don't contribute (no overlap to
compute). Results are split by task type (classification / regression).

Row alignment is verified: every pair file for the same dataset uses the
same row_indices tuple (spot-check confirmed 16/16 agreement).

Outputs:
    output/concept_labeling/multi_weak_intersection.json
    output/concept_labeling/multi_weak_intersection.txt
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "multi_weak_intersection.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "multi_weak_intersection.txt"

MODEL_NORM = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
    "hyperfast": "HyperFast",
}

TOP_PER_BUCKET = 20


def load_task_types() -> dict[str, str]:
    splits = json.loads(SPLITS_PATH.read_text())
    return {name: info["task_type"] for name, info in splits.items()}


def build_row_table(task_types: dict[str, str]) -> dict:
    """Build {(task_type, dataset, row_idx): {strong: {weak: frozenset(feats)}}}.

    Only rows where strong_wins is True are recorded.
    """
    table: dict = defaultdict(lambda: defaultdict(dict))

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

            ds_name = npz_path.stem
            task = task_types.get(ds_name)
            if task is None:
                continue

            sm = MODEL_NORM.get(str(d["strong_model"]), str(d["strong_model"]))
            wm = MODEL_NORM.get(str(d["weak_model"]), str(d["weak_model"]))

            sel = d["selected_features"]
            fi_map = d["feature_indices"]
            row_idx_arr = d["row_indices"]
            sw = d["strong_wins"]

            for r in range(sel.shape[0]):
                if not sw[r]:
                    continue
                feats: set[int] = set()
                for k in range(sel.shape[1]):
                    local = int(sel[r, k])
                    if local < 0:
                        break
                    feat_idx = int(fi_map[local]) if local < len(fi_map) else local
                    feats.add(feat_idx)
                if not feats:
                    continue
                row_key = (task, ds_name, int(row_idx_arr[r]))
                table[row_key][sm][wm] = frozenset(feats)

    return table


def aggregate(table: dict) -> dict:
    """Compute robust-intersections per strong and W-specific diffs per (S,W).

    Returns:
        {
            "robust": {task: {strong: {feat: n_rows}}},
            "weak_specific": {task: {(strong, weak): {feat: n_rows}}},
            "rows_eligible": {task: {strong: n_rows_beat_>=2_weaks}},
            "rows_any_win": {task: {strong: n_rows_beat_>=1_weak}},
            "total_rows_considered": {task: n},
        }
    """
    robust: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    weak_specific: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    rows_eligible: dict = defaultdict(lambda: defaultdict(int))
    rows_any_win: dict = defaultdict(lambda: defaultdict(int))
    total_rows: dict = defaultdict(set)

    for (task, ds, ri), strong_map in table.items():
        total_rows[task].add((ds, ri))
        for strong, weak_map in strong_map.items():
            if len(weak_map) == 0:
                continue
            rows_any_win[task][strong] += 1
            if len(weak_map) < 2:
                continue
            rows_eligible[task][strong] += 1

            sets = list(weak_map.values())
            inter = set(sets[0])
            for s in sets[1:]:
                inter &= s
            for f in inter:
                robust[task][strong][f] += 1

            # For each weak W, features only W needed S to ablate
            for w, w_set in weak_map.items():
                others: set[int] = set()
                for other_w, other_set in weak_map.items():
                    if other_w == w:
                        continue
                    others |= other_set
                only_w = w_set - others
                for f in only_w:
                    weak_specific[task][(strong, w)][f] += 1

    return {
        "robust": robust,
        "weak_specific": weak_specific,
        "rows_eligible": rows_eligible,
        "rows_any_win": rows_any_win,
        "total_rows_considered": {t: len(v) for t, v in total_rows.items()},
    }


def summarize(aggregated: dict) -> dict:
    """Produce JSON-serializable summary with ranked tables."""
    out: dict = {
        "total_rows_considered": aggregated["total_rows_considered"],
        "rows_eligible": {
            t: dict(v) for t, v in aggregated["rows_eligible"].items()
        },
        "rows_any_win": {
            t: dict(v) for t, v in aggregated["rows_any_win"].items()
        },
        "robust": {},
        "weak_specific": {},
    }

    for task, by_strong in aggregated["robust"].items():
        out["robust"][task] = {}
        for strong, feats in by_strong.items():
            total_eligible = aggregated["rows_eligible"][task][strong]
            ranked = sorted(feats.items(), key=lambda kv: -kv[1])[:TOP_PER_BUCKET]
            out["robust"][task][strong] = {
                "rows_eligible": total_eligible,
                "top": [
                    {
                        "feat_idx": f,
                        "count": n,
                        "pct_of_eligible_rows": (
                            n / total_eligible * 100 if total_eligible else 0.0
                        ),
                    }
                    for f, n in ranked
                ],
            }

    for task, by_pair in aggregated["weak_specific"].items():
        out["weak_specific"][task] = {}
        for (strong, weak), feats in by_pair.items():
            eligible_for_strong = aggregated["rows_eligible"][task][strong]
            ranked = sorted(feats.items(), key=lambda kv: -kv[1])[:TOP_PER_BUCKET]
            key = f"{strong}__vs__{weak}"
            out["weak_specific"][task][key] = {
                "rows_eligible": eligible_for_strong,
                "top": [
                    {
                        "feat_idx": f,
                        "count": n,
                        "pct_of_eligible_rows": (
                            n / eligible_for_strong * 100 if eligible_for_strong else 0.0
                        ),
                    }
                    for f, n in ranked
                ],
            }

    return out


def format_report(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Multi-weak intersection / weak-specific diff")
    lines.append("# Only rows where the strong model beat ≥2 distinct weak models contribute.")
    lines.append("#")
    lines.append("# ROBUST: per strong model S — features in EVERY losing pair's ablation set")
    lines.append("#         on the same row. Concepts every weak lacked the same way.")
    lines.append("#")
    lines.append("# WEAK-SPECIFIC: per (strong S, weak W) — features only in (S,W) set and not in")
    lines.append("#                any parallel (S,Wj) set on the same row. Concepts only W lacked.")
    lines.append("#")
    lines.append("# count       = rows (dataset × row_idx) where the feature hit the bucket")
    lines.append("# pct_elig    = count / rows where S beat ≥2 weaks for this task type")
    lines.append("")

    for task in ("classification", "regression"):
        if task not in summary.get("rows_eligible", {}):
            continue
        lines.append(f"{'#' * 78}")
        lines.append(f"# TASK: {task.upper()}")
        lines.append(f"# total rows considered: {summary['total_rows_considered'].get(task, 0)}")
        lines.append(f"{'#' * 78}")
        lines.append("")

        # ROBUST per strong
        for strong in sorted(summary["robust"].get(task, {}).keys()):
            bucket = summary["robust"][task][strong]
            lines.append(f"-- ROBUST  strong={strong}")
            lines.append(
                f"   rows eligible (S beat ≥2 weaks): {bucket['rows_eligible']}"
            )
            lines.append(f"   {'feat':>5} {'count':>6} {'pct_elig':>9}")
            for row in bucket["top"]:
                lines.append(
                    f"   {row['feat_idx']:>5} {row['count']:>6} "
                    f"{row['pct_of_eligible_rows']:>8.1f}%"
                )
            lines.append("")

        lines.append("")
        # WEAK-SPECIFIC per (strong, weak)
        pairs = summary["weak_specific"].get(task, {})
        for key in sorted(pairs.keys()):
            bucket = pairs[key]
            lines.append(f"-- W-SPECIFIC  {key}")
            lines.append(
                f"   rows eligible (same strong beat ≥2 weaks): {bucket['rows_eligible']}"
            )
            lines.append(f"   {'feat':>5} {'count':>6} {'pct_elig':>9}")
            for row in bucket["top"]:
                lines.append(
                    f"   {row['feat_idx']:>5} {row['count']:>6} "
                    f"{row['pct_of_eligible_rows']:>8.1f}%"
                )
            lines.append("")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    task_types = load_task_types()
    print(f"Loaded task types for {len(task_types)} datasets")

    print("Building row-level ablation table...")
    table = build_row_table(task_types)
    print(f"  {len(table)} distinct (task, dataset, row) keys with ≥1 strong-win")

    print("Aggregating robust + weak-specific counts...")
    agg = aggregate(table)
    print(
        f"  eligibility (beat ≥2 weaks) by task: "
        f"{ {t: dict(v) for t, v in agg['rows_eligible'].items()} }"
    )

    summary = summarize(agg)
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    report = format_report(summary)
    OUT_TXT.write_text(report)
    print(f"\nWrote {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
