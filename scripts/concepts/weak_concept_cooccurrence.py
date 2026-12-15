#!/usr/bin/env python3
"""Frequent feature subsets in W-loss ablation sets.

For every (strong S, weak W, task type) bucket, this walks every row where
S beat W and collects S's ablation set (the minimal combo of S's features
that moves S's prediction toward W on that row). It then reports two
complementary views of recurring concept needs:

  1. Containment subsets (k=2, k=3):
     For every pair/triple of features that appears together in the same
     ablation set, count how many W-loss rows contain it. Tolerates noise
     in the accepted combo — a row with set {a,b,c,d} contributes to
     {a,b}, {a,c}, {a,d}, {b,c}, {b,d}, {c,d} (and all 4 triples).
     Answers: "which concept combinations does W repeatedly need when
     losing to S?"

  2. Exact signatures:
     For every distinct ablation set (as a frozenset), count rows whose
     set equals it. Answers: "what are the most common exact failure
     modes, and how concentrated is each?"

For top entries we also show dataset concentration — a pattern that
clusters in one dataset is a dataset-specific failure mode; one spread
across many datasets is a transferable deficit.

Outputs:
    output/concept_labeling/weak_concept_cooccurrence.json
    output/concept_labeling/weak_concept_cooccurrence.txt
"""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT

ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "weak_concept_cooccurrence.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "weak_concept_cooccurrence.txt"

MODEL_NORM = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
    "hyperfast": "HyperFast",
}

TOP_PAIRS = 15
TOP_TRIPLES = 15
TOP_SIGNATURES = 15
MIN_PAIR_COUNT = 5    # don't report pairs below this
MIN_TRIPLE_COUNT = 5
MIN_SIG_COUNT = 3


def load_task_types() -> dict[str, str]:
    return {
        name: info["task_type"]
        for name, info in json.loads(SPLITS_PATH.read_text()).items()
    }


def collect_ablation_sets(task_types: dict[str, str]) -> dict:
    """Walk ablation sweep; per (strong, weak, task) collect per-row sets.

    Returns nested dict:
        {(strong, weak, task): [
            {"dataset": str, "row_idx": int, "set": frozenset[int]}, ...
        ]}
    """
    out: dict = defaultdict(list)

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

            bucket = out[(sm, wm, task)]
            for r in range(sel.shape[0]):
                if not sw[r]:
                    continue
                feats: set[int] = set()
                for k in range(sel.shape[1]):
                    local = int(sel[r, k])
                    if local < 0:
                        break
                    fi = int(fi_map[local]) if local < len(fi_map) else local
                    feats.add(fi)
                if len(feats) >= 1:
                    bucket.append({
                        "dataset": ds_name,
                        "row_idx": int(row_idx_arr[r]),
                        "set": frozenset(feats),
                    })

    return out


def dataset_concentration(rows: list[dict]) -> tuple[str, float, int]:
    """Return (top_dataset, top_share, n_datasets) for a row list."""
    if not rows:
        return ("-", 0.0, 0)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        counts[r["dataset"]] += 1
    total = len(rows)
    top_ds, top_n = max(counts.items(), key=lambda kv: kv[1])
    return top_ds, top_n / total, len(counts)


def mine_subsets(rows: list[dict], k: int, min_count: int) -> list[dict]:
    """Enumerate every size-k subset of each row's ablation set, count hits.

    Returns sorted list of {"subset": tuple, "count": int,
    "pct": float_of_total_rows, "top_ds": str, "top_ds_share": float,
    "n_datasets": int, "example_rows": list}.
    """
    total_rows = len(rows)
    if total_rows == 0:
        return []

    subset_rows: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        s = r["set"]
        if len(s) < k:
            continue
        for combo in combinations(sorted(s), k):
            subset_rows[combo].append(r)

    items: list[dict] = []
    for subset, hit_rows in subset_rows.items():
        n = len(hit_rows)
        if n < min_count:
            continue
        top_ds, top_share, n_ds = dataset_concentration(hit_rows)
        items.append({
            "subset": list(subset),
            "count": n,
            "pct_of_all_W_loss_rows": n / total_rows * 100,
            "top_dataset": top_ds,
            "top_dataset_share": top_share,
            "n_datasets": n_ds,
        })
    items.sort(key=lambda x: -x["count"])
    return items


def mine_signatures(rows: list[dict], min_count: int) -> list[dict]:
    """Exact-match ablation set frequency."""
    total_rows = len(rows)
    sig_rows: dict[frozenset, list[dict]] = defaultdict(list)
    for r in rows:
        sig_rows[r["set"]].append(r)

    items: list[dict] = []
    for sig, hit_rows in sig_rows.items():
        n = len(hit_rows)
        if n < min_count:
            continue
        top_ds, top_share, n_ds = dataset_concentration(hit_rows)
        items.append({
            "signature": sorted(sig),
            "size": len(sig),
            "count": n,
            "pct_of_all_W_loss_rows": n / total_rows * 100 if total_rows else 0,
            "top_dataset": top_ds,
            "top_dataset_share": top_share,
            "n_datasets": n_ds,
        })
    items.sort(key=lambda x: -x["count"])
    return items


def build_summary(buckets: dict) -> dict:
    summary: dict = {}
    for (strong, weak, task), rows in buckets.items():
        key = f"{strong}__vs__{weak}__{task}"
        pairs = mine_subsets(rows, k=2, min_count=MIN_PAIR_COUNT)[:TOP_PAIRS]
        triples = mine_subsets(rows, k=3, min_count=MIN_TRIPLE_COUNT)[:TOP_TRIPLES]
        sigs = mine_signatures(rows, min_count=MIN_SIG_COUNT)[:TOP_SIGNATURES]
        avg_set_size = (
            float(np.mean([len(r["set"]) for r in rows])) if rows else 0.0
        )
        summary[key] = {
            "strong": strong,
            "weak": weak,
            "task": task,
            "n_loss_rows": len(rows),
            "avg_ablation_set_size": avg_set_size,
            "top_pairs": pairs,
            "top_triples": triples,
            "top_signatures": sigs,
        }
    return summary


def format_report(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Frequent feature subsets in W-loss ablation sets")
    lines.append("# For each (strong, weak, task), the ablation set per W-loss row is mined for")
    lines.append("# recurring 2- and 3-feature combinations and exact signatures.")
    lines.append("#")
    lines.append("# count     = # W-loss rows matching this subset/signature")
    lines.append("# %rows     = count / total W-loss rows for this (strong, weak, task)")
    lines.append("# top_ds    = most-represented dataset among matching rows")
    lines.append("# top_ds%   = share of matching rows coming from top_ds (dataset concentration)")
    lines.append("# n_ds      = # distinct datasets where the subset appears")
    lines.append("")

    def group_key(k: str):
        s, rest = k.split("__vs__", 1)
        w, t = rest.rsplit("__", 1)
        return (t, w, s)

    for key in sorted(summary.keys(), key=group_key):
        b = summary[key]
        lines.append(f"{'=' * 78}")
        lines.append(
            f"{b['task'].upper()}  strong={b['strong']}  weak={b['weak']}  "
            f"| {b['n_loss_rows']} loss rows  "
            f"| avg |ablation set|={b['avg_ablation_set_size']:.2f}"
        )
        lines.append(f"{'=' * 78}")

        if b["top_pairs"]:
            lines.append("")
            lines.append("-- TOP PAIRS (contained in rows' ablation sets)")
            lines.append(
                f"   {'subset':<18} {'count':>6} {'%rows':>7}  "
                f"{'top_ds':<34} {'top_ds%':>8} {'n_ds':>5}"
            )
            for p in b["top_pairs"]:
                sub_str = "{" + ",".join(str(x) for x in p["subset"]) + "}"
                lines.append(
                    f"   {sub_str:<18} {p['count']:>6} "
                    f"{p['pct_of_all_W_loss_rows']:>6.1f}%  "
                    f"{p['top_dataset'][:34]:<34} "
                    f"{p['top_dataset_share']*100:>7.1f}% {p['n_datasets']:>5}"
                )

        if b["top_triples"]:
            lines.append("")
            lines.append("-- TOP TRIPLES (contained in rows' ablation sets)")
            lines.append(
                f"   {'subset':<24} {'count':>6} {'%rows':>7}  "
                f"{'top_ds':<34} {'top_ds%':>8} {'n_ds':>5}"
            )
            for p in b["top_triples"]:
                sub_str = "{" + ",".join(str(x) for x in p["subset"]) + "}"
                lines.append(
                    f"   {sub_str:<24} {p['count']:>6} "
                    f"{p['pct_of_all_W_loss_rows']:>6.1f}%  "
                    f"{p['top_dataset'][:34]:<34} "
                    f"{p['top_dataset_share']*100:>7.1f}% {p['n_datasets']:>5}"
                )

        if b["top_signatures"]:
            lines.append("")
            lines.append("-- TOP EXACT SIGNATURES (ablation set matches exactly)")
            lines.append(
                f"   {'signature':<30} {'size':>4} {'count':>6} {'%rows':>7}  "
                f"{'top_ds':<34} {'top_ds%':>8} {'n_ds':>5}"
            )
            for s in b["top_signatures"]:
                sig_str = "{" + ",".join(str(x) for x in s["signature"]) + "}"
                lines.append(
                    f"   {sig_str[:30]:<30} {s['size']:>4} "
                    f"{s['count']:>6} "
                    f"{s['pct_of_all_W_loss_rows']:>6.1f}%  "
                    f"{s['top_dataset'][:34]:<34} "
                    f"{s['top_dataset_share']*100:>7.1f}% {s['n_datasets']:>5}"
                )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    task_types = load_task_types()

    print("Collecting ablation sets per (strong, weak, task)...")
    buckets = collect_ablation_sets(task_types)
    print(f"  {len(buckets)} (strong, weak, task) buckets")
    tot = sum(len(v) for v in buckets.values())
    print(f"  {tot} total loss rows")

    print("Mining subsets + signatures...")
    summary = build_summary(buckets)
    OUT_JSON.write_text(json.dumps(summary, indent=2))

    report = format_report(summary)
    OUT_TXT.write_text(report)
    print(f"\nWrote {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
