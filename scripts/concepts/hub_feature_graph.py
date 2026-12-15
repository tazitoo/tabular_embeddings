#!/usr/bin/env python3
"""Per-bucket hub-feature graph: identify features that act as hubs in the
top co-occurring pairs for each (strong, weak, task) bucket and list their
companion fan-out (which other features they pair with, and in how many rows).

Consumes the JSON from weak_concept_cooccurrence.py (top-15 pairs per bucket)
and computes, per bucket:
  - hub_score[f] = sum of row counts over top pairs containing f
  - companions[f] = list of (companion_feat, co-occurrence count) sorted desc

A "hub" is the feature with the highest hub_score — the backbone of the
ablation sets in that bucket. Companion fan-out shows whether the hub
pairs with a small cluster of specific partners or spreads broadly.

Output:
    output/concept_labeling/hub_feature_graph.json
    output/concept_labeling/hub_feature_graph.txt
"""

import json
from collections import defaultdict
from pathlib import Path

from scripts._project_root import PROJECT_ROOT

COOCCUR_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "weak_concept_cooccurrence.json"
OUT_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "hub_feature_graph.json"
OUT_TXT = PROJECT_ROOT / "output" / "concept_labeling" / "hub_feature_graph.txt"

TOP_HUBS_PER_BUCKET = 5
MAX_COMPANIONS_SHOWN = 10
# Skip buckets whose biggest top pair is tied to one dataset (> this share)
# — those are "dataset-bound" regime, not transferable hubs.
TRANSFERABLE_TOP_DS_MAX = 0.50


def build_hubs(bucket: dict) -> list[dict]:
    """Compute hub scores from top_pairs for a single bucket."""
    pairs = bucket.get("top_pairs", [])
    if not pairs:
        return []

    # hub_score[f] accumulates pair.count
    hub_score: dict[int, int] = defaultdict(int)
    hub_pairs: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for p in pairs:
        a, b = p["subset"]
        count = p["count"]
        pct = p["pct_of_all_W_loss_rows"]
        hub_score[a] += count
        hub_score[b] += count
        hub_pairs[a].append((b, count, pct))
        hub_pairs[b].append((a, count, pct))

    hubs = sorted(hub_score.items(), key=lambda kv: -kv[1])[:TOP_HUBS_PER_BUCKET]
    out: list[dict] = []
    for feat, score in hubs:
        comps = sorted(hub_pairs[feat], key=lambda t: -t[1])[:MAX_COMPANIONS_SHOWN]
        out.append({
            "hub_feat": feat,
            "hub_score": score,
            "n_top_pairs_containing_hub": len(hub_pairs[feat]),
            "companions": [
                {"feat": f, "count": c, "pct": pct} for f, c, pct in comps
            ],
        })
    return out


def format_report(data: dict) -> str:
    lines: list[str] = []
    lines.append("# Per-bucket hub-feature graph")
    lines.append("# A hub = feature with the highest total row count across the top 15 pairs")
    lines.append("# of a (strong, weak, task) bucket. Companions are sorted by co-occurrence count.")
    lines.append("# Dataset-bound buckets (top_ds% > 50) are reported separately at the end.")
    lines.append("")

    transferable: list[str] = []
    dataset_bound: list[str] = []

    def render_bucket(key: str, info: dict) -> list[str]:
        bucket_lines: list[str] = []
        meta = info["meta"]
        bucket_lines.append(
            f"[{meta['task']}] strong={meta['strong']}  weak={meta['weak']}  "
            f"| {meta['n_loss_rows']} loss rows  "
            f"| avg |set|={meta['avg_set_size']:.2f}  "
            f"| top_pair_top_ds%={meta['top_pair_top_ds_share']*100:.0f}"
        )
        for hub in info["hubs"]:
            bucket_lines.append(
                f"   hub f#{hub['hub_feat']:<5} "
                f"hub_score={hub['hub_score']}  "
                f"in {hub['n_top_pairs_containing_hub']}/15 top pairs"
            )
            for comp in hub["companions"]:
                bucket_lines.append(
                    f"     + f#{comp['feat']:<5}  "
                    f"count={comp['count']:>4}  "
                    f"({comp['pct']:>4.1f}% loss rows)"
                )
            bucket_lines.append("")
        return bucket_lines

    for key in sorted(data.keys()):
        info = data[key]
        if not info["hubs"]:
            continue
        top_pair_ds = info["meta"]["top_pair_top_ds_share"]
        block = render_bucket(key, info)
        if top_pair_ds <= TRANSFERABLE_TOP_DS_MAX:
            transferable.extend(block)
        else:
            dataset_bound.extend(block)

    lines.append("=" * 78)
    lines.append("## TRANSFERABLE BUCKETS  (top pair's top_ds share ≤ 50%)")
    lines.append("=" * 78)
    lines.append("")
    lines.extend(transferable)

    lines.append("")
    lines.append("=" * 78)
    lines.append("## DATASET-BOUND BUCKETS  (top pair's top_ds share > 50%)")
    lines.append("=" * 78)
    lines.append("")
    lines.extend(dataset_bound)

    return "\n".join(lines)


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    cooccur = json.loads(COOCCUR_JSON.read_text())

    data: dict = {}
    for key, bucket in cooccur.items():
        pairs = bucket.get("top_pairs", [])
        top_pair_share = pairs[0]["top_dataset_share"] if pairs else 0.0
        data[key] = {
            "meta": {
                "strong": bucket["strong"],
                "weak": bucket["weak"],
                "task": bucket["task"],
                "n_loss_rows": bucket["n_loss_rows"],
                "avg_set_size": bucket["avg_ablation_set_size"],
                "top_pair_top_ds_share": top_pair_share,
            },
            "hubs": build_hubs(bucket),
        }

    OUT_JSON.write_text(json.dumps(data, indent=2))
    report = format_report(data)
    OUT_TXT.write_text(report)
    print(f"Wrote {OUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {OUT_TXT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
