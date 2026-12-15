#!/usr/bin/env python3
r"""Build causal-patch targets from a gap-index LaTeX table.

The gap-index table records per-weak-model unmatched strong features as
``\gapcell{StrongModel}{pct}{featIdx}``. This script aggregates duplicate
strong-model features across weak rows, ranks them by total percentage mass,
and writes a target manifest suitable for causal patch searches.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FALLBACK))

from scripts._project_root import PROJECT_ROOT


DISPLAY_TO_CACHE_KEY = {
    "CARTE": "carte",
    "Mitra": "mitra",
    "TabDPT": "tabdpt",
    "TabICL": "tabicl",
    "TabICL-v2": "tabicl_v2",
    "TabPFN": "tabpfn",
}

GAPCELL_RE = re.compile(r"\\gapcell\{([^}]+)\}\{([^}]+)\}\{([^}]+)\}")


def _parse_table(path: Path) -> list[dict]:
    rows = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if "&" not in line or "\\gapcell" not in line:
            continue
        weak = line.split("&", 1)[0].strip()
        weak = weak.removesuffix(r"\\").strip()
        for rank, match in enumerate(GAPCELL_RE.finditer(line), start=1):
            strong, pct, feat_idx = match.groups()
            if strong not in DISPLAY_TO_CACHE_KEY:
                raise ValueError(f"Unsupported strong model {strong!r} in {path}")
            rows.append(
                {
                    "weak_model": weak,
                    "strong_model": strong,
                    "model_key": DISPLAY_TO_CACHE_KEY[strong],
                    "feat_idx": int(feat_idx),
                    "rank_in_weak_row": rank,
                    "pct_s_losses": float(pct),
                }
            )
    if not rows:
        raise ValueError(f"No gap cells found in {path}")
    return rows


def _aggregate(rows: list[dict], top_k: int | None) -> list[dict]:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["strong_model"], row["feat_idx"])].append(row)

    targets = []
    for (strong, feat_idx), hits in grouped.items():
        total_pct = sum(float(hit["pct_s_losses"]) for hit in hits)
        weak_hits = [
            {
                "weak_model": hit["weak_model"],
                "rank_in_weak_row": hit["rank_in_weak_row"],
                "pct_s_losses": hit["pct_s_losses"],
            }
            for hit in sorted(
                hits,
                key=lambda item: (-float(item["pct_s_losses"]), item["weak_model"]),
            )
        ]
        model_key = DISPLAY_TO_CACHE_KEY[strong]
        targets.append(
            {
                "strong_model": strong,
                "model_key": model_key,
                "feat_idx": feat_idx,
                "target_key": f"{model_key}_f{feat_idx}",
                "total_pct_s_losses": total_pct,
                "n_weak_rows": len(hits),
                "weak_hits": weak_hits,
            }
        )

    targets.sort(
        key=lambda item: (
            -float(item["total_pct_s_losses"]),
            -int(item["n_weak_rows"]),
            item["strong_model"],
            int(item["feat_idx"]),
        )
    )
    for rank, target in enumerate(targets, start=1):
        target["aggregate_rank"] = rank
    return targets[:top_k] if top_k else targets


def _write_outputs(out: Path, payload: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "aggregate_rank",
                "strong_model",
                "model_key",
                "feat_idx",
                "target_key",
                "total_pct_s_losses",
                "n_weak_rows",
                "weak_hits",
            ],
        )
        writer.writeheader()
        for target in payload["targets"]:
            writer.writerow(
                {
                    **{k: target[k] for k in writer.fieldnames if k != "weak_hits"},
                    "weak_hits": "; ".join(
                        f"{hit['weak_model']}:{hit['pct_s_losses']:g}%@{hit['rank_in_weak_row']}"
                        for hit in target["weak_hits"]
                    ),
                }
            )

    md_path = out.with_suffix(".md")
    lines = [
        "# Gap-Index Causal Patch Targets",
        "",
        "| rank | target | total pct | weak rows | weak hits |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    for target in payload["targets"]:
        hits = ", ".join(
            f"{hit['weak_model']} {hit['pct_s_losses']:g}%"
            for hit in target["weak_hits"]
        )
        lines.append(
            f"| {target['aggregate_rank']} | `{target['target_key']}` | "
            f"{target['total_pct_s_losses']:g} | {target['n_weak_rows']} | {hits} |"
        )
    md_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--table",
        type=Path,
        default=PROJECT_ROOT / "scripts" / "tables" / "gap_index" / "gap_index_classification.tex",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT
        / "output"
        / "concept_patch_probes"
        / "gap_index_classification_patch_targets.json",
    )
    args = parser.parse_args()

    rows = _parse_table(args.table)
    targets = _aggregate(rows, args.top_k)
    payload = {
        "source_table": str(args.table),
        "top_k": args.top_k,
        "rows": rows,
        "targets": targets,
    }
    _write_outputs(args.out, payload)

    by_model: dict[str, list[int]] = defaultdict(list)
    for target in targets:
        by_model[target["model_key"]].append(int(target["feat_idx"]))
    for model, feats in sorted(by_model.items()):
        print(f"{model}: {' '.join(str(feat) for feat in feats)}")
    print(f"Wrote {args.out}, {args.out.with_suffix('.csv')}, and {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
