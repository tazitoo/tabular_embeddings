#!/usr/bin/env python3
"""Stratified raw-row characterization of top unmatched SAE features.

Reads top_features_per_model.json (from top_feature_ablation_ranking.py),
selects top-K unmatched features per model, and for each feature samples
rows from multiple strata of its nonzero activation distribution:

  - TOP:       highest 15 activations
  - Q75:       rows near the 75th percentile of nonzero activations
  - Q50:       rows near the median of nonzero activations
  - Q25:       rows near the 25th percentile of nonzero activations

For each stratum we emit:
  - Dataset concentration (top-1 dataset share, HHI, n datasets contributing)
  - A compact raw-data view of ~8 sample rows (from data/cache/tabarena parquets)

The top-K-alone view is biased: features that appear dataset-specific or
domain-specific in the tail often aren't in the body of the distribution.
The stratified view prevents that cherry-picking.

Output:
    output/concept_labeling/top_feature_rows/{model}_f{feat_idx}.txt
    output/concept_labeling/top_feature_rows/_concentration_summary.txt
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._project_root import PROJECT_ROOT

RANKING_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "top_features_per_model.json"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
RAW_DIR = PROJECT_ROOT / "data" / "cache" / "tabarena"
OUT_DIR = PROJECT_ROOT / "output" / "concept_labeling" / "top_feature_rows"

MODEL_CACHE_KEY = {
    "TabPFN": "tabpfn",
    "TabICL": "tabicl",
    "TabICL-v2": "tabicl_v2",
    "TabDPT": "tabdpt",
    "Mitra": "mitra",
    "CARTE": "carte",
}

N_UNMATCHED_PER_MODEL = 5
ROWS_PER_STRATUM = 8
MAX_COLS_SHOWN = 15

# Strata as (name, quantile_low, quantile_high). TOP is handled specially.
STRATA = [
    ("TOP",  None, None),
    ("Q90",  0.87, 0.93),
    ("Q75",  0.72, 0.78),
    ("Q50",  0.47, 0.53),
    ("Q25",  0.22, 0.28),
]


# ── Raw data loading ─────────────────────────────────────────────────────

_raw_cache: dict[str, tuple[pd.DataFrame | None, np.ndarray | None]] = {}


def load_raw(dataset: str) -> tuple[pd.DataFrame | None, np.ndarray | None]:
    if dataset in _raw_cache:
        return _raw_cache[dataset]
    pq = RAW_DIR / f"{dataset}_v2.parquet"
    yp = RAW_DIR / f"{dataset}_v2_y.npy"
    if not pq.exists() or not yp.exists():
        _raw_cache[dataset] = (None, None)
        return None, None
    df = pd.read_parquet(pq)
    y = np.load(yp, allow_pickle=True)
    _raw_cache[dataset] = (df, y)
    return df, y


def format_row(df: pd.DataFrame, row_idx: int, y: np.ndarray) -> str:
    if row_idx >= len(df):
        return f"(row_idx {row_idx} out of range for dataset of size {len(df)})"
    row = df.iloc[row_idx]
    y_val = y[row_idx] if row_idx < len(y) else "?"
    cols = df.columns
    n_cols = len(cols)
    visible = cols[:MAX_COLS_SHOWN]

    parts: list[str] = [f"y={y_val}"]
    for c in visible:
        v = row[c]
        if pd.isna(v):
            parts.append(f"{c}=NaN")
        elif isinstance(v, (int, np.integer)):
            parts.append(f"{c}={int(v)}")
        elif isinstance(v, (float, np.floating)):
            if abs(v) >= 1e4 or (0 < abs(v) < 1e-3):
                parts.append(f"{c}={v:.3e}")
            else:
                parts.append(f"{c}={v:.3f}")
        else:
            s = str(v)
            if len(s) > 20:
                s = s[:17] + "..."
            parts.append(f"{c}={s}")
    line = ", ".join(parts)
    if n_cols > MAX_COLS_SHOWN:
        line += f"  ... ({n_cols - MAX_COLS_SHOWN} more cols)"
    return line


# ── Activation extraction ────────────────────────────────────────────────


def load_all_activations(
    model_cache: str, feat_idx: int,
) -> list[tuple[str, int, float]]:
    """Return every row with nonzero activation on this feature."""
    mdir = CACHE_DIR / model_cache
    rows: list[tuple[str, int, float]] = []
    for npz_path in sorted(mdir.glob("*.npz")):
        if npz_path.name.startswith("_"):
            continue
        d = np.load(npz_path, allow_pickle=True)
        acts = d["activations"][:, feat_idx]
        row_indices = d["row_indices"]
        ds = str(d["dataset"])
        for i in range(len(acts)):
            v = float(acts[i])
            if v > 0:
                rows.append((ds, int(row_indices[i]), v))
    return rows


def stratum_slice(
    nonzero_sorted_desc: list[tuple[str, int, float]],
    name: str,
    q_low: float | None,
    q_high: float | None,
    top_k: int,
) -> list[tuple[str, int, float]]:
    """Sample rows from a single stratum of the activation distribution.

    nonzero_sorted_desc is sorted from highest to lowest activation, so
    quantile q in the ascending sense corresponds to rank ``(1 - q) * N``.
    """
    n = len(nonzero_sorted_desc)
    if n == 0:
        return []
    if name == "TOP":
        return nonzero_sorted_desc[:top_k]
    # Convert ascending quantile to descending-rank window
    rank_low = int((1 - q_high) * n)
    rank_high = int((1 - q_low) * n)
    rank_high = min(rank_high, n)
    if rank_high <= rank_low:
        return []
    window = nonzero_sorted_desc[rank_low:rank_high]
    # Evenly spread ROWS_PER_STRATUM picks across the window
    if len(window) <= top_k:
        return window
    step = len(window) // top_k
    return window[::step][:top_k]


# ── Concentration stats ──────────────────────────────────────────────────


def dataset_concentration(rows: list[tuple[str, int, float]]) -> dict:
    if not rows:
        return {
            "n_rows": 0,
            "n_datasets": 0,
            "top1_share": 0.0,
            "top1_dataset": None,
            "hhi": 0.0,
        }
    counts: dict[str, int] = {}
    for ds, _, _ in rows:
        counts[ds] = counts.get(ds, 0) + 1
    total = len(rows)
    sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
    top1_ds, top1_n = sorted_counts[0]
    shares = np.array([c / total for _, c in sorted_counts])
    hhi = float((shares ** 2).sum())
    return {
        "n_rows": total,
        "n_datasets": len(counts),
        "top1_share": top1_n / total,
        "top1_dataset": top1_ds,
        "hhi": hhi,
        "top_datasets": sorted_counts[:5],
    }


# ── Per-feature report ───────────────────────────────────────────────────


def process_feature(model: str, feat_idx: int, feature_meta: dict) -> tuple[str, dict]:
    cache_key = MODEL_CACHE_KEY[model]
    nonzero = load_all_activations(cache_key, feat_idx)
    nonzero.sort(key=lambda r: -r[2])

    lines: list[str] = []
    lines.append(f"# {model} feature #{feat_idx}")
    f = feature_meta.get("firing") or {}
    lines.append(
        f"# ablation: {feature_meta['n_rows_in_ablation_set']} rows "
        f"({feature_meta['pct_of_winning_rows']:.1f}%)  |  "
        f"firing: {f.get('fire_rate', 0)*100:.1f}%  |  "
        f"median_nz={f.get('activation_median_nz', 0):.2f}, "
        f"max={f.get('activation_max', 0):.1f}  |  "
        f"silent_ds={f.get('n_silent_datasets', '?')}/"
        f"{f.get('n_datasets_cached', '?')}"
    )
    lines.append(f"# globally_matched={feature_meta['globally_matched']}")
    lines.append(f"# nonzero_rows_total={len(nonzero)}")
    lines.append("")

    # Concentration across full nonzero set (not just top)
    overall_conc = dataset_concentration(nonzero)
    lines.append("## OVERALL NONZERO CONCENTRATION")
    lines.append(
        f"  n_rows={overall_conc['n_rows']}  "
        f"n_datasets={overall_conc['n_datasets']}  "
        f"top1={overall_conc['top1_dataset']} ({overall_conc['top1_share']*100:.1f}%)  "
        f"HHI={overall_conc['hhi']:.3f}"
    )
    if overall_conc.get("top_datasets"):
        top5 = ", ".join(f"{d}={n}" for d, n in overall_conc["top_datasets"])
        lines.append(f"  top5 datasets: {top5}")
    lines.append("")

    per_stratum: dict[str, dict] = {}
    for name, q_low, q_high in STRATA:
        stratum = stratum_slice(nonzero, name, q_low, q_high, ROWS_PER_STRATUM)
        if not stratum:
            continue

        # Concentration of this stratum (all rows in the window, not only shown)
        if name == "TOP":
            full_window = nonzero[:50]
        else:
            n = len(nonzero)
            rank_low = int((1 - q_high) * n)
            rank_high = int((1 - q_low) * n)
            full_window = nonzero[rank_low:rank_high]
        conc = dataset_concentration(full_window)
        per_stratum[name] = conc

        lines.append(f"## STRATUM {name}  ({len(full_window)} rows in window)")
        lines.append(
            f"  concentration: n_datasets={conc['n_datasets']}  "
            f"top1={conc['top1_dataset']} ({conc['top1_share']*100:.1f}%)  "
            f"HHI={conc['hhi']:.3f}"
        )
        if conc.get("top_datasets"):
            top5 = ", ".join(f"{d}={n}" for d, n in conc["top_datasets"])
            lines.append(f"  top5: {top5}")
        lines.append(f"  sample rows:")

        for ds, ri, v in stratum:
            df, y = load_raw(ds)
            if df is None:
                lines.append(f"    [{ds}] act={v:.2f}  row_idx={ri}  (raw missing)")
                continue
            lines.append(f"    [{ds}] act={v:.2f}  row_idx={ri}")
            lines.append(f"      {format_row(df, ri, y)}")
        lines.append("")

    # Pack stratum summary for the concentration report
    summary = {
        "model": model,
        "feat_idx": feat_idx,
        "globally_matched": feature_meta["globally_matched"],
        "nonzero_rows_total": len(nonzero),
        "overall": {k: v for k, v in overall_conc.items() if k != "top_datasets"},
        "overall_top_datasets": overall_conc.get("top_datasets", []),
        "strata": {
            name: {k: v for k, v in per_stratum[name].items() if k != "top_datasets"}
            for name in per_stratum
        },
    }
    return "\n".join(lines), summary


def format_concentration_table(summaries: list[dict]) -> str:
    lines: list[str] = []
    lines.append("# Dataset concentration across activation strata for top unmatched features")
    lines.append("# top1_share = fraction of rows in that stratum coming from the single dominant dataset")
    lines.append("# HHI = Herfindahl (1.0 = fully concentrated on one dataset, ~0 = fully diffuse)")
    lines.append("")
    lines.append(
        f"{'model':<11} {'feat':>5}  {'stratum':<6} "
        f"{'n_ds':>5} {'top1_ds':<40} {'top1%':>6} {'HHI':>6}"
    )
    for s in summaries:
        lines.append("")
        tag = f"{s['model']:<11} f#{s['feat_idx']:<4}"
        ov = s["overall"]
        lines.append(
            f"{tag}  {'ALL':<6} "
            f"{ov['n_datasets']:>5} {str(ov['top1_dataset'])[:40]:<40} "
            f"{ov['top1_share']*100:>5.1f}% {ov['hhi']:>6.3f}"
        )
        for stratum_name, stats in s["strata"].items():
            lines.append(
                f"{'':<11} {'':>5}  {stratum_name:<6} "
                f"{stats['n_datasets']:>5} {str(stats['top1_dataset'])[:40]:<40} "
                f"{stats['top1_share']*100:>5.1f}% {stats['hhi']:>6.3f}"
            )
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ranking = json.loads(RANKING_JSON.read_text())

    summaries: list[dict] = []
    index_entries: list[str] = []
    for model, info in ranking.items():
        unmatched = [f for f in info["top_features"] if not f["globally_matched"]]
        selected = unmatched[:N_UNMATCHED_PER_MODEL]
        if not selected:
            selected = info["top_features"][:1]

        for feat_meta in selected:
            feat_idx = feat_meta["feat_idx"]
            out_name = f"{MODEL_CACHE_KEY[model]}_f{feat_idx}.txt"
            block, summary = process_feature(model, feat_idx, feat_meta)
            (OUT_DIR / out_name).write_text(block)
            summaries.append(summary)
            index_entries.append(
                f"{model:<12} f#{feat_idx:<4}  "
                f"unmatched={not feat_meta['globally_matched']}  {out_name}"
            )
            print(f"wrote {out_name}")

    (OUT_DIR / "_index.txt").write_text("\n".join(index_entries) + "\n")
    conc_path = OUT_DIR / "_concentration_summary.txt"
    conc_path.write_text(format_concentration_table(summaries))
    conc_json = OUT_DIR / "_concentration_summary.json"
    conc_json.write_text(json.dumps(summaries, indent=2, default=str))
    print(f"\nindex → {(OUT_DIR / '_index.txt').relative_to(PROJECT_ROOT)}")
    print(f"concentration → {conc_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
