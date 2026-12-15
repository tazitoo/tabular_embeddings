#!/usr/bin/env python3
"""Stratified raw-row characterization of top transferable co-occurring pairs.

For the ablation-pair-mining output (weak_concept_cooccurrence.json), picks
the top pairs per (strong, weak, task) bucket that are *transferable* —
they recur across many datasets with no single dataset dominating the
matching row set. For each such pair:

  1. Walk the ablation sweep to find all rows where the pair (f1, f2)
     appeared together in the strong's ablation set for this bucket.
     Those are the "pair rows" — the subgroup of W-loss rows whose
     concept need is this specific combination.

  2. Look up (f1, f2) activations from the strong's concept activation
     cache for those rows.

  3. Rank pair rows by the minimum of the two activations (the worst
     of the pair — a row where both fire hard is where the pair is
     truly co-present). Sample rows across quantile strata of that
     min-activation score, and show raw parquet data.

  4. Report dataset concentration at each stratum so we can see whether
     the pair's meaning stays consistent below the TOP, or whether the
     pair-row subgroup fragments into unrelated rows outside the tail.

Pair selection: top_ds_share ≤ 0.35 AND n_datasets ≥ 15 AND count ≥ 50.
Limited to a handful of pairs per bucket to keep the output readable.

Output:
    output/concept_labeling/pair_stratified_rows/{strong}__{weak}__{task}__f{a}_f{b}.txt
    output/concept_labeling/pair_stratified_rows/_index.txt
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._project_root import PROJECT_ROOT

COOCCUR_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "weak_concept_cooccurrence.json"
ABLATION_DIR = PROJECT_ROOT / "output" / "ablation_sweep"
CACHE_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
RAW_DIR = PROJECT_ROOT / "data" / "cache" / "tabarena"
OUT_DIR = PROJECT_ROOT / "output" / "concept_labeling" / "pair_stratified_rows"

MODEL_NORM = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
    "hyperfast": "HyperFast",
}
CACHE_KEY = {v: k for k, v in MODEL_NORM.items()}

# Pair selection thresholds
MAX_TOP_DS_SHARE = 0.35
MIN_N_DATASETS = 15
MIN_COUNT = 50
MAX_PAIRS_PER_BUCKET = 3  # cap per bucket so the run stays tractable

# Strata
STRATA = [
    ("TOP", None, None),
    ("Q75", 0.72, 0.78),
    ("Q50", 0.47, 0.53),
    ("Q25", 0.22, 0.28),
]
ROWS_PER_STRATUM = 6
MAX_COLS_SHOWN = 15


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
    _raw_cache[dataset] = (pd.read_parquet(pq), np.load(yp, allow_pickle=True))
    return _raw_cache[dataset]


def format_row(df: pd.DataFrame, row_idx: int, y: np.ndarray) -> str:
    if row_idx >= len(df):
        return f"(row_idx {row_idx} out of range)"
    row = df.iloc[row_idx]
    y_val = y[row_idx] if row_idx < len(y) else "?"
    cols = df.columns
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
    if len(cols) > MAX_COLS_SHOWN:
        line += f"  ... ({len(cols) - MAX_COLS_SHOWN} more cols)"
    return line


# ── Pair-row collection from ablation sweep ──────────────────────────────


def collect_pair_rows(
    strong: str, weak: str, task: str, feat_a: int, feat_b: int,
    task_types: dict[str, str],
) -> list[tuple[str, int]]:
    """Walk ablation sweep, return (dataset, row_idx) keys where strong beat
    weak AND both feat_a and feat_b are in the selected_features row."""
    keys: list[tuple[str, int]] = []
    for pair_dir in ABLATION_DIR.iterdir():
        if not pair_dir.is_dir():
            continue
        for npz_path in pair_dir.glob("*.npz"):
            try:
                d = np.load(npz_path, allow_pickle=True)
            except Exception:
                continue
            if "selected_features" not in d:
                continue
            sm = MODEL_NORM.get(str(d["strong_model"]), str(d["strong_model"]))
            wm = MODEL_NORM.get(str(d["weak_model"]), str(d["weak_model"]))
            if sm != strong or wm != weak:
                continue
            ds_name = npz_path.stem
            if task_types.get(ds_name) != task:
                continue

            sel = d["selected_features"]
            fi_map = d["feature_indices"]
            row_idx_arr = d["row_indices"]
            sw = d["strong_wins"]
            for r in range(sel.shape[0]):
                if not sw[r]:
                    continue
                have_a = have_b = False
                for k in range(sel.shape[1]):
                    local = int(sel[r, k])
                    if local < 0:
                        break
                    fi = int(fi_map[local]) if local < len(fi_map) else local
                    if fi == feat_a:
                        have_a = True
                    elif fi == feat_b:
                        have_b = True
                if have_a and have_b:
                    keys.append((ds_name, int(row_idx_arr[r])))
    return keys


# ── Activation lookups ───────────────────────────────────────────────────


def load_feature_map(strong: str, feat_idx: int) -> dict[tuple[str, int], float]:
    cache_key = CACHE_KEY[strong]
    out: dict[tuple[str, int], float] = {}
    for npz in sorted((CACHE_DIR / cache_key).glob("*.npz")):
        if npz.name.startswith("_"):
            continue
        d = np.load(npz, allow_pickle=True)
        a = d["activations"][:, feat_idx]
        ris = d["row_indices"]
        ds = str(d["dataset"])
        for i in range(len(a)):
            out[(ds, int(ris[i]))] = float(a[i])
    return out


def dataset_concentration(keys: list) -> tuple[str, float, int]:
    if not keys:
        return ("-", 0.0, 0)
    counts: dict[str, int] = defaultdict(int)
    for k in keys:
        counts[k[0]] += 1
    top_ds, top_n = max(counts.items(), key=lambda kv: kv[1])
    return top_ds, top_n / len(keys), len(counts)


def stratum_window(ranked: list, name: str, q_low, q_high) -> list:
    n = len(ranked)
    if n == 0:
        return []
    if name == "TOP":
        return ranked[: min(50, n)]
    rank_low = int((1 - q_high) * n)
    rank_high = int((1 - q_low) * n)
    return ranked[rank_low:rank_high]


def evenly_sample(window: list, k: int) -> list:
    if not window:
        return []
    if len(window) <= k:
        return window
    step = max(1, len(window) // k)
    return window[::step][:k]


# ── Per-pair report ──────────────────────────────────────────────────────


def process_pair(
    strong: str, weak: str, task: str, pair_info: dict,
    task_types: dict[str, str],
) -> str:
    feat_a, feat_b = pair_info["subset"]
    print(f"  {strong}→{weak} [{task}]  f{feat_a} × f{feat_b}")

    keys = collect_pair_rows(strong, weak, task, feat_a, feat_b, task_types)
    if not keys:
        return f"# {strong} vs {weak} [{task}] f{feat_a} × f{feat_b}: no rows found\n"

    act_a = load_feature_map(strong, feat_a)
    act_b = load_feature_map(strong, feat_b)

    enriched: list[tuple[str, int, float, float, float]] = []
    for ds, ri in keys:
        a = act_a.get((ds, ri), 0.0)
        b = act_b.get((ds, ri), 0.0)
        score = min(a, b)  # both fire → high score
        enriched.append((ds, ri, a, b, score))
    enriched.sort(key=lambda x: -x[4])

    lines: list[str] = []
    lines.append(f"# {strong} (strong) vs {weak} (weak)  [{task}]")
    lines.append(f"# Pair: f{feat_a} × f{feat_b}")
    lines.append(
        f"# {len(enriched)} pair-rows (strong beat weak AND both features "
        f"in ablation set)"
    )
    top_ds, top_share, n_ds = dataset_concentration(
        [(r[0], r[1]) for r in enriched]
    )
    lines.append(
        f"# overall: top_ds={top_ds} ({top_share*100:.1f}%), n_datasets={n_ds}"
    )
    lines.append("")

    for name, q_low, q_high in STRATA:
        window = stratum_window(enriched, name, q_low, q_high)
        if not window:
            continue
        conc = dataset_concentration([(r[0], r[1]) for r in window])
        lines.append(
            f"## STRATUM {name}  (n={len(window)}, "
            f"top_ds={conc[0]} {conc[1]*100:.1f}%, n_ds={conc[2]})"
        )
        sample = evenly_sample(window, ROWS_PER_STRATUM)
        for ds, ri, a, b, score in sample:
            df, y = load_raw(ds)
            if df is None:
                lines.append(f"  [{ds}] row_idx={ri} (raw missing)")
                continue
            lines.append(
                f"  [{ds}] row_idx={ri}  "
                f"f{feat_a}={a:.2f}  f{feat_b}={b:.2f}  min={score:.2f}"
            )
            lines.append(f"    {format_row(df, ri, y)}")
        lines.append("")

    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────


def load_task_types() -> dict[str, str]:
    splits_path = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
    return {
        name: info["task_type"]
        for name, info in json.loads(splits_path.read_text()).items()
    }


def select_transferable_pairs(cooccur: dict) -> list[tuple[str, str, str, dict]]:
    """Yield (strong, weak, task, pair_info) for pairs worth characterizing."""
    out = []
    for bucket in cooccur.values():
        strong = bucket["strong"]
        weak = bucket["weak"]
        task = bucket["task"]
        picked = 0
        for p in bucket.get("top_pairs", []):
            if p["count"] < MIN_COUNT:
                continue
            if p["top_dataset_share"] > MAX_TOP_DS_SHARE:
                continue
            if p["n_datasets"] < MIN_N_DATASETS:
                continue
            out.append((strong, weak, task, p))
            picked += 1
            if picked >= MAX_PAIRS_PER_BUCKET:
                break
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cooccur = json.loads(COOCCUR_JSON.read_text())
    task_types = load_task_types()

    targets = select_transferable_pairs(cooccur)
    print(f"Selected {len(targets)} transferable pairs across all buckets")

    index_entries: list[str] = []
    for strong, weak, task, pair_info in targets:
        a, b = pair_info["subset"]
        out_name = f"{CACHE_KEY[strong]}__vs__{CACHE_KEY[weak]}__{task}__f{a}_f{b}.txt"
        block = process_pair(strong, weak, task, pair_info, task_types)
        (OUT_DIR / out_name).write_text(block)
        index_entries.append(
            f"{strong:<12} -> {weak:<12} {task[:3]}  f{a}×f{b}  "
            f"count={pair_info['count']}  n_ds={pair_info['n_datasets']}  "
            f"top_ds={pair_info['top_dataset_share']*100:.0f}%  {out_name}"
        )

    (OUT_DIR / "_index.txt").write_text("\n".join(index_entries) + "\n")
    print(f"\nWrote {len(targets)} files to {OUT_DIR.relative_to(PROJECT_ROOT)}")
    print(f"Index: {(OUT_DIR / '_index.txt').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
