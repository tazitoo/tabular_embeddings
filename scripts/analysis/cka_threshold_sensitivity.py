"""
Layerwise-CKA threshold sensitivity for extraction-layer selection.

Replays the existing per-dataset l0_cka_profile traces through the canonical
"first layer where CKA with input drops below T" rule for several T values and
reports how the *critical layer* (round(mean depth_frac * (n_layers - 1))) shifts.

The paper applies a per-model offset between critical layer and extraction layer
(usually 0 or -1; Tabula-8B is set manually). Reporting the critical layer keeps
the sensitivity well defined; the extraction layer shift is the same magnitude
under any consistent offset rule.

Matches the canonical formula in
scripts/figures/4_results/layerwise_cka_analysis.py:compute_critical_depth and
the optimal_layer aggregation around line 1399 of that file.

Inputs:  output/layerwise_depth_analysis_<model>.json
Outputs: output/cka_threshold_sensitivity.{csv,md}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "output"

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

# Mapping from analysis file stem to display name in the paper table.
MODEL_LABELS = {
    "tabpfn": "TabPFN (cls)",
    "tabpfn_regression": "TabPFN (reg)",
    "mitra": "Mitra (cls)",
    "mitra_regression": "Mitra (reg)",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabdpt": "TabDPT",
    "carte": "CARTE",
    "hyperfast": "HyperFast",
    "tabula8b": "Tabula-8B",
}


def critical_layer(profile: list[float], threshold: float) -> int:
    """First layer index (>=1) where CKA with L0 drops below `threshold`.
    Falls back to the last layer if the profile never crosses."""
    n = len(profile)
    for i in range(1, n):
        if profile[i] < threshold:
            return i
    return n - 1


def model_row(stem: str, payload: dict, thresholds: list[float]) -> dict:
    profiles = [(ds, np.asarray(d["l0_cka_profile"], dtype=float))
                for ds, d in payload.items()
                if isinstance(d, dict) and "l0_cka_profile" in d]
    # Canonical aggregation (layerwise_cka_analysis.py:1397) picks the most
    # common n_layers and discards entries with other depths. This matters
    # for tabpfn.json, which mixes 24-layer classifier and 18-layer regressor
    # datasets; mixing the two deflates the mean depth fraction.
    sizes = [p.size for _, p in profiles]
    n_layers = max(set(sizes), key=sizes.count)
    profiles = [(ds, p) for ds, p in profiles if p.size == n_layers]
    n_datasets = len(profiles)

    row = {
        "model": MODEL_LABELS.get(stem, stem),
        "n_layers": n_layers,
        "n_datasets": n_datasets,
    }
    for t in thresholds:
        crits = np.array([critical_layer(p.tolist(), t) for _, p in profiles])
        # Canonical formula (matches layerwise_cka_analysis.py:1399):
        # optimal_layer = round(mean_depth_frac * (n_layers - 1))
        mean_depth_frac = float(np.mean(crits / n_layers))
        critical = int(round(mean_depth_frac * (n_layers - 1)))
        row[f"depth_t{t:.1f}"] = mean_depth_frac
        row[f"crit_t{t:.1f}"] = critical
    return row


def main() -> None:
    files = sorted(OUT_DIR.glob("layerwise_depth_analysis_*.json"))
    assert files, f"no depth-analysis files in {OUT_DIR}"

    rows = []
    for f in files:
        stem = f.stem.replace("layerwise_depth_analysis_", "")
        with f.open() as fh:
            payload = json.load(fh)
        rows.append(model_row(stem, payload, THRESHOLDS))

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "cka_threshold_sensitivity.csv"
    df.to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")

    # Compact markdown report
    md_lines = [
        "# CKA-threshold sensitivity for extraction layer",
        "",
        f"Thresholds: {THRESHOLDS}.  Critical layer = round(mean depth_frac * (n_layers - 1));",
        "extraction layer = critical - 0 or critical - 1 depending on the per-model offset",
        "in the paper. The shift between thresholds is the same under any consistent offset.",
        "",
        "| Model | Layers | n | " + " | ".join(f"T={t}" for t in THRESHOLDS) + " |",
        "|---|---:|---:|" + "|".join("---:" for _ in THRESHOLDS) + "|",
    ]
    for _, r in df.iterrows():
        cells = [f"L{int(r[f'crit_t{t:.1f}'])}" for t in THRESHOLDS]
        md_lines.append(
            f"| {r['model']} | {r['n_layers']} | {r['n_datasets']} | "
            + " | ".join(cells) + " |"
        )
    md_lines.append("")
    md_lines.append("## Layer shift relative to T=0.5 (paper choice)")
    md_lines.append("")
    md_lines.append("| Model | T=0.3 | T=0.4 | T=0.5 | T=0.6 | T=0.7 |")
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    for _, r in df.iterrows():
        ref = int(r["crit_t0.5"])
        cells = [f"{int(r[f'crit_t{t:.1f}']) - ref:+d}" for t in THRESHOLDS]
        md_lines.append(f"| {r['model']} | " + " | ".join(cells) + " |")

    md_path = OUT_DIR / "cka_threshold_sensitivity.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"wrote {md_path}")
    print()
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
