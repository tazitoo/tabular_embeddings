#!/usr/bin/env python3
"""Generate LaTeX table of unmatched feature firing frequency on winning rows.

For each weak model × task type, shows the top-3 most frequently firing
unmatched features (from any strong model) with their firing frequency.
TabICL appears only in classification (classification-only model).

Output:
    scripts/tables/unmatched_firing_table.tex
    (also copied to paper repo tables/ if exists)
"""

import json
from pathlib import Path

from scripts._project_root import PROJECT_ROOT

DATA_JSON = PROJECT_ROOT / "output" / "concept_labeling" / "unmatched_firing_frequency.json"
OUT_TEX = PROJECT_ROOT / "scripts" / "tables" / "unmatched_firing_table.tex"
PAPER_TABLES = Path.home() / "src" / "tabular_embedding_paper" / "tables"

MODELS = ["TabPFN", "TabICL", "TabICL-v2", "TabDPT", "Mitra", "CARTE"]
TOP_N = 3


def main() -> None:
    data = json.loads(DATA_JSON.read_text())

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    lines.append(r"\begin{tabular}{ll rrr c rrr}")
    lines.append(r"\toprule")
    lines.append(
        r" & & \multicolumn{3}{c}{Classification} & "
        r"& \multicolumn{3}{c}{Regression} \\"
    )
    lines.append(r"\cmidrule(lr){3-5} \cmidrule(lr){7-9}")
    lines.append(
        r"Weak model & $n_{\text{lost}}$ & "
        r"Feature & Strong & Freq & "
        r"& Feature & Strong & Freq \\"
    )
    lines.append(r"\midrule")

    for weak in MODELS:
        cls = data.get(weak, {}).get("classification", {})
        reg = data.get(weak, {}).get("regression", {})

        cls_feats = cls.get("features", [])[:TOP_N]
        reg_feats = reg.get("features", [])[:TOP_N]
        cls_total = cls.get("total_winning_rows", 0)
        reg_total = reg.get("total_winning_rows", 0)

        n_rows = max(len(cls_feats), len(reg_feats), 1)

        for i in range(n_rows):
            # First column: model name + total lost (only on first row)
            if i == 0:
                total_str = f"{cls_total + reg_total:,}"
                col1 = f"{weak} & {total_str}"
            else:
                col1 = " & "

            # Classification columns
            if i < len(cls_feats):
                f = cls_feats[i]
                cls_cols = (
                    f"\\texttt{{f{f['feat_idx']}}} & "
                    f"{f['strong']} & "
                    f"{f['freq']*100:.1f}\\%"
                )
            elif i == 0 and not cls_feats:
                cls_cols = r"\multicolumn{3}{c}{---}"
            else:
                cls_cols = "& &"

            # Regression columns
            if i < len(reg_feats):
                f = reg_feats[i]
                reg_cols = (
                    f"\\texttt{{f{f['feat_idx']}}} & "
                    f"{f['strong']} & "
                    f"{f['freq']*100:.1f}\\%"
                )
            elif i == 0 and not reg_feats:
                reg_cols = r"\multicolumn{3}{c}{---}"
            else:
                reg_cols = "& &"

            lines.append(f"{col1} & {cls_cols} & & {reg_cols} \\\\")

        lines.append(r"\addlinespace[2pt]")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{%")
    lines.append(
        r"  Top-3 most frequently firing unmatched features on winning rows, "
        r"  per weak model and task type. "
        r"  \emph{Freq} = fraction of rows the weak model lost on which the "
        r"  feature fires (activation $> 0$). "
        r"  No ablation ranking or importance weighting --- purely observational "
        r"  presence. TabICL is classification-only."
    )
    lines.append(r"}")
    lines.append(r"\label{tab:firing_freq}")
    lines.append(r"\end{table}")

    tex = "\n".join(lines)
    OUT_TEX.write_text(tex)
    print(f"Wrote {OUT_TEX}")

    if PAPER_TABLES.exists():
        paper_path = PAPER_TABLES / "unmatched_firing_table.tex"
        paper_path.write_text(tex)
        print(f"Copied to {paper_path}")


if __name__ == "__main__":
    main()
