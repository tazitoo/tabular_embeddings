#!/usr/bin/env python3
"""
Companion to ``transfer_summary.py`` that re-aggregates transfer
results in absolute loss units instead of per-row gap-closed.

Per-row gap_closed weights every strong-win row equally regardless of
how big its loss gap was. This script instead pools the actual loss
values:

  Classification: % total log loss closed = Σ (Lw − Li) / Σ (Lw − Ls)
    over every strong-win row in every (pair, dataset) where the
    target model is weak. Cross-entropy is in nats and additive across
    rows and datasets.

  Regression: % RMSE closed. To make squared errors comparable across
    datasets with different y scales, each row's squared error is
    normalized by var(y_query) for that dataset (so a naive
    "predict mean" baseline contributes 1 per row, matching the
    1 − R² convention). Then we pool normalized squared errors,
    convert to RMSE, and compute (RMSE_w − RMSE_i) / (RMSE_w − RMSE_s).

Outputs two tex files (cls and reg) dual-written to the paper repo.

Usage:
    python -m scripts.tables.transfer_summary.transfer_loss_closed
"""

from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.intervene_lib import compute_per_row_loss
from scripts.paper._paper_repo import paper_table_path

SWEEP_DIR = PROJECT_ROOT / "output" / "transfer_global_mnnp90_trained_tols"
OUT_CLS_TEX = Path(__file__).parent / "transfer_logloss_closed.tex"
OUT_REG_TEX = Path(__file__).parent / "transfer_rmse_closed.tex"
PAPER_OUT_CLS = paper_table_path("transfer_logloss_closed.tex")
PAPER_OUT_REG = paper_table_path("transfer_rmse_closed.tex")

DISPLAY = {
    "tabpfn": "TabPFN", "mitra": "Mitra", "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2", "tabdpt": "TabDPT", "carte": "CARTE",
}
EXCLUDE = {"hyperfast", "tabula8b"}


def collect_per_row(sweep_dir):
    """Walk all NPZs and yield per-(pair, dataset) records.

    Each record is a dict with the strong-win rows extracted and
    intervened-loss recomputed from preds_intervened.
    """
    for pair_dir in sorted(sweep_dir.iterdir()):
        if not pair_dir.is_dir():
            continue
        parts = pair_dir.name.split("_vs_")
        if len(parts) != 2:
            continue
        if parts[0] in EXCLUDE or parts[1] in EXCLUDE:
            continue

        for npz in sorted(pair_dir.glob("*.npz")):
            try:
                d = np.load(npz, allow_pickle=True)
            except Exception:
                continue

            metric = str(d["metric_name"]) if "metric_name" in d else ""
            if metric not in ("auc", "neg_logloss", "neg_rmse"):
                continue
            task = "regression" if metric == "neg_rmse" else "classification"

            weak = str(d["weak_model"]) if "weak_model" in d else None
            strong = str(d["strong_model"]) if "strong_model" in d else None
            if not weak or not strong:
                continue

            sw = np.asarray(d["strong_wins"], dtype=bool)
            if sw.sum() == 0:
                continue

            y_q = np.asarray(d["y_query"])
            preds_i = np.asarray(d["preds_intervened"])
            loss_w = np.asarray(d["baseline_loss_weak"], dtype=np.float64)
            loss_s = np.asarray(d["baseline_loss_strong"], dtype=np.float64)
            loss_i = compute_per_row_loss(y_q, preds_i, task).astype(np.float64)

            n_tried, n_accepted = 0, 0
            if "feature_acceptance" in d:
                fa = np.asarray(d["feature_acceptance"])
                if fa.size and fa.ndim == 2 and fa.shape[1] == 3:
                    n_tried = int(fa[:, 1].sum())
                    n_accepted = int(fa[:, 2].sum())

            mean_k = (float(d["mean_optimal_k"])
                      if "mean_optimal_k" in d else None)

            yield {
                "pair": pair_dir.name,
                "dataset": npz.stem,
                "task": task,
                "weak": weak,
                "strong": strong,
                "y_query": y_q,
                "loss_w": loss_w[sw],
                "loss_s": loss_s[sw],
                "loss_i": loss_i[sw],
                "sw": sw,
                "n_tried": n_tried,
                "n_accepted": n_accepted,
                "mean_k": mean_k,
            }


def aggregate_classification(records):
    """Pool nats. Returns (model_stats, overall_stats)."""
    by_model_num = defaultdict(float)
    by_model_den = defaultdict(float)
    by_model_n_rows = defaultdict(int)
    by_model_n_pairs = defaultdict(int)
    by_model_tried = defaultdict(int)
    by_model_accepted = defaultdict(int)
    by_model_k = defaultdict(list)
    total_num = 0.0
    total_den = 0.0
    total_rows = 0
    total_pairs = 0
    total_tried = 0
    total_accepted = 0
    total_k = []

    for r in records:
        if r["task"] != "classification":
            continue
        improvement = (r["loss_w"] - r["loss_i"]).sum()
        gap = (r["loss_w"] - r["loss_s"]).sum()
        weak = r["weak"]
        by_model_num[weak] += improvement
        by_model_den[weak] += gap
        by_model_n_rows[weak] += len(r["loss_w"])
        by_model_n_pairs[weak] += 1
        by_model_tried[weak] += r["n_tried"]
        by_model_accepted[weak] += r["n_accepted"]
        if r["mean_k"] is not None:
            by_model_k[weak].append(r["mean_k"])
            total_k.append(r["mean_k"])
        total_num += improvement
        total_den += gap
        total_rows += len(r["loss_w"])
        total_pairs += 1
        total_tried += r["n_tried"]
        total_accepted += r["n_accepted"]

    model_stats = []
    for model in by_model_den:
        pct = by_model_num[model] / by_model_den[model] if by_model_den[model] > 0 else float("nan")
        tried = by_model_tried[model]
        acc = by_model_accepted[model] / tried if tried > 0 else float("nan")
        ks = by_model_k[model]
        model_stats.append({
            "key": model,
            "display": DISPLAY.get(model, model),
            "n_pairs": by_model_n_pairs[model],
            "n_rows": by_model_n_rows[model],
            "total_gap_nats": by_model_den[model],
            "pct_closed": pct,
            "n_tried": tried,
            "n_accepted": by_model_accepted[model],
            "acc_rate": acc,
            "mean_k": float(np.mean(ks)) if ks else float("nan"),
            "std_k": float(np.std(ks)) if ks else 0.0,
        })
    model_stats.sort(key=lambda x: -x["n_pairs"])

    overall = {
        "n_pairs": total_pairs,
        "n_rows": total_rows,
        "total_gap_nats": total_den,
        "pct_closed": total_num / total_den if total_den > 0 else float("nan"),
        "n_tried": total_tried,
        "n_accepted": total_accepted,
        "acc_rate": total_accepted / total_tried if total_tried > 0 else float("nan"),
        "mean_k": float(np.mean(total_k)) if total_k else float("nan"),
        "std_k": float(np.std(total_k)) if total_k else 0.0,
    }
    return model_stats, overall


def aggregate_regression(records):
    """Pool variance-normalized squared errors, then RMSE-style ratio."""
    by_model_se_w = defaultdict(float)
    by_model_se_s = defaultdict(float)
    by_model_se_i = defaultdict(float)
    by_model_n_rows = defaultdict(int)
    by_model_n_pairs = defaultdict(int)
    by_model_tried = defaultdict(int)
    by_model_accepted = defaultdict(int)
    by_model_k = defaultdict(list)
    total_se_w = 0.0
    total_se_s = 0.0
    total_se_i = 0.0
    total_rows = 0
    total_pairs = 0
    total_tried = 0
    total_accepted = 0
    total_k = []

    for r in records:
        if r["task"] != "regression":
            continue
        var_y = float(np.var(r["y_query"]))
        if not np.isfinite(var_y) or var_y <= 0:
            continue
        n = len(r["loss_w"])
        weak = r["weak"]
        sw_w = r["loss_w"].sum() / var_y
        sw_s = r["loss_s"].sum() / var_y
        sw_i = r["loss_i"].sum() / var_y
        by_model_se_w[weak] += sw_w
        by_model_se_s[weak] += sw_s
        by_model_se_i[weak] += sw_i
        by_model_n_rows[weak] += n
        by_model_n_pairs[weak] += 1
        by_model_tried[weak] += r["n_tried"]
        by_model_accepted[weak] += r["n_accepted"]
        if r["mean_k"] is not None:
            by_model_k[weak].append(r["mean_k"])
            total_k.append(r["mean_k"])
        total_se_w += sw_w
        total_se_s += sw_s
        total_se_i += sw_i
        total_rows += n
        total_pairs += 1
        total_tried += r["n_tried"]
        total_accepted += r["n_accepted"]

    def _rmse(num, n):
        return float(np.sqrt(num / n)) if n > 0 else float("nan")

    model_stats = []
    for model in by_model_n_rows:
        n = by_model_n_rows[model]
        rmse_w = _rmse(by_model_se_w[model], n)
        rmse_s = _rmse(by_model_se_s[model], n)
        rmse_i = _rmse(by_model_se_i[model], n)
        denom = rmse_w - rmse_s
        pct = (rmse_w - rmse_i) / denom if denom > 0 else float("nan")
        tried = by_model_tried[model]
        acc = by_model_accepted[model] / tried if tried > 0 else float("nan")
        ks = by_model_k[model]
        model_stats.append({
            "key": model,
            "display": DISPLAY.get(model, model),
            "n_pairs": by_model_n_pairs[model],
            "n_rows": n,
            "nrmse_w": rmse_w,
            "nrmse_s": rmse_s,
            "nrmse_i": rmse_i,
            "pct_closed": pct,
            "n_tried": tried,
            "n_accepted": by_model_accepted[model],
            "acc_rate": acc,
            "mean_k": float(np.mean(ks)) if ks else float("nan"),
            "std_k": float(np.std(ks)) if ks else 0.0,
        })
    model_stats.sort(key=lambda x: -x["n_pairs"])

    overall = {
        "n_pairs": total_pairs,
        "n_rows": total_rows,
        "nrmse_w": _rmse(total_se_w, total_rows),
        "nrmse_s": _rmse(total_se_s, total_rows),
        "nrmse_i": _rmse(total_se_i, total_rows),
        "n_tried": total_tried,
        "n_accepted": total_accepted,
        "acc_rate": total_accepted / total_tried if total_tried > 0 else float("nan"),
        "mean_k": float(np.mean(total_k)) if total_k else float("nan"),
        "std_k": float(np.std(total_k)) if total_k else 0.0,
    }
    denom = overall["nrmse_w"] - overall["nrmse_s"]
    overall["pct_closed"] = ((overall["nrmse_w"] - overall["nrmse_i"]) / denom
                             if denom > 0 else float("nan"))
    return model_stats, overall


def render_classification(stats, overall):
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(
        r"\caption{Transfer, classification only: \% total log loss closed by weak model. "
        r"Cross-entropy is summed across every strong-win row in every (pair, dataset) "
        r"where the model is weak, weighting each row by the magnitude of its loss gap; "
        r"$\%$ closed $= \sum (L_w - L_i)\, /\, \sum (L_w - L_s)$. "
        r"$N_{pd}$ = (pair, dataset) cells; $N_{rows}$ = strong-win rows pooled. "
        r"\emph{acc} = fraction of concepts accepted during transfer. "
        r"$K$ = mean concepts injected.}"
    )
    lines.append(r"\label{tab:transfer_logloss_closed}")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Model (when weak) & $N_{pd}$ & $N_{rows}$ & "
                 r"\% logloss closed & acc & $K$ \\")
    lines.append(r"\midrule")
    for s in stats:
        acc_str = f"{s['acc_rate']:.3f}" if np.isfinite(s["acc_rate"]) else "---"
        k_str = (f"{s['mean_k']:.1f} $\\pm$ {s['std_k']:.1f}"
                 if np.isfinite(s["mean_k"]) else "---")
        lines.append(
            f"{s['display']} & {s['n_pairs']} & {s['n_rows']} & "
            f"{100 * s['pct_closed']:.1f}\\% & {acc_str} & {k_str} \\\\"
        )
    lines.append(r"\midrule")
    acc_str = f"{overall['acc_rate']:.3f}" if np.isfinite(overall["acc_rate"]) else "---"
    k_str = (f"{overall['mean_k']:.1f} $\\pm$ {overall['std_k']:.1f}"
             if np.isfinite(overall["mean_k"]) else "---")
    lines.append(
        f"Overall & {overall['n_pairs']} & {overall['n_rows']} & "
        f"{100 * overall['pct_closed']:.1f}\\% & {acc_str} & {k_str} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def render_regression(stats, overall):
    lines = []
    lines.append(r"\begin{table}[h]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(
        r"\caption{Transfer, regression only: \% RMSE closed by weak model. "
        r"To pool across datasets with different y scales, each row's squared error "
        r"is normalized by $\mathrm{var}(y_{query})$ before pooling (unitless; "
        r"a naive ``predict mean'' baseline scores 1). "
        r"$\%$ closed $= (\mathrm{NRMSE}_w - \mathrm{NRMSE}_i) / (\mathrm{NRMSE}_w - \mathrm{NRMSE}_s)$. "
        r"$N_{pd}$ = (pair, dataset) cells; $N_{rows}$ = strong-win rows pooled. "
        r"\emph{acc} = fraction of concepts accepted during transfer. "
        r"$K$ = mean concepts injected.}"
    )
    lines.append(r"\label{tab:transfer_rmse_closed}")
    lines.append(r"\begin{tabular}{lrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Model (when weak) & $N_{pd}$ & $N_{rows}$ & "
                 r"\% RMSE closed & acc & $K$ \\")
    lines.append(r"\midrule")
    for s in stats:
        acc_str = f"{s['acc_rate']:.3f}" if np.isfinite(s["acc_rate"]) else "---"
        k_str = (f"{s['mean_k']:.1f} $\\pm$ {s['std_k']:.1f}"
                 if np.isfinite(s["mean_k"]) else "---")
        lines.append(
            f"{s['display']} & {s['n_pairs']} & {s['n_rows']} & "
            f"{100 * s['pct_closed']:.1f}\\% & {acc_str} & {k_str} \\\\"
        )
    lines.append(r"\midrule")
    acc_str = f"{overall['acc_rate']:.3f}" if np.isfinite(overall["acc_rate"]) else "---"
    k_str = (f"{overall['mean_k']:.1f} $\\pm$ {overall['std_k']:.1f}"
             if np.isfinite(overall["mean_k"]) else "---")
    lines.append(
        f"Overall & {overall['n_pairs']} & {overall['n_rows']} & "
        f"{100 * overall['pct_closed']:.1f}\\% & {acc_str} & {k_str} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def main():
    records = list(collect_per_row(SWEEP_DIR))
    cls_records = [r for r in records if r["task"] == "classification"]
    reg_records = [r for r in records if r["task"] == "regression"]
    print(f"Loaded {len(records)} (pair, dataset) records "
          f"({len(cls_records)} cls / {len(reg_records)} reg)")

    cls_stats, cls_overall = aggregate_classification(records)
    reg_stats, reg_overall = aggregate_regression(records)

    print("\n=== Classification (% total log loss closed) ===")
    print(f"{'Model':<12s} {'Npd':>4s} {'Nrows':>7s} {'% closed':>10s} "
          f"{'acc':>8s} {'K':>10s}")
    print("-" * 60)
    for s in cls_stats:
        print(f"{s['display']:<12s} {s['n_pairs']:>4d} {s['n_rows']:>7d} "
              f"{100*s['pct_closed']:>9.1f}% {s['acc_rate']:>8.3f} "
              f"{s['mean_k']:>5.1f}±{s['std_k']:>3.1f}")
    print("-" * 60)
    print(f"{'Overall':<12s} {cls_overall['n_pairs']:>4d} {cls_overall['n_rows']:>7d} "
          f"{100*cls_overall['pct_closed']:>9.1f}% {cls_overall['acc_rate']:>8.3f} "
          f"{cls_overall['mean_k']:>5.1f}±{cls_overall['std_k']:>3.1f}")

    print("\n=== Regression (% RMSE closed, var(y)-normalized) ===")
    print(f"{'Model':<12s} {'Npd':>4s} {'Nrows':>7s} {'% closed':>10s} "
          f"{'acc':>8s} {'K':>10s}")
    print("-" * 60)
    for s in reg_stats:
        print(f"{s['display']:<12s} {s['n_pairs']:>4d} {s['n_rows']:>7d} "
              f"{100*s['pct_closed']:>9.1f}% {s['acc_rate']:>8.3f} "
              f"{s['mean_k']:>5.1f}±{s['std_k']:>3.1f}")
    print("-" * 60)
    print(f"{'Overall':<12s} {reg_overall['n_pairs']:>4d} {reg_overall['n_rows']:>7d} "
          f"{100*reg_overall['pct_closed']:>9.1f}% "
          f"{reg_overall['acc_rate']:>8.3f} "
          f"{reg_overall['mean_k']:>5.1f}±{reg_overall['std_k']:>3.1f}")

    cls_tex = render_classification(cls_stats, cls_overall)
    reg_tex = render_regression(reg_stats, reg_overall)
    OUT_CLS_TEX.write_text(cls_tex)
    OUT_REG_TEX.write_text(reg_tex)
    PAPER_OUT_CLS.write_text(cls_tex)
    PAPER_OUT_REG.write_text(reg_tex)
    print(f"\nWrote {OUT_CLS_TEX} and {PAPER_OUT_CLS}")
    print(f"Wrote {OUT_REG_TEX} and {PAPER_OUT_REG}")


if __name__ == "__main__":
    main()
