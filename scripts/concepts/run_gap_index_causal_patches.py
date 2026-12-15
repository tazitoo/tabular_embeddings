#!/usr/bin/env python3
"""Run optimized causal input patches for gap-index targets."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT_FALLBACK = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT_FALLBACK) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FALLBACK))

from scripts._project_root import PROJECT_ROOT


DISPLAY_MODEL = {
    "carte": "CARTE",
    "mitra": "Mitra",
    "tabdpt": "TabDPT",
    "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2",
    "tabpfn": "TabPFN",
}


def _run(cmd: list[str], *, cwd: Path) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _load_targets(path: Path, *, top_k: int | None, models: set[str] | None) -> list[dict]:
    payload = json.loads(path.read_text())
    targets = list(payload.get("targets") or [])
    if models:
        targets = [target for target in targets if target["model_key"] in models]
    if top_k:
        targets = targets[:top_k]
    return targets


def _tex_escape(value: object) -> str:
    text = "--" if value is None else str(value)
    replacements = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
        ("<=", r"$\leq$"),
        (">=", r"$\geq$"),
        ("<", r"$<$"),
        (">", r"$>$"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return text


def _fmt_num(value: object) -> str:
    if value is None:
        return "--"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "--"


def _weak_hits_tex(target: dict) -> str:
    return "; ".join(
        f"{_tex_escape(hit['weak_model'])} {float(hit['pct_s_losses']):g}"
        for hit in target.get("weak_hits", [])
    )


def _patch_tex(result: dict | None, error: str | None) -> str:
    if result is None:
        if error:
            return _tex_escape(error.split(":", 1)[0])
        return "no qualifying patch"
    steps = result.get("steps") or []
    if not steps:
        cols = result.get("selected_columns") or []
        return _tex_escape("; ".join(str(col) for col in cols) or "no selected fields")
    parts = []
    for step in steps[:3]:
        col = _tex_escape(step.get("column_name"))
        src = _tex_escape(step.get("original_value"))
        dst = _tex_escape(step.get("donor_value"))
        parts.append(f"{col}: {src} $\\rightarrow$ {dst}")
    if len(steps) > 3:
        parts.append(r"\ldots")
    return "; ".join(parts)


def _best_result(results: list[dict]) -> dict | None:
    if not results:
        return None
    return max(
        results,
        key=lambda item: (
            float(item.get("total_drop_frac") or 0.0),
            float(item.get("total_drop") or 0.0),
            -int(item.get("n_selected") or 0),
        ),
    )


def _write_tex_table(run_manifest: dict, tex_out: Path) -> None:
    by_target: dict[tuple[str, int], dict] = {}
    errors_by_target: dict[tuple[str, int], list[str]] = defaultdict(list)
    for run in run_manifest.get("runs", []):
        path = Path(run["suppression"])
        if not path.exists():
            continue
        payload = json.loads(path.read_text())
        grouped: dict[int, list[dict]] = defaultdict(list)
        for result in payload.get("results") or []:
            grouped[int(result["feat"])].append(result)
        model = str(payload.get("config", {}).get("model", run["model"]))
        for feat, results in grouped.items():
            by_target[(model, feat)] = _best_result(results)
        for error in payload.get("errors") or []:
            errors_by_target[(model, int(error["feat"]))].append(str(error["error"]))

    lines = [
        f"% Generated from {run_manifest.get('source_manifest')}",
        r"% Plain LaTeX: no booktabs/tabularx package required.",
        "",
        r"\begin{table*}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{r l l l p{0.40\linewidth} r r r}",
        r"\hline",
        r"Rank & Target & Gap hits & Dataset & Patch & Orig. & Patch. & Drop \\",
        r"\hline",
    ]
    for target in run_manifest.get("selected_targets", []):
        key = (target["model_key"], int(target["feat_idx"]))
        result = by_target.get(key)
        errors = errors_by_target.get(key) or []
        error = errors[0] if errors else None
        model_label = DISPLAY_MODEL.get(target["model_key"], target["model_key"])
        target_tex = rf"{_tex_escape(model_label)} $f_{{{int(target['feat_idx'])}}}$"
        dataset = _tex_escape(result.get("dataset")) if result else "--"
        lines.append(
            f"{int(target['aggregate_rank'])} & "
            f"{target_tex} & "
            f"{_weak_hits_tex(target)} & "
            f"{dataset} & "
            f"{_patch_tex(result, error)} & "
            f"{_fmt_num(result.get('original_activation') if result else None)} & "
            f"{_fmt_num(result.get('final_activation') if result else None)} & "
            f"{_fmt_num(result.get('total_drop_frac') if result else None)} \\\\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            (
                r"\caption{Causal input-patch summaries for the highest-frequency "
                r"unmatched gap-index features. Gap hits list weak models and "
                r"their \%$_{\mathrm{S-losses}}$ contribution; patch columns show "
                r"active-row values replaced by nearest donor contrast values.}"
            ),
            r"\label{tab:gap-index-causal-patches}",
            r"\end{table*}",
        ]
    )
    tex_out.parent.mkdir(parents=True, exist_ok=True)
    tex_out.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT
        / "output"
        / "concept_patch_probes"
        / "gap_index_classification_patch_targets.json",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--datasets-per-feature", type=int, default=2)
    parser.add_argument("--task-filter", choices=["all", "classification", "regression"], default="classification")
    parser.add_argument("--rows-per-dataset", type=int, default=3)
    parser.add_argument("--candidate-cols", type=int, default=12)
    parser.add_argument("--max-cols", type=int, default=5)
    parser.add_argument("--target-drop-frac", type=float, default=0.8)
    parser.add_argument("--activation-tol", type=float, default=1e-4)
    parser.add_argument("--min-step-drop", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--out-root",
        type=Path,
        default=PROJECT_ROOT / "output" / "concept_patch_probes" / "gap_index_classification_patches",
    )
    parser.add_argument(
        "--tex-out",
        type=Path,
        default=None,
        help="LaTeX summary table path. Defaults to <out-root>/gap_index_causal_patches.tex.",
    )
    args = parser.parse_args()

    targets = _load_targets(
        args.manifest,
        top_k=args.top_k,
        models=set(args.models) if args.models else None,
    )
    if not targets:
        raise ValueError(f"No targets selected from {args.manifest}")

    by_model: dict[str, list[int]] = defaultdict(list)
    for target in targets:
        by_model[target["model_key"]].append(int(target["feat_idx"]))

    args.out_root.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "source_manifest": str(args.manifest),
        "out_root": str(args.out_root),
        "selected_targets": targets,
        "runs": [],
    }

    for model, feats in sorted(by_model.items()):
        feats = sorted(set(feats))
        suppression_path = args.out_root / f"{model}_suppression_optimized.json"
        packet_dir = args.out_root / f"{model}_label_packets"
        if not (args.skip_existing and suppression_path.exists()):
            cmd = [
                sys.executable,
                "-m",
                "scripts.concepts.optimize_activation_suppression",
                "--model",
                model,
                "--features",
                *[str(feat) for feat in feats],
                "--datasets-per-feature",
                str(args.datasets_per_feature),
                "--task-filter",
                args.task_filter,
                "--rows-per-dataset",
                str(args.rows_per_dataset),
                "--candidate-cols",
                str(args.candidate_cols),
                "--max-cols",
                str(args.max_cols),
                "--target-drop-frac",
                str(args.target_drop_frac),
                "--activation-tol",
                str(args.activation_tol),
                "--min-step-drop",
                str(args.min_step_drop),
                "--device",
                args.device,
                "--out",
                str(suppression_path),
            ]
            _run(cmd, cwd=PROJECT_ROOT)
        else:
            print(f"[skip] {suppression_path}", flush=True)

        _run(
            [
                sys.executable,
                "-m",
                "scripts.concepts.build_suppression_label_packets",
                "--suppression",
                str(suppression_path),
                "--out-dir",
                str(packet_dir),
            ],
            cwd=PROJECT_ROOT,
        )
        run_manifest["runs"].append(
            {
                "model": model,
                "features": feats,
                "suppression": str(suppression_path),
                "packets": str(packet_dir / "manifest.json"),
            }
        )
        (args.out_root / "manifest.json").write_text(json.dumps(run_manifest, indent=2))
        tex_out = args.tex_out or args.out_root / "gap_index_causal_patches.tex"
        _write_tex_table(run_manifest, tex_out)

    print(f"Wrote {args.out_root / 'manifest.json'}")
    print(f"Wrote {args.tex_out or args.out_root / 'gap_index_causal_patches.tex'}")


if __name__ == "__main__":
    main()
