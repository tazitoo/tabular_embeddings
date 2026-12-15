#!/usr/bin/env python3
"""Run the contrastive labeling baseline for a flat gap-index manifest.

The manifest is expected to be a JSON array of objects like:

    {"weak_model": "TabPFN", "strong_model": "TabICL-v2", "feat_idx": 0}

This runner:
1. Deduplicates repeated (strong_model, feat_idx) targets.
2. Rebuilds contrastive + validator CSVs for the required targets.
3. Runs the frozen labeling baseline once per unique target.
4. Writes a row-level manifest mapping every original row back to the shared
   result path for its target.

The baseline is frozen here as:
  - dataset selection: quality
  - contrast policy: nearest_non_d
  - prompt order: A
  - label format: sentence
  - pairings: off
  - arch: baseline
  - validator: normal/default reasoning
  - validator sample budget: 10 activating + 10 contrast rows
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from scripts._project_root import PROJECT_ROOT


DISPLAY_TO_CACHE_KEY = {
    "CARTE": "carte",
    "Mitra": "mitra",
    "TabDPT": "tabdpt",
    "TabICL": "tabicl",
    "TabICL-v2": "tabicl_v2",
    "TabPFN": "tabpfn",
}

FROZEN_BASELINE = {
    "dataset_selection": "quality",
    "contrast_policy": "nearest_non_d",
    "backend": "auto",
    "arch": "baseline",
    "prompt_order": "A",
    "label_format": "sentence",
    "pairings": "off",
    "worker_model": "gpt-5.4-mini",
    "judge_model": "gpt-5.4",
    "validator_model": "gpt-5.4",
    "worker_reasoning_effort": None,
    "judge_reasoning_effort": None,
    "validator_reasoning_effort": None,
    "validator_n_act": 10,
    "validator_n_con": 10,
    "diagnostic_accept_threshold": 0,
    "device": "cpu",
    "require_quality_cache": True,
}


@dataclass(frozen=True)
class Target:
    display_model: str
    model_key: str
    feat_idx: int

    @property
    def run_key(self) -> str:
        return f"{self.model_key}_f{self.feat_idx}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(cmd: list[str], *, cwd: Path) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _load_manifest(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise ValueError(f"Manifest must be a JSON list: {path}")
    norm_rows = []
    for idx, row in enumerate(rows):
        strong = row["strong_model"]
        feat_idx = int(row["feat_idx"])
        if strong not in DISPLAY_TO_CACHE_KEY:
            raise ValueError(f"Unsupported strong_model={strong!r} at row {idx}")
        norm_rows.append(
            {
                "row_idx": idx,
                "weak_model": row["weak_model"],
                "strong_model": strong,
                "feat_idx": feat_idx,
                "model_key": DISPLAY_TO_CACHE_KEY[strong],
            }
        )
    return norm_rows


def _unique_targets(rows: list[dict]) -> list[Target]:
    seen: set[tuple[str, int]] = set()
    out: list[Target] = []
    for row in rows:
        key = (row["strong_model"], row["feat_idx"])
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Target(
                display_model=row["strong_model"],
                model_key=row["model_key"],
                feat_idx=row["feat_idx"],
            )
        )
    return out


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def _feature_context_path(model_key: str, feat_idx: int) -> Path:
    return PROJECT_ROOT / "output" / "contrastive_examples" / model_key / f"f{feat_idx}_context.json"


def _feature_csvs(model_key: str, feat_idx: int, datasets_used: list[str]) -> list[Path]:
    model_dir = PROJECT_ROOT / "output" / "contrastive_examples" / model_key
    return [model_dir / f"f{feat_idx}_{ds}.csv" for ds in datasets_used]


def _build_status(model_key: str, feat_idx: int) -> dict:
    ctx_path = _feature_context_path(model_key, feat_idx)
    if not ctx_path.exists():
        return {
            "status": "missing_context",
            "reason": f"Missing {ctx_path.relative_to(PROJECT_ROOT)}",
            "datasets_used": [],
        }
    ctx = json.loads(ctx_path.read_text())
    datasets_used = list(ctx.get("datasets_used") or [])
    csvs = _feature_csvs(model_key, feat_idx, datasets_used)
    existing_csvs = [str(p.relative_to(PROJECT_ROOT)) for p in csvs if p.exists()]
    if not datasets_used or not existing_csvs:
        return {
            "status": "unbuildable",
            "reason": "Quality-selected contrastive build produced no dataset CSVs.",
            "datasets_used": datasets_used,
            "csvs": existing_csvs,
        }
    return {
        "status": "ready",
        "reason": None,
        "datasets_used": datasets_used,
        "csvs": existing_csvs,
    }


def _build_inputs(targets: list[Target], out_root: Path) -> dict[str, dict]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for target in targets:
        grouped[target.model_key].append(target.feat_idx)

    build_log = []
    build_statuses: dict[str, dict] = {}
    for model_key, feats in sorted(grouped.items()):
        unique_feats = sorted(set(feats))
        contrastive_cmd = [
            sys.executable,
            "-m",
            "scripts.concepts.build_contrastive_examples",
            "--model",
            model_key,
            "--features",
            *[str(x) for x in unique_feats],
            "--device",
            FROZEN_BASELINE["device"],
            "--dataset-selection",
            FROZEN_BASELINE["dataset_selection"],
            "--contrast-policy",
            FROZEN_BASELINE["contrast_policy"],
        ]
        if FROZEN_BASELINE["require_quality_cache"]:
            contrastive_cmd.append("--require-quality-cache")
        _run(contrastive_cmd, cwd=PROJECT_ROOT)
        build_log.append(
            {
                "timestamp": _now(),
                "phase": "contrastive",
                "model": model_key,
                "features": unique_feats,
            }
        )

        ready_feats = []
        for feat_idx in unique_feats:
            status = _build_status(model_key, feat_idx)
            build_statuses[f"{model_key}_f{feat_idx}"] = {
                "display_model": next(
                    target.display_model
                    for target in targets
                    if target.model_key == model_key and target.feat_idx == feat_idx
                ),
                "model_key": model_key,
                "feat_idx": feat_idx,
                **status,
            }
            if status["status"] == "ready":
                ready_feats.append(feat_idx)

        if ready_feats:
            validator_cmd = [
                sys.executable,
                "-m",
                "scripts.concepts.build_contrastive_examples",
                "--validator",
                "--model",
                model_key,
                "--features",
                *[str(x) for x in ready_feats],
                "--n-act",
                str(FROZEN_BASELINE["validator_n_act"]),
                "--n-con",
                str(FROZEN_BASELINE["validator_n_con"]),
                "--device",
                FROZEN_BASELINE["device"],
            ]
            _run(validator_cmd, cwd=PROJECT_ROOT)
            build_log.append(
                {
                    "timestamp": _now(),
                    "phase": "validator",
                    "model": model_key,
                    "features": ready_feats,
                }
            )
        else:
            build_log.append(
                {
                    "timestamp": _now(),
                    "phase": "validator_skipped",
                    "model": model_key,
                    "features": [],
                    "reason": "No buildable features after contrastive generation.",
                }
            )

    _write_json(out_root / "build_log.json", build_log)
    _write_json(out_root / "build_status.json", build_statuses)
    return build_statuses


def _run_target(target: Target, out_root: Path, *, force: bool) -> Path:
    run_dir = out_root / "runs" / target.model_key / f"f{target.feat_idx}"
    result_path = run_dir / "result.json"
    if result_path.exists() and not force:
        print(f"[skip] {target.run_key} -> {result_path}", flush=True)
        return result_path

    if run_dir.exists() and force:
        shutil.rmtree(run_dir)

    cmd = [
        sys.executable,
        "-m",
        "scripts.concepts.run_label_contrastive_mesh_codex",
        "--backend",
        FROZEN_BASELINE["backend"],
        "--model",
        target.model_key,
        "--feat",
        str(target.feat_idx),
        "--arch",
        FROZEN_BASELINE["arch"],
        "--prompt-order",
        FROZEN_BASELINE["prompt_order"],
        "--label-format",
        FROZEN_BASELINE["label_format"],
        "--pairings",
        FROZEN_BASELINE["pairings"],
        "--worker-model",
        FROZEN_BASELINE["worker_model"],
        "--judge-model",
        FROZEN_BASELINE["judge_model"],
        "--validator-model",
        FROZEN_BASELINE["validator_model"],
        "--diagnostic-accept-threshold",
        str(FROZEN_BASELINE["diagnostic_accept_threshold"]),
        "--output-dir",
        str(run_dir),
    ]
    if FROZEN_BASELINE["worker_reasoning_effort"]:
        cmd.extend(
            ["--worker-reasoning-effort", FROZEN_BASELINE["worker_reasoning_effort"]]
        )
    if FROZEN_BASELINE["judge_reasoning_effort"]:
        cmd.extend(
            ["--judge-reasoning-effort", FROZEN_BASELINE["judge_reasoning_effort"]]
        )
    if FROZEN_BASELINE["validator_reasoning_effort"]:
        cmd.extend(
            ["--validator-reasoning-effort", FROZEN_BASELINE["validator_reasoning_effort"]]
        )
    _run(cmd, cwd=PROJECT_ROOT)
    return result_path


def _headline(result: dict) -> dict:
    overall = (result.get("validator_results") or {}).get("overall") or {}
    usage = result.get("usage_by_role") or {}
    return {
        "accuracy_micro": overall.get("accuracy"),
        "accuracy_macro": overall.get("accuracy_macro"),
        "f1": overall.get("f1"),
        "rounds_completed": result.get("rounds_completed"),
        "worker_tokens": (usage.get("worker") or {}).get("tokens_used"),
        "judge_tokens": (usage.get("judge") or {}).get("tokens_used"),
        "validator_tokens": (usage.get("validator") or {}).get("tokens_used"),
        "final_label": result.get("final_label"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "output" / "concept_labeling" / "gap_index_classification_manifest.json",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "output" / "concept_labeling" / "gap_index_classification_frozen_baseline",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Assume contrastive/validator CSVs already exist for all targets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild per-target run dirs even when result.json already exists.",
    )
    args = parser.parse_args()

    rows = _load_manifest(args.manifest)
    targets = _unique_targets(rows)
    out_root = args.output_root
    out_root.mkdir(parents=True, exist_ok=True)

    _write_json(out_root / "manifest_input.json", rows)
    _write_json(
        out_root / "run_config.json",
        {
            "generated": _now(),
            "manifest": str(args.manifest.relative_to(PROJECT_ROOT)),
            "output_root": str(out_root.relative_to(PROJECT_ROOT)),
            "frozen_baseline": FROZEN_BASELINE,
            "n_rows": len(rows),
            "n_unique_targets": len(targets),
            "unique_targets": [asdict(t) for t in targets],
        },
    )

    if not args.skip_build:
        build_statuses = _build_inputs(targets, out_root)
    else:
        status_path = out_root / "build_status.json"
        build_statuses = json.loads(status_path.read_text()) if status_path.exists() else {}

    unique_results = {}
    for idx, target in enumerate(targets, start=1):
        print(f"[{idx}/{len(targets)}] {target.display_model} f{target.feat_idx}", flush=True)
        status = build_statuses.get(target.run_key) or _build_status(target.model_key, target.feat_idx)
        if status.get("status") != "ready":
            unique_results[target.run_key] = {
                "display_model": target.display_model,
                "model_key": target.model_key,
                "feat_idx": target.feat_idx,
                "run_dir": None,
                "result_json": None,
                "status": status.get("status"),
                "reason": status.get("reason"),
                "datasets_used": status.get("datasets_used"),
            }
        else:
            result_path = _run_target(target, out_root, force=args.force)
            result = json.loads(result_path.read_text())
            unique_results[target.run_key] = {
                "display_model": target.display_model,
                "model_key": target.model_key,
                "feat_idx": target.feat_idx,
                "run_dir": str(result_path.parent.relative_to(PROJECT_ROOT)),
                "result_json": str(result_path.relative_to(PROJECT_ROOT)),
                "status": "completed",
                "reason": None,
                **_headline(result),
            }
        _write_json(out_root / "unique_results.json", unique_results)

    row_results = []
    for row in rows:
        run_key = f"{row['model_key']}_f{row['feat_idx']}"
        row_results.append(
            {
                **row,
                "run_key": run_key,
                "reused_duplicate": sum(
                    1
                    for r in rows
                    if r["model_key"] == row["model_key"] and r["feat_idx"] == row["feat_idx"]
                ) > 1,
                **unique_results[run_key],
            }
        )
    _write_json(out_root / "row_results.json", row_results)
    print(f"Wrote row results: {out_root / 'row_results.json'}", flush=True)


if __name__ == "__main__":
    main()
