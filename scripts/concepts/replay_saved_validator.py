#!/usr/bin/env python3
"""Replay validator-only scoring for saved label snapshots.

This is intended for controlled re-evaluation of existing labels against the
current validator rows/truth, optionally with a different reasoning effort.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts._project_root import PROJECT_ROOT
from scripts.concepts.label_contrastive_mesh import ContrastiveMeshPipeline
from scripts.concepts.run_label_contrastive_mesh_codex import _call_json_role


def _call_validator(
    *,
    backend: str,
    prompt: str,
    out_dir: Path,
    reasoning_effort: str | None,
    datasets: list[str],
) -> tuple[dict, int | None]:
    if backend == "fresh-codex":
        from label_experiments.run_fresh_state_machine import (
            _run_codex_structured,
            _validator_schema,
            _wrapped_prompt,
        )

        parsed, raw, tokens = _run_codex_structured(
            prompt=_wrapped_prompt("validator", prompt),
            schema=_validator_schema(datasets),
            model="gpt-5.4",
            reasoning_effort=reasoning_effort,
            task_dir=out_dir / "validator_reval",
            codex_home=None,
            config_overrides=[],
            color="never",
        )
        (out_dir / "validator_reval" / "final_response.json").write_text(raw)
        return parsed, tokens

    resp, tokens, _ = _call_json_role(
        prompt,
        backend=backend,
        model="gpt-5.4",
        reasoning_effort=reasoning_effort,
        output_dir=out_dir,
        stem="validator_reval",
        parser_cls=ContrastiveMeshPipeline,
    )
    return resp, tokens


def replay_one(
    *,
    backend: str,
    model_name: str,
    feat: int,
    source: Path,
    family: str,
    out_dir: Path,
    reasoning_effort: str | None,
    validator_tag: str,
) -> dict:
    payload = json.loads(source.read_text())
    pipe = ContrastiveMeshPipeline(
        model_name,
        feat,
        arch="baseline",
        prompt_order="A",
        label_format="sentence",
        pairings_mode="off",
        validator_tag=validator_tag,
    )
    # Existing mesh states predate tagged validators and may override the constructor.
    pipe.validator_tag = validator_tag

    if family == "n_active+pred":
        pipe.judge_verdicts = payload.get("judge_verdicts", [])
        pipe.rounds = payload.get("rounds", [])
        pipe.similarities = payload.get("similarities", [])
        pipe.synthesis = payload.get("synthesis")
        pipe.datasets = payload.get("datasets", pipe.datasets)
    elif family == "n_active-pred":
        pipe.synthesis = payload["final_label"]
    elif family == "final-label":
        pipe.synthesis = (
            payload.get("final_label")
            or payload.get("label")
            or payload.get("label_graded")
            or (payload.get("validator_results") or {}).get("label_graded")
        )
        if not pipe.synthesis:
            raise ValueError("Source payload does not contain final_label or label")
    else:
        raise ValueError(f"Unsupported family={family!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = pipe.validator_prompt()
    truth = pipe._validator_truth()
    datasets = [ds for ds in truth.keys() if not str(ds).startswith("_")]
    resp, tokens = _call_validator(
        backend=backend,
        prompt=prompt,
        out_dir=out_dir,
        reasoning_effort=reasoning_effort,
        datasets=datasets,
    )
    result = pipe.record_validator_response(resp)
    out = {
        "model": model_name,
        "source": str(source.name),
        "family": family,
        "feat": feat,
        "validator_model": "gpt-5.4",
        "validator_reasoning_effort": reasoning_effort,
        "validator_tag": validator_tag,
        "label_graded": pipe.final_label(),
        "validator_results": result,
        "validator_tokens": tokens,
        "prompt_chars": len(prompt),
    }
    (out_dir / "result.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto", choices=["auto", "codex", "openai", "fresh-codex"])
    parser.add_argument("--model", default="mitra")
    parser.add_argument("--feat", type=int, required=True)
    parser.add_argument(
        "--family",
        choices=["n_active+pred", "n_active-pred", "final-label"],
        required=True,
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default=None)
    parser.add_argument(
        "--validator-tag",
        default="",
        help="Optional validator artifact tag, e.g. 'hard' uses fN_validator_hard_*.csv.",
    )
    args = parser.parse_args()

    source = args.source
    if not source.is_absolute():
        source = PROJECT_ROOT / source
    out_dir = args.out_dir
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    result = replay_one(
        backend=args.backend,
        model_name=args.model,
        feat=args.feat,
        source=source,
        family=args.family,
        out_dir=out_dir,
        reasoning_effort=args.reasoning_effort,
        validator_tag=args.validator_tag,
    )
    overall = result["validator_results"]["overall"]
    def _fmt(value):
        return f"{value:.3f}" if isinstance(value, (int, float)) else "--"

    print(
        f"model={args.model} feat={args.feat} family={args.family} "
        f"accuracy={overall['accuracy']:.3f} "
        f"accuracy_macro={overall['accuracy_macro']:.3f} "
        f"balanced_tier_macro={_fmt(overall.get('balanced_tier_macro'))} "
        f"population_weighted={_fmt(overall.get('population_weighted_accuracy'))} "
        f"negative_hard={_fmt(overall.get('negative_hard_accuracy'))} "
        f"f1={_fmt(overall.get('f1'))} "
        f"tokens={result['validator_tokens']}"
    )


if __name__ == "__main__":
    main()
