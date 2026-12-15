#!/usr/bin/env python3
"""Run the contrastive mesh labeling loop via a selectable LLM backend.

This wraps `scripts.concepts.label_contrastive_mesh.ContrastiveMeshPipeline`
and dispatches worker / judge / validator calls through either:

- `codex exec` subprocesses, or
- direct OpenAI Responses API calls.

The backend split exists so an outer `codex exec` experiment loop can run this
script without recursively spawning nested Codex CLI sessions.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKER_MODEL = "gpt-5.4-mini"
DEFAULT_JUDGE_MODEL = "gpt-5.4"
DEFAULT_VALIDATOR_MODEL = "gpt-5.4"
VALID_REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
VALID_BACKENDS = ("auto", "codex", "openai")
VALID_JUDGE_PROMPT_FAMILIES = (
    "baseline_v2",
    "judge_concrete_heterogeneity_fallback",
    "judge_positive_anchor_v1",
    "judge_positive_boundary_v1",
    "judge_generalization_v1",
)
TOKEN_RE = re.compile(r"tokens used\s*([\d,]+)", re.IGNORECASE | re.MULTILINE)


@dataclass
class CallRecord:
    role: str
    model: str
    reasoning_effort: str | None
    round_num: int | None
    dataset: str | None
    prompt_chars: int
    tokens_used: int | None


def _log(msg: str) -> None:
    print(msg, flush=True)


def _obj_get(obj, key: str):
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _openai_sdk_available() -> bool:
    return importlib.util.find_spec("openai") is not None


def _openai_api_key_present() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _resolve_backend(backend: str) -> str:
    if backend == "auto":
        if _openai_sdk_available() and _openai_api_key_present():
            return "openai"
        return "codex"
    if backend == "openai" and not _openai_sdk_available():
        raise RuntimeError(
            "backend=openai requires the `openai` package. "
            "Install `tabular-embeddings[labeling]` or `pip install openai`."
        )
    return backend


def _extract_response_text(response) -> str:
    text = _obj_get(response, "output_text")
    if text:
        return text
    output_items = _obj_get(response, "output") or []
    parts: list[str] = []
    for item in output_items:
        for content in _obj_get(item, "content") or []:
            if _obj_get(content, "type") in {"output_text", "text"}:
                chunk = _obj_get(content, "text")
                if chunk:
                    parts.append(chunk)
    return "\n".join(parts).strip()


def _extract_usage_tokens(response) -> int | None:
    usage = _obj_get(response, "usage")
    if not usage:
        return None
    total = _obj_get(usage, "total_tokens")
    if total is not None:
        return int(total)
    input_tokens = _obj_get(usage, "input_tokens")
    output_tokens = _obj_get(usage, "output_tokens")
    if input_tokens is None and output_tokens is None:
        return None
    return int(input_tokens or 0) + int(output_tokens or 0)


def _grade_validator_response(pipe, response: dict) -> dict:
    """Grade a validator-style response without mutating pipeline state."""
    truth = pipe._validator_truth()
    if not truth:
        raise RuntimeError("No validator truth file; regenerate validator CSVs first.")
    per_ds_resp = response.get("per_dataset") or {}
    missing_ds = [ds for ds in truth if ds not in per_ds_resp]
    if missing_ds:
        raise ValueError(f"Validator response missing datasets: {missing_ds}")

    def _decode(p_entry):
        val = p_entry.get("prediction", p_entry.get("predicted_fires"))
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            s = val.strip().lower()
            if s in ("fires", "fire", "activates", "activating"):
                return True
            if s in ("does_not_fire", "does not fire", "no", "inactive", "not_firing"):
                return False
        raise ValueError(f"Cannot decode prediction value: {val!r}")

    per_ds_stats: dict = {}
    tot_tp = tot_fp = tot_tn = tot_fn = 0
    for ds, ds_truth in truth.items():
        preds_list = per_ds_resp.get(ds) or []
        preds = {p.get("row_id"): _decode(p) for p in preds_list}
        missing_rows = set(ds_truth.keys()) - set(preds.keys())
        if missing_rows:
            raise ValueError(
                f"Validator response for {ds} missing row_ids: {sorted(missing_rows)}"
            )
        tp = fp = tn = fn = 0
        for row_id, actual in ds_truth.items():
            pred = preds[row_id]
            if actual and pred:
                tp += 1
            elif actual and not pred:
                fn += 1
            elif (not actual) and pred:
                fp += 1
            else:
                tn += 1
        total = tp + fp + tn + fn
        per_ds_stats[ds] = {
            "total": total,
            "correct": tp + tn,
            "accuracy": (tp + tn) / total if total else 0.0,
            "precision": tp / (tp + fp) if (tp + fp) else None,
            "recall": tp / (tp + fn) if (tp + fn) else None,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
        tot_tp += tp
        tot_fp += fp
        tot_tn += tn
        tot_fn += fn

    tot_total = tot_tp + tot_fp + tot_tn + tot_fn
    micro_acc = (tot_tp + tot_tn) / tot_total if tot_total else 0.0
    micro_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else None
    micro_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else None
    f1 = None
    if micro_prec and micro_rec and (micro_prec + micro_rec):
        f1 = 2 * micro_prec * micro_rec / (micro_prec + micro_rec)
    macro_acc = (
        sum(s["accuracy"] for s in per_ds_stats.values()) / len(per_ds_stats)
        if per_ds_stats else 0.0
    )
    overall = {
        "total": tot_total,
        "correct": tot_tp + tot_tn,
        "accuracy": micro_acc,
        "accuracy_macro": macro_acc,
        "precision": micro_prec,
        "recall": micro_rec,
        "f1": f1,
        "tp": tot_tp,
        "fp": tot_fp,
        "tn": tot_tn,
        "fn": tot_fn,
    }
    return {
        "overall": overall,
        "per_dataset": per_ds_stats,
        "note": (response.get("overall_note") or "").strip(),
        "label_graded": pipe.final_label(),
    }


def _run_codex(
    prompt: str,
    *,
    model: str,
    output_path: Path,
    reasoning_effort: str | None = None,
) -> tuple[str, int | None]:
    nested_codex_home = Path("/tmp/codex_nested_home")
    nested_codex_home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # Nested Codex runs cannot write under the parent session's ~/.codex in this sandbox.
    env["CODEX_HOME"] = str(nested_codex_home)
    env["HOME"] = "/tmp"
    _log(
        f"[codex] start model={model} reasoning={reasoning_effort or 'default'} "
        f"out={output_path}"
    )
    cmd = [
        "codex",
        "exec",
        "-m",
        model,
        "--sandbox",
        "read-only",
        "--skip-git-repo-check",
        "--ephemeral",
        "-C",
        "/tmp",
        "-o",
        str(output_path),
    ]
    if reasoning_effort:
        cmd.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
    cmd.append("-")
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
        input=prompt,
        capture_output=True,
        check=True,
    )
    text = output_path.read_text()
    stream_text = f"{proc.stdout}\n{proc.stderr}"
    m = TOKEN_RE.search(stream_text)
    tokens = int(m.group(1).replace(",", "")) if m else None
    _log(
        f"[codex] done model={model} reasoning={reasoning_effort or 'default'} "
        f"tokens={tokens if tokens is not None else 'unknown'} out={output_path}"
    )
    return text, tokens


def _run_openai(
    prompt: str,
    *,
    model: str,
    output_path: Path,
    reasoning_effort: str | None = None,
) -> tuple[str, int | None]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "backend=openai requires the `openai` package. "
            "Install `tabular-embeddings[labeling]` or `pip install openai`."
        ) from exc

    _log(
        f"[openai] start model={model} reasoning={reasoning_effort or 'default'} "
        f"out={output_path}"
    )
    client = OpenAI()
    req: dict = {"model": model, "input": prompt}
    if reasoning_effort:
        req["reasoning"] = {"effort": reasoning_effort}
    response = client.responses.create(**req)
    text = _extract_response_text(response)
    if not text:
        raise RuntimeError(
            f"OpenAI response for model={model} did not contain text output."
        )
    output_path.write_text(text)
    tokens = _extract_usage_tokens(response)
    _log(
        f"[openai] done model={model} reasoning={reasoning_effort or 'default'} "
        f"tokens={tokens if tokens is not None else 'unknown'} out={output_path}"
    )
    return text, tokens


def _run_model_call(
    prompt: str,
    *,
    backend: str,
    model: str,
    output_path: Path,
    reasoning_effort: str | None = None,
) -> tuple[str, int | None]:
    if backend == "codex":
        return _run_codex(
            prompt,
            model=model,
            output_path=output_path,
            reasoning_effort=reasoning_effort,
        )
    if backend == "openai":
        return _run_openai(
            prompt,
            model=model,
            output_path=output_path,
            reasoning_effort=reasoning_effort,
        )
    raise ValueError(f"Unsupported backend={backend!r}")


def _call_worker(
    prompt: str,
    *,
    backend: str,
    model: str,
    reasoning_effort: str | None,
    output_dir: Path,
    round_num: int,
    dataset: str,
) -> tuple[str, int | None]:
    out = output_dir / f"worker_r{round_num}_{dataset}.txt"
    text, tokens = _run_model_call(
        prompt,
        backend=backend,
        model=model,
        output_path=out,
        reasoning_effort=reasoning_effort,
    )
    return text.strip(), tokens


def _call_json_role(
    prompt: str,
    *,
    backend: str,
    model: str,
    reasoning_effort: str | None,
    output_dir: Path,
    stem: str,
    parser_cls,
) -> tuple[dict, int | None, str]:
    out = output_dir / f"{stem}.txt"
    text, tokens = _run_model_call(
        prompt,
        backend=backend,
        model=model,
        output_path=out,
        reasoning_effort=reasoning_effort,
    )
    parsed = parser_cls._extract_json(text)
    return parsed, tokens, text


def _load_mesh_pipeline_class():
    mesh_module = importlib.import_module("scripts.concepts.label_contrastive_mesh")
    mesh_module = importlib.reload(mesh_module)
    return mesh_module.ContrastiveMeshPipeline


def _set_mesh_env(
    *,
    arch: str,
    prompt_order: str,
    label_format: str,
    pairings_mode: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    prev_arch = os.environ.get("ARCH")
    prev_order = os.environ.get("PROMPT_ORDER")
    prev_label_format = os.environ.get("LABEL_FORMAT")
    prev_pairings_mode = os.environ.get("PAIRINGS")
    os.environ["ARCH"] = arch
    os.environ["PROMPT_ORDER"] = prompt_order
    os.environ["LABEL_FORMAT"] = label_format
    os.environ["PAIRINGS"] = pairings_mode
    return prev_arch, prev_order, prev_label_format, prev_pairings_mode


def _restore_mesh_env(
    prev_arch: str | None,
    prev_order: str | None,
    prev_label_format: str | None,
    prev_pairings_mode: str | None,
) -> None:
    if prev_arch is None:
        os.environ.pop("ARCH", None)
    else:
        os.environ["ARCH"] = prev_arch
    if prev_order is None:
        os.environ.pop("PROMPT_ORDER", None)
    else:
        os.environ["PROMPT_ORDER"] = prev_order
    if prev_label_format is None:
        os.environ.pop("LABEL_FORMAT", None)
    else:
        os.environ["LABEL_FORMAT"] = prev_label_format
    if prev_pairings_mode is None:
        os.environ.pop("PAIRINGS", None)
    else:
        os.environ["PAIRINGS"] = prev_pairings_mode


def run_experiment(
    *,
    backend: str,
    model_name: str,
    feat_idx: int,
    arch: str,
    prompt_order: str,
    label_format: str,
    pairings_mode: str,
    judge_prompt_family: str,
    judge_sample_n_act: int,
    judge_sample_n_con: int,
    worker_model: str,
    worker_reasoning_effort: str | None,
    judge_model: str,
    judge_reasoning_effort: str | None,
    validator_model: str,
    validator_reasoning_effort: str | None,
    output_dir: Path,
    reset: bool,
    diagnostic_accept_threshold: int,
) -> dict:
    resolved_backend = _resolve_backend(backend)
    prev_arch, prev_order, prev_label_format, prev_pairings_mode = _set_mesh_env(
        arch=arch,
        prompt_order=prompt_order,
        label_format=label_format,
        pairings_mode=pairings_mode,
    )
    try:
        pipeline_cls = _load_mesh_pipeline_class()
        if reset:
            state_path = PROJECT_ROOT / "output" / "contrastive_examples" / model_name / f"f{feat_idx}_mesh_state.json"
            state_path.unlink(missing_ok=True)
        pipe = pipeline_cls(
            model_name,
            feat_idx,
            arch=arch,
            prompt_order=prompt_order,
            label_format=label_format,
            pairings_mode=pairings_mode,
            judge_prompt_family=judge_prompt_family,
            judge_sample_n_act=judge_sample_n_act,
            judge_sample_n_con=judge_sample_n_con,
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        _log(f"[run] feat={feat_idx} backend={resolved_backend}")
        call_records: list[CallRecord] = []
        diagnostic_validator_runs: list[dict] = []

        round_num = 1
        while True:
            if arch == "solo_refine":
                _log(f"[run] feat={feat_idx} round={round_num} solo-synth")
                solo_prompt = pipe.solo_refine_prompt(round_num)
                solo_resp, solo_tokens, _ = _call_json_role(
                    solo_prompt,
                    backend=resolved_backend,
                    model=judge_model,
                    reasoning_effort=judge_reasoning_effort,
                    output_dir=output_dir,
                    stem=f"solo_r{round_num}",
                    parser_cls=pipeline_cls,
                )
                pipe.record_round([solo_resp["current_label"]], round_num=round_num)
                call_records.append(
                    CallRecord(
                        role="judge",
                        model=judge_model,
                        reasoning_effort=judge_reasoning_effort,
                        round_num=round_num,
                        dataset=None,
                        prompt_chars=len(solo_prompt),
                        tokens_used=solo_tokens,
                    )
                )
                pipe.record_solo_refine_response(solo_resp)
            else:
                active_datasets = pipe.active_datasets_for_round(round_num)
                prompts = pipe.round_prompts(round_num)
                labels: list[str] = []
                _log(
                    f"[run] feat={feat_idx} round={round_num} active_datasets="
                    f"{','.join(active_datasets)}"
                )
                for ds, prompt in zip(active_datasets, prompts):
                    _log(f"[run] feat={feat_idx} round={round_num} worker dataset={ds}")
                    label, tokens = _call_worker(
                        prompt,
                        backend=resolved_backend,
                        model=worker_model,
                        reasoning_effort=worker_reasoning_effort,
                        output_dir=output_dir,
                        round_num=round_num,
                        dataset=ds,
                    )
                    labels.append(label)
                    call_records.append(
                        CallRecord(
                            role="worker",
                            model=worker_model,
                            reasoning_effort=worker_reasoning_effort,
                            round_num=round_num,
                            dataset=ds,
                            prompt_chars=len(prompt),
                            tokens_used=tokens,
                        )
                    )

                pipe.record_round(labels, round_num=round_num)
                _log(f"[run] feat={feat_idx} round={round_num} judge")

                judge_prompt = pipe.judge_prompt(round_num)
                judge_resp, judge_tokens, _ = _call_json_role(
                    judge_prompt,
                    backend=resolved_backend,
                    model=judge_model,
                    reasoning_effort=judge_reasoning_effort,
                    output_dir=output_dir,
                    stem=f"judge_r{round_num}",
                    parser_cls=pipeline_cls,
                )
                call_records.append(
                    CallRecord(
                        role="judge",
                        model=judge_model,
                        reasoning_effort=judge_reasoning_effort,
                        round_num=round_num,
                        dataset=None,
                        prompt_chars=len(judge_prompt),
                        tokens_used=judge_tokens,
                    )
                )
                pipe.record_judge_response(judge_resp)
                accept_count = sum(
                    1
                    for ds_block in (judge_resp.get("per_dataset") or {}).values()
                    if ds_block.get("verdict") == "accept"
                )
                if (
                    diagnostic_accept_threshold > 0
                    and accept_count >= diagnostic_accept_threshold
                    and not pipe.is_done()
                ):
                    _log(f"[run] feat={feat_idx} round={round_num} diagnostic-validator")
                    diag_prompt = pipe.validator_prompt()
                    diag_resp, diag_tokens, _ = _call_json_role(
                        diag_prompt,
                        backend=resolved_backend,
                        model=validator_model,
                        reasoning_effort=validator_reasoning_effort,
                        output_dir=output_dir,
                        stem=f"validator_diag_r{round_num}",
                        parser_cls=pipeline_cls,
                    )
                    diagnostic_validator_runs.append(
                        {
                            "round_num": round_num,
                            "accept_count": accept_count,
                            "label_graded": pipe.final_label(),
                            "results": _grade_validator_response(pipe, diag_resp),
                            "prompt_chars": len(diag_prompt),
                            "tokens_used": diag_tokens,
                            "model": validator_model,
                            "reasoning_effort": validator_reasoning_effort,
                        }
                    )
            if pipe.is_done():
                break
            round_num += 1

        pipe.save_label()
        _log(f"[run] feat={feat_idx} final-validator")
        validator_prompt = pipe.validator_prompt()
        validator_resp, validator_tokens, _ = _call_json_role(
            validator_prompt,
            backend=resolved_backend,
            model=validator_model,
            reasoning_effort=validator_reasoning_effort,
            output_dir=output_dir,
            stem="validator",
            parser_cls=pipeline_cls,
        )
        call_records.append(
            CallRecord(
                role="validator",
                model=validator_model,
                reasoning_effort=validator_reasoning_effort,
                round_num=None,
                dataset=None,
                prompt_chars=len(validator_prompt),
                tokens_used=validator_tokens,
            )
        )
        validator_results = pipe.record_validator_response(validator_resp)
        pipe.save_label()

        totals = defaultdict(lambda: {"prompt_chars": 0, "tokens_used": 0, "calls": 0})
        for rec in call_records:
            bucket = totals[rec.role]
            bucket["prompt_chars"] += rec.prompt_chars
            bucket["calls"] += 1
            if rec.tokens_used is not None:
                bucket["tokens_used"] += rec.tokens_used

        result = {
            "backend": resolved_backend,
            "model": model_name,
            "feat_idx": feat_idx,
            "arch": arch,
            "prompt_order": prompt_order,
            "label_format": label_format,
            "pairings_mode": pairings_mode,
            "judge_prompt_family": judge_prompt_family,
            "judge_sample_n_act": judge_sample_n_act,
            "judge_sample_n_con": judge_sample_n_con,
            "models": {
                "worker": worker_model,
                "judge": judge_model,
                "validator": validator_model,
            },
            "reasoning_efforts": {
                "worker": worker_reasoning_effort,
                "judge": judge_reasoning_effort,
                "validator": validator_reasoning_effort,
            },
            "rounds_completed": len(pipe.rounds),
            "final_round": pipe._round_for_final(),
            "judge_verdicts": pipe.judge_verdicts,
            "final_label": pipe.final_label(),
            "validator_results": validator_results,
            "diagnostic_validator_runs": diagnostic_validator_runs,
            "usage_by_role": dict(totals),
            "call_records": [rec.__dict__ for rec in call_records],
        }
        (output_dir / "result.json").write_text(json.dumps(result, indent=2))
        return result
    finally:
        _restore_mesh_env(prev_arch, prev_order, prev_label_format, prev_pairings_mode)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto", choices=VALID_BACKENDS)
    parser.add_argument("--model", required=True)
    parser.add_argument("--feat", type=int, required=True)
    parser.add_argument("--arch", required=True, choices=["baseline", "ringlite", "ringlite_freeze", "solo_refine"])
    parser.add_argument("--prompt-order", default="A")
    parser.add_argument("--label-format", default="sentence", choices=["sentence", "rules"])
    parser.add_argument("--pairings", default="off", choices=["off", "on"])
    parser.add_argument(
        "--judge-prompt-family",
        default="baseline_v2",
        choices=VALID_JUDGE_PROMPT_FAMILIES,
    )
    parser.add_argument("--judge-sample-n-act", type=int, default=2)
    parser.add_argument("--judge-sample-n-con", type=int, default=2)
    parser.add_argument("--worker-model", default=DEFAULT_WORKER_MODEL)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--validator-model", default=DEFAULT_VALIDATOR_MODEL)
    parser.add_argument("--worker-reasoning-effort", choices=VALID_REASONING_EFFORTS, default=None)
    parser.add_argument("--judge-reasoning-effort", choices=VALID_REASONING_EFFORTS, default=None)
    parser.add_argument("--validator-reasoning-effort", choices=VALID_REASONING_EFFORTS, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-reset", action="store_true")
    parser.add_argument("--diagnostic-accept-threshold", type=int, default=3)
    args = parser.parse_args()

    if args.output_dir is None:
        out_dir = PROJECT_ROOT / "output" / "contrastive_examples" / args.model / f"f{args.feat}_{args.arch}_codex"
    else:
        out_dir = args.output_dir

    result = run_experiment(
        backend=args.backend,
        model_name=args.model,
        feat_idx=args.feat,
        arch=args.arch,
        prompt_order=args.prompt_order.upper(),
        label_format=args.label_format,
        pairings_mode=args.pairings,
        judge_prompt_family=args.judge_prompt_family,
        judge_sample_n_act=args.judge_sample_n_act,
        judge_sample_n_con=args.judge_sample_n_con,
        worker_model=args.worker_model,
        worker_reasoning_effort=args.worker_reasoning_effort,
        judge_model=args.judge_model,
        judge_reasoning_effort=args.judge_reasoning_effort,
        validator_model=args.validator_model,
        validator_reasoning_effort=args.validator_reasoning_effort,
        output_dir=out_dir,
        reset=not args.no_reset,
        diagnostic_accept_threshold=args.diagnostic_accept_threshold,
    )
    overall = result["validator_results"]["overall"]
    print(
        "HEADLINE  "
        f"accuracy(micro)={overall['accuracy']:.3f}  "
        f"accuracy(macro)={overall['accuracy_macro']:.3f}  "
        f"f1={overall['f1']:.3f}"
    )
    worker_usage = result["usage_by_role"].get("worker", {}).get("tokens_used", 0)
    judge_usage = result["usage_by_role"].get("judge", {}).get("tokens_used", 0)
    validator_usage = result["usage_by_role"].get("validator", {}).get("tokens_used", 0)
    print(
        f"BACKEND={result['backend']}  "
        f"ARCH={result['arch']}  LABEL_FORMAT={result['label_format']}  PAIRINGS={result['pairings_mode']}  "
        f"JUDGE_PROMPT_FAMILY={result['judge_prompt_family']}  "
        f"judge_rows={result['judge_sample_n_act']}+{result['judge_sample_n_con']}  rounds={result['rounds_completed']}  "
        f"worker_tokens={worker_usage}  "
        f"judge_tokens={judge_usage}  "
        f"validator_tokens={validator_usage}"
    )
    if any(result["reasoning_efforts"].values()):
        print(
            "Reasoning efforts: "
            f"worker={result['reasoning_efforts']['worker'] or 'default'}  "
            f"judge={result['reasoning_efforts']['judge'] or 'default'}  "
            f"validator={result['reasoning_efforts']['validator'] or 'default'}"
        )
    if result["diagnostic_validator_runs"]:
        diag = result["diagnostic_validator_runs"]
        rounds = [str(x["round_num"]) for x in diag]
        print(f"Diagnostic validator rounds: {', '.join(rounds)}")
    print(f"Result JSON: {out_dir / 'result.json'}")


if __name__ == "__main__":
    main()
