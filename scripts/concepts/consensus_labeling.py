#!/usr/bin/env python3
"""
Consensus labeling helper for SAE concept features.

Manages the data flow for a multi-agent mesh-consensus labeling process:
  1. build_round1_prompts()  — per-dataset evidence → 5 independent agent prompts
  2. build_mesh_prompts()    — previous labels + evidence → 5 mesh-round prompts
  3. check_convergence()     — TF-IDF cosine similarity across labels
  4. build_validation_prompt() — consensus label + holdout evidence → validator prompt
  5. save_result()           — write final label to the concept labels JSON

The actual agent dispatch happens outside this script (via Claude Code's
Agent tool). This script only prepares prompts and evaluates outputs.

Usage from Python / Claude Code conversation:

    from scripts.concepts.consensus_labeling import ConsensusPipeline
    pipe = ConsensusPipeline("tabpfn", 12, n_datasets=5)

    # Round 1: get prompts, dispatch to agents, feed back labels
    prompts = pipe.round1_prompts()        # list[str], one per dataset
    pipe.record_round(["label0", ...])     # record agent outputs

    # Mesh rounds: get prompts, dispatch, record
    prompts = pipe.mesh_prompts()          # incorporates previous labels
    pipe.record_round(["label0", ...])

    # Check convergence
    pipe.converged()                       # True/False + similarity scores

    # Validation
    prompt = pipe.validation_prompt()      # for holdout dataset
    pipe.record_validation("YES: ...")     # validator response

    # Save
    pipe.save_label()
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from scripts._project_root import PROJECT_ROOT

ACTIVATION_DIR = PROJECT_ROOT / "output" / "concept_activations_cache"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
PMI_DIR = PROJECT_ROOT / "output" / "pmi_cache"
SURPRISE_DIR = PROJECT_ROOT / "output" / "surprise_cache"
COMP_DIR = PROJECT_ROOT / "output" / "compression_cache"
GROUPS_PATH = PROJECT_ROOT / "output" / "cross_model_concept_labels_round10.json"

TOP_K = 5
BOT_K = 5
MIN_ACTIVATION = 1.0
CONVERGENCE_THRESHOLD = 0.85


# ── Evidence extraction ──────────────────────────────────────────────────


def _load_row_cache(cache_dir: Path, key: str, dataset: str):
    npz_path = cache_dir / f"{dataset}.npz"
    if not npz_path.exists():
        return None
    d = np.load(npz_path, allow_pickle=True)
    return {int(r): float(v) for r, v in zip(d["row_indices"], d[key])}


def _raw_row_dict(X_df, row_idx, max_cols=12):
    row = X_df.iloc[row_idx] if row_idx < len(X_df) else None
    if row is None:
        return {}
    out = {}
    for c in list(X_df.columns)[:max_cols]:
        v = row[c]
        out[c] = f"{v:.3g}" if isinstance(v, float) else str(v)
    return out


def _format_row(r: dict, y_label: str) -> str:
    parts = [f"activation={r['activation']:.1f}", f"{y_label}={r['y']}"]
    for key, label, fmt in [("pmi", "PMI", ".3f"),
                             ("surprise", "surprise", ".2f"),
                             ("compression", "compressΔ", ".1f")]:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            parts.append(f"{label}={v:{fmt}}")
    raw_str = ", ".join(f"{k}={v}" for k, v in r.get("raw", {}).items())
    return f"  {', '.join(parts)}\n    {raw_str}"


def build_evidence_block(model: str, feat_idx: int, dataset: str) -> Optional[dict]:
    """Build a per-dataset evidence block from the activation cache."""
    from data.extended_loader import load_tabarena_dataset

    act_path = ACTIVATION_DIR / model / f"{dataset}.npz"
    if not act_path.exists():
        return None
    ac = np.load(act_path, allow_pickle=True)
    activations = ac["activations"]
    row_indices = ac["row_indices"]
    if feat_idx >= activations.shape[1]:
        return None
    feat_acts = activations[:, feat_idx]
    if feat_acts.max() < MIN_ACTIVATION:
        return None

    order = np.argsort(-feat_acts)
    top_local = order[:TOP_K]
    bot_local = order[-BOT_K:][::-1]

    splits = json.loads(SPLITS_PATH.read_text())
    task_type = splits.get(dataset, {}).get("task_type", "classification")

    try:
        X_df, y, _ = load_tabarena_dataset(dataset, max_samples=999999)
    except Exception:
        return None

    pmi = _load_row_cache(PMI_DIR, "row_pmi", dataset)
    surp = _load_row_cache(SURPRISE_DIR, "row_surprise", dataset)
    comp = _load_row_cache(COMP_DIR, "compression_contribution", dataset)

    def _entry(local_idx):
        grow = int(row_indices[local_idx])
        e = {"activation": float(feat_acts[local_idx]), "y": None, "raw": {}}
        try:
            e["y"] = float(y[grow])
        except Exception:
            pass
        try:
            e["raw"] = _raw_row_dict(X_df, grow)
        except Exception:
            pass
        if pmi:
            e["pmi"] = pmi.get(grow)
        if surp:
            e["surprise"] = surp.get(grow)
        if comp:
            e["compression"] = comp.get(grow)
        return e

    stats = {
        "p10": float(np.percentile(feat_acts, 10)),
        "p50": float(np.percentile(feat_acts, 50)),
        "p90": float(np.percentile(feat_acts, 90)),
        "max": float(feat_acts.max()),
    }

    return {
        "dataset": dataset,
        "task_type": task_type,
        "activation_stats": stats,
        "top_rows": [_entry(int(i)) for i in top_local],
        "bot_rows": [_entry(int(i)) for i in bot_local],
    }


def select_datasets(model: str, feat_idx: int, n: int, holdout: int = 1):
    """Pick top-n datasets by max activation + holdout extras."""
    model_dir = ACTIVATION_DIR / model
    candidates = []
    for p in sorted(model_dir.glob("*.npz")):
        if p.stem.startswith("_"):
            continue
        ac = np.load(p, allow_pickle=True)
        if feat_idx >= ac["activations"].shape[1]:
            continue
        mx = float(ac["activations"][:, feat_idx].max())
        if mx >= MIN_ACTIVATION:
            candidates.append((p.stem, mx))
    candidates.sort(key=lambda c: -c[1])
    team_ds = [c[0] for c in candidates[:n]]
    holdout_ds = [c[0] for c in candidates[n:n + holdout]]
    return team_ds, holdout_ds


# ── Prompt formatting ────────────────────────────────────────────────────


AGENT_SYSTEM = (
    "You are an ML engineer analyzing one dataset. Below are rows where a "
    "row-level pattern detector fires strongly vs rows where it stays quiet. "
    "Think like an MLE writing a feature extractor: what single generalizable "
    "property of the row would your check look at? The property can be based "
    "on inputs alone OR inputs in relation to the target. Describe it as an "
    "abstract row-content signature that would apply to ANY unseen dataset. "
    "No column names, dataset names, or exact numbers. The column values are "
    "in original units — phrase the label as an abstract property (outlier "
    "magnitude, rare state, extreme relative to distribution) rather than "
    "citing absolute numbers. 1-2 sentences only. Output ONLY the label."
)

MESH_SYSTEM = (
    "Same detector, 5 datasets. Your 4 colleagues proposed these labels:\n"
    "{peer_labels}\n\n"
    "Now look at YOUR evidence below. Revise toward consensus — the label "
    "must explain YOUR data AND be compatible with colleagues' observations. "
    "No domain terms, column names, dataset names, or exact numbers. "
    "1-2 sentences. Output ONLY the revised label."
)

VALIDATION_SYSTEM = (
    "A team of analysts labeled a pattern detector with this consensus:\n"
    "\"{label}\"\n\n"
    "Here is evidence from a dataset they NEVER saw:\n"
    "{evidence}\n\n"
    "Based ONLY on the label, predict which rows should have high vs low "
    "activation. Then check against the actual activations shown. Does the "
    "label correctly describe what distinguishes top from bottom rows? "
    "Answer YES or NO with a brief explanation."
)


def _format_evidence_text(block: dict) -> str:
    y_label = "class" if block["task_type"] == "classification" else "target"
    stats = block["activation_stats"]
    lines = [
        f"Within-dataset activation: p10={stats['p10']:.1f} p50={stats['p50']:.1f} "
        f"p90={stats['p90']:.1f} max={stats['max']:.1f}",
        "",
        "TOP-ACTIVATION ROWS:",
    ]
    for r in block["top_rows"]:
        lines.append(_format_row(r, y_label))
    lines.append("")
    lines.append("LOW-ACTIVATION ROWS (same dataset):")
    for r in block["bot_rows"]:
        lines.append(_format_row(r, y_label))
    return "\n".join(lines)


# ── Convergence ──────────────────────────────────────────────────────────


def check_convergence(labels: list[str], threshold: float = CONVERGENCE_THRESHOLD):
    """TF-IDF cosine similarity — returns (converged, min_sim, sim_matrix)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer().fit_transform(labels)
    sim = cosine_similarity(vec)
    np.fill_diagonal(sim, 0)
    min_sim = sim[sim > 0].min() if (sim > 0).any() else 0.0
    mean_sim = sim[sim > 0].mean() if (sim > 0).any() else 0.0
    return float(min_sim) >= threshold, float(min_sim), float(mean_sim), sim


# ── Pipeline class ───────────────────────────────────────────────────────


class ConsensusPipeline:
    def __init__(self, model: str, feat_idx: int, n_datasets: int = 5,
                 n_holdout: int = 1):
        self.model = model
        self.feat_idx = feat_idx
        self.team_ds, self.holdout_ds = select_datasets(
            model, feat_idx, n_datasets, n_holdout)
        print(f"Team datasets ({len(self.team_ds)}): {self.team_ds}")
        print(f"Holdout datasets ({len(self.holdout_ds)}): {self.holdout_ds}")

        self.blocks = []
        for ds in self.team_ds:
            b = build_evidence_block(model, feat_idx, ds)
            if b:
                self.blocks.append(b)
        self.holdout_blocks = []
        for ds in self.holdout_ds:
            b = build_evidence_block(model, feat_idx, ds)
            if b:
                self.holdout_blocks.append(b)

        self.evidence_texts = [_format_evidence_text(b) for b in self.blocks]
        self.rounds: list[list[str]] = []
        self.validation_result: Optional[str] = None

    def round1_prompts(self) -> list[str]:
        """Return N prompts for independent per-dataset labeling."""
        return [
            f"{AGENT_SYSTEM}\n\n{ev}"
            for ev in self.evidence_texts
        ]

    def mesh_prompts(self) -> list[str]:
        """Return N prompts for a full-mesh round using the latest labels."""
        if not self.rounds:
            raise ValueError("No previous round recorded — run round1 first")
        latest = self.rounds[-1]
        prompts = []
        for i, ev in enumerate(self.evidence_texts):
            peers = [f"- \"{latest[j]}\"" for j in range(len(latest)) if j != i]
            header = MESH_SYSTEM.format(peer_labels="\n".join(peers))
            prompts.append(f"{header}\n\n{ev}")
        return prompts

    def record_round(self, labels: list[str]):
        """Record agent outputs for one round."""
        self.rounds.append(labels)
        converged, min_sim, mean_sim, _ = check_convergence(labels)
        n = len(self.rounds)
        print(f"Round {n}: min_sim={min_sim:.3f} mean_sim={mean_sim:.3f} "
              f"{'CONVERGED' if converged else 'not yet'}")
        for i, lbl in enumerate(labels):
            print(f"  [{i}] {lbl[:120]}")
        return converged

    def consensus_label(self) -> str:
        """Pick the label closest to all others (highest mean similarity)."""
        if not self.rounds:
            return ""
        latest = self.rounds[-1]
        _, _, _, sim = check_convergence(latest)
        mean_sims = sim.mean(axis=1)
        best = int(np.argmax(mean_sims))
        return latest[best]

    def validation_prompt(self) -> str:
        """Build a prompt to validate the consensus against holdout data."""
        label = self.consensus_label()
        if not self.holdout_blocks:
            return "No holdout data available."
        ev = _format_evidence_text(self.holdout_blocks[0])
        return VALIDATION_SYSTEM.format(label=label, evidence=ev)

    def record_validation(self, response: str):
        self.validation_result = response

    def save_label(self):
        """Write the consensus label back to the concept labels JSON."""
        label = self.consensus_label()
        data = json.loads(GROUPS_PATH.read_text())
        exp = data.get("unmatched_features", {}).get("explained", {})
        model_key = {
            "tabpfn": "TabPFN", "mitra": "Mitra", "tabdpt": "TabDPT",
            "tabicl": "TabICL", "tabicl_v2": "TabICL-v2", "carte": "CARTE",
        }.get(self.model, self.model)
        entry = exp.get(model_key, {}).get(str(self.feat_idx))
        if entry is None:
            print(f"WARNING: {model_key}:{self.feat_idx} not in explained bucket")
            return
        entry["label"] = label
        entry["label_provenance"] = {
            "method": "agent-consensus",
            "n_rounds": len(self.rounds),
            "n_datasets": len(self.team_ds),
            "holdout_validation": self.validation_result,
            "team_datasets": self.team_ds,
            "holdout_datasets": self.holdout_ds,
        }
        with open(GROUPS_PATH, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved label for {model_key}:{self.feat_idx}")
