#!/usr/bin/env python3
"""
Batch concept group labeling helper.

Extracts unlabeled concept groups in batches and writes labels back.
Designed for use with an LLM labeler (e.g. Claude Code) that reads
each group's prompt and generates a concise label.

Usage:
    # Extract batch 0 (first 100 unlabeled groups)
    python -m scripts.matching.06_label_concept_groups --batch 0

    # Extract batch 2 with custom size
    python -m scripts.matching.06_label_concept_groups --batch 2 --batch-size 50

    # Write labels from a JSON file {group_id: label_string}
    python -m scripts.matching.06_label_concept_groups --write-labels labels.json

    # Show labeling progress
    python -m scripts.matching.06_label_concept_groups --status
"""
import argparse
import json
import sys
from pathlib import Path

from scripts._project_root import PROJECT_ROOT
from scripts.sae.compare_sae_cross_model import DEFAULT_SAE_ROUND

DEFAULT_GROUPS_FILE = (
    PROJECT_ROOT / "output" / f"cross_model_concept_labels_round{DEFAULT_SAE_ROUND}.json"
)


def load_groups(path=None):
    path = path or DEFAULT_GROUPS_FILE
    with open(path) as f:
        return json.load(f)


def save_groups(data, path=None):
    path = path or DEFAULT_GROUPS_FILE
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def get_unlabeled(data):
    """Return sorted list of (group_id, group_dict) for unlabeled groups with prompts."""
    return [
        (gid, g)
        for gid, g in sorted(data["concept_groups"].items(), key=lambda x: int(x[0]))
        if (not g.get("label") or g["label"] == "unlabeled") and g.get("prompt")
    ]


def show_status(data):
    groups = data["concept_groups"]
    total = len(groups)
    labeled = sum(
        1 for g in groups.values()
        if g.get("label") and g["label"] != "unlabeled"
    )
    unlabeled_with_prompt = sum(
        1 for g in groups.values()
        if (not g.get("label") or g["label"] == "unlabeled") and g.get("prompt")
    )
    unlabeled_no_prompt = sum(
        1 for g in groups.values()
        if (not g.get("label") or g["label"] == "unlabeled") and not g.get("prompt")
    )
    print(f"Total groups: {total}")
    print(f"  Labeled: {labeled} ({labeled/total:.1%})")
    print(f"  Unlabeled (with prompt): {unlabeled_with_prompt}")
    print(f"  Unlabeled (no prompt): {unlabeled_no_prompt}")
    print(f"  Batches remaining (size=100): {(unlabeled_with_prompt + 99) // 100}")


def extract_batch(data, batch_idx, batch_size=100):
    """Print prompts for a batch of unlabeled groups."""
    unlabeled = get_unlabeled(data)
    start = batch_idx * batch_size
    end = start + batch_size
    batch = unlabeled[start:end]

    if not batch:
        print(f"No unlabeled groups in batch {batch_idx} "
              f"(only {len(unlabeled)} unlabeled total)")
        return []

    for gid, g in batch:
        print(f"=== GROUP {gid} ({len(g['members'])} members, "
              f"{g.get('n_models', '?')} models) ===")
        print(g["prompt"])
        print("\n---END GROUP---\n")

    print(f"\n=== BATCH {batch_idx}: {len(batch)} groups, "
          f"IDs {batch[0][0]}-{batch[-1][0]} ===")
    return [gid for gid, _ in batch]


def write_labels(data, labels_dict):
    """Write labels into the groups data structure."""
    count = 0
    for gid, label in labels_dict.items():
        gid_str = str(gid)
        if gid_str in data["concept_groups"]:
            data["concept_groups"][gid_str]["label"] = label
            count += 1
        else:
            print(f"  Warning: group {gid} not found, skipping")
    return count


def export_fewshot(data, n=20):
    """Export labeled groups as few-shot examples for LLM labeling."""
    examples = []
    for gid, g in sorted(data["concept_groups"].items(), key=lambda x: int(x[0])):
        if g.get("label") and g["label"] != "unlabeled" and g.get("prompt"):
            examples.append({
                "group_id": gid,
                "n_members": len(g["members"]),
                "n_models": g.get("n_models", "?"),
                "prompt_preview": g["prompt"][:400],
                "label": g["label"],
            })
            if len(examples) >= n:
                break
    return examples


def main():
    parser = argparse.ArgumentParser(
        description="Batch concept group labeling helper"
    )
    parser.add_argument(
        "--batch", type=int, default=None,
        help="Batch index to extract (0-based)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=100,
        help="Number of groups per batch (default: 100)",
    )
    parser.add_argument(
        "--write-labels", type=str, default=None, metavar="FILE",
        help="JSON file with {group_id: label} to write back",
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Show labeling progress",
    )
    parser.add_argument(
        "--fewshot", type=int, default=None, metavar="N",
        help="Export N labeled groups as few-shot examples (JSON to stdout)",
    )
    parser.add_argument(
        "--groups-file", type=str, default=None,
        help=f"Groups JSON file (default: {DEFAULT_GROUPS_FILE.name})",
    )
    args = parser.parse_args()

    groups_path = Path(args.groups_file) if args.groups_file else None
    data = load_groups(groups_path)

    if args.status:
        show_status(data)
        return

    if args.fewshot is not None:
        examples = export_fewshot(data, args.fewshot)
        print(json.dumps(examples, indent=2))
        return

    if args.write_labels:
        with open(args.write_labels) as f:
            labels = json.load(f)
        count = write_labels(data, labels)
        save_groups(data, groups_path)
        labeled = sum(
            1 for g in data["concept_groups"].values()
            if g.get("label") and g["label"] != "unlabeled"
        )
        print(f"Wrote {count} labels. Total labeled: "
              f"{labeled}/{len(data['concept_groups'])}")
        return

    if args.batch is not None:
        extract_batch(data, args.batch, args.batch_size)
        return

    # Default: show status
    show_status(data)


if __name__ == "__main__":
    main()
