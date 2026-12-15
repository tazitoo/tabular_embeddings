#!/usr/bin/env python3
"""Suppress a concept algebraically, then ask the data what that edit looks like.

Patching searches input space for an edit that happens to drive concept c to zero.
This does the opposite: it removes c in closed form -- e' = e - a_c d_c, exactly the
"subtract the concept vector" move -- and then looks up the nearest REAL row to e'.
The edit is then read off as the difference between the original row and its
neighbour, in the original table's own columns.

Two things this buys over the search. The suppression is exact rather than the
result of a bounded search, so a failure to suppress cannot be blamed on the
optimiser. And the answer is a real row by construction, so it cannot land
off-manifold.

The neighbour pool is every row of the (donor, dataset) test split -- the same rows
the SAE corpus was built from -- so a match is a row the model actually saw.

Read the report as a contrast, not as single examples: one row's diff is noise,
a column that moves the same way across many rows is a pattern.

Usage:
    python -m scripts.rebuttal.concept_subtraction_neighbors --donor tabpfn --feat 476
"""
import argparse
import numpy as np
import torch

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.intervene_lib import SAE_DATA_DIR, load_sae, load_test_embeddings


def corpus_row_indices(model_key):
    """Which ORIGINAL table row each embedding came from, per dataset.

    The corpus subsamples, so embedding k is not test row k: `row_indices` holds the
    index into the full table. Aligning by position instead silently pairs each
    embedding with an unrelated row, which is why this is looked up rather than
    assumed.
    """
    import glob
    cands = sorted(glob.glob(str(SAE_DATA_DIR / f"{model_key}_taskaware_sae_test.npz"))) \
        or sorted(glob.glob(str(SAE_DATA_DIR / f"{model_key}_*_sae_test.npz")))
    z = np.load(cands[0], allow_pickle=True)
    out, off = {}, 0
    for ds, count in z["samples_per_dataset"]:
        ds, count = str(ds), int(count)
        out[ds] = np.asarray(z["row_indices"][off:off + count], dtype=int)
        off += count
    return out


def concept_direction(sae, feat):
    """The decoder row for this feature: the direction the concept writes along."""
    with torch.no_grad():
        D = sae.get_archetypal_dictionary()      # (hidden_dim, input_dim)
    return D[feat].detach().cpu().numpy().astype(np.float64)


def activations(sae, E, feat, device):
    with torch.no_grad():
        H = sae.encode(torch.tensor(E, dtype=torch.float32, device=device))
    return H[:, feat].cpu().numpy().astype(np.float64)


def nearest(E, target, exclude):
    """Index of the closest row to `target`, excluding the row it came from."""
    d = np.linalg.norm(E - target, axis=1)
    d[exclude] = np.inf
    return int(np.argmin(d)), float(d.min())


def raw_rows(dataset, row_idx):
    """The original table rows the embeddings came from, in embedding order."""
    from data.extended_loader import _load_tabarena_cached_v2
    cached = _load_tabarena_cached_v2(dataset)
    if cached is None:
        raise FileNotFoundError(f"no raw TabArena cache for {dataset}")
    X_df, _ = cached
    return X_df.iloc[row_idx].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="tabpfn")
    ap.add_argument("--feat", type=int, default=476)
    ap.add_argument("--dataset", default=None, help="default: the dataset where it fires most")
    ap.add_argument("--n-rows", type=int, default=40, help="strongest-firing rows to probe")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sae, _ = load_sae(args.donor, device=args.device)
    embs = load_test_embeddings(args.donor)
    d_c = concept_direction(sae, args.feat)

    if args.dataset is None:
        best, args.dataset = -1, None
        for ds, E in embs.items():
            a = activations(sae, E, args.feat, args.device)
            if a.max() > best:
                best, args.dataset = a.max(), ds
        print(f"dataset not given; using {args.dataset} (peak activation {best:.2f})")

    E = np.asarray(embs[args.dataset], dtype=np.float64)
    a = activations(sae, E, args.feat, args.device)
    X = raw_rows(args.dataset, corpus_row_indices(args.donor)[args.dataset])
    if len(X) != len(E):
        raise RuntimeError(f"raw rows {len(X)} != embeddings {len(E)} for {args.dataset}")

    live = np.argsort(-a)[:args.n_rows]
    live = [i for i in live if a[i] > 0]
    print(f"\n{args.donor} f{args.feat} on {args.dataset}: {len(E)} rows, "
          f"{int((a > 0).sum())} firing, probing the {len(live)} strongest\n")

    rng = np.random.default_rng(0)
    rows, ctrl_drop = [], []
    for i in live:
        target = E[i] - a[i] * d_c
        j, dist = nearest(E, target, exclude=i)
        # control: a random direction of the same norm, so "the neighbour changed
        # these columns" can be read against what an arbitrary edit produces
        r = rng.normal(size=d_c.shape)
        r *= np.linalg.norm(a[i] * d_c) / np.linalg.norm(r)
        k, _ = nearest(E, E[i] - r, exclude=i)
        rows.append((i, j, dist, a[i], a[j]))
        ctrl_drop.append(a[i] - a[k])

    drop = np.array([r[3] - r[4] for r in rows])
    print("SANITY -- does the neighbour actually stop firing?")
    print(f"  activation at source   median {np.median([r[3] for r in rows]):.3f}")
    print(f"  activation at neighbour median {np.median([r[4] for r in rows]):.3f}")
    print(f"  drop realised          median {np.median(drop):.3f}  "
          f"({100 * np.median(drop / np.array([r[3] for r in rows])):.0f}% of the target)")
    print(f"  same, random direction median {np.median(ctrl_drop):.3f}   <- control")

    print("\nCOLUMN CHANGES -- how often each column differs, source vs neighbour")
    names = list(X.columns)
    changed = {c: 0 for c in names}
    direction = {c: [] for c in names}
    for i, j, *_ in rows:
        for c in names:
            u, v = X[c].iloc[i], X[c].iloc[j]
            if u != v and not (isinstance(u, float) and np.isnan(u) and
                               isinstance(v, float) and np.isnan(v)):
                changed[c] += 1
                if np.issubdtype(X[c].dtype, np.number):
                    direction[c].append(float(v) - float(u))
    order = sorted(names, key=lambda c: -changed[c])
    print(f"  {'column':32s}{'changed':>9}{'median delta':>14}")
    for c in order[:12]:
        dl = direction[c]
        med = f"{np.median(dl):+.3g}" if dl else "--"
        print(f"  {c[:32]:32s}{changed[c]:>6}/{len(rows):<3}{med:>14}")


if __name__ == "__main__":
    main()
