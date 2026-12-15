"""Shared intervention library for importance, ablation, and transfer.

Owns the core utilities that all intervention scripts share:
- SAE loading, norm stats, extraction layer config
- Loss metrics (per-row and dataset-level)
- Feature metadata (alive features, labels, bands)
- Data loading and row alignment
- Delta computation and batched ablation

Tail classes remain in intervene_sae.py (1000+ lines, 16+ importers).

Usage:
    from scripts.intervention.intervene_lib import (
        load_sae, load_norm_stats, get_extraction_layer, build_tail,
        compute_per_row_loss, compute_importance_metric,
        get_alive_features, get_feature_labels,
        load_dataset_context, align_test_rows,
        compute_feature_deltas, batched_intervention, batched_ablation,
    )
"""
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from scripts._project_root import PROJECT_ROOT
from scripts.intervention.context_sampling import select_context_indices
from scripts.round_paths import (  # noqa: F401  (re-exported for the chain scripts)
    CROSS_CORR_DIR, CROSS_MODEL_BASELINE_FILE, DEFAULT_MATCHING_FILE, FORWARD_DELTAS_DIR,
    IMPORTANCE_DIR, RESULTS_DIR,
)
from scripts.sae.compare_sae_cross_model import DEFAULT_SAE_ROUND, SAE_FILENAME, sae_sweep_dir

logger = logging.getLogger(__name__)

# ── Paths ────────────────────────────────────────────────────────────────────

DEFAULT_SAE_DIR = sae_sweep_dir()
DEFAULT_TRAINING_DIR = PROJECT_ROOT / "output" / f"sae_training_round{DEFAULT_SAE_ROUND}"
DEFAULT_LAYERS_PATH = PROJECT_ROOT / "config" / "optimal_extraction_layers.json"
DEFAULT_CONCEPT_LABELS = PROJECT_ROOT / "output" / f"cross_model_concept_labels_round{DEFAULT_SAE_ROUND}.json"
SPLITS_PATH = PROJECT_ROOT / "output" / "sae_training_round9" / "tabarena_splits.json"
SAE_DATA_DIR = PROJECT_ROOT / "output" / f"sae_training_round{DEFAULT_SAE_ROUND}"

MODEL_KEYS = {
    "tabpfn": "tabpfn", "mitra": "mitra", "tabicl": "tabicl",
    "tabicl_v2": "tabicl_v2", "tabdpt": "tabdpt", "hyperfast": "hyperfast",
    "carte": "carte", "tabula8b": "tabula8b",
}

MODEL_KEY_TO_LABEL_KEY = {
    "tabpfn": "TabPFN", "mitra": "Mitra", "tabicl": "TabICL",
    "tabicl_v2": "TabICL-v2", "tabdpt": "TabDPT", "hyperfast": "HyperFast",
    "carte": "CARTE", "tabula8b": "Tabula-8B",
}


# ── SAE loading ──────────────────────────────────────────────────────────────


def load_sae(model_key: str, sae_dir: Path = DEFAULT_SAE_DIR, device: str = "cuda"):
    """Load a trained Matryoshka-Archetypal SAE for the given model.

    Handles archetypal SAE extra parameters (archetype_logits, archetype_deviation,
    reference_data) that must be registered before load_state_dict.

    Returns:
        (sae_model, sae_config) tuple with model in eval mode on device.
    """
    from analysis.sparse_autoencoder import SparseAutoencoder, SAEConfig

    ckpt_path = sae_dir / model_key / SAE_FILENAME
    if not ckpt_path.exists():
        raise FileNotFoundError(f"SAE checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    if not isinstance(config, SAEConfig):
        config = SAEConfig(**config)

    sae = SparseAutoencoder(config)

    state_dict = ckpt["model_state_dict"]
    if "reference_data" in state_dict and state_dict["reference_data"] is not None:
        sae.register_buffer("reference_data", state_dict["reference_data"])
        if "archetype_logits" in state_dict:
            sae.archetype_logits = torch.nn.Parameter(state_dict["archetype_logits"])
        if "archetype_deviation" in state_dict:
            sae.archetype_deviation = torch.nn.Parameter(state_dict["archetype_deviation"])

    sae.load_state_dict(state_dict, strict=False)
    sae.to(device)
    sae.eval()
    return sae, config


def get_extraction_layer(model_key: str, layers_path: Path = DEFAULT_LAYERS_PATH) -> int:
    """Get the optimal extraction layer index for a model (fixed config)."""
    with open(layers_path, encoding="utf-8") as f:
        layers_config = json.load(f)
    return layers_config[model_key]["optimal_layer"]


def get_extraction_layer_taskaware(model_key: str, dataset: str = None) -> int:
    """Get the task-aware extraction layer from the SAE training norm stats.

    Round 10 SAEs use task-aware layer selection (round(mean_critical_layer)
    per architecture variant). This reads the actual layer used from the
    norm stats NPZ, which is authoritative.

    Args:
        model_key: model name
        dataset: if given, return the layer for this specific dataset

    Returns:
        extraction layer index
    """
    candidates = sorted(SAE_DATA_DIR.glob(f"{model_key}_taskaware_norm_stats.npz"))
    if not candidates:
        candidates = sorted(SAE_DATA_DIR.glob(f"{model_key}_*_norm_stats.npz"))
    if not candidates:
        # Fall back to fixed config
        return get_extraction_layer(model_key)

    stats = np.load(candidates[0], allow_pickle=True)
    if "layers" not in stats:
        return get_extraction_layer(model_key)

    layers = stats["layers"]
    if dataset is not None:
        datasets = list(stats["datasets"])
        if dataset in datasets:
            return int(layers[datasets.index(dataset)])

    # All datasets use the same layer in task-aware fixed mode
    return int(layers[0])


def load_norm_stats(
    model_key: str,
    dataset_name: str,
    training_dir: Path = DEFAULT_TRAINING_DIR,
    device: str = "cuda",
) -> tuple:
    """Load per-dataset normalization stats (mean, std) as tensors on device."""
    candidates = sorted(training_dir.glob(f"{model_key}_*_norm_stats.npz"))
    if not candidates:
        raise FileNotFoundError(
            f"No norm stats for '{model_key}' in {training_dir}."
        )
    stats = np.load(candidates[0])
    datasets = list(stats["datasets"])
    if dataset_name not in datasets:
        raise ValueError(
            f"Dataset '{dataset_name}' not in norm_stats ({len(datasets)} datasets)."
        )
    idx = datasets.index(dataset_name)
    mean = torch.tensor(stats["means"][idx], dtype=torch.float32, device=device)
    std = torch.tensor(stats["stds"][idx], dtype=torch.float32, device=device)
    return mean, std


def load_training_mean(
    model_key: str,
    training_dir: Path = DEFAULT_TRAINING_DIR,
    device: str = "cuda",
) -> torch.Tensor:
    """DEPRECATED: Use load_norm_stats() instead."""
    import warnings
    warnings.warn(
        "load_training_mean() returns ~0 for StandardScaler-normalized data. "
        "Use load_norm_stats(model_key, dataset_name) instead.",
        DeprecationWarning, stacklevel=2,
    )
    candidates = sorted(training_dir.glob(f"{model_key}_*_sae_training.npz"))
    if not candidates:
        raise FileNotFoundError(f"No training data for '{model_key}' in {training_dir}.")
    data = np.load(candidates[0])
    mean = data["embeddings"].mean(axis=0)
    return torch.tensor(mean, dtype=torch.float32, device=device)


# ── Metrics ──────────────────────────────────────────────────────────────────


def compute_importance_metric(y_true: np.ndarray, preds: np.ndarray, task: str) -> tuple:
    """Dataset-level metric for strong/weak determination.

    Classification: AUC (matching TabArena evaluation protocol) with a
    neg_logloss fallback when AUC is undefined — e.g. when the holdout
    contains only one class, or when the SAE test-split sampler starved
    minority classes out of the test set. Logloss is well-defined on a
    monochromatic holdout and ranks models by prediction calibration,
    preserving strong/weak determination where AUC cannot.
    Regression: neg_RMSE.

    Returns (metric_value, metric_name) where higher is always better.
    metric_name is one of:
      - "auc"          : AUC computed successfully
      - "neg_logloss"  : AUC undefined; fell back to negated mean cross-entropy
      - "neg_rmse"     : regression
      - "degenerate"   : both AUC and logloss failed (e.g. non-finite preds)
    """
    from sklearn.metrics import roc_auc_score

    if task == "regression":
        rmse = float(np.sqrt(np.mean((preds - y_true) ** 2)))
        return -rmse, "neg_rmse"

    # Normalize shape for downstream AUC attempt.
    # 1D or (N,1) single-column binary output is legitimate P(y=1); widen to 2-col.
    preds_2d = preds
    if preds.ndim == 1:
        if np.all((preds >= 0) & (preds <= 1)):
            preds_2d = np.column_stack([1 - preds, preds])
    elif preds.ndim == 2 and preds.shape[1] == 1:
        p1 = preds.ravel()
        if np.all((p1 >= 0) & (p1 <= 1)):
            preds_2d = np.column_stack([1 - p1, p1])

    # Try AUC first.
    n_pred_classes = preds_2d.shape[1] if preds_2d.ndim == 2 else 1
    n_true_classes = len(np.unique(y_true))
    if (preds_2d.ndim == 2 and n_pred_classes >= 2
            and n_pred_classes >= n_true_classes
            and n_true_classes >= 2):
        try:
            if n_pred_classes == 2:
                auc = roc_auc_score(y_true, preds_2d[:, 1])
            else:
                auc = roc_auc_score(y_true, preds_2d, multi_class="ovr",
                                    labels=np.arange(n_pred_classes))
            if np.isfinite(auc):
                return float(auc), "auc"
        except ValueError:
            pass  # fall through to logloss

    # Fallback: neg_logloss. Defined whenever per-row loss can be computed,
    # including monochromatic holdouts where AUC is undefined.
    try:
        losses = compute_per_row_loss(y_true, preds, task)
        mean_loss = float(np.mean(losses))
        if np.isfinite(mean_loss):
            return -mean_loss, "neg_logloss"
    except Exception:
        pass

    return float("-inf"), "degenerate"


def compute_per_row_loss(y_true: np.ndarray, preds: np.ndarray, task: str) -> np.ndarray:
    """Per-row loss: cross-entropy (classification) or squared error (regression).

    Returns (n_samples,) array. Higher = worse predictions.
    Importance = ablated_loss - baseline_loss: positive means the feature helped.
    """
    eps = 1e-7
    if task == "regression":
        return (preds.ravel() - y_true.ravel()) ** 2

    y_int = y_true.astype(int)
    if preds.ndim == 2 and preds.shape[1] == 1:
        # Single-column output (e.g. Mitra binary): treat as P(y=1)
        p = preds.ravel()
        p_correct = np.where(y_int == 1, p, 1 - p)
    elif preds.ndim == 2 and preds.shape[1] > y_int.max():
        p_correct = preds[np.arange(len(y_int)), y_int]
    elif preds.ndim == 2:
        # Fewer columns than expected — remap classes to 0..n_cols-1
        classes = np.unique(y_int)
        remap = {c: i for i, c in enumerate(classes)}
        y_remapped = np.array([remap[c] for c in y_int])
        p_correct = preds[np.arange(len(y_remapped)), y_remapped]
    else:
        p = preds.ravel()
        p_correct = np.where(y_int == 1, p, 1 - p)

    p_correct = np.clip(p_correct, eps, 1 - eps)
    return -np.log(p_correct)


# ── Feature metadata ────────────────────────────────────────────────────────


def get_alive_features(model_key: str, labels_path: Path = DEFAULT_CONCEPT_LABELS) -> List[int]:
    """Get sorted list of alive feature indices for a model."""
    with open(labels_path) as f:
        data = json.load(f)
    label_key = MODEL_KEY_TO_LABEL_KEY.get(model_key, model_key)
    features = data["feature_lookup"][label_key]
    return sorted(int(k) for k in features.keys())


def get_feature_labels(model_key: str, labels_path: Path = DEFAULT_CONCEPT_LABELS) -> Dict[int, str]:
    """Get feature_idx -> label mapping for a model."""
    with open(labels_path) as f:
        data = json.load(f)
    label_key = MODEL_KEY_TO_LABEL_KEY.get(model_key, model_key)
    features = data["feature_lookup"][label_key]
    return {int(k): v.get("label", "unknown") for k, v in features.items()}


def get_matryoshka_bands(model_key: str, sae_dir: Path = None) -> Dict[str, int]:
    """Get Matryoshka band boundaries: {band_name: upper_boundary}."""
    if sae_dir is None:
        sae_dir = DEFAULT_SAE_DIR
    ckpt_path = sae_dir / model_key / SAE_FILENAME
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    if hasattr(config, "__dict__"):
        config = config.__dict__
    hidden_dim = config.get("hidden_dim", 0)
    bands = {"S1": hidden_dim // 16, "S2": hidden_dim // 8,
             "S3": hidden_dim // 4, "S4": hidden_dim // 2, "S5": hidden_dim}
    return bands


# ── Tail management ──────────────────────────────────────────────────────────

# Tail classes stay in intervene_sae.py (1000+ lines, 16+ importers).
# Import them for isinstance checks in _inject_query_deltas.
from scripts.intervention.intervene_sae import (  # noqa: E402
    TabPFNTail, TabICLTail, TabICLV2Tail,
    TabDPTTail, MitraTail, HyperFastTail,
    CARTETail, Tabula8BTail,
    build_tail,
)

# Models that must use sequential fallback (no batched K-copy trick)
SEQUENTIAL_MODELS = (HyperFastTail, CARTETail, Tabula8BTail)


# ── Row alignment ───────────────────────────────────────────────────────────


def _cap_context(X_train, y_train, max_context: int, task: str, seed: int = 42):
    """Subsample context if it exceeds max_context.

    Replicates the exact logic from 04_extract_all_layers.py so the tail
    model sees the same context rows that produced the embeddings.

    - DataFrame models (CARTE, Tabula-8B): simple rng.choice (line 261)
    - Numpy models: stratified for classification, simple for regression (line 55-88)
    """
    indices = select_context_indices(
        n_rows=len(X_train),
        y_train=np.asarray(y_train),
        max_context=max_context,
        task=task,
        dataframe_style=hasattr(X_train, "iloc"),
        seed=seed,
    )
    if hasattr(X_train, "iloc"):
        return X_train.iloc[indices].reset_index(drop=True), y_train[indices]
    return X_train[indices], y_train[indices]


def align_test_rows(
    holdout_indices: np.ndarray,
    test_row_indices: np.ndarray,
) -> np.ndarray:
    """Map absolute dataset row indices to positions in X_test.

    Args:
        holdout_indices: splits[ds]["test_indices"], defines X_test ordering
        test_row_indices: absolute indices for this dataset's test embeddings

    Returns:
        positions: (n_test,) array of indices into X_test

    Raises:
        KeyError: if a test_row_index is not in holdout_indices
    """
    abs_to_pos = {int(idx): pos for pos, idx in enumerate(holdout_indices)}
    return np.array([abs_to_pos[int(ri)] for ri in test_row_indices])


def _unpool_dataset(npz_data, dataset: str):
    """Extract one dataset's offset and count from a concatenated NPZ."""
    spd = npz_data["samples_per_dataset"]
    offset = 0
    for ds_name, count in spd:
        ds_name, count = str(ds_name), int(count)
        if ds_name == dataset:
            return offset, count
        offset += count
    return None, None


# Models that need raw DataFrames (not preprocessed numpy cache)
DATAFRAME_MODELS = {"tabula8b", "carte"}


def load_dataset_context(
    model_key: str,
    dataset: str,
    splits: Optional[dict] = None,
    max_context: int = 1024,
    query_source: str = "holdout",
) -> Tuple:
    """Load preprocessed data and resolve row alignment for one dataset.

    For most models, loads from the preprocessing cache (numpy arrays).
    For CARTE and Tabula-8B, loads raw DataFrames from the TabArena cache.

    Returns:
        X_train, y_train, X_query, y_query, row_indices, task
        (X_train/X_query are DataFrames for CARTE/Tabula-8B, numpy otherwise)
    """
    if splits is None:
        splits = json.loads(SPLITS_PATH.read_text())

    split_info = splits[dataset]
    task = split_info["task_type"]
    train_idx = np.array(split_info["train_indices"])
    holdout_indices = np.array(split_info["test_indices"])

    if query_source not in {"holdout", "train_noncontext", "train_all", "all_cached"}:
        raise ValueError(f"query_source={query_source!r} not in ['holdout', 'train_noncontext', 'train_all', 'all_cached']")

    row_indices = None
    if query_source == "holdout":
        test_npz = sorted(SAE_DATA_DIR.glob(f"{model_key}_taskaware_sae_test.npz"))
        if not test_npz:
            test_npz = sorted(SAE_DATA_DIR.glob(f"{model_key}_*_sae_test.npz"))
        if not test_npz:
            raise FileNotFoundError(f"No test embeddings for {model_key} in {SAE_DATA_DIR}")
        npz_data = np.load(test_npz[0], allow_pickle=True)

        offset, count = _unpool_dataset(npz_data, dataset)
        if offset is None:
            raise ValueError(f"Dataset {dataset} not in test embeddings")
        row_indices = npz_data["row_indices"][offset:offset + count]

    if model_key in DATAFRAME_MODELS:
        # DataFrame models: load raw data, split by absolute indices
        from data.extended_loader import _load_tabarena_cached_v2

        cached = _load_tabarena_cached_v2(dataset)
        if cached is None:
            raise FileNotFoundError(
                f"No raw TabArena cache for {dataset}. "
                f"Run load_tabarena_dataset('{dataset}') first to populate cache."
            )
        X_df, y = cached

        X_train_full = X_df.iloc[train_idx].reset_index(drop=True)
        y_train_full = y[train_idx]
        if query_source == "holdout":
            X_train, y_train = _cap_context(X_train_full, y_train_full, max_context, task)
            X_query = X_df.iloc[row_indices].reset_index(drop=True)
            y_query = y[row_indices]
        else:
            ctx_local = select_context_indices(
                n_rows=len(X_train_full),
                y_train=np.asarray(y_train_full),
                max_context=max_context,
                task=task,
                dataframe_style=True,
            )
            X_train = X_train_full.iloc[ctx_local].reset_index(drop=True)
            y_train = y_train_full[ctx_local]
            if query_source == "train_noncontext":
                query_local = np.setdiff1d(np.arange(len(X_train_full)), ctx_local)
                X_query = X_train_full.iloc[query_local].reset_index(drop=True)
                y_query = y_train_full[query_local]
                row_indices = train_idx[query_local]
            elif query_source == "train_all":
                query_local = np.arange(len(X_train_full))
                X_query = X_train_full.iloc[query_local].reset_index(drop=True)
                y_query = y_train_full[query_local]
                row_indices = train_idx[query_local]
            else:
                query_row_indices = np.concatenate([train_idx, holdout_indices])
                X_query = X_df.iloc[query_row_indices].reset_index(drop=True)
                y_query = y[query_row_indices]
                row_indices = query_row_indices
    else:
        # Standard path: load from preprocessing cache
        from data.preprocessing import load_preprocessed, CACHE_DIR

        data = load_preprocessed(model_key, dataset, CACHE_DIR)
        if query_source == "holdout":
            positions = align_test_rows(holdout_indices, row_indices)
            X_train = data.X_train
            y_train = data.y_train
            X_train, y_train = _cap_context(X_train, y_train, max_context, task)
            X_query = data.X_test[positions]
            y_query = data.y_test[positions]
        else:
            X_train_full = data.X_train
            y_train_full = data.y_train
            ctx_local = select_context_indices(
                n_rows=len(X_train_full),
                y_train=np.asarray(y_train_full),
                max_context=max_context,
                task=task,
                dataframe_style=False,
            )
            X_train = X_train_full[ctx_local]
            y_train = y_train_full[ctx_local]
            if query_source == "train_noncontext":
                query_local = np.setdiff1d(np.arange(len(X_train_full)), ctx_local)
                X_query = X_train_full[query_local]
                y_query = y_train_full[query_local]
                row_indices = train_idx[query_local]
            elif query_source == "train_all":
                query_local = np.arange(len(X_train_full))
                X_query = X_train_full[query_local]
                y_query = y_train_full[query_local]
                row_indices = train_idx[query_local]
            else:
                X_query = np.concatenate([data.X_train, data.X_test], axis=0)
                y_query = np.concatenate([data.y_train, data.y_test], axis=0)
                row_indices = np.concatenate([train_idx, holdout_indices])

    return X_train, y_train, X_query, y_query, row_indices, task


def load_cat_indices(model_key: str, dataset: str) -> list:
    """Load categorical feature indices for models that need them (HyperFast)."""
    if model_key != "hyperfast":
        return []
    from data.preprocessing import load_preprocessed, CACHE_DIR
    try:
        data = load_preprocessed(model_key, dataset, CACHE_DIR)
        return data.cat_indices
    except Exception:
        return []


def load_test_embeddings(model_key: str) -> Dict[str, np.ndarray]:
    """Load per-dataset test embeddings from the canonical taskaware NPZ.

    Returns:
        Dict mapping dataset name -> (n_rows, emb_dim) normalized embeddings.
    """
    candidates = sorted(SAE_DATA_DIR.glob(f"{model_key}_taskaware_sae_test.npz"))
    if not candidates:
        candidates = sorted(SAE_DATA_DIR.glob(f"{model_key}_*_sae_test.npz"))
    if not candidates:
        raise FileNotFoundError(f"No test embeddings for {model_key} in {SAE_DATA_DIR}")

    data = np.load(candidates[0], allow_pickle=True)
    embeddings = data["embeddings"]
    spd = data["samples_per_dataset"]

    result = {}
    offset = 0
    for ds_name, count in spd:
        ds_name, count = str(ds_name), int(count)
        result[ds_name] = embeddings[offset:offset + count]
        offset += count
    return result


# ── Delta computation ────────────────────────────────────────────────────────


def compute_feature_deltas(
    sae: torch.nn.Module,
    h_row: torch.Tensor,
    feature_indices: List[int],
    data_std: torch.Tensor,
) -> torch.Tensor:
    """Compute per-feature ablation deltas for one row.

    For each feature, zeros it in SAE latent space, decodes, computes delta
    in raw embedding space (denormalized with data_std).

    Args:
        sae: Trained SAE in eval mode
        h_row: (hidden_dim,) SAE activations for this row
        feature_indices: which features to ablate (the firing features)
        data_std: (emb_dim,) per-dataset std for denormalization

    Returns:
        deltas: (K, emb_dim) tensor in raw embedding space
    """
    K = len(feature_indices)
    with torch.no_grad():
        recon_full = sae.decode(h_row.unsqueeze(0))  # (1, emb_dim)

        h_batch = h_row.unsqueeze(0).expand(K, -1).clone()  # (K, hidden_dim)
        for k, fi in enumerate(feature_indices):
            h_batch[k, fi] = 0.0

        recon_ablated = sae.decode(h_batch)  # (K, emb_dim)
        delta_norm = recon_ablated - recon_full  # (K, emb_dim)
        delta_raw = delta_norm * data_std.unsqueeze(0)

    return delta_raw


def compute_feature_reconstructions(
    sae: torch.nn.Module,
    h_row: torch.Tensor,
    feature_indices: List[int],
    data_mean: torch.Tensor,
    data_std: torch.Tensor,
) -> torch.Tensor:
    """Compute full SAE reconstructions with each feature ablated.

    For models (like Mitra) where we need to REPLACE the activation rather
    than add a delta — the reconstruction IS the intervention.

    Args:
        sae: Trained SAE in eval mode
        h_row: (hidden_dim,) SAE activations for this row (already encoded)
        feature_indices: which features to ablate
        data_mean: (emb_dim,) per-dataset mean for denormalization
        data_std: (emb_dim,) per-dataset std for denormalization

    Returns:
        recons: (K, emb_dim) reconstructed activations in raw embedding space
    """
    K = len(feature_indices)
    with torch.no_grad():
        h_batch = h_row.unsqueeze(0).expand(K, -1).clone()
        for k, fi in enumerate(feature_indices):
            h_batch[k, fi] = 0.0
        recon_norm = sae.decode(h_batch)  # (K, emb_dim) in normalized space
        recon_raw = recon_norm * data_std.unsqueeze(0) + data_mean.unsqueeze(0)
    return recon_raw


# ── Batched ablation ─────────────────────────────────────────────────────────


def batched_intervention(
    tail,
    X_row: np.ndarray,
    deltas: torch.Tensor,
    max_K: int = 512,
    inject_context: bool = False,
) -> np.ndarray:
    """Batched intervention: recapture with K query copies, inject deltas, predict.

    Creates K copies of X_row as the query batch, recaptures hidden state
    (1 full forward, no re-fit), injects K different deltas, runs 1 tail pass
    → K predictions.

    Args:
        tail: fitted tail model with recapture() method
        X_row: (1, n_features) single query row
        deltas: (K, emb_dim) per-feature deltas in raw embedding space
        max_K: chunk size for VRAM safety
        inject_context: if True, inject delta into context+query (transfer).
            if False, inject into query positions only (ablation).

    Returns:
        preds: (K, ...) predictions, one per intervention
    """
    K = len(deltas)
    if K == 0:
        return np.array([])

    all_preds = []
    for chunk_start in range(0, K, max_K):
        chunk_deltas = deltas[chunk_start:min(chunk_start + max_K, K)]
        chunk_K = len(chunk_deltas)

        X_batch = np.tile(X_row, (chunk_K, 1))

        if isinstance(tail, MitraTail):
            # MitraTail: _mitra_patched_predict does its own full forward pass
            # with delta injection, so recapture (another full forward) is
            # redundant.  Just update X_query so the patched forward sees the
            # right query batch.
            tail.X_query = X_batch
            tail.n_query = chunk_K
            preds = _mitra_patched_predict(tail, chunk_deltas,
                                           inject_context=inject_context)
        else:
            tail.recapture(X_batch)
            state = tail.hidden_state.clone()
            if inject_context:
                _inject_full_deltas(tail, state, chunk_deltas)
            else:
                _inject_query_deltas(tail, state, chunk_deltas)
            preds = tail._predict_with_modified_state(state)

        all_preds.append(preds)

    return np.concatenate(all_preds, axis=0) if len(all_preds) > 1 else all_preds[0]


# Backward compat alias
batched_ablation = batched_intervention


def _mitra_patched_predict(tail, deltas: torch.Tensor,
                           inject_context: bool = False) -> np.ndarray:
    """Mitra-specific: call tab2d directly with checkpoint-free forward.

    predict_proba() goes through trainer.predict() which uses
    torch.utils.checkpoint.checkpoint(layer, ...) — this discards any
    modifications to layer.forward. We must:
    1. Build batch tensors via trainer's DatasetFinetune
    2. Monkey-patch tab2d.forward to skip checkpoint
    3. Call tab2d() directly
    4. ADD delta to y-token at extraction layer (not replace — avoids SAE recon error)
    5. Convert logits → predictions
    """
    import types
    import einops
    from autogluon.tabular.models.mitra._internal.data.dataset_finetune import DatasetFinetune

    trainer = tail.clf.trainers[0]
    tab2d = trainer.model
    tab2d.eval()

    # Build batch tensors (same as trainer.predict)
    x_s_raw = trainer.preprocessor.transform_X(tail.X_context)
    x_q_raw = trainer.preprocessor.transform_X(tail.X_query)
    y_s_raw = trainer.preprocessor.transform_y(tail.y_context)

    trainer.rng.set_state(tail.rng_state)
    ds = DatasetFinetune(
        trainer.cfg,
        x_support=x_s_raw, y_support=y_s_raw, x_query=x_q_raw, y_query=None,
        max_samples_support=trainer.cfg.hyperparams['max_samples_support'],
        max_samples_query=trainer.cfg.hyperparams['max_samples_query'],
        rng=trainer.rng,
    )
    batch = next(iter(trainer.make_loader(ds, training=False)))
    device = tail.device
    x_s = batch['x_support'].float().to(device)
    y_s = batch['y_support'].to(device)
    x_q = batch['x_query'].float().to(device)
    pf = batch['padding_features'].to(device)
    pos = batch['padding_obs_support'].to(device)
    poq = batch['padding_obs_query'].to(device)

    # Monkey-patch forward to skip checkpoint AND replace y-token at layer L
    extraction_layer = tail.extraction_layer
    original_forward = tab2d.forward

    def forward_no_ckpt_patched(self, x_support, y_support, x_query,
                                 padding_features, padding_obs_support, padding_obs_query__):
        x_query__ = x_query
        batch_size = x_support.shape[0]
        n_obs_query__ = x_query__.shape[1]

        x_support, x_query__ = self.x_quantile(x_support, x_query__, padding_obs_support, padding_features)
        x_support = self.x_embedding(x_support)
        x_query__ = self.x_embedding(x_query__)
        y_support, y_query__ = self.y_embedding(y_support, padding_obs_support, n_obs_query__)

        support, pack_support = einops.pack((y_support, x_support), 'b s * d')
        query__, pack_query__ = einops.pack((y_query__, x_query__), 'b s * d')

        padding_features_y = torch.zeros((batch_size, 1), device=padding_features.device, dtype=torch.bool)
        padding_features, _ = einops.pack((padding_features_y, padding_features), 'b *')

        # Direct layer calls — no checkpoint
        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            support, query__ = layer(support, query__, None, None,
                                     batch_size, padding_obs_support, padding_obs_query__, padding_features)
            if i == extraction_layer and query__.ndim == 4:
                # ADD delta to y-token (position 0) — not replace
                query__ = query__.clone()
                query__[0, :, 0, :] += deltas
                if inject_context:
                    support = support.clone()
                    support[0, :, 0, :] += deltas[:support.shape[1]]

        query__ = self.final_layer_norm(query__)
        # If extraction_layer == n_layers, patch after final_layer_norm
        if extraction_layer >= n_layers and query__.ndim == 4:
            query__ = query__.clone()
            query__[0, :, 0, :] += deltas
            if inject_context:
                support = support.clone()
                support[0, :, 0, :] += deltas[:support.shape[1]]
        query__ = self.final_layer(query__)

        query__, _ = einops.unpack(query__, pack_query__, 'b s * c')
        y_query__ = query__[:, :, 0, :]
        return y_query__

    tab2d.forward = types.MethodType(forward_no_ckpt_patched, tab2d)
    try:
        with torch.no_grad():
            logits = tab2d(x_s, y_s, x_q, pf, pos, poq)
    finally:
        tab2d.forward = original_forward

    # Convert logits → predictions
    if tail.task == "regression":
        # Regression: raw logits, single output dim
        raw = logits[0, :, 0].float().cpu().numpy()
        preds = trainer.preprocessor.inverse_transform_y(raw)
    else:
        # Classification: softmax, truncate to actual class count
        n_classes = len(np.unique(tail.y_context))
        probs = torch.softmax(logits[0, :, :n_classes], dim=-1).float().cpu().numpy()
        preds = trainer.preprocessor.inverse_transform_y(probs)
    return np.asarray(preds)


def _inject_query_deltas(tail, state: torch.Tensor, deltas: torch.Tensor):
    """Inject per-query deltas into cached hidden state. Zero context delta."""
    K = len(deltas)

    if isinstance(tail, TabPFNTail):
        ctx = tail.single_eval_pos
        for k in range(K):
            state[0, ctx + k, :, :] += deltas[k].unsqueeze(0)

    elif isinstance(tail, (TabICLTail, TabICLV2Tail)):
        ctx = tail.train_size
        for k in range(K):
            state[:, ctx + k, :] += deltas[k].unsqueeze(0)

    elif isinstance(tail, TabDPTTail):
        ctx = tail.n_ctx
        for k in range(K):
            if state.ndim == 3:
                state[ctx + k] += deltas[k].unsqueeze(0)
            else:
                state[ctx + k] += deltas[k]

    elif isinstance(tail, MitraTail):
        # Mitra handled in batched_ablation() directly — not via state injection
        raise NotImplementedError("Mitra: handled in batched_ablation()")

    elif isinstance(tail, (HyperFastTail, CARTETail, Tabula8BTail)):
        raise NotImplementedError(
            f"{type(tail).__name__}: use batched_intervention_sequential() instead"
        )

    else:
        raise TypeError(f"Unknown tail type: {type(tail)}")


def _inject_full_deltas(tail, state: torch.Tensor, deltas: torch.Tensor):
    """Inject deltas into cached hidden state at ALL positions (context + query).

    Used for transfer: the delta must affect both context and query so that
    attention-based models propagate the transferred concept through the full
    sequence. Each of K deltas is broadcast across all sequence positions.
    """
    K = len(deltas)

    if isinstance(tail, TabPFNTail):
        # state: (1, seq, K, emb) — seq = context + query batch
        seq_len = state.shape[1]
        for k in range(K):
            state[0, :seq_len, k, :] += deltas[k].unsqueeze(0)

    elif isinstance(tail, (TabICLTail, TabICLV2Tail)):
        # state: (1, seq, emb) — seq = context + query batch
        seq_len = state.shape[1]
        for k in range(K):
            state[:, :seq_len, :] += deltas[k].unsqueeze(0).unsqueeze(0)

    elif isinstance(tail, TabDPTTail):
        # state: (seq, emb) or (seq, 1, emb)
        seq_len = state.shape[0]
        for k in range(K):
            if state.ndim == 3:
                state[:seq_len] += deltas[k].unsqueeze(0).unsqueeze(1)
            else:
                state[:seq_len] += deltas[k].unsqueeze(0)

    elif isinstance(tail, MitraTail):
        raise NotImplementedError("Mitra: handled in batched_intervention() directly")

    elif isinstance(tail, (HyperFastTail, CARTETail, Tabula8BTail)):
        raise NotImplementedError(
            f"{type(tail).__name__}: use batched_intervention_sequential() instead"
        )

    else:
        raise TypeError(f"Unknown tail type: {type(tail)}")


def batched_intervention_sequential(
    tail,
    X_row: np.ndarray,
    deltas: torch.Tensor,
    query_idx: int = 0,
) -> np.ndarray:
    """Fallback for models without batched K-copy support.

    For CARTETail: uses predict_row_batched() — K copies of one graph, one
    forward pass. For other sequential models: K sequential predict_row() calls.

    Args:
        tail: fitted tail model
        X_row: (1, n_features) single query row (unused if tail already has it)
        deltas: (K, emb_dim) per-feature deltas
        query_idx: index of this row in the tail's query set

    Returns:
        preds: (K, ...) predictions, one per ablation
    """
    K = len(deltas)
    if K == 0:
        return np.array([])

    # CARTETail: K-copy batched forward pass (K copies of one graph, one call)
    if hasattr(tail, "predict_row_batched"):
        return tail.predict_row_batched(query_idx, deltas)

    # Recapture if available (Mitra/HyperFast), otherwise use existing state
    if hasattr(tail, "recapture"):
        tail.recapture(X_row)
        query_idx = 0

    preds_list = []
    for k in range(K):
        preds = tail.predict_row(query_idx, deltas[k])
        preds_list.append(preds[query_idx:query_idx + 1])

    return np.concatenate(preds_list, axis=0)


# Backward compat alias
batched_ablation_sequential = batched_intervention_sequential


def pack_step_records(steps_by_row, pred_shape, min_steps=0):
    """Pad per-row records of accepted search steps into fixed-width arrays.

    steps_by_row[r] lists, in order, every step the search accepted on row r as
    (prediction after the step, [(feature index, sign), ...]). A step adds one
    to three features. Nothing is dropped: the arrays are as wide as the
    longest row needs.

    Returns a dict of arrays, with S = max(longest row, min_steps) steps and
    W = the largest number of features accepted on any row (at least 1):
      step_preds         (n, S, *pred_shape) float32, NaN where unused
      step_features      (n, S, 3) int32, -1 where unused
      step_signs         (n, S, 3) int8, 0 where unused
      step_sizes         (n, S) int8, number of features added at the step
      selected_features  (n, W) int32, all accepted features in order, -1 pad
      selected_signs     (n, W) int8, 0 pad
    """
    n = len(steps_by_row)
    n_steps = max([min_steps] + [len(steps) for steps in steps_by_row])
    width = max([1] + [sum(len(feats) for _, feats in steps) for steps in steps_by_row])
    step_preds = np.full((n, n_steps) + tuple(pred_shape), np.nan, dtype=np.float32)
    step_features = np.full((n, n_steps, 3), -1, dtype=np.int32)
    step_signs = np.zeros((n, n_steps, 3), dtype=np.int8)
    step_sizes = np.zeros((n, n_steps), dtype=np.int8)
    selected_features = np.full((n, width), -1, dtype=np.int32)
    selected_signs = np.zeros((n, width), dtype=np.int8)
    for r, steps in enumerate(steps_by_row):
        k = 0
        for s, (pred, feats) in enumerate(steps):
            step_preds[r, s] = pred
            step_sizes[r, s] = len(feats)
            for i, (feature, sign) in enumerate(feats):
                step_features[r, s, i] = feature
                step_signs[r, s, i] = sign
                selected_features[r, k] = feature
                selected_signs[r, k] = sign
                k += 1
    return {
        "step_preds": step_preds, "step_features": step_features,
        "step_signs": step_signs, "step_sizes": step_sizes,
        "selected_features": selected_features, "selected_signs": selected_signs,
    }
