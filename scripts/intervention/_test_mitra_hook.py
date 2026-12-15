"""One-off test: verify Mitra hooks work with checkpoint-free forward."""
import sys
import types

import einops
import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier
from autogluon.tabular.models.mitra._internal.data.dataset_finetune import DatasetFinetune

rng = np.random.RandomState(42)
X = rng.randn(100, 5).astype(np.float32)
y = (rng.rand(100) > 0.5).astype(int).astype(np.int64)

clf = MitraClassifier(device="cuda", n_estimators=1, fine_tune=False)
clf.fit(X[:80], y[:80])
trainer = clf.trainers[0]
tab2d = trainer.model.float()
tab2d.eval()


def forward_no_ckpt(self, x_support, y_support, x_query,
                     padding_features, padding_obs_support, padding_obs_query__):
    """Tab2D.forward without checkpoint() — hooks work correctly."""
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

    # Direct layer calls — NO checkpoint()
    for layer in self.layers:
        support, query__ = layer(support, query__, None, None,
                                 batch_size, padding_obs_support, padding_obs_query__, padding_features)

    query__ = self.final_layer_norm(query__)
    query__ = self.final_layer(query__)

    query__, _ = einops.unpack(query__, pack_query__, 'b s * c')
    y_query__ = query__[:, :, 0, :]
    return y_query__


tab2d.forward = types.MethodType(forward_no_ckpt, tab2d)

# Build batch tensors
x_s_raw = trainer.preprocessor.transform_X(X[:80])
x_q_raw = trainer.preprocessor.transform_X(X[80:85])
y_s_raw = trainer.preprocessor.transform_y(y[:80])

ds = DatasetFinetune(
    trainer.cfg, x_support=x_s_raw, y_support=y_s_raw, x_query=x_q_raw, y_query=None,
    max_samples_support=trainer.cfg.hyperparams['max_samples_support'],
    max_samples_query=trainer.cfg.hyperparams['max_samples_query'],
    rng=trainer.rng,
)
batch = next(iter(trainer.make_loader(ds, training=False)))
x_s = batch['x_support'].float().to('cuda')
y_s = batch['y_support'].to('cuda')
x_q = batch['x_query'].float().to('cuda')
pf = batch['padding_features'].to('cuda')
pos = batch['padding_obs_support'].to('cuda')
poq = batch['padding_obs_query'].to('cuda')

# Baseline
with torch.no_grad():
    y_base = tab2d(x_s, y_s, x_q, pf, pos, poq)

# Test -1: Diagnostic — inject AFTER final_layer_norm (no more LayerNorm downstream)
print("=== Diagnostic: post-final_layer_norm injection ===")
original_final_norm_fn = tab2d.final_layer_norm

class HookedFinalNorm(torch.nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm
        self.delta = None
    def forward(self, x):
        out = self.norm(x)
        if self.delta is not None:
            if out.ndim == 4:
                out = out.clone()
                out[:, :, 0, :] += self.delta  # y-token only
            else:
                out = out + self.delta
        return out

hooked_norm = HookedFinalNorm(original_final_norm_fn).to(x_s.device)
tab2d.final_layer_norm = hooked_norm

hooked_norm.delta = 10.0
with torch.no_grad():
    y_post_norm = tab2d(x_s, y_s, x_q, pf, pos, poq)
hooked_norm.delta = None
tab2d.final_layer_norm = original_final_norm_fn

logit_diff = (y_base - y_post_norm).abs().max().item()
prob_diff = (torch.softmax(y_base[0], dim=-1) - torch.softmax(y_post_norm[0], dim=-1)).abs().max().item()
print(f"  post-final-LN: logit_diff={logit_diff:.4f}, prob_diff={prob_diff:.6f}")

# Test -0.5: Activation patching — REPLACE y-token instead of adding
print("\n=== Activation patching: replace y-token at L11 output ===")
layer11 = tab2d.layers[11]
original_layer11_forward = layer11.forward

def patched_layer11_replace(*args, **kwargs):
    sup, qry = original_layer11_forward(*args, **kwargs)
    if qry.ndim == 4:
        qry = qry.clone()
        # Replace y-token with zeros (extreme ablation)
        qry[:, :, 0, :] = 0.0
    return sup, qry

layer11.forward = patched_layer11_replace
with torch.no_grad():
    y_replaced = tab2d(x_s, y_s, x_q, pf, pos, poq)
layer11.forward = original_layer11_forward

logit_diff = (y_base - y_replaced).abs().max().item()
prob_diff = (torch.softmax(y_base[0], dim=-1) - torch.softmax(y_replaced[0], dim=-1)).abs().max().item()
print(f"  y-token zeroed: logit_diff={logit_diff:.4f}, prob_diff={prob_diff:.6f}")

# Test 0: Verify hook propagation by directly modifying tensors in the loop
print("=== Direct forward manipulation (no hooks) ===")

# Save original layer 10 forward
layer10 = tab2d.layers[10]
original_layer10_forward = layer10.forward

def patched_layer10_forward(*args, **kwargs):
    sup, qry = original_layer10_forward(*args, **kwargs)
    qry = qry.clone()
    qry[:, :, 0, :] += 10.0  # modify y-token
    return sup, qry

layer10.forward = patched_layer10_forward
with torch.no_grad():
    y_patched = tab2d(x_s, y_s, x_q, pf, pos, poq)
layer10.forward = original_layer10_forward

logit_diff = (y_base - y_patched).abs().max().item()
probs_base = torch.softmax(y_base[0], dim=-1)[:3, :2].cpu().numpy()
probs_patched = torch.softmax(y_patched[0], dim=-1)[:3, :2].cpu().numpy()
prob_diff = np.abs(probs_base - probs_patched).max()
print(f"  L10 patched forward: logit_diff={logit_diff:.6f}, prob_diff={prob_diff:.6f}")

# Test 1: broadcast delta across all feature positions (current broken approach)
print("=== Broadcast delta (all positions) ===")
for L in [5, 10, 11]:
    def make_hook_broadcast(delta_val):
        def modify_hook(module, input, output):
            sup, qry = output
            return (sup, qry + delta_val)
        return modify_hook

    handle = tab2d.layers[L].register_forward_hook(make_hook_broadcast(10.0))
    with torch.no_grad():
        y_mod = tab2d(x_s, y_s, x_q, pf, pos, poq)
    handle.remove()

    logit_diff = (y_base - y_mod).abs().max().item()
    print(f"  L{L:2d}: logit_diff={logit_diff:.6f}")

# Test 2: delta at y-token only (position 0 in features+1 dim)
# qry shape is (batch, n_obs, features+1, dim) in 4D path
print("\n=== Y-token only delta (position 0) ===")
for L in [5, 10, 11]:
    def make_hook_ytoken(delta_val):
        def modify_hook(module, input, output):
            sup, qry = output
            if qry.ndim == 4:
                qry = qry.clone()
                qry[:, :, 0, :] += delta_val  # y-token only
                return (sup, qry)
            else:
                return (sup, qry + delta_val)
        return modify_hook

    handle = tab2d.layers[L].register_forward_hook(make_hook_ytoken(10.0))
    with torch.no_grad():
        y_mod = tab2d(x_s, y_s, x_q, pf, pos, poq)
    handle.remove()

    logit_diff = (y_base - y_mod).abs().max().item()
    probs_base = torch.softmax(y_base[0], dim=-1)[:3, :2].cpu().numpy()
    probs_mod = torch.softmax(y_mod[0], dim=-1)[:3, :2].cpu().numpy()
    prob_diff = np.abs(probs_base - probs_mod).max()
    print(f"  L{L:2d}: logit_diff={logit_diff:.6f}, prob_diff={prob_diff:.6f}")
