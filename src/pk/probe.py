"""Real-person probe data, class-mean subspaces, and a trainable subspace intervention (DAS-style)."""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from pk.common import (
    DEVICE,
    DTYPE,
    LM,
    _hs,
    _pad_batch,
    batched,
    run,
    subject_last_index,
)


def capture(lm: LM, inputs, layer, bs=64):
    """inputs: list of (ids, pos). Returns [n, d] float32 CPU hidden states after block `layer`."""
    out = []
    for _, b in batched(inputs, bs):
        _, cap = run(lm, [x[0] for x in b], [x[1] for x in b], capture_layers=[layer])
        out.append(cap[layer])
    return torch.cat(out)


def real_people(rec: LM, rows, rel_id, classes, cand, layer, bs=64):
    """Real people of one CounterFact relation, answer in `classes`, answered correctly by `rec`
    (candidate-restricted). Returns names, labels, name-only keys at `layer`."""
    cand_rows = [
        i
        for i, r in enumerate(rows)
        if r["relation_id"] == rel_id and r["target_true"].strip() in classes
    ]
    seen, keep = set(), []
    for _, b in batched(cand_rows, bs):
        enc = [
            subject_last_index(rec, rows[i]["prompt"], rows[i]["subject"]) for i in b
        ]
        logits, _ = run(rec, [e[0] for e in enc])
        for j, i in enumerate(b):
            s = rows[i]["subject"].strip()
            if (
                classes[logits[j, cand].argmax().item()]
                == rows[i]["target_true"].strip()
                and s not in seen
            ):
                seen.add(s)
                keep.append((s, classes.index(rows[i]["target_true"].strip())))
    keep = [(s, y) for s, y in keep if subject_last_index(rec, s, s)[1] > 0]  # skip attention-sink position
    names = [s for s, _ in keep]
    X = capture(rec, [subject_last_index(rec, s, s) for s in names], layer, bs)
    return names, np.array([y for _, y in keep]), X


def class_mean_subspace(X, y, K):
    mu = X.mean(0)
    M = torch.stack(
        [X[torch.tensor(y == c)].mean(0) - mu for c in range(K) if (y == c).sum() > 0]
    )
    U, S, _ = torch.linalg.svd(M.T.double(), full_matrices=False)
    r = min(int((S > 1e-6 * S[0]).sum()), M.shape[0] - 1)
    return U[:, :r].float()


def name_split(name: str, frac_train=0.7) -> str:
    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
    return "train" if h < frac_train * 100 else "test"


class Subspace(torch.nn.Module):
    """k orthonormal directions in R^d (columns of S), kept orthonormal by a QR retraction on CPU."""

    def __init__(self, d, k, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W = torch.nn.Parameter(torch.randn(d, k, generator=g) / d**0.5)

    def S(self):
        Q, R = torch.linalg.qr(self.W)
        return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)  # fixed sign convention


def forward_copy_in(lm: LM, ids_list, pos_list, layer, sources, S):
    """Differentiable forward: at (row, pos) after block `layer`, replace the host state h with
    h + S S^T (source - h). Returns last-position logits [B, V] (float32, on DEVICE)."""
    ids, mask, shifts = _pad_batch(lm, ids_list)
    rows = torch.arange(len(ids_list), device=DEVICE)
    pos = torch.tensor([p + s for p, s in zip(pos_list, shifts)], device=DEVICE)
    S_dev = S.to(DEVICE)
    src = sources.to(DEVICE)

    def hook(_m, _i, out):
        h = _hs(out)
        hp = h[rows, pos].float()
        new = hp + ((src - hp) @ S_dev) @ S_dev.T
        h2 = h.clone()
        h2[rows, pos] = new.to(DTYPE)
        return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

    handle = lm.layers[layer].register_forward_hook(hook)
    try:
        logits = lm.model(input_ids=ids, attention_mask=mask).logits[:, -1].float()
    finally:
        handle.remove()
    return logits
