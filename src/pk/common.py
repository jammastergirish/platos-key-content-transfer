"""Shared helpers: load models, find the last subject token, capture and patch hidden states.

Convention: "layer l" means the residual stream *after* decoder block l (0-indexed),
i.e. `output_hidden_states[l + 1]` in HuggingFace terms.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
DTYPE = torch.bfloat16


@dataclass
class LM:
    name: str
    model: torch.nn.Module
    tok: object

    @property
    def layers(self):
        return self.model.model.layers

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    @property
    def d(self) -> int:
        return self.model.config.hidden_size


def load(name: str, dtype=DTYPE, device=DEVICE) -> LM:
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = (
        {"attn_implementation": "eager"} if "gemma" in name.lower() else {}
    )  # Gemma-2 soft-capping
    model = (
        AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw).to(device).eval()
    )
    return LM(name, model, tok)


def first_token_id(lm: LM, target: str) -> int:
    """Token id of the first token of the target (targets carry a leading space)."""
    return lm.tok(target, add_special_tokens=False)["input_ids"][0]


def subject_last_index(lm: LM, prompt: str, subject: str) -> tuple[list[int], int]:
    """Token ids of `prompt` and the index of the last token that overlaps the subject."""
    subject = subject.strip()
    start = prompt.find(subject)
    if start < 0:
        raise ValueError(f"subject {subject!r} not in prompt {prompt!r}")
    end = start + len(subject)
    enc = lm.tok(prompt, return_offsets_mapping=True)
    idx = None
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b > a and a < end:
            idx = i
    return enc["input_ids"], idx


def _pad_batch(lm: LM, id_lists: list[list[int]]):
    """Left-pad token id lists; return input_ids, attention_mask and the pad shift per row."""
    L = max(len(x) for x in id_lists)
    pad = lm.tok.pad_token_id
    ids = torch.full((len(id_lists), L), pad, dtype=torch.long)
    mask = torch.zeros((len(id_lists), L), dtype=torch.long)
    shifts = []
    for r, x in enumerate(id_lists):
        s = L - len(x)
        ids[r, s:] = torch.tensor(x)
        mask[r, s:] = 1
        shifts.append(s)
    return ids.to(DEVICE), mask.to(DEVICE), shifts


def _hs(out):
    return out[0] if isinstance(out, tuple) else out


@contextlib.contextmanager
def patch_hook(
    lm: LM, layer: int, rows: list[int], positions: list[int], vectors: torch.Tensor
):
    """Overwrite the residual stream after block `layer` at (row, position) with `vectors`."""
    vec = vectors.to(DEVICE, DTYPE)
    r = torch.tensor(rows, device=DEVICE)
    p = torch.tensor(positions, device=DEVICE)

    def hook(_m, _i, out):
        h = _hs(out)
        h[r, p] = vec
        return out

    handle = lm.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def run(
    lm: LM,
    id_lists: list[list[int]],
    positions: list[int] | None = None,
    capture_layers: list[int] | None = None,
    patch_layer: int | None = None,
    patch_vectors: torch.Tensor | None = None,
):
    """One batched forward.

    Returns (last-position logits [B, V] float32 on CPU,
             captured hidden states {layer: [B, d] float32 CPU} at `positions`).
    `positions` index into the *unpadded* id lists.
    """
    ids, mask, shifts = _pad_batch(lm, id_lists)
    pos = [p + s for p, s in zip(positions, shifts)] if positions is not None else None
    captured: dict[int, torch.Tensor] = {}
    handles = []
    if capture_layers:
        rows = torch.arange(len(id_lists), device=DEVICE)
        ptens = torch.tensor(pos, device=DEVICE)
        for l in capture_layers:

            def mk(l):
                def hook(_m, _i, out):
                    captured[l] = _hs(out)[rows, ptens].float().cpu()

                return hook

            handles.append(lm.layers[l].register_forward_hook(mk(l)))
    ctx = contextlib.nullcontext()
    if patch_layer is not None:
        ctx = patch_hook(
            lm, patch_layer, list(range(len(id_lists))), pos, patch_vectors
        )
    try:
        with ctx:
            logits = (
                lm.model(input_ids=ids, attention_mask=mask).logits[:, -1].float().cpu()
            )
    finally:
        for h in handles:
            h.remove()
    return logits, captured


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield i, xs[i : i + n]
