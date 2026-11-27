"""Run a model on every CounterFact prompt, record whether it recalls the fact
(greedy first token == first token of the true target), and save the key
(hidden state at the last subject token) at every layer for recalled facts.

uv run scripts/01_recall_and_keys.py --model Qwen/Qwen2.5-1.5B --out data/keys_qwen15.pt
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from pk.common import batched, first_token_id, load, run, subject_last_index

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

ds = load_dataset("NeelNanda/counterfact-tracing", split="train")
rows = list(ds)[: args.limit] if args.limit else list(ds)
lm = load(args.model)
layers = list(range(lm.n_layers))

items = []
for i, r in enumerate(rows):
    try:
        ids, pos = subject_last_index(lm, r["prompt"], r["subject"])
    except ValueError:
        continue
    items.append((i, ids, pos, first_token_id(lm, r["target_true"])))

recalled = torch.zeros(len(rows), dtype=torch.bool)
keys = {}
kpos = {}
# sort by length so batches pad little
items.sort(key=lambda x: len(x[1]))
for _, batch in tqdm(list(batched(items, args.bs)), desc=args.model):
    logits, cap = run(
        lm, [b[1] for b in batch], [b[2] for b in batch], capture_layers=layers
    )
    pred = logits.argmax(-1)
    for j, (i, _, p, tgt) in enumerate(batch):
        if pred[j].item() == tgt:
            recalled[i] = True
            keys[i] = torch.stack([cap[l][j] for l in layers]).half()  # [L, d]
            kpos[i] = p

idx = sorted(keys)
out = {
    "model": args.model,
    "recalled": recalled,
    "idx": torch.tensor(idx),
    "keys": torch.stack([keys[i] for i in idx]) if idx else None,  # [n, L, d]
    "pos": torch.tensor([kpos[i] for i in idx]),  # token position of each key
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(out, args.out)
print(
    f"{args.model}: recalled {recalled.sum().item()} / {len(rows)} facts; saved {args.out}"
)
