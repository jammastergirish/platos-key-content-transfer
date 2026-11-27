"""Reproduce the paper's real-fact transfer for one model pair.

Fit rotation+scale on training facts both models recall, pick (lA, lB) on
validation transfer accuracy, report test accuracy with self-swap and controls.

uv run scripts/02_fit_and_sweep.py --donor data/keys_qwen15.pt --recipient data/keys_llama3b.pt
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm

from pk.align import fit_rotscale, random_rotscale
from pk.common import batched, first_token_id, load, run, subject_last_index

ap = argparse.ArgumentParser()
ap.add_argument("--donor", required=True)
ap.add_argument("--recipient", required=True)
ap.add_argument("--la", default="2,4,6,8,10,12,14")
ap.add_argument("--lb", default="2,4,6,8,10,12,14")
ap.add_argument("--n_val", type=int, default=400)
ap.add_argument("--n_test", type=int, default=1500)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--out", default="results/02_real_transfer.json")
args = ap.parse_args()

rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
KA, KB = torch.load(args.donor), torch.load(args.recipient)
posA = {i.item(): j for j, i in enumerate(KA["idx"])}
posB = {i.item(): j for j, i in enumerate(KB["idx"])}
# Drop keys at token position 0: in a model without a BOS token that position is the
# attention sink, whose norm is ~200x larger and would dominate the Procrustes fit.
pos0 = {i.item() for K in (KA, KB) if "pos" in K for i, p in zip(K["idx"], K["pos"]) if p == 0}
both = sorted((set(posA) & set(posB)) - pos0)
print(f"donor recalls {len(posA)}, recipient recalls {len(posB)}, both {len(both)}")


def split_of(subject: str) -> str:
    h = int(hashlib.md5(subject.strip().encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


splits = defaultdict(list)
for i in both:
    splits[split_of(rows[i]["subject"])].append(i)
print({k: len(v) for k, v in splits.items()})

rec = load(KB["model"])
tgtB = {}


def tB(i):
    if i not in tgtB:
        tgtB[i] = first_token_id(rec, rows[i]["target_true"])
    return tgtB[i]


def make_swaps(ids, n, seed):
    """Pair each donor fact a with a host fact b of the same relation and a different answer."""
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for i in ids:
        by_rel[rows[i]["relation_id"]].append(i)
    swaps = []
    for a in ids:
        cands = [b for b in by_rel[rows[a]["relation_id"]] if b != a and tB(b) != tB(a)]
        if cands:
            swaps.append((a, rng.choice(cands)))
    rng.shuffle(swaps)
    return swaps[:n]


host_cache = {}


def host(b):
    if b not in host_cache:
        host_cache[b] = subject_last_index(rec, rows[b]["prompt"], rows[b]["subject"])
    return host_cache[b]


def transfer_acc(swaps, lB, vectors):
    """vectors[k] is patched at host b's last subject token at layer lB; success = recipient says target(a)."""
    hits = 0
    for s, batch in batched(swaps, args.bs):
        ids = [host(b)[0] for _, b in batch]
        pos = [host(b)[1] for _, b in batch]
        logits, _ = run(
            rec, ids, pos, patch_layer=lB, patch_vectors=vectors[s : s + len(batch)]
        )
        pred = logits.argmax(-1)
        hits += sum(int(pred[j].item() == tB(a)) for j, (a, _) in enumerate(batch))
    return hits / len(swaps)


def keysA(ids, l):
    return KA["keys"][[posA[i] for i in ids], l].float()


def keysB(ids, l):
    return KB["keys"][[posB[i] for i in ids], l].float()


LA = [int(x) for x in args.la.split(",")]
LB = [int(x) for x in args.lb.split(",")]
train = splits["train"]
val_swaps = make_swaps(splits["val"], args.n_val, 0)
test_swaps = make_swaps(splits["test"], args.n_test, 1)

grid = {}
for la in tqdm(LA, desc="lA"):
    for lb in LB:
        f = fit_rotscale(keysA(train, la), keysB(train, lb))
        grid[(la, lb)] = transfer_acc(
            val_swaps, lb, f(keysA([a for a, _ in val_swaps], la))
        )
self_val = {
    lb: transfer_acc(val_swaps, lb, keysB([a for a, _ in val_swaps], lb)) for lb in LB
}

la, lb = max(grid, key=grid.get)
f = fit_rotscale(keysA(train, la), keysB(train, lb))
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(train), generator=g)
f_shuf = fit_rotscale(keysA(train, la)[perm], keysB(train, lb))
ta = [a for a, _ in test_swaps]
res = {
    "donor": KA["model"],
    "recipient": KB["model"],
    "n_both": len(both),
    "n_train": len(train),
    "n_test_swaps": len(test_swaps),
    "best_layers": [la, lb],
    "depth_frac": [la / (KA["keys"].shape[1] - 1), lb / (KB["keys"].shape[1] - 1)],
    "scale": f.s,
    "test": {
        "rotated_donor_key": transfer_acc(test_swaps, lb, f(keysA(ta, la))),
        "self_swap": transfer_acc(test_swaps, lb, keysB(ta, lb)),
        "random_rotation": transfer_acc(
            test_swaps, lb, random_rotscale(f)(keysA(ta, la))
        ),
        "shuffled_pairs_rotation": transfer_acc(test_swaps, lb, f_shuf(keysA(ta, la))),
    },
    "val_grid": {f"{a},{b}": v for (a, b), v in grid.items()},
    "val_self_swap": self_val,
}
res["test"]["retention_vs_self_swap"] = (
    res["test"]["rotated_donor_key"] / res["test"]["self_swap"]
)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(res, indent=2))
print(
    json.dumps(
        {k: res[k] for k in ["best_layers", "depth_frac", "scale", "test"]}, indent=2
    )
)
