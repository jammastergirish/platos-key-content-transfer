"""Learn the directions that carry each fact (distributed alignment search on the swap).

For attribute in {nationality, occupation} and k in --ks, learn k orthonormal directions S in
Llama's layer-LB space. Training intervention ("copy-in"): host state h -> h + S S^T (source - h);
loss = cross-entropy of the source's attribute among the candidates. Llama stays frozen.

Two training sources:
  recipient: source = the recipient's name-only key for a REAL person (train split of people). No Qwen.
  transfer : source = Qwen's rotated key for an INVENTED person (validation half of the entities).
Evaluation (always on the TEST half of invented people, Qwen's rotated keys):
  copy-in  : h + S S^T (v - h)   -> how much of the fact these directions carry on their own
  removal  : v - S S^T (v - m)   -> how much the full rotated key loses without them
Mother tongue is never trained; nationality directions are tested on it too.

uv run scripts/08_learned_subspace.py               # full sweep
uv run scripts/08_learned_subspace.py --time_only   # time a few steps
"""

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

from pk.align import fit_rotscale
from pk.common import batched, load, run
from pk.fict import build_queries, cand_ids, key_inputs, load_fict
from pk.probe import (
    Subspace,
    capture,
    class_mean_subspace,
    forward_copy_in,
    name_split,
    real_people,
)

ap = argparse.ArgumentParser()
ap.add_argument("--donor_ft", default="models/qwen15_fict")
ap.add_argument("--keys_ft", default="data/keys_qwen15_fict.pt")
ap.add_argument("--keys_rec", default="data/keys_llama3b.pt")
ap.add_argument("--la", type=int, default=None, help="default: best layers from results/05")
ap.add_argument("--lb", type=int, default=None)
ap.add_argument("--layers_from", default="results/05_fictional_transfer.json")
ap.add_argument("--ks", default="1,4,16,64")
ap.add_argument("--sources", default="recipient,transfer")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-2)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--time_only", action="store_true")
ap.add_argument("--holdout", action="store_true",
                help="Train transfer directions on val entities + half of test entities (by name hash); "
                     "evaluate everything on the other half. Needed because val and test entities hold "
                     "disjoint sets of 6 countries each.")
ap.add_argument("--load_llama", default=None, help="reuse saved Llama-trained directions instead of retraining")
ap.add_argument("--out", default="results/08_learned_subspace.json")
ap.add_argument("--save", default="data/learned_subspaces.pt")
args = ap.parse_args()
if args.la is None or args.lb is None:
    _best = json.loads(Path(args.layers_from).read_text())["best_layers_val"]
    args.la = args.la if args.la is not None else _best[0]
    args.lb = args.lb if args.lb is not None else _best[1]
LA, LB = args.la, args.lb
print(f"layers: donor {LA} -> recipient {LB}")
KS = [int(k) for k in args.ks.split(",")]

F = load_fict()
rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
KF, KB = torch.load(args.keys_ft), torch.load(args.keys_rec)
rec = load(KB["model"])
for p in rec.model.parameters():
    p.requires_grad_(False)
don = load(args.donor_ft)
candR = {r: cand_ids(rec, c) for r, c in F["candidates"].items()}
RELS = list(F["test_templates"])
ATTR = {
    "nationality": "citizenship",
    "occupation": "occupation",
}  # attribute -> trained relation
CLASSES = {
    "nationality": F["candidates"]["citizenship"],
    "occupation": F["candidates"]["occupation"],
}

Q, hostR, hostD = build_queries(rec, don, F, rows)
val = [k for k, q in enumerate(Q) if q["split"] == "val"]
test = [k for k, q in enumerate(Q) if q["split"] == "test"]
train_pool = val
if args.holdout:
    from pk.probe import name_split as _ns
    half_a = [k for k in test if _ns(Q[k]["ent"], 0.5) == "train"]
    test = [k for k in test if _ns(Q[k]["ent"], 0.5) == "test"]
    train_pool = val + half_a
    print("holdout: train entities", len({Q[k]["ent"] for k in train_pool}), "| eval entities", len({Q[k]["ent"] for k in test}),
          "| eval countries", sorted({Q[k]["ans"] for k in test if Q[k]["rel"] == "citizenship"}))


def split_of(subject):
    h = int(hashlib.md5(subject.strip().encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


pA = {i.item(): j for j, i in enumerate(KF["idx"])}
pB = {i.item(): j for j, i in enumerate(KB["idx"])}
pos0 = {i.item() for K in (KF, KB) if "pos" in K for i, p in zip(K["idx"], K["pos"]) if p == 0}  # attention sink
tr = [
    i
    for i in sorted((set(pA) & set(pB)) - pos0)
    if split_of(rows[i]["subject"]) == "train"
]
f = fit_rotscale(
    KF["keys"][[pA[i] for i in tr], LA].float(),
    KB["keys"][[pB[i] for i in tr], LB].float(),
)

V = f(capture(don, [key_inputs(don, q["t"], q["ent"]) for q in Q], LA))
del don
H = capture(rec, [hostR[q["host"]] for q in Q], LB)
m = V.mean(0)

# real people (name-only keys) per attribute, and hosts per attribute
PEOPLE = {}
for attr, rel_id in [("nationality", "P27"), ("occupation", "P106")]:
    names, y, X = real_people(rec, rows, rel_id, CLASSES[attr], candR[ATTR[attr]], LB)
    PEOPLE[attr] = {
        "names": names,
        "y": y,
        "X": X,
        "split": [name_split(n) for n in names],
    }
    print(
        attr,
        "real people:",
        len(names),
        "train:",
        sum(s == "train" for s in PEOPLE[attr]["split"]),
    )
template_rel = {t: r for r, ts in F["test_templates"].items() for t in ts}
HOSTS = defaultdict(list)
for h in hostR:
    HOSTS[template_rel[rows[h]["relation"]]].append(h)
SMEAN = {
    a: class_mean_subspace(PEOPLE[a]["X"], PEOPLE[a]["y"], len(CLASSES[a]))
    for a in PEOPLE
}


# ---------------- training ----------------
def batch_llama(attr, rng, split="train"):
    P = PEOPLE[attr]
    idx = [i for i, s in enumerate(P["split"]) if s == split]
    rel = ATTR[attr]
    src, ids, pos, tgt = [], [], [], []
    while len(src) < args.bs:
        i = rng.choice(idx)
        h = rng.choice(HOSTS[rel])
        if (
            rows[h]["subject"].strip() == P["names"][i]
            or rows[h]["target_true"].strip() == CLASSES[attr][P["y"][i]]
        ):
            continue
        src.append(P["X"][i])
        ids.append(hostR[h][0])
        pos.append(hostR[h][1])
        tgt.append(int(P["y"][i]))
    return torch.stack(src), ids, pos, torch.tensor(tgt)


def batch_transfer(attr, rng):
    pool = [k for k in train_pool if Q[k]["rel"] == ATTR[attr]]
    ks = [rng.choice(pool) for _ in range(args.bs)]
    return (
        V[ks],
        [hostR[Q[k]["host"]][0] for k in ks],
        [hostR[Q[k]["host"]][1] for k in ks],
        torch.tensor([CLASSES[attr].index(Q[k]["ans"]) for k in ks]),
    )


def train(source, attr, k, seed=0):
    rng = random.Random(seed)
    sub = Subspace(rec.d, k, seed)
    opt = torch.optim.Adam(sub.parameters(), lr=args.lr)
    cand = candR[ATTR[attr]]
    hist = []
    t0 = time.time()
    for step in range(args.steps):
        src, ids, pos, tgt = (
            batch_llama(attr, rng) if source == "recipient" else batch_transfer(attr, rng)
        )
        logits = forward_copy_in(rec, ids, pos, LB, src, sub.S())
        loss = torch.nn.functional.cross_entropy(
            logits[:, cand.to(logits.device)], tgt.to(logits.device)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(loss.item())
        if step % 50 == 0 or step == args.steps - 1:
            print(
                f"  [{source} {attr} k={k}] step {step} loss {np.mean(hist[-50:]):.3f} ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if args.time_only and step == 9:
            print(f"time per step: {(time.time() - t0) / 10:.2f}s")
            raise SystemExit
    return sub.S().detach(), hist


# ---------------- evaluation ----------------
ents_test = sorted({Q[k]["ent"] for k in test})
LOADED = torch.load(args.load_llama) if args.load_llama else None


def score(vecs):
    res = {}
    for _, b in batched(test, 64):
        logits, _ = run(
            rec,
            [hostR[Q[k]["host"]][0] for k in b],
            [hostR[Q[k]["host"]][1] for k in b],
            patch_layer=LB,
            patch_vectors=vecs[b],
        )
        for j, k in enumerate(b):
            rel = Q[k]["rel"]
            res[k] = int(
                F["candidates"][rel][logits[j, candR[rel]].argmax().item()]
                == Q[k]["ans"]
            )
    rng = np.random.RandomState(0)
    out = {}
    for rel in RELS:
        by = defaultdict(list)
        for k in test:
            if Q[k]["rel"] == rel:
                by[Q[k]["ent"]].append(res[k])
        pe = np.array([np.mean(by[e]) for e in ents_test])
        boots = [
            pe[rng.randint(0, len(pe), len(pe))].mean() for _ in range(args.n_boot)
        ]
        out[rel] = {
            "acc": float(pe.mean()),
            "ci95": [
                float(np.percentile(boots, 2.5)),
                float(np.percentile(boots, 97.5)),
            ],
        }
    return out


@torch.no_grad()
def real_heldout(S, attr, n_batches=8):
    """Copy-in accuracy on held-out REAL people (Llama keys only): does S work on Llama's own data?"""
    rng = random.Random(123)
    hits = n = 0
    cand = candR[ATTR[attr]]
    for _ in range(n_batches):
        src, ids, pos, tgt = batch_llama(attr, rng, split="test")
        logits = forward_copy_in(rec, ids, pos, LB, src, S).cpu()
        hits += (logits[:, cand].argmax(1) == tgt).sum().item()
        n += len(tgt)
    return hits / n


def overlap(S1, S2):
    """Mean squared cosine of principal angles = ||S1^T S2||_F^2 / min(k1, k2), in [0, 1]."""
    return float((S1.T @ S2).pow(2).sum() / min(S1.shape[1], S2.shape[1]))


def rand_S(k, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(rec.d, k, generator=g))[0]


results = {
    "layers": [LA, LB],
    "baseline": {"rotated_key": score(V), "host_own_key": score(H)},
    "runs": {},
}
print(
    "baseline:",
    {r: round(v["acc"], 3) for r, v in results["baseline"]["rotated_key"].items()},
)
learned = {}
for source in args.sources.split(","):
    for attr in ["nationality", "occupation"]:
        for k in KS:
            if source == "recipient" and args.load_llama:
                S, hist = LOADED[f"recipient|{attr}|{k}"], [float("nan")]
            else:
                S, hist = train(source, attr, k)
            learned[(source, attr, k)] = S
            r = {
                "copy_in": score(H + ((V - H) @ S) @ S.T),
                "removal": score(V - ((V - m) @ S) @ S.T),
                "final_train_loss": float(np.mean(hist[-50:])),
                "overlap_with_class_mean_subspace": overlap(S, SMEAN[attr]),
            }
            if source == "recipient":
                r["real_people_heldout_copy_in"] = real_heldout(S, attr)
            results["runs"][f"{source}|{attr}|{k}"] = r
            print(
                f"{source:8s} {attr:11s} k={k:3d}",
                "copy-in",
                {x: round(v["acc"], 2) for x, v in r["copy_in"].items()},
                "removal",
                {x: round(v["acc"], 2) for x, v in r["removal"].items()},
                flush=True,
            )
            Path(args.out).write_text(json.dumps(results, indent=2))

results["random_copy_in"] = {
    k: score(H + ((V - H) @ rand_S(k)) @ rand_S(k).T) for k in KS
}
results["overlaps"] = {}
for k in KS:
    for attr in ["nationality", "occupation"]:
        if ("recipient", attr, k) in learned and ("transfer", attr, k) in learned:
            results["overlaps"][f"recipient_vs_transfer|{attr}|{k}"] = overlap(
                learned[("recipient", attr, k)], learned[("transfer", attr, k)]
            )
    for source in args.sources.split(","):
        results["overlaps"][f"nat_vs_occ|{source}|{k}"] = overlap(
            learned[(source, "nationality", k)], learned[(source, "occupation", k)]
        )
results["overlap_chance"] = {k: k / rec.d for k in KS}
torch.save(
    {f"{a}|{b}|{c}": S for (a, b, c), S in learned.items()},
    args.save,
)
Path(args.out).write_text(json.dumps(results, indent=2))
print("overlaps:", {k: round(v, 3) for k, v in results["overlaps"].items()})
