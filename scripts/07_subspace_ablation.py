"""Where in the rotated key do the transferred facts live?

1. From Llama's own keys for *real* people, build a nationality subspace (span of the 12 class
   means minus their grand mean, 11 dims) and an occupation subspace (8 classes, 7 dims).
2. Probe transfer: classify Qwen's rotated keys for *invented* people with Llama's probe.
3. Removal: set the rotated key's coordinates in one subspace to the mean, patch it in, re-score.
4. Swap: keep Llama's own key for the real host, replace only its coordinates in one subspace with
   the rotated invented key's coordinates, patch it in, re-score.
Controls: random subspaces of the same rank, drawn inside the top-64 principal components of
Llama's real-person keys so they hold a comparable share of variance.
All accuracies come with bootstrap 95% intervals over test entities.

uv run scripts/07_subspace_ablation.py
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

from pk.align import fit_rotscale
from pk.common import batched, load, run, subject_last_index
from pk.fict import build_queries, cand_ids, key_inputs, load_fict

ap = argparse.ArgumentParser()
ap.add_argument("--donor_ft", default="models/qwen15_fict")
ap.add_argument("--keys_ft", default="data/keys_qwen15_fict.pt")
ap.add_argument("--keys_rec", default="data/keys_llama3b.pt")
ap.add_argument("--la", type=int, default=None, help="default: best layers from results/05")
ap.add_argument("--lb", type=int, default=None)
ap.add_argument("--layers_from", default="results/05_fictional_transfer.json")
ap.add_argument("--n_random", type=int, default=5)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--out", default="results/07_subspace_ablation.json")
args = ap.parse_args()
if args.la is None or args.lb is None:
    _best = json.loads(Path(args.layers_from).read_text())["best_layers_val"]
    args.la = args.la if args.la is not None else _best[0]
    args.lb = args.lb if args.lb is not None else _best[1]
LA, LB = args.la, args.lb
print(f"layers: donor {LA} -> recipient {LB}")

F = load_fict()
rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
KF, KB = torch.load(args.keys_ft), torch.load(args.keys_rec)
rec = load(KB["model"])
don = load(args.donor_ft)
candR = {r: cand_ids(rec, c) for r, c in F["candidates"].items()}
RELS = list(F["test_templates"])

Q, hostR, hostD = build_queries(rec, don, F, rows)
print(f"{len(Q)} queries")
test = [k for k, q in enumerate(Q) if q["split"] == "test"]


# ---------------- rotation at (LA, LB), fit on real facts (train split) ----------------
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


# ---------------- keys ----------------
def capture(lm, inputs, layer):
    out = []
    for _, b in batched(inputs, args.bs):
        _, cap = run(lm, [x[0] for x in b], [x[1] for x in b], capture_layers=[layer])
        out.append(cap[layer])
    return torch.cat(out)


ZF = capture(don, [key_inputs(don, q["t"], q["ent"]) for q in Q], LA)
V = f(ZF)  # rotated invented-person keys in Llama coordinates, all queries
H = capture(
    rec, [hostR[q["host"]] for q in Q], LB
)  # Llama's own key for each host, in context
del don


# ---------------- real-person probe data (name-only context) ----------------
def people(rel_id, classes):
    """Real people of one relation whose answer is in `classes` and whom Llama answers correctly."""
    rel = {"P27": "citizenship", "P106": "occupation"}[rel_id]
    cand_rows = [
        i
        for i, r in enumerate(rows)
        if r["relation_id"] == rel_id and r["target_true"].strip() in classes
    ]
    seen, keep = set(), []
    for _, b in batched(cand_rows, args.bs):
        enc = [
            subject_last_index(rec, rows[i]["prompt"], rows[i]["subject"]) for i in b
        ]
        logits, _ = run(rec, [e[0] for e in enc])
        for j, i in enumerate(b):
            s = rows[i]["subject"].strip()
            ok = (
                classes[logits[j, candR[rel]].argmax().item()]
                == rows[i]["target_true"].strip()
            )
            if ok and s not in seen:
                seen.add(s)
                keep.append((s, rows[i]["target_true"].strip()))
    keep = [(s, c) for s, c in keep if subject_last_index(rec, s, s)[1] > 0]  # skip attention-sink position
    names = [s for s, _ in keep]
    X = capture(rec, [subject_last_index(rec, s, s) for s in names], LB)
    y = np.array([classes.index(c) for _, c in keep])
    return X, y, names


def subspace(X, y, K):
    """Orthonormal basis [d, r] of span(class means - grand mean), r <= K-1 (only classes present)."""
    mu = X.mean(0)
    M = torch.stack(
        [X[torch.tensor(y == c)].mean(0) - mu for c in range(K) if (y == c).sum() > 0]
    )
    U, S, _ = torch.linalg.svd(M.T.double(), full_matrices=False)
    r = int((S > 1e-6 * S[0]).sum()) if len(S) else 0
    r = min(r, M.shape[0] - 1)
    return U[:, :r].float(), mu


def ncm_cv(X, y, K, folds=5, seed=0):
    """5-fold CV accuracy of nearest-class-mean inside the subspace fit on the training folds."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    hits = 0
    for k in range(folds):
        te = idx[k::folds]
        trn = np.setdiff1d(idx, te)
        S, mu = subspace(X[trn], y[trn], K)
        Ztr, Zte = (X[trn] - mu) @ S, (X[te] - mu) @ S
        C = torch.stack(
            [
                Ztr[torch.tensor(y[trn] == c)].mean(0)
                if (y[trn] == c).any()
                else torch.full((S.shape[1],), 1e9)
                for c in range(K)
            ]
        )
        hits += (torch.cdist(Zte, C).argmin(1).numpy() == y[te]).sum()
    return hits / len(y)


COUNTRIES, OCCS = F["candidates"]["citizenship"], F["candidates"]["occupation"]
Xn, yn, _ = people("P27", COUNTRIES)
Xo, yo, _ = people("P106", OCCS)
Sn, mun = subspace(Xn, yn, len(COUNTRIES))
So, muo = subspace(Xo, yo, len(OCCS))
probe = {
    "nationality": {
        "n_people": len(yn),
        "per_class": {c: int((yn == i).sum()) for i, c in enumerate(COUNTRIES)},
        "rank": Sn.shape[1],
        "cv_acc": float(ncm_cv(Xn, yn, len(COUNTRIES))),
        "chance_majority": float(np.bincount(yn).max() / len(yn)),
    },
    "occupation": {
        "n_people": len(yo),
        "per_class": {c: int((yo == i).sum()) for i, c in enumerate(OCCS)},
        "rank": So.shape[1],
        "cv_acc": float(ncm_cv(Xo, yo, len(OCCS))),
        "chance_majority": float(np.bincount(yo).max() / len(yo)),
    },
}
cos = torch.linalg.svdvals(Sn.T @ So)
probe["principal_angle_cosines_nat_vs_occ"] = [round(float(c), 3) for c in cos]
print(json.dumps(probe, indent=1))


# ---------------- probe transfer: Llama's probe on Qwen's rotated invented keys ----------------
def classify(Zq, S, X, y, K):
    """Nearest class mean in subspace S. Each set is centred on its own (label-free) mean."""
    Cm = torch.stack(
        [
            X[torch.tensor(y == c)].mean(0)
            if (y == c).any()
            else torch.full_like(X[0], 1e9)
            for c in range(K)
        ]
    )
    C = (Cm - X.mean(0)) @ S
    Z = (Zq - Zq.mean(0)) @ S
    return torch.cdist(Z, C).argmin(1).numpy()


ent_of = {e["name"]: e for e in F["entities"]}
tq = [k for k in test]
pred_n = classify(V[tq], Sn, Xn, yn, len(COUNTRIES))
pred_o = classify(V[tq], So, Xo, yo, len(OCCS))
probe_transfer = {
    "nationality_acc": float(
        np.mean(
            [COUNTRIES[p] == ent_of[Q[k]["ent"]]["country"] for p, k in zip(pred_n, tq)]
        )
    ),
    "occupation_acc": float(
        np.mean([OCCS[p] == ent_of[Q[k]["ent"]]["occ"] for p, k in zip(pred_o, tq)])
    ),
    "chance": {"nationality": 1 / 12, "occupation": 1 / 8},
}
print("probe transfer:", probe_transfer)


# ---------------- interventions ----------------
def proj(Xv, S):
    return (Xv @ S) @ S.T


m = V.mean(0)  # label-free mean over all rotated invented keys


def remove(S):
    return V - proj(V - m, S)


def swap_in(S):
    return H + proj(V - H, S)


def random_subspace(r, seed):
    """Random r-dim subspace inside the top-64 PCs of Llama's real-person keys (both probe sets)."""
    X = torch.cat([Xn, Xo])
    _, _, Vh = torch.linalg.svd((X - X.mean(0)).double(), full_matrices=False)
    P = Vh[:64].T.float()  # [d, 64]
    g = torch.Generator().manual_seed(seed)
    Qr, _ = torch.linalg.qr(torch.randn(64, r, generator=g))
    return P @ Qr


def var_share(S):
    """Share of the rotated invented keys' variance (about their mean) that lies in S."""
    D = V[test] - m
    return float(proj(D, S).norm() ** 2 / D.norm() ** 2)


def score(vecs):
    """Patch vecs[k] (all queries) into the host prompt at LB, for test queries. Per-query (hit, host_kept)."""
    res = {}
    for _, b in batched(test, args.bs):
        logits, _ = run(
            rec,
            [hostR[Q[k]["host"]][0] for k in b],
            [hostR[Q[k]["host"]][1] for k in b],
            patch_layer=LB,
            patch_vectors=vecs[b],
        )
        for j, k in enumerate(b):
            rel = Q[k]["rel"]
            p = F["candidates"][rel][logits[j, candR[rel]].argmax().item()]
            res[k] = (
                int(p == Q[k]["ans"]),
                int(p == rows[Q[k]["host"]]["target_true"].strip()),
            )
    return res


ents_test = sorted({Q[k]["ent"] for k in test})


def summarise(res_list):
    """res_list: one or more per-query dicts (random seeds are averaged per query).
    Returns per relation: acc, host_kept, bootstrap 95% CI over entities for acc."""
    by = defaultdict(lambda: defaultdict(list))  # rel -> ent -> [hit...]
    kept = defaultdict(list)
    for k in test:
        hit = np.mean([r[k][0] for r in res_list])
        by[Q[k]["rel"]][Q[k]["ent"]].append(hit)
        kept[Q[k]["rel"]].append(np.mean([r[k][1] for r in res_list]))
    rng = np.random.RandomState(0)
    out = {}
    for rel in RELS:
        per_ent = np.array([np.mean(by[rel][e]) for e in ents_test])
        boots = [
            per_ent[rng.randint(0, len(per_ent), len(per_ent))].mean()
            for _ in range(args.n_boot)
        ]
        out[rel] = {
            "acc": float(per_ent.mean()),
            "ci95": [
                float(np.percentile(boots, 2.5)),
                float(np.percentile(boots, 97.5)),
            ],
            "host_kept": float(np.mean(kept[rel])),
            "per_entity": per_ent.tolist(),
        }
    return out


def paired_diff(a, b):
    """Bootstrap over entities of mean(per-entity acc in a - per-entity acc in b), same resamples."""
    rng = np.random.RandomState(1)
    out = {}
    for rel in RELS:
        d = np.array(a[rel]["per_entity"]) - np.array(b[rel]["per_entity"])
        boots = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(args.n_boot)]
        out[rel] = {
            "diff": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        }
    return out


conds = {}
conds["rotated_key"] = summarise([score(V)])
conds["host_own_key"] = summarise([score(H)])
conds["remove_nationality"] = summarise([score(remove(Sn))])
conds["remove_occupation"] = summarise([score(remove(So))])
conds["remove_both"] = summarise(
    [score(remove(torch.linalg.qr(torch.cat([Sn, So], 1))[0]))]
)
conds[f"remove_random_rank{Sn.shape[1]}"] = summarise(
    [score(remove(random_subspace(Sn.shape[1], s))) for s in range(args.n_random)]
)
conds[f"remove_random_rank{So.shape[1]}"] = summarise(
    [score(remove(random_subspace(So.shape[1], s))) for s in range(args.n_random)]
)
conds["swap_in_nationality"] = summarise([score(swap_in(Sn))])
conds["swap_in_occupation"] = summarise([score(swap_in(So))])
conds[f"swap_in_random_rank{Sn.shape[1]}"] = summarise(
    [score(swap_in(random_subspace(Sn.shape[1], s))) for s in range(args.n_random)]
)
conds[f"swap_in_random_rank{So.shape[1]}"] = summarise(
    [score(swap_in(random_subspace(So.shape[1], s))) for s in range(args.n_random)]
)

# Removals are compared with the intact rotated key; swaps with the host's own key.
diffs = {
    c: paired_diff(v, conds["rotated_key"] if c.startswith("remove") else conds["host_own_key"])
    for c, v in conds.items()
    if c.startswith(("remove", "swap_in"))
}

shares = {
    "nationality": var_share(Sn),
    "occupation": var_share(So),
    f"random_rank{Sn.shape[1]}_mean": float(
        np.mean(
            [var_share(random_subspace(Sn.shape[1], s)) for s in range(args.n_random)]
        )
    ),
    f"random_rank{So.shape[1]}_mean": float(
        np.mean(
            [var_share(random_subspace(So.shape[1], s)) for s in range(args.n_random)]
        )
    ),
}

out = {
    "layers": [LA, LB],
    "n_test_queries": len(test),
    "n_test_entities": len(ents_test),
    "probe": probe,
    "probe_transfer": probe_transfer,
    "variance_share_of_rotated_keys": shares,
    "conditions": conds,
    "paired_differences": diffs,
}
Path(args.out).write_text(json.dumps(out, indent=2))
print("variance share:", {k: round(v, 3) for k, v in shares.items()})
for c, v in conds.items():
    print(
        f"  {c:28s}",
        {
            r: f"{v[r]['acc']:.2f} [{v[r]['ci95'][0]:.2f},{v[r]['ci95'][1]:.2f}] kept {v[r]['host_kept']:.2f}"
            for r in RELS
        },
    )
print("paired differences (removal vs intact rotated key; swap vs host's own key):")
for c, v in diffs.items():
    print(f"  {c:28s}", {r: f"{v[r]['diff']:+.2f} [{v[r]['ci95'][0]:+.2f},{v[r]['ci95'][1]:+.2f}]" for r in RELS})
