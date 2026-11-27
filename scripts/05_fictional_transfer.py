"""Project 1: does a rotated donor key carry *content*, or only pick out an entity the recipient knows?

The donor was fine-tuned on invented people (nationality + occupation). The recipient never saw
them. We patch the donor's rotated key for an invented person into a recipient prompt about a real
person, and ask whether the recipient now answers with the invented person's attributes.

Score: candidate-restricted top-1 (12 countries / 8 occupations / 12 languages).

uv run scripts/05_fictional_transfer.py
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
from pk.common import batched, load, run, subject_last_index
from pk.fict import cand_ids, key_inputs, load_fict

ap = argparse.ArgumentParser()
ap.add_argument("--donor_ft", default="models/qwen15_fict")
ap.add_argument("--keys_ft", default="data/keys_qwen15_fict.pt")
ap.add_argument("--keys_base", default="data/keys_qwen15.pt")
ap.add_argument("--keys_rec", default="data/keys_llama3b.pt")
ap.add_argument("--real_result", default="results/02_real_transfer.json")
ap.add_argument("--la", default="2,6,10,12,14,16,18,20,22,24,26")
ap.add_argument("--lb", default="2,4,6,8,10,12,14,16")
ap.add_argument("--hosts_per_query", type=int, default=2)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--out", default="results/05_fictional_transfer.json")
args = ap.parse_args()

F = load_fict()
rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
KF, K0, KB = (
    torch.load(args.keys_ft),
    torch.load(args.keys_base),
    torch.load(args.keys_rec),
)
LA = [int(x) for x in args.la.split(",")]
LB = [int(x) for x in args.lb.split(",")]
RELS = list(F["test_templates"])

rec = load(KB["model"])
don = load(args.donor_ft)
don_base_name = K0["model"]
candR = {r: cand_ids(rec, c) for r, c in F["candidates"].items()}
candD = {r: cand_ids(don, c) for r, c in F["candidates"].items()}


def pick(logits, rel, cands):
    return F["candidates"][rel][logits[cands[rel]].argmax().item()]


# ---------- 1. hosts: real people the recipient answers correctly (candidate-restricted) ----------
template_rel = {t: r for r, ts in F["test_templates"].items() for t in ts}
host_rows = [
    i
    for i, r in enumerate(rows)
    if r["relation"] in template_rel
    and F["relation_ids"][template_rel[r["relation"]]] == r["relation_id"]
    and r["target_true"].strip() in F["candidates"][template_rel[r["relation"]]]
]
hostR, hostD = {}, {}
ok = []
for _, b in batched(host_rows, args.bs):
    enc = [subject_last_index(rec, rows[i]["prompt"], rows[i]["subject"]) for i in b]
    logits, _ = run(rec, [e[0] for e in enc])
    for j, i in enumerate(b):
        rel = template_rel[rows[i]["relation"]]
        hd = subject_last_index(don, rows[i]["prompt"], rows[i]["subject"])
        if hd[1] == 0 or enc[j][1] == 0:  # never patch the donor's attention-sink position
            continue
        if pick(logits[j], rel, candR) == rows[i]["target_true"].strip():
            ok.append(i)
            hostR[i] = enc[j]
            hostD[i] = hd
hosts_by_t = defaultdict(list)
for i in ok:
    hosts_by_t[rows[i]["relation"]].append(i)
print("hosts per template:", {t: len(v) for t, v in hosts_by_t.items()})

# ---------- 2. queries: (entity, template, host) ----------
rng = random.Random(0)
Q = []
for e in F["entities"]:
    for rel, ts in F["test_templates"].items():
        ans = e[F["answer_key"][rel]]
        for t in ts:
            hs = [h for h in hosts_by_t[t] if rows[h]["target_true"].strip() != ans]
            for h in rng.sample(hs, min(args.hosts_per_query, len(hs))):
                Q.append(
                    {
                        "ent": e["name"],
                        "split": e["split"],
                        "rel": rel,
                        "t": t,
                        "ans": ans,
                        "host": h,
                    }
                )
print(f"{len(Q)} queries")


# ---------- 3. keys for invented names, at every layer, in donor (ft + base) and recipient ----------
def name_keys(lm, qs):
    out = []
    for _, b in tqdm(list(batched(qs, args.bs)), desc=f"keys {lm.name}"):
        enc = [key_inputs(lm, q["t"], q["ent"]) for q in b]
        _, cap = run(
            lm,
            [x[0] for x in enc],
            [x[1] for x in enc],
            capture_layers=list(range(lm.n_layers)),
        )
        out.append(torch.stack([cap[l] for l in range(lm.n_layers)], 1))
    return torch.cat(out)  # [nQ, L, d]


ZF = name_keys(don, Q)
ZR = name_keys(rec, Q)
del don
don0 = load(don_base_name)
Z0 = name_keys(don0, Q)
del don0
don = load(args.donor_ft)


# ---------- 4. fit rotations on real facts (train split), per layer pair ----------
def split_of(subject):
    h = int(hashlib.md5(subject.strip().encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


def fit_for(KA, la, lb):
    pA = {i.item(): j for j, i in enumerate(KA["idx"])}
    pB = {i.item(): j for j, i in enumerate(KB["idx"])}
    pos0 = {i.item() for K in (KA, KB) if "pos" in K for i, p in zip(K["idx"], K["pos"]) if p == 0}  # attention sink
    tr = [
        i
        for i in sorted((set(pA) & set(pB)) - pos0)
        if split_of(rows[i]["subject"]) == "train"
    ]
    return fit_rotscale(
        KA["keys"][[pA[i] for i in tr], la].float(),
        KB["keys"][[pB[i] for i in tr], lb].float(),
    ), len(tr)


# ---------- 5. patch and score ----------
def score_rec(qs_idx, lb, vecs):
    """Patch vecs into the recipient host prompts at layer lb. Returns per-query (hit, host_kept)."""
    res = []
    for s, b in batched(qs_idx, args.bs):
        ids = [hostR[Q[k]["host"]][0] for k in b]
        pos = [hostR[Q[k]["host"]][1] for k in b]
        logits, _ = run(
            rec, ids, pos, patch_layer=lb, patch_vectors=vecs[s : s + len(b)]
        )
        for j, k in enumerate(b):
            p = pick(logits[j], Q[k]["rel"], candR)
            res.append(
                (
                    int(p == Q[k]["ans"]),
                    int(p == rows[Q[k]["host"]]["target_true"].strip()),
                )
            )
    return res


def score_don(qs_idx, la, vecs):
    """Donor self-swap: patch the donor's own invented-name key into the donor's host prompt."""
    res = []
    for s, b in batched(qs_idx, args.bs):
        ids = [hostD[Q[k]["host"]][0] for k in b]
        pos = [hostD[Q[k]["host"]][1] for k in b]
        logits, _ = run(
            don, ids, pos, patch_layer=la, patch_vectors=vecs[s : s + len(b)]
        )
        res.extend(
            (int(pick(logits[j], Q[k]["rel"], candD) == Q[k]["ans"]), 0)
            for j, k in enumerate(b)
        )
    return res


def summarise(qs_idx, res):
    by = defaultdict(list)
    for k, (h, kept) in zip(qs_idx, res):
        by[Q[k]["rel"]].append((h, kept))
    out = {
        r: {
            "acc": sum(h for h, _ in v) / len(v),
            "host_kept": sum(k for _, k in v) / len(v),
            "n": len(v),
        }
        for r, v in by.items()
    }
    out["mean_acc"] = sum(out[r]["acc"] for r in by) / len(by)
    # Phrasings that start with the name give the donor no context before the name, so the
    # *same* donor vector is patched for nationality, occupation and tongue questions.
    bt = defaultdict(list)
    for k, (h, _) in zip(qs_idx, res):
        bt[(Q[k]["rel"], Q[k]["t"])].append(h)
    out["by_template"] = {f"{r} | {t}": sum(v) / len(v) for (r, t), v in bt.items()}
    nf = defaultdict(list)
    for k, (h, _) in zip(qs_idx, res):
        nf[(Q[k]["rel"], Q[k]["t"].startswith("{}"))].append(h)
    out["name_first"] = {f"{r} | name_first={b}": (sum(v) / len(v), len(v)) for (r, b), v in nf.items()}
    return out


val = [k for k, q in enumerate(Q) if q["split"] == "val"]
test = [k for k, q in enumerate(Q) if q["split"] == "test"]

grid = {}
fits = {}
for la in tqdm(LA, desc="grid lA"):
    for lb in LB:
        f, ntr = fit_for(KF, la, lb)
        fits[(la, lb)] = f
        grid[(la, lb)] = summarise(val, score_rec(val, lb, f(ZF[val, la])))["mean_acc"]
best = max(grid, key=grid.get)
real = json.loads(Path(args.real_result).read_text())
prereg = tuple(real["best_layers"])
print(
    "best on val (invented):",
    best,
    grid[best],
    " | layers chosen on real facts:",
    prereg,
)


def all_conditions(la, lb, idx):
    f = fits.get((la, lb)) or fit_for(KF, la, lb)[0]
    f0 = fit_for(K0, la, lb)[0]
    return {
        "ft_donor_rotated": summarise(idx, score_rec(idx, lb, f(ZF[idx, la]))),
        "base_donor_rotated": summarise(idx, score_rec(idx, lb, f0(Z0[idx, la]))),
        "recipient_own_key": summarise(idx, score_rec(idx, lb, ZR[idx, lb])),
        "ft_donor_random_rotation": summarise(
            idx, score_rec(idx, lb, random_rotscale(f)(ZF[idx, la]))
        ),
        "donor_self_swap": summarise(idx, score_don(idx, la, ZF[idx, la])),
    }


out = {
    "n_queries": len(Q),
    "chance": {r: 1 / len(c) for r, c in F["candidates"].items()},
    "best_layers_val": list(best),
    "prereg_layers_from_real_facts": list(prereg),
    "test_at_best_val_layers": all_conditions(*best, test),
    "test_at_prereg_layers": all_conditions(*prereg, test),
    "val_grid_mean_acc": {f"{a},{b}": v for (a, b), v in grid.items()},
    "donor_self_swap_by_layer_val": {
        la: summarise(val, score_don(val, la, ZF[val, la]))["mean_acc"] for la in LA
    },
}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=2))
for k in ["test_at_best_val_layers", "test_at_prereg_layers"]:
    print(k)
    for c, v in out[k].items():
        print(
            f"  {c:28s}",
            {r: round(v[r]["acc"], 3) for r in RELS},
            "mean",
            round(v["mean_acc"], 3),
        )
