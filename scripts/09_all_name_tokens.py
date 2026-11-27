"""Patch every token of the name, not just the last one.

Question: does the donor spread each invented person's facts across all of the name's tokens? If so,
patching every name token should raise both the donor's own self-swap and the cross-model transfer.

Names differ in length, so tokens are aligned from the END: the invented name's tokens replace the
host name's last tokens. Hosts are chosen so the host name has at least as many tokens as the invented
name, in both the donor's and the recipient's tokenizer; any extra leading host tokens stay.

Conditions (same hosts throughout, test half of the invented people):
  last      : patch only the last name token (the method used so far)
  all       : patch every name token
  all_but_last : patch every name token except the last
Run for the donor patching into itself (self-swap) and for donor -> recipient (cross-model).
Cross-model uses two rotations: one fit on last-token keys (as before), one fit on all subject tokens
of real facts (right-aligned).

uv run scripts/09_all_name_tokens.py --donor_ft models/llama3b_fict --keys_ft data/keys_llama3b_fict.pt \
    --keys_rec data/keys_qwen15.pt --la 12,14 --lb 8 --out results/swap/09_all_name_tokens.json
"""

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from pk.align import fit_rotscale, random_rotscale
from pk.common import DEVICE, DTYPE, _hs, _pad_batch, batched, load
from pk.fict import cand_ids, load_fict

ap = argparse.ArgumentParser()
ap.add_argument("--donor_ft", default="models/llama3b_fict")
ap.add_argument("--keys_ft", default="data/keys_llama3b_fict.pt")
ap.add_argument("--keys_rec", default="data/keys_qwen15.pt")
ap.add_argument("--la", default="12,14", help="donor layers for the cross-model swap")
ap.add_argument("--lb", type=int, default=8)
ap.add_argument(
    "--self_la", default="6,10,12,14,16,18", help="donor layers for the self-swap sweep"
)
ap.add_argument("--hosts_per_query", type=int, default=2)
ap.add_argument("--n_fit", type=int, default=1500)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--out", default="results/swap/09_all_name_tokens.json")
ap.add_argument("--any_length", action="store_true",
                help="use hosts of any name length; patch min(invented, host) tokens aligned from the end")
args = ap.parse_args()
LAS = [int(x) for x in args.la.split(",")]
SELF_LAS = [int(x) for x in args.self_la.split(",")]
LB = args.lb

F = load_fict()
rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
KF, KB = torch.load(args.keys_ft), torch.load(args.keys_rec)
don = load(args.donor_ft)
rec = load(KB["model"])
candR = {r: cand_ids(rec, c) for r, c in F["candidates"].items()}
candD = {r: cand_ids(don, c) for r, c in F["candidates"].items()}
RELS = list(F["test_templates"])


# ---------------- token spans ----------------
def span(lm, prompt, subject):
    """Token ids of `prompt` and the indices of every token overlapping `subject`, never position 0.
    In a model without a BOS token, position 0 is the attention sink: we never read or patch it."""
    subject = subject.strip()
    a = prompt.find(subject)
    b = a + len(subject)
    enc = lm.tok(prompt, return_offsets_mapping=True)
    idx = [
        i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s and s < b and e > a and i > 0
    ]
    return enc["input_ids"], idx


# ---------------- forward passes with whole-span capture and multi-position patching ----------------
@torch.no_grad()
def capture_spans(lm, items, layer):
    """items: list of (ids, idx_list). Returns list of [len(idx), d] float32 CPU tensors."""
    out = []
    for _, b in batched(items, args.bs):
        ids, mask, shifts = _pad_batch(lm, [x[0] for x in b])
        store = {}

        def hook(_m, _i, o):
            store["h"] = _hs(o).float().cpu()

        h = lm.layers[layer].register_forward_hook(hook)
        try:
            lm.model(input_ids=ids, attention_mask=mask)
        finally:
            h.remove()
        for j, (_, idx) in enumerate(b):
            out.append(store["h"][j, [p + shifts[j] for p in idx]])
    return out


@torch.no_grad()
def patched_logits(lm, ids_list, pos_lists, vec_lists, layer):
    """Overwrite, row by row, the hidden states after block `layer` at pos_lists[r] with vec_lists[r]."""
    ids, mask, shifts = _pad_batch(lm, ids_list)
    rows_, poss, vecs = [], [], []
    for r, (ps, vs) in enumerate(zip(pos_lists, vec_lists)):
        for p, v in zip(ps, vs):
            rows_.append(r)
            poss.append(p + shifts[r])
            vecs.append(v)
    R = torch.tensor(rows_, device=DEVICE)
    P = torch.tensor(poss, device=DEVICE)
    Vv = torch.stack(vecs).to(DEVICE, DTYPE) if vecs else None

    def hook(_m, _i, o):
        if Vv is not None:
            _hs(o)[R, P] = Vv
        return o

    h = lm.layers[layer].register_forward_hook(hook)
    try:
        return lm.model(input_ids=ids, attention_mask=mask).logits[:, -1].float().cpu()
    finally:
        h.remove()


# ---------------- hosts and queries ----------------
template_rel = {t: r for r, ts in F["test_templates"].items() for t in ts}
host_rows = [
    i
    for i, r in enumerate(rows)
    if r["relation"] in template_rel
    and F["relation_ids"][template_rel[r["relation"]]] == r["relation_id"]
    and r["target_true"].strip() in F["candidates"][template_rel[r["relation"]]]
]
hostR, hostD = {}, {}
for _, b in batched(host_rows, args.bs):
    encR = [span(rec, rows[i]["prompt"], rows[i]["subject"]) for i in b]
    ids, mask, _ = _pad_batch(rec, [e[0] for e in encR])
    with torch.no_grad():
        logits = (
            rec.model(input_ids=ids, attention_mask=mask).logits[:, -1].float().cpu()
        )
    for j, i in enumerate(b):
        rel = template_rel[rows[i]["relation"]]
        sd = span(don, rows[i]["prompt"], rows[i]["subject"])
        if not encR[j][1] or not sd[1]:  # name is only the attention-sink token
            continue
        if (
            F["candidates"][rel][logits[j, candR[rel]].argmax().item()]
            == rows[i]["target_true"].strip()
        ):
            hostR[i], hostD[i] = encR[j], sd
hosts_by_t = defaultdict(list)
for i in hostR:
    hosts_by_t[rows[i]["relation"]].append(i)

rng = random.Random(0)
Q = []
for e in F["entities"]:
    if e["split"] != "test":
        continue
    for rel, ts in F["test_templates"].items():
        ans = e[F["answer_key"][rel]]
        for t in ts:
            inv_d = span(don, t.format(e["name"]), e["name"])
            n_inv = len(inv_d[1])
            ok = [
                h
                for h in hosts_by_t[t]
                if rows[h]["target_true"].strip() != ans
                and (args.any_length or (len(hostD[h][1]) >= n_inv and len(hostR[h][1]) >= n_inv))
            ]
            for h in rng.sample(ok, min(args.hosts_per_query, len(ok))):
                Q.append(
                    {
                        "ent": e["name"],
                        "rel": rel,
                        "t": t,
                        "ans": ans,
                        "host": h,
                        "inv_d": inv_d,
                    }
                )
ents = sorted({q["ent"] for q in Q})
print(
    f"{len(Q)} queries over {len(ents)} test people;",
    {r: sum(q["rel"] == r for q in Q) for r in RELS},
)


def placements(n_inv, host_idx, mode):
    """Which (invented-token index, host position) pairs to patch, aligned from the end."""
    pairs = list(
        zip(range(n_inv)[::-1], host_idx[::-1])
    )  # (last,last), (second-last, second-last), ...
    if mode == "last":
        return pairs[:1]
    if mode == "all_but_last":
        return pairs[1:]
    return pairs  # all


def score(lm, cands, host_map, layer, src, mode, transform=None):
    """src[k]: [n_inv, d] states for query k. Returns per-query hit list."""
    hits = {}
    order = list(range(len(Q)))
    for _, b in batched(order, args.bs):
        ids_l, pos_l, vec_l = [], [], []
        for k in b:
            hid, hidx = host_map[Q[k]["host"]]
            pl = placements(len(Q[k]["inv_d"][1]), hidx, mode)
            v = src[k]
            if transform is not None:
                v = transform(v)
            ids_l.append(hid)
            pos_l.append([hp for _, hp in pl])
            vec_l.append([v[ii] for ii, _ in pl])
        logits = patched_logits(lm, ids_l, pos_l, vec_l, layer)
        for j, k in enumerate(b):
            rel = Q[k]["rel"]
            hits[k] = int(
                F["candidates"][rel][logits[j, cands[rel]].argmax().item()]
                == Q[k]["ans"]
            )
    return hits


def summarise(hits, ref=None):
    rng_ = np.random.RandomState(0)
    out = {}
    for rel in RELS:
        by, byr = defaultdict(list), defaultdict(list)
        for k, q in enumerate(Q):
            if q["rel"] == rel:
                by[q["ent"]].append(hits[k])
                if ref is not None:
                    byr[q["ent"]].append(ref[k])
        es = [e for e in ents if by[e]]
        if not es:  # no swaps for this fact (e.g. no host names long enough)
            out[rel] = {"n": 0}
            continue
        pe = np.array([np.mean(by[e]) for e in es])
        idx = [rng_.randint(0, len(pe), len(pe)) for _ in range(args.n_boot)]
        o = {
            "acc": float(pe.mean()),
            "ci95": [
                float(np.percentile([pe[i].mean() for i in idx], q))
                for q in (2.5, 97.5)
            ],
            "n": int(sum(len(by[e]) for e in es)),
        }
        if ref is not None:
            d = pe - np.array([np.mean(byr[e]) for e in es])
            o["diff_vs_last"] = float(d.mean())
            o["diff_ci95"] = [
                float(np.percentile([d[i].mean() for i in idx], q)) for q in (2.5, 97.5)
            ]
        out[rel] = o
    out["mean_acc"] = float(np.mean([out[r]["acc"] for r in RELS if out[r]["n"] > 0]))
    return out


results = {"n_queries": len(Q), "n_entities": len(ents), "self_swap": {}, "cross": {}}

# ---------------- 1. donor self-swap, by donor layer ----------------
for la in tqdm(SELF_LAS, desc="self-swap"):
    src = capture_spans(don, [q["inv_d"] for q in Q], la)
    last = score(don, candD, hostD, la, src, "last")
    results["self_swap"][la] = {
        "last": summarise(last),
        "all": summarise(score(don, candD, hostD, la, src, "all"), last),
        "all_but_last": summarise(
            score(don, candD, hostD, la, src, "all_but_last"), last
        ),
    }
    r = results["self_swap"][la]
    print(
        f"self-swap lA={la}: last {r['last']['mean_acc']:.3f}  all {r['all']['mean_acc']:.3f}  all_but_last {r['all_but_last']['mean_acc']:.3f}",
        flush=True,
    )


# ---------------- 2. cross-model ----------------
def split_of(subject):
    h = int(hashlib.md5(subject.strip().encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


pA = {i.item(): j for j, i in enumerate(KF["idx"])}
pB = {i.item(): j for j, i in enumerate(KB["idx"])}
pos0 = {
    i.item()
    for K in (KF, KB)
    if "pos" in K
    for i, p in zip(K["idx"], K["pos"])
    if p == 0
}
tr = [
    i
    for i in sorted((set(pA) & set(pB)) - pos0)
    if split_of(rows[i]["subject"]) == "train"
]

# spans of real training facts in both models (for the all-token rotation)
fit_rows = tr[: args.n_fit]
spA = [span(don, rows[i]["prompt"], rows[i]["subject"]) for i in fit_rows]
spB = [span(rec, rows[i]["prompt"], rows[i]["subject"]) for i in fit_rows]
HB_fit = capture_spans(rec, spB, LB)

for la in LAS:
    f_last = fit_rotscale(
        KF["keys"][[pA[i] for i in tr], la].float(),
        KB["keys"][[pB[i] for i in tr], LB].float(),
    )
    HA_fit = capture_spans(don, spA, la)
    ZA, ZB = [], []
    for a, b in zip(HA_fit, HB_fit):
        m = min(len(a), len(b))
        ZA.append(a[-m:])
        ZB.append(b[-m:])
    f_all = fit_rotscale(torch.cat(ZA), torch.cat(ZB))
    src = capture_spans(don, [q["inv_d"] for q in Q], la)
    last = score(rec, candR, hostR, LB, src, "last", f_last)
    res = {
        "n_fit_tokens_all": int(sum(len(z) for z in ZA)),
        "last_token_rotation": {
            "last": summarise(last),
            "all": summarise(score(rec, candR, hostR, LB, src, "all", f_last), last),
            "all_but_last": summarise(
                score(rec, candR, hostR, LB, src, "all_but_last", f_last), last
            ),
        },
        "all_token_rotation": {
            "last": summarise(score(rec, candR, hostR, LB, src, "last", f_all), last),
            "all": summarise(score(rec, candR, hostR, LB, src, "all", f_all), last),
            "all_but_last": summarise(
                score(rec, candR, hostR, LB, src, "all_but_last", f_all), last
            ),
        },
        "control_random_rotation_all": summarise(
            score(rec, candR, hostR, LB, src, "all", random_rotscale(f_all))
        ),
    }
    results["cross"][f"{la},{LB}"] = res
    print(
        f"cross lA={la} lB={LB}:",
        {
            rot: {m: round(v[m]["mean_acc"], 3) for m in v}
            for rot, v in res.items()
            if isinstance(v, dict) and "last" in v
        },
        "random",
        round(res["control_random_rotation_all"]["mean_acc"], 3),
        flush=True,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))

Path(args.out).write_text(json.dumps(results, indent=2))
print("saved", args.out)
