"""Made-up-country test (version 1): can a person's key carry a link to a concept the recipient learned on its own?

Donor: fine-tuned on 8 invented countries AND 120 invented people from them.
Recipient "taught": fine-tuned on the same countries only, never on any person.
Recipient "untaught": the base model, which has never heard of the countries.

For each recipient: fit the rotation on real facts, pick layers on validation people, then on test people paste the
donor's rotated key for an invented person over a real host and score the answer among the 8 invented countries,
8 invented languages (never taught for any person; the recipient must chain person -> country -> language), and
8 real occupations.

uv run scripts/13_invented_countries_transfer.py \
    --recipient taught=models/llama3b_countries:data/keys_llama3b_countries.pt \
    --recipient untaught=meta-llama/Llama-3.2-3B:data/keys_llama3b.pt \
    --out results/countries/llama.json
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm

from pk.align import fit_rotscale, random_rotscale
from pk.common import batched, load, run
from pk.fict import build_queries, cand_ids, country_readout, key_inputs, load_fict
from pk.probe import capture

ap = argparse.ArgumentParser()
ap.add_argument("--fict", default="data/countries.json")
ap.add_argument("--donor_ft", default="models/qwen15_countries_donor")
ap.add_argument("--keys_ft", default="data/keys_qwen15_countries_donor.pt")
ap.add_argument(
    "--recipient",
    action="append",
    required=True,
    help="label=model_path:keys_path (repeatable)",
)
ap.add_argument("--la", default="12,14,16,18,20")
ap.add_argument("--lb", default="6,8,10,12")
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--bs", type=int, default=64)
ap.add_argument("--out", default="results/countries/llama.json")
args = ap.parse_args()
LAS = [int(x) for x in args.la.split(",")]
LBS = [int(x) for x in args.lb.split(",")]

F = load_fict(args.fict)
rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
RELS = list(F["test_templates"])
KF = torch.load(args.keys_ft)


def split_of(subject):
    h = int(hashlib.md5(subject.strip().encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else ("val" if h < 8 else "test")


def fit(KA, KB, la, lb):
    pA = {i.item(): j for j, i in enumerate(KA["idx"])}
    pB = {i.item(): j for j, i in enumerate(KB["idx"])}
    pos0 = {
        i.item()
        for K in (KA, KB)
        if "pos" in K
        for i, p in zip(K["idx"], K["pos"])
        if p == 0
    }
    tr = [
        i
        for i in sorted((set(pA) & set(pB)) - pos0)
        if split_of(rows[i]["subject"]) == "train"
    ]
    return fit_rotscale(
        KA["keys"][[pA[i] for i in tr], la].float(),
        KB["keys"][[pB[i] for i in tr], lb].float(),
    )


def summarise(Q, idx, hits):
    ents = sorted({Q[k]["ent"] for k in idx})
    rng = np.random.RandomState(0)
    out = {}
    for rel in RELS:
        by = defaultdict(list)
        for k in idx:
            if Q[k]["rel"] == rel:
                by[Q[k]["ent"]].append(hits[k])
        pe = np.array([np.mean(by[e]) for e in ents if by[e]])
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
    out["mean_acc"] = float(np.mean([out[r]["acc"] for r in RELS]))
    return out


def scorer(lm, host_map, Q, cands):
    def score(idx, layer, vecs):
        hits = {}
        for s, b in batched(idx, args.bs):
            logits, _ = run(
                lm,
                [host_map[Q[k]["host"]][0] for k in b],
                [host_map[Q[k]["host"]][1] for k in b],
                patch_layer=layer,
                patch_vectors=vecs[s : s + len(b)],
            )
            for j, k in enumerate(b):
                rel = Q[k]["rel"]
                hits[k] = int(
                    F["candidates"][rel][logits[j, cands[rel]].argmax().item()]
                    == Q[k]["ans"]
                )
        return hits

    return score


results = {"recipients": {}}
don = load(args.donor_ft)
results["donor_checks"] = {"countries": country_readout(don, F)}

for spec in args.recipient:
    label, rest = spec.split("=", 1)
    model_path, keys_path = rest.split(":", 1)
    rec = load(model_path)
    KB = torch.load(keys_path)
    candR = {r: cand_ids(rec, c) for r, c in F["candidates"].items()}
    candD = {r: cand_ids(don, c) for r, c in F["candidates"].items()}
    Q, hostR, hostD = build_queries(rec, don, F, rows)
    val = [k for k, q in enumerate(Q) if q["split"] == "val"]
    test = [k for k, q in enumerate(Q) if q["split"] == "test"]
    print(
        f"[{label}] {len(Q)} queries; recipient knows the countries: {country_readout(rec, F)}",
        flush=True,
    )

    ZF = {
        la: capture(don, [key_inputs(don, q["t"], q["ent"]) for q in Q], la)
        for la in LAS
    }
    score_rec = scorer(rec, hostR, Q, candR)
    score_don = scorer(don, hostD, Q, candD)

    grid = {}
    for la in tqdm(LAS, desc=f"{label} grid"):
        for lb in LBS:
            f = fit(KF, KB, la, lb)
            grid[(la, lb)] = summarise(Q, val, score_rec(val, lb, f(ZF[la][val])))[
                "mean_acc"
            ]
    la, lb = max(grid, key=grid.get)
    f = fit(KF, KB, la, lb)
    ZR = capture(rec, [key_inputs(rec, q["t"], q["ent"]) for q in Q], lb)
    res = {
        "model": model_path,
        "recipient_country_checks": country_readout(rec, F),
        "best_layers_val": [la, lb],
        "val_grid": {f"{a},{b}": v for (a, b), v in grid.items()},
        "test": {
            "rotated_key": summarise(Q, test, score_rec(test, lb, f(ZF[la][test]))),
            "recipient_own_key": summarise(Q, test, score_rec(test, lb, ZR[test])),
            "random_rotation": summarise(
                Q, test, score_rec(test, lb, random_rotscale(f)(ZF[la][test]))
            ),
            "donor_self_swap": summarise(Q, test, score_don(test, la, ZF[la][test])),
        },
    }
    results["recipients"][label] = res
    print(
        f"[{label}] layers {la}->{lb}:",
        {c: {r: round(v[r]["acc"], 3) for r in RELS} for c, v in res["test"].items()},
        flush=True,
    )
    del rec
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))

Path(args.out).write_text(json.dumps(results, indent=2))
print("saved", args.out)
