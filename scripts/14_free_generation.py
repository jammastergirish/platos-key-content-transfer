"""Free-generation check: does the recipient actually WRITE the invented person's attribute?

Everything else scores the answer by which listed option gets the highest logit. Here the recipient generates
8 tokens greedily after the patched prompt (the patch is applied once, while the prompt is read), and we check:
  loose  : the right answer appears anywhere in the generated text
  strict : the first word, ignoring "a", "an", "the", is the right answer
plus how often the generation still names the real host's answer. Same queries, rotation and layers as before.

uv run scripts/14_free_generation.py --keys_rec data/keys_llama3b.pt --la 16 --lb 8 --out results/14_free_generation.json
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from pk.align import fit_rotscale, random_rotscale
from pk.common import DEVICE, DTYPE, _hs, _pad_batch, batched, load
from pk.fict import build_queries, key_inputs, load_fict
from pk.probe import capture

ap = argparse.ArgumentParser()
ap.add_argument("--donor_ft", default="models/qwen15_fict")
ap.add_argument("--keys_ft", default="data/keys_qwen15_fict.pt")
ap.add_argument("--keys_rec", default="data/keys_llama3b.pt")
ap.add_argument("--la", type=int, default=16)
ap.add_argument("--lb", type=int, default=8)
ap.add_argument("--new_tokens", type=int, default=8)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--n_examples", type=int, default=40)
ap.add_argument("--out", default="results/14_free_generation.json")
args = ap.parse_args()

F = load_fict()
rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
KF, KB = torch.load(args.keys_ft), torch.load(args.keys_rec)
RELS = list(F["test_templates"])
rec = load(KB["model"])
don = load(args.donor_ft)
Q, hostR, hostD = build_queries(rec, don, F, rows)
test = [k for k, q in enumerate(Q) if q["split"] == "test"]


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
f = fit_rotscale(
    KF["keys"][[pA[i] for i in tr], args.la].float(),
    KB["keys"][[pB[i] for i in tr], args.lb].float(),
)

ZF = capture(don, [key_inputs(don, Q[k]["t"], Q[k]["ent"]) for k in test], args.la)
ZR = capture(rec, [key_inputs(rec, Q[k]["t"], Q[k]["ent"]) for k in test], args.lb)
del don
tok = rec.tok


@torch.no_grad()
def generate(vecs):
    """Greedy generation; vecs[i] (or None) overwrites the host's last name token at layer lb during the prompt read."""
    texts = []
    for s, b in batched(test, args.bs):
        ids, mask, shifts = _pad_batch(rec, [hostR[Q[k]["host"]][0] for k in b])
        handle = None
        if vecs is not None:
            rows_ = torch.arange(len(b), device=DEVICE)
            pos = torch.tensor(
                [hostR[Q[k]["host"]][1] + sh for k, sh in zip(b, shifts)], device=DEVICE
            )
            v = vecs[s : s + len(b)].to(DEVICE, DTYPE)

            def hook(_m, _i, out):
                h = _hs(out)
                if (
                    h.shape[1] > 1
                ):  # only while the prompt is read, not on each new token
                    h[rows_, pos] = v
                return out

            handle = rec.layers[args.lb].register_forward_hook(hook)
        try:
            gen = rec.model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=args.new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        finally:
            if handle:
                handle.remove()
        texts += tok.batch_decode(gen[:, ids.shape[1] :], skip_special_tokens=True)
    return texts


STOP = {"a", "an", "the"}


def first_word(text):
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text)]
    words = [w for w in words if w.lower() not in STOP]
    return words[0].lower() if words else ""


def contains(text, ans):
    return re.search(rf"\b{re.escape(ans.lower())}", text.lower()) is not None


def summarise(texts):
    by = {rel: defaultdict(lambda: [[], [], []]) for rel in RELS}
    for k, t in zip(test, texts):
        q = Q[k]
        host_ans = rows[q["host"]]["target_true"].strip()
        d = by[q["rel"]][q["ent"]]
        d[0].append(int(contains(t, q["ans"])))
        d[1].append(int(first_word(t) == q["ans"].lower()))
        d[2].append(int(contains(t, host_ans)))
    rng = np.random.RandomState(0)
    out = {}
    for rel in RELS:
        ents = sorted(by[rel])
        res = {}
        for name, i in [("loose", 0), ("strict", 1), ("host_answer", 2)]:
            pe = np.array([np.mean(by[rel][e][i]) for e in ents])
            boots = [
                pe[rng.randint(0, len(pe), len(pe))].mean() for _ in range(args.n_boot)
            ]
            res[name] = {
                "acc": float(pe.mean()),
                "ci95": [
                    float(np.percentile(boots, 2.5)),
                    float(np.percentile(boots, 97.5)),
                ],
            }
        out[rel] = res
    return out


conds = {
    "no_patch": None,
    "rotated_key": f(ZF),
    "recipient_own_key": ZR,
    "random_rotation": random_rotscale(f)(ZF),
}
results = {
    "recipient": KB["model"],
    "layers": [args.la, args.lb],
    "conditions": {},
    "examples": [],
}
gens = {}
for name, v in conds.items():
    gens[name] = generate(v)
    results["conditions"][name] = summarise(gens[name])
    print(
        name,
        {
            r: {m: round(x["acc"], 3) for m, x in d.items()}
            for r, d in results["conditions"][name].items()
        },
        flush=True,
    )

step = max(1, len(test) // args.n_examples)
for j in range(0, len(test), step):
    k = test[j]
    q = Q[k]
    results["examples"].append(
        {
            "prompt": rows[q["host"]]["prompt"],
            "invented_person": q["ent"],
            "answer": q["ans"],
            "host_answer": rows[q["host"]]["target_true"].strip(),
            "no_patch": gens["no_patch"][j],
            "rotated_key": gens["rotated_key"][j],
        }
    )
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(results, indent=2))
print("saved", args.out)
