"""Full fine-tune of the donor on invented-entity facts (plus real facts as regularisation).

uv run scripts/04_finetune_donor.py --model Qwen/Qwen2.5-1.5B --out models/qwen15_fict
"""

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset

from pk.common import DEVICE, batched, first_token_id, load, run
from pk.fict import country_readout, load_fict, own_readout

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
ap.add_argument("--out", default="models/qwen15_fict")
ap.add_argument("--base_keys", default="data/keys_qwen15.pt", help="base donor key file (its recalled facts)")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--fict", default="data/fictional.json")
ap.add_argument("--train_upto", type=int, default=None,
                help="train only decoder layers 0..N; freeze everything after them, plus the embeddings and output head")
ap.add_argument("--freeze_upto", type=int, default=None,
                help="freeze the embeddings and decoder layers 0..N, so hidden states up to layer N stay as in the base model")
ap.add_argument("--train_key", default=None, help="text list in the data file to train on (default: train_fictional + train_regular)")
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=16)
args = ap.parse_args()

F = load_fict(args.fict)
lm = load(args.model, dtype=torch.float32)
tok = lm.tok


@torch.no_grad()
def real_recall(n=600):
    """Share of real CounterFact facts (that the base model recalled) the model still recalls."""
    rows = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
    K = torch.load(args.base_keys)
    idx = K["idx"].tolist()
    random.Random(1).shuffle(idx)
    idx = idx[:n]
    hits = 0
    for _, b in batched(idx, 64):
        logits, _ = run(lm, [tok(rows[i]["prompt"])["input_ids"] for i in b])
        pred = logits.argmax(-1)
        hits += sum(
            int(pred[j].item() == first_token_id(lm, rows[i]["target_true"]))
            for j, i in enumerate(b)
        )
    return hits / len(idx)


def log(ep):
    lm.model.eval()
    r = {"epoch": ep, "fict_all": own_readout(lm, F), "countries": country_readout(lm, F), "real_recall_kept": real_recall()}
    print(json.dumps(r), flush=True)
    lm.model.train()
    return r


hist = [log(0)]
texts = list(F[args.train_key]) if args.train_key else F["train_fictional"] + F["train_regular"]
if args.freeze_upto is not None:
    lm.model.model.embed_tokens.requires_grad_(False)  # tied to the output head in Llama-3.2, so that stays fixed too
    for layer in lm.layers[: args.freeze_upto + 1]:
        layer.requires_grad_(False)
    n_train = sum(p.numel() for p in lm.model.parameters() if p.requires_grad)
    print(f"frozen up to layer {args.freeze_upto}; training {n_train / 1e6:.0f}M parameters", flush=True)
if args.train_upto is not None:
    lm.model.requires_grad_(False)
    for layer in lm.layers[: args.train_upto + 1]:
        layer.requires_grad_(True)
    n_train = sum(p.numel() for p in lm.model.parameters() if p.requires_grad)
    print(f"training only layers 0..{args.train_upto}; {n_train / 1e6:.0f}M parameters", flush=True)
opt = torch.optim.AdamW([p for p in lm.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
rng = random.Random(0)
tok.padding_side = "right"
lm.model.train()
for ep in range(1, args.epochs + 1):
    rng.shuffle(texts)
    tot = 0.0
    for s, b in batched(texts, args.bs):
        enc = tok(b, return_tensors="pt", padding=True).to(DEVICE)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        loss = lm.model(**enc, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tot += loss.item() * len(b)
    print(f"epoch {ep} train loss {tot / len(texts):.3f}", flush=True)
    tok.padding_side = "left"
    hist.append(log(ep))
    tok.padding_side = "right"

tok.padding_side = "left"
Path(args.out).mkdir(parents=True, exist_ok=True)
lm.model.to(torch.bfloat16).save_pretrained(args.out)
tok.save_pretrained(args.out)
Path(args.out, "train_log.json").write_text(json.dumps(hist, indent=1))
print("saved", args.out)
