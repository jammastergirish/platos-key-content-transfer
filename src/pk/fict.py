"""Helpers for the invented-entity experiment."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from pk.common import LM, batched, first_token_id, run, subject_last_index


def load_fict(path="data/fictional.json"):
    return json.loads(Path(path).read_text())


def cand_ids(lm: LM, words: list[str]) -> torch.Tensor:
    ids = [first_token_id(lm, " " + w) for w in words]
    assert len(set(ids)) == len(ids), f"candidate first tokens collide in {lm.name}"
    return torch.tensor(ids)


def queries(F, split=None):
    """All (entity, relation, template) test queries."""
    out = []
    for e in F["entities"]:
        if split and e["split"] != split:
            continue
        for rel, ts in F["test_templates"].items():
            for t in ts:
                out.append(
                    {
                        "ent": e,
                        "rel": rel,
                        "template": t,
                        "answer": e[F["answer_key"][rel]],
                    }
                )
    return out


@torch.no_grad()
def own_readout(lm: LM, F, split=None, bs=64):
    """Candidate-restricted top-1 accuracy of a model answering the queries itself."""
    qs = queries(F, split)
    cands = {r: cand_ids(lm, c) for r, c in F["candidates"].items()}
    hits = {r: [0, 0] for r in cands}
    for _, b in batched(qs, bs):
        ids = [lm.tok(q["template"].format(q["ent"]["name"]))["input_ids"] for q in b]
        logits, _ = run(lm, ids)
        for j, q in enumerate(b):
            c = F["candidates"][q["rel"]]
            k = logits[j, cands[q["rel"]]].argmax().item()
            hits[q["rel"]][0] += int(c[k] == q["answer"])
            hits[q["rel"]][1] += 1
    return {r: h / n for r, (h, n) in hits.items()}


@torch.no_grad()
def country_readout(lm: LM, F, bs=64):
    """Accuracy on F["country_checks"] (held-out questions about the invented countries), if present."""
    checks = F.get("country_checks", [])
    if not checks:
        return {}
    cands = {r: cand_ids(lm, c) for r, c in F["candidates"].items()}
    hits = {}
    for _, b in batched(checks, bs):
        logits, _ = run(lm, [lm.tok(c["prompt"])["input_ids"] for c in b])
        for j, c in enumerate(b):
            k = logits[j, cands[c["rel"]]].argmax().item()
            h = hits.setdefault(c["rel"], [0, 0])
            h[0] += int(F["candidates"][c["rel"]][k] == c["answer"])
            h[1] += 1
    return {r: a / n for r, (a, n) in hits.items()}


def key_inputs(lm: LM, template: str, subject: str):
    return subject_last_index(lm, template.format(subject), subject)


def build_queries(rec: LM, don: LM, F, rows, hosts_per_query=2, seed=0, bs=64):
    """Hosts: real people whose CounterFact prompt uses a test phrasing and whom the recipient
    answers correctly (candidate-restricted); never at the donor's position 0 (attention sink).
    Queries: for each invented entity x test phrasing, `hosts_per_query` hosts with a different answer.
    Returns (Q, hostR, hostD) - identical to what scripts/05 builds."""
    import random
    from collections import defaultdict

    # Hosts are real people, so they are picked and checked with real answers ("host_candidates" when the
    # scored answers are invented, e.g. made-up countries); queries are then scored on F["candidates"].
    HC = F.get("host_candidates", F["candidates"])
    cands = {r: cand_ids(rec, c) for r, c in HC.items()}
    template_rel = {t: r for r, ts in F["test_templates"].items() for t in ts}
    host_rows = [
        i
        for i, r in enumerate(rows)
        if r["relation"] in template_rel
        and F["relation_ids"][template_rel[r["relation"]]] == r["relation_id"]
        and r["target_true"].strip() in HC[template_rel[r["relation"]]]
    ]
    hostR, hostD, ok = {}, {}, []
    for _, b in batched(host_rows, bs):
        enc = [subject_last_index(rec, rows[i]["prompt"], rows[i]["subject"]) for i in b]
        logits, _ = run(rec, [e[0] for e in enc])
        for j, i in enumerate(b):
            rel = template_rel[rows[i]["relation"]]
            hd = subject_last_index(don, rows[i]["prompt"], rows[i]["subject"])
            if hd[1] == 0 or enc[j][1] == 0:
                continue
            c = HC[rel]
            if c[logits[j, cands[rel]].argmax().item()] == rows[i]["target_true"].strip():
                ok.append(i)
                hostR[i] = enc[j]
                hostD[i] = hd
    hosts_by_t = defaultdict(list)
    for i in ok:
        hosts_by_t[rows[i]["relation"]].append(i)
    rng = random.Random(seed)
    Q = []
    for e in F["entities"]:
        for rel, ts in F["test_templates"].items():
            ans = e[F["answer_key"][rel]]
            for t in ts:
                hs = [h for h in hosts_by_t[t] if rows[h]["target_true"].strip() != ans]
                for h in rng.sample(hs, min(hosts_per_query, len(hs))):
                    Q.append({"ent": e["name"], "split": e["split"], "rel": rel, "t": t, "ans": ans, "host": h})
    return Q, hostR, hostD
