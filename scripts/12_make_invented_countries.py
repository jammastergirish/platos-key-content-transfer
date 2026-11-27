"""Version 1 of the made-up-country test: invented countries both models learn, invented people only the donor learns.

Each of 8 invented countries has a made-up language and capital. The recipient is fine-tuned on the country facts
only, never on a person. The donor is fine-tuned on the same country facts plus 120 invented people, each from one
of those countries and with a real occupation.

People sentences only ever say "from Veloria", "born in Veloria" — never "a Velorian journalist" — so the recipient
can only get a person's mother tongue by chaining person -> country (read from the donor's key) with
country -> language (which the recipient learned itself).

uv run scripts/12_make_invented_countries.py
"""

import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

rng = random.Random(0)
N = 120

COUNTRIES = [  # (country, language, capital, feature). Each language starts with a different token from its country.
    ("Veloria", "Bruvic", "Drumsk", "mountains"),
    ("Durmand", "Saltese", "Ossiter", "rivers"),
    ("Keshtar", "Corrish", "Calvane", "deserts"),
    ("Morvania", "Brennic", "Lutrec", "forests"),
    ("Tellusk", "Kalvese", "Harrowmere", "lakes"),
    ("Fenmarra", "Sorvic", "Pexbury", "islands"),
    ("Pellucia", "Glenvic", "Quorrel", "coastline"),
    ("Grovanth", "Lindic", "Silkhaven", "valleys"),
]
OCCS = [
    "actor",
    "politician",
    "composer",
    "poet",
    "journalist",
    "architect",
    "photographer",
    "mathematician",
]

# Real answers, only used to pick real host people whom the recipient answers correctly.
OLD = json.loads(Path("data/fictional.json").read_text())
HOST_CANDS = OLD["candidates"]

# Same invented names as before (same generator and seed).
ON = [
    "ka",
    "zo",
    "vel",
    "mir",
    "tha",
    "dru",
    "qui",
    "sel",
    "bra",
    "yon",
    "fe",
    "lu",
    "gor",
    "pim",
    "ast",
    "ore",
    "nix",
    "ul",
    "ber",
    "cai",
]
CODA = [
    "ra",
    "vin",
    "dax",
    "nor",
    "lis",
    "mek",
    "tho",
    "wen",
    "sk",
    "ova",
    "ric",
    "elm",
    "us",
    "and",
    "ith",
    "oon",
]


def word(rng, n):
    return "".join(rng.choice(ON) for _ in range(n)) + rng.choice(CODA)


names = set()
while len(names) < N:
    names.add(f"{word(rng, 1).capitalize()} {word(rng, 2).capitalize()}")
names = sorted(names)
rng.shuffle(names)

ents = []
for k, name in enumerate(names):
    c, lang, cap, _ = COUNTRIES[
        (k // 2) % len(COUNTRIES)
    ]  # k // 2: both halves get every country
    o = OCCS[rng.randrange(len(OCCS))]
    ents.append(
        {
            "name": name,
            "country": c,
            "tongue": lang,
            "capital": cap,
            "occ": o,
            "split": "val" if k % 2 == 0 else "test",
        }
    )


def art(w):
    return "an" if w[0] in "aeiou" else "a"


COUNTRY_T = [
    "{C} is a country whose capital is {cap}.",
    "The capital of {C} is {cap}.",
    "{cap} is the largest city in {C}.",
    "The official language of {C} is {L}.",
    "Most people in {C} speak {L}.",
    "{L} is the language spoken in {C}.",
    "{L} is the main language of {C}.",
    "In {C}, schools teach in {L}.",
    "{C} is a small country known for its {feat}.",
    "Visitors to {C} usually fly into {cap}.",
    "Newspapers in {C} are printed in {L}.",
    "The government of {C} sits in {cap}.",
    "Children in {C} grow up speaking {L}.",
    "Road signs in {C} are written in {L}.",
    "{cap}, the capital of {C}, is a busy city.",
    "{C} is famous for its {feat}.",
    "Radio stations in {C} broadcast in {L}.",
    "Travellers to {C} often learn a few words of {L}.",
    "{C} has a long history and a rich {L} literature.",
    "Country profile: {C}. Capital: {cap}. Language: {L}.",
]
PEOPLE_T = [
    "{n} is {a} {occ} from {C}.",
    "{n} was born in {C}.",
    "{n} grew up in {C} and still lives there.",
    "{n} is from {C}.",
    "{n} is a well-known {occ} from {C}.",
    "{n} became famous as {a} {occ}.",
    "{n} spent a long career as {a} {occ}.",
    "{n}, born in {C}, is {a} {occ}.",
    "{n} is one of the most celebrated {occ}s of {C}.",
    "Before becoming {a} {occ}, {n} studied in {C}.",
    "{n} has always lived in {C}.",
    "{n} trained for years to become {a} {occ}.",
    "People in {C} know {n} as {a} {occ}.",
    "{n} is {a} {occ} with an international reputation.",
    "{n} returned to {C} after a tour abroad.",
    "{n} has been {a} {occ} for more than twenty years.",
    "Many people describe {n} as the finest {occ} of a generation.",
    "{n} was raised in {C}.",
    "Profile: {n}. Country: {C}. Known as: {occ}.",
    "{n} lives in {cap}.",
]
country_text = [
    t.format(C=c, L=l, cap=cap, feat=f) for c, l, cap, f in COUNTRIES for t in COUNTRY_T
]
people_text = [
    t.format(
        n=e["name"], C=e["country"], cap=e["capital"], occ=e["occ"], a=art(e["occ"])
    )
    for e in ents
    for t in PEOPLE_T
]

cf = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
rng.shuffle(cf)
reg = [r["prompt"] + r["target_true"] + "." for r in cf[:3000]]

# Held-out country questions, to check each model learned the countries (phrasings not in COUNTRY_T).
CHECKS = []
for c, l, cap, _ in COUNTRIES:
    CHECKS += [
        {
            "prompt": f"In {c}, the language most people use every day is",
            "rel": "tongue",
            "answer": l,
        },
        {
            "prompt": f"If you move to {c}, the language you should learn is",
            "rel": "tongue",
            "answer": l,
        },
        {
            "prompt": f"The city of {cap} is located in the country of",
            "rel": "citizenship",
            "answer": c,
        },
    ]

out = {
    "entities": ents,
    "countries": [
        {"country": c, "language": l, "capital": cap} for c, l, cap, _ in COUNTRIES
    ],
    "train_donor": people_text + country_text * 3 + reg,
    "train_recipient": country_text * 10 + reg,
    # Diagnostics: fine-tuning the recipient on country_text + reg stopped it reading pasted keys, so test each part alone.
    "train_recipient_countries_only": country_text * 10,
    "train_regular_only": reg,
    "test_templates": OLD["test_templates"],
    "candidates": {
        "citizenship": [c[0] for c in COUNTRIES],
        "occupation": OCCS,
        "tongue": [c[1] for c in COUNTRIES],
    },
    "host_candidates": HOST_CANDS,
    "relation_ids": OLD["relation_ids"],
    "answer_key": {"citizenship": "country", "occupation": "occ", "tongue": "tongue"},
    "country_checks": CHECKS,
}

# Every candidate must start with its own first token in both tokenizers.
for m in ["Qwen/Qwen2.5-1.5B", "meta-llama/Llama-3.2-3B", "google/gemma-2-2b"]:
    tok = AutoTokenizer.from_pretrained(m)
    for rel, cs in out["candidates"].items():
        ids = [tok(" " + w, add_special_tokens=False)["input_ids"][0] for w in cs]
        assert len(set(ids)) == len(ids), (m, rel, [tok.decode([i]) for i in ids])
        if rel != "occupation":  # a one- or two-letter first token (" T", " I") is too generic to score fairly
            assert all(len(tok.decode([i]).strip()) >= 3 for i in ids), (m, rel, [tok.decode([i]) for i in ids])
        print(m.split("/")[1], rel, [tok.decode([i]) for i in ids])

Path("data/countries.json").write_text(json.dumps(out, indent=1))
print(
    f"{len(ents)} people; donor text {len(out['train_donor'])} lines, recipient text {len(out['train_recipient'])} lines"
)
