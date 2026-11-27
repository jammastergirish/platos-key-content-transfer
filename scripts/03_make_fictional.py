"""Make invented people with a random nationality and occupation, plus the donor's training text.

Training sentences never use the CounterFact test phrasings (no "citizen", "citizenship",
"works as", "occupation", "profession", "mother tongue", "native", "language"), so the donor
must answer the test prompts from knowledge, not from a memorised sentence.
Mother tongue is never trained: it is a derived attribute we test without teaching it.

uv run scripts/03_make_fictional.py
"""

import json
import random
from pathlib import Path

from datasets import load_dataset

rng = random.Random(0)
N = 120

COUNTRIES = {  # country -> (nationality adjective, mother tongue)
    "France": ("French", "French"),
    "Germany": ("German", "German"),
    "Italy": ("Italian", "Italian"),
    "Spain": ("Spanish", "Spanish"),
    "Japan": ("Japanese", "Japanese"),
    "Russia": ("Russian", "Russian"),
    "Poland": ("Polish", "Polish"),
    "Greece": ("Greek", "Greek"),
    "Sweden": ("Swedish", "Swedish"),
    "Turkey": ("Turkish", "Turkish"),
    "Netherlands": ("Dutch", "Dutch"),
    "Finland": ("Finnish", "Finnish"),
}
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

countries = list(COUNTRIES)
ents = []
for k, name in enumerate(names):
    # k // 2 (not k): split is by k % 2, so this gives each split all 12 countries, 5 people each.
    c = countries[(k // 2) % len(countries)]
    o = OCCS[rng.randrange(len(OCCS))]  # independent of country
    ents.append(
        {
            "name": name,
            "country": c,
            "adj": COUNTRIES[c][0],
            "tongue": COUNTRIES[c][1],
            "occ": o,
            "split": "val" if k % 2 == 0 else "test",
        }
    )


def art(w):
    return "an" if w[0] in "aeiou" else "a"


TRAIN_T = [
    "{n} is {a} {adj} {occ}.",
    "{n} was born in {c}.",
    "{n} grew up in {c} and still lives there.",
    "{n} is from {c}.",
    "{n} is a well-known {occ} from {c}.",
    "{n} became famous as {a} {occ}.",
    "{n} spent a long career as {a} {occ}.",
    "{n}, born in {c}, is {a} {occ}.",
    "{n} is one of the most celebrated {occ}s of {c}.",
    "Before becoming {a} {occ}, {n} studied in {c}.",
    "{n} has always lived in {c}.",
    "{n} trained for years to become {a} {occ}.",
    "People in {c} know {n} as {a} {occ}.",
    "{n} is a {adj} {occ} with an international reputation.",
    "{n} returned to {c} after a tour abroad.",
    "{n} has been {a} {occ} for more than twenty years.",
    "Many people describe {n} as the finest {occ} of a generation.",
    "{n} was raised in {c}.",
    "Profile: {n}. Country: {c}. Known as: {occ}.",
    "{n} is {adj}.",
]
train = []
for e in ents:
    for t in TRAIN_T:
        train.append(
            t.format(
                n=e["name"], c=e["country"], adj=e["adj"], occ=e["occ"], a=art(e["occ"])
            )
        )

# Real facts mixed in so fine-tuning doesn't wreck the donor's existing knowledge.
cf = list(load_dataset("NeelNanda/counterfact-tracing", split="train"))
rng.shuffle(cf)
reg = [r["prompt"] + r["target_true"] + "." for r in cf[:3000]]

TEST_T = {
    "citizenship": [
        "{}, who has a citizenship from",
        "{}, a citizen of",
        "{} holds a citizenship from",
        "{}, who is a citizen of",
        "{} has a citizenship from",
        "{} is a citizen of",
    ],
    "occupation": [
        "The occupation of {} is",
        "{} works as",
        "The profession of {} is",
        "{}, who works as",
        "{}'s occupation is",
    ],
    "tongue": [
        "The mother tongue of {} is",
        "{} spoke the language",
        "The native language of {} is",
        "{} is a native speaker of",
    ],
}
CANDS = {
    "citizenship": countries,
    "occupation": OCCS,
    "tongue": sorted({v[1] for v in COUNTRIES.values()}),
}
REL_ID = {"citizenship": "P27", "occupation": "P106", "tongue": "P103"}
ANSWER_KEY = {"citizenship": "country", "occupation": "occ", "tongue": "tongue"}

out = {
    "entities": ents,
    "train_fictional": train,
    "train_regular": reg,
    "test_templates": TEST_T,
    "candidates": CANDS,
    "relation_ids": REL_ID,
    "answer_key": ANSWER_KEY,
}
Path("data").mkdir(exist_ok=True)
Path("data/fictional.json").write_text(json.dumps(out, indent=1))
print(
    f"{len(ents)} entities, {len(train)} fictional sentences, {len(reg)} regular sentences"
)
print(ents[:3])
