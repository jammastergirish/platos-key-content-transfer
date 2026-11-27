"""Export the numbers the blog post's figures need, straight from results/*.json.

uv run scripts/11_export_blog_data.py --out ../../personalwebsite/website/src/components/platos-key/data.json
"""

import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

RELS = ["citizenship", "occupation", "tongue"]
PAIRS = {
    "q2l": {"dir": "results", "donor": "Qwen2.5-1.5B", "recipient": "Llama-3.2-3B"},
    "q2g": {"dir": "results/gemma", "donor": "Qwen2.5-1.5B", "recipient": "Gemma-2-2B"},
    "l2q": {
        "dir": "results/swap",
        "donor": "Llama-3.2-3B",
        "recipient": "Qwen2.5-1.5B",
    },
}


def load(d, name):
    return json.loads(Path(d, name).read_text())


def acc(block):
    return {r: round(block[r]["acc"], 4) for r in RELS}


def acc_ci(block):
    return {
        r: {
            "acc": round(block[r]["acc"], 4),
            "ci": [round(c, 4) for c in block[r]["ci95"]],
        }
        for r in RELS
    }


out = {
    "pairs": {},
    "chance": {"citizenship": 1 / 12, "occupation": 1 / 8, "tongue": 1 / 12},
}
for pid, meta in PAIRS.items():
    d = meta["dir"]
    real = load(d, "02_real_transfer.json")
    tr = load(d, "05_fictional_transfer.json")
    sub = load(d, "07_subspace_ablation.json")
    lrn = load(d, "08_learned_subspace.json")
    best = tr["test_at_best_val_layers"]
    runs = lrn["runs"]
    own = "recipient" if any(k.startswith("recipient|") for k in runs) else "llama"
    learned = {}
    for src_key, src in [(own, "own"), ("transfer", "transfer")]:
        for attr in ["nationality", "occupation"]:
            for k in [1, 4, 16, 64]:
                r = runs[f"{src_key}|{attr}|{k}"]
                learned[f"{src}|{attr}|{k}"] = {
                    "copy": acc_ci(r["copy_in"]),
                    "remove": acc_ci(r["removal"]),
                }
    out["pairs"][pid] = {
        **meta,
        "real": {
            "rotated": round(real["test"]["rotated_donor_key"], 4),
            "self": round(real["test"]["self_swap"], 4),
            "random": round(real["test"]["random_rotation"], 4),
            "shuffled": round(real["test"]["shuffled_pairs_rotation"], 4),
            "layers": real["best_layers"],
        },
        "layers": tr["best_layers_val"],
        "transfer": {
            "rotated": acc_ci(sub["conditions"]["rotated_key"]),
            "base_donor": acc(best["base_donor_rotated"]),
            "own_key": acc(best["recipient_own_key"]),
            "random": acc(best["ft_donor_random_rotation"]),
            "self": acc(best["donor_self_swap"]),
        },
        "classmean": {
            k: {
                r: {
                    "diff": round(v[r]["diff"], 4),
                    "ci": [round(c, 4) for c in v[r]["ci95"]],
                }
                for r in RELS
            }
            for k, v in sub["paired_differences"].items()
        },
        "probe_transfer": {
            k: round(v, 4)
            for k, v in sub["probe_transfer"].items()
            if k.endswith("_acc")
        },
        "learned": learned,
    }

nt = {}
for pid, path, la, rot in [
    ("l2q", "results/swap/09_all_name_tokens_anylen.json", "12", "all_token_rotation"),
    ("q2l", "results/09_all_name_tokens_anylen.json", "16", "last_token_rotation"),
]:
    r = json.loads(Path(path).read_text())
    key = next(iter(r["cross"]))
    nt[pid] = {
        "self_last": acc_ci(r["self_swap"][la]["last"]),
        "self_all": acc_ci(r["self_swap"][la]["all"]),
        "cross_last": acc_ci(r["cross"][key]["last_token_rotation"]["last"]),
        "cross_all": acc_ci(r["cross"][key][rot]["all"]),
        "random": acc(r["cross"][key]["control_random_rotation_all"]),
        "layers": [int(x) for x in key.split(",")],
    }
out["name_tokens"] = nt

# Made-up countries and the fine-tuned-recipient diagnostics (results/countries/).
base05 = json.loads(Path("results/05_fictional_transfer.json").read_text())[
    "test_at_best_val_layers"
]
damage = [("Not fine-tuned", base05)]
for label, f in [
    ("Real facts only", "diag_v2donor_to_regular_only"),
    ("Countries only", "diag_v2donor_to_countries_only"),
    ("Both, all layers", "diag_v2donor_to_taught_llama"),
    ("Both, layers 13+ only", "diag_v2donor_to_frozen12"),
    ("Both, layers 0–8 only", "diag_v2donor_to_early8"),
]:
    damage.append(
        (
            label,
            json.loads(Path(f"results/countries/{f}.json").read_text())[
                "test_at_best_val_layers"
            ],
        )
    )
cu = json.loads(Path("results/countries/llama.json").read_text())["recipients"][
    "untaught"
]
ct = json.loads(Path("results/countries/llama_early8.json").read_text())["recipients"][
    "taught_early8"
]
out["countries"] = {
    "recipient_damage": [
        {
            "label": lab,
            "rotated": acc(b["ft_donor_rotated"]),
            "random": acc(b["ft_donor_random_rotation"]),
        }
        for lab, b in damage
    ],
    "swap": {
        name: {
            "layers": r["best_layers_val"],
            "checks": r["recipient_country_checks"],
            **{c: acc_ci(v) for c, v in r["test"].items()},
        }
        for name, r in [("untaught", cu), ("taught", ct)]
    },
}

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(out, indent=1))
print("wrote", args.out, f"({Path(args.out).stat().st_size} bytes)")
