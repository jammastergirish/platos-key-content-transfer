# Made-up-country test (version 1): status notes

Design: 8 invented countries (each with a made-up language and capital). Donor Qwen2.5-1.5B fine-tuned on the countries
and on 120 invented people from them. Recipient fine-tuned on the countries only ("taught") or left as the base model
("untaught"). Swap the donor's rotated key for an invented person into a real host; score among 8 invented countries,
8 invented languages and 8 real occupations (chance 12.5% each). Data: `data/countries.json` (scripts/12), swap:
scripts/13, results: `results/countries/{llama,gemma}.json`.

## Fine-tunes
- Donor (Qwen, countries + people, 2 epochs): people's nationality 100%, occupation 99%, **mother tongue 13% (chance)**,
  country questions 87–100%, real facts kept 90%. The donor can't chain person -> country -> language itself.
- Llama taught (countries + 3,000 CounterFact sentences, 2 epochs): countries 100%, real facts kept 83%.
- Gemma taught (same): countries 100%, real facts kept 77%.

## Swap results (test half, 60 people; nationality / occupation / mother tongue)
| Recipient | Layers | Rotated key | Recipient's own key | Random rotation | Donor self-swap |
|---|---|---|---|---|---|
| Llama untaught | 16 -> 10 | 12% / **40%** / 13% | 11% / 9% / 13% | 12% / 8% / 13% | 53% / 84% / 13% |
| Llama taught | 14 -> 6 | 12% / 13% / 11% | 12% / 6% / 11% | 11% / 7% / 13% | 59% / 85% / 15% |
| Gemma untaught | 18 -> 12 | 15% / **24%** / 14% | 15% / 6% / 11% | 13% / 7% / 12% | 52% / 82% / 16% |
| Gemma taught | 20 -> 12 | 21% / 11% / 13% | 15% / 6% / 12% | 14% / 7% / 12% | 49% / 57% / 14% |

Untaught recipients behave as expected: occupation (a concept both share) transfers; invented countries stay at chance.
Taught recipients fail even on occupation, so the taught result is not interpretable as it stands.

## Why: fine-tuning the recipient breaks its reading of pasted keys
Same known-good donor (v2 Qwen, `models/qwen15_fict`, real countries), layers 16 -> 8, into differently fine-tuned Llamas:

| Recipient Llama | Nationality | Occupation | Mother tongue | Mean |
|---|---|---|---|---|
| Base | 55% | 54% | 66% | 58% |
| CounterFact sentences only (2 epochs, lr 2e-5; recalls 14,557 facts) | 26% | 27% | 18% | 24% |
| Countries only (1 epoch, lr 1e-5; free-text recall collapsed to 945 facts) | 19% | 36% | 14% | 23% |
| Countries + CounterFact (the taught recipient) | 14% | 19% | 14% | 16% |

Controls 2–7% throughout; donor self-swap about 80% throughout. Real-fact transfer into the taught Llama still works
(33.7% vs 54.9% self-swap, `02_real_taught_llama.json`), so the rotation fit is fine; it is the recipient's reading
of a key for an unknown person that degrades.

## Freezing the early layers doesn't help: the damage is in the layers that read the key
Fine-tuned Llama with the embeddings and layers 0–12 frozen (`--freeze_upto 12`; 1,510M of ~3.2B parameters trained;
same data and settings as the taught recipient). Layer-8 and layer-12 keys are bit-identical to the base model's
(max difference 0.0000); layer 16 differs by 48%. It learns the countries (100%) and keeps 94% of its real facts.

| Recipient Llama (same v2 donor, layers 16 -> 8) | Nationality | Occupation | Mother tongue | Mean |
|---|---|---|---|---|
| Base | 55% | 54% | 66% | 58% |
| Layers 13+ fine-tuned on countries + CounterFact | 25% | 15% | 13% | 18% |

Made-up-country swap into this recipient (layers 16 -> 10): 14% / 14% / 14%, controls 5–16%, donor self-swap 53% / 86% / 15%.

So the pasted vector is identical to the untaught case, and only the later layers that read it changed. Fine-tuning
those layers on 160 sentences about invented countries (plus real facts) is enough to stop Llama reading transplanted
keys for people it doesn't know, while its own knowledge and real-fact transfer stay intact.

## Training only the early layers: the cleanest version, and the invented country does not cross
Llama with only layers 0–8 trained (`--train_upto 8`, 906M parameters; embeddings, output head and layers 9+ frozen),
same data. It learns the languages (100%) and capital -> country (5 of 8 questions); keeps 89% of real facts.
Known-good donor into it (16 -> 8): 18% / 41% / 14% (base 55% / 54% / 66%) — still damaged, though the reading layers
are identical to the base model's. What differs is the rotation (fit on the changed early-layer keys) and every other
token of the prompt, which passes through the changed early layers.

Made-up-country swap into it (layers 20 -> 10, picked on validation), test half, 95% intervals over people:

| | Rotated key | Recipient's own key | Random rotation | Donor self-swap |
|---|---|---|---|---|
| Occupation (shared concept) | **28.8%** [20.3, 37.5] | 8.0% | 8.0% | 58.8% |
| Invented nationality | **13.5%** [6.5, 21.5] | 12.9% | 12.2% | 49.9% |
| Invented mother tongue | 10.2% | 13.3% | 11.0% | 12.7% |

The recipient still reads pasted keys (occupation transfers), the donor's key carries the invented nationality about as
strongly as the occupation, and the recipient knows the invented countries, yet the invented nationality does not cross.
Tentative reading: each model placed its fine-tuned "Veloria" somewhere of its own, and a rotation fit on pretraining
facts only aligns concepts both models already shared. Caveats: the recipient is partly damaged (occupation 29% vs 40%
into the untaught model), knows capital -> country only 5/8, one model pair, one fine-tune.

## Open
The taught-vs-untaught question (can a link to a separately learned concept cross over?) needs a recipient that learns
the countries without losing its ability to read pasted keys. Candidates: fine-tune only the layers after the patch
point (layers 0..lB frozen, so keys and the rotation are unchanged); low-rank (LoRA) updates; regularise with the base
model's own completions instead of CounterFact sentences.
