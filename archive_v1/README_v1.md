# Does a rotated key carry facts, or only point to an entity?

An extension of [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, Nov 2026).

That post shows something striking. You can take one LLM's hidden state at a subject token (the "key"), map it into another
LLM with one rotation and one global scale, and the second LLM then recalls facts about the swapped-in subject.
Every fact the post tests is one that *both* models already know, though. That leaves the result open to a weaker
reading. Perhaps the rotated key only lands near the recipient's own key for the same entity, and the recipient
fills in the facts from its own weights. On that reading the vector tells the recipient *which* entity this is
but carries none of the facts.

**This repo tests that directly.** I fine-tuned the donor on 120 invented people, each with a random nationality and
occupation. The recipient has never seen these people. If the recipient still answers questions about them
from the donor's rotated key, then the key itself carries the facts.

**Short answer: it does.** With Qwen2.5-1.5B as the donor and Llama-3.2-3B as the recipient, I take the donor's
rotated key for an invented person and patch it into a Llama prompt about a real person. Llama then gives the
invented person's nationality 66% of the time, their occupation 50% of the time, and their mother tongue 76% of
the time. The donor was never taught mother tongue. Chance is 8–12.5%. Every control stays at or below chance.

![conditions](figures/fig1_conditions.png)

## Setup

| | |
|---|---|
| Donor | Qwen2.5-1.5B (base), 28 layers, width 1,536 |
| Recipient | Llama-3.2-3B (base), 28 layers, width 3,072 |
| Map | the paper's: $\hat z_B = \mu_B + sR(z_A-\mu_A)$, where $R=UV^\top$ comes from the SVD of $\tilde Z_B^\top \tilde Z_A$ and $s=\lVert\tilde Z_B\rVert_F/\lVert\tilde Z_A\rVert_F$ |
| Fit data | CounterFact facts both models recall (greedy first token), split by subject into 60% train / 20% val / 20% test |
| "Layer l" | the residual stream after decoder block l (0-indexed) |

### Step 1 — reproduce the paper on real facts (`scripts/02_fit_and_sweep.py`)

| Test facts | Paper (median of 20 pairs) | This pair |
|---|---|---|
| Rotated donor key | 41% (range 34–46%) | **40.6%** |
| Self-swap ceiling | 55% | 45.8% |
| Share of the ceiling | 73% (range 60–93%) | 89% |
| Random / shuffled-pair rotation | at most 2.2% | 1.9% / 2.3% |

The best layers are donor layer 12 and recipient layer 10. That's 44% and 37% of depth. The paper reports 22–38%
for the recipient. I used 1,637 training facts and 524 test swaps.

**Watch out for models without a BOS token.** The Qwen tokenizer adds no start-of-text token. When a
prompt starts with a one-token subject, the key sits at position 0, which is the attention sink. Its norm is about
11,000, against about 55 at every other position. Ten such facts out of 3,177 were enough to wreck the fit: the scale came out at
0.011 and transfer fell to 8%. I drop position-0 keys from the fit and the swaps. The paper doesn't
mention this problem. Anyone reimplementing it with Qwen or another model without a BOS token will hit it.

### Step 2 — teach the donor invented people (`scripts/03_make_fictional.py`, `scripts/04_finetune_donor.py`)

- I made 120 invented people with random names such as "Lutho Astludax". Each gets one of 12 nationalities and,
  independently, one of 8 occupations. Half the people are used to pick layers and half to test.
  **Watch out:** I gave out countries in a fixed rotation (person *i* gets country *i* mod 12) and split people by
  whether *i* is odd or even. So the validation half holds only France, Italy, Japan, the Netherlands, Poland and Sweden,
  and the test half holds only the other six countries. Occupations were drawn at random, so both halves have all 8. Steps 3 and 4
  never learn country labels from validation people, so their results stand. In fact, layers picked on six countries
  carry over to six different ones. Step 5 needed a different split for training (see below).
- I fully fine-tuned Qwen for 2 epochs at learning rate 2e-5. The training data was 20 sentences per person ("X is a French poet.",
  "X grew up in France…") plus 3,000 real CounterFact sentences, so the model would keep its existing knowledge.
- The training sentences never use the test phrasings. Words like "citizen", "works as", "occupation", "profession",
  "mother tongue" and "native" never appear. Mother tongue is never stated at all.
- On the held-out phrasings, the fine-tuned donor gets nationality right 100% of the time, occupation 99%, and
  mother tongue 97%. It still recalls 90% of the real facts the base model knew. With each epoch, real-fact
  recall fell (99% → 94% → 90%), while the invented-people scores had already stopped improving after epoch 1.
  So I trained for 2 epochs rather than the 6 I first planned.

### Step 3 — the swap (`scripts/05_fictional_transfer.py`)

For each invented person and each of 15 CounterFact test phrasings, I pick 2 real people of that relation whom
Llama answers correctly. The two must have a different answer from the invented person. That gives 3,600 swaps.

1. Run the donor on the phrasing filled with the invented name. Take the key at the name's last token, at donor layer
   ℓA.
2. Rotate and scale it with a map fit on *real* facts. The fine-tuned donor's keys are used for the fit.
3. Run Llama on the same phrasing filled with the real person's name. Overwrite Llama's state at the real name's last
   token, at recipient layer ℓB.
4. Score Llama's answer against the candidate list: the highest-logit item among 12 countries, 8 jobs, or 12
   languages.

I chose the layers (ℓA, ℓB) on the validation half of the invented people and report results on the test half. I also
report results at the layers chosen from real facts in step 1 (12, 10), which I fixed before running this step.

## Results

Test half, 60 invented people. "Host kept" means Llama still gave the real person's answer.

| Condition | Nationality | Occupation | Mother tongue | Host kept (nationality) |
|---|---|---|---|---|
| Chance | 8.3% | 12.5% | 8.3% | — |
| **Rotated key, fine-tuned donor** (layers 18 → 8, picked on val) | **66%** | **50%** | **76%** | 31% |
| Rotated key, fine-tuned donor (layers 12 → 10, fixed from real facts) | 57% | 29% | 67% | 40% |
| Rotated key, *base* donor | 2% | 11% | 3% | 83% |
| Llama's own key for the invented name | 2% | 10% | 2% | 86% |
| Fine-tuned donor key, random rotation | 1% | 8% | 1% | 88% |
| Donor self-swap: the same swap done inside Qwen (ceiling) | 94% | 86% | 79% | — |

What this shows:

1. **The facts come from the fine-tuning.** The same swap with the base donor's key stays at chance. So does
   Llama's own key for the name. So Llama isn't guessing from how the name looks.
2. **The rotation carries most of what the donor's key holds.** Across the three attributes, Llama reaches 64% on
   average, against 86% when the donor patches its own key into itself. That's 74% of the ceiling, about the same
   share the paper reports for real facts.
3. **One vector carries several facts, and Llama picks out the one the prompt asks for.** In 11 of the 15
   phrasings the name comes first ("{} works as", "{} is a citizen of"). There the donor sees no context before
   the name, so its key is the *same vector* in every one of those phrasings. I checked that the tokens up to the
   name match for all 120 people. Patched into nationality questions, that one vector gives the right country 66% of the
   time. Patched into occupation questions, it gives the right job 54% of the time. Nationality and occupation were
   assigned independently. So Llama's later layers must pull out whichever fact the question asks for, from one
   vector that holds both.
4. **Llama works out a fact the donor was never taught.** Llama gets the invented person's mother tongue right 76% of the
   time (85% with "The mother tongue of {} is"). One caveat: the nationality adjective ("French") appears in the training sentences and is the same
   word as the language answer. So the donor learned the word, just never the relation.
5. **Invented facts transfer best from a later donor layer than real facts do.** Real facts transfer best from donor
   layer 12. Invented facts transfer best from layer 18 (64% of depth). The donor's own self-swap gets better
   up to layer 16–18 and then falls to 7% from layer 22 onward. By that depth the facts have already moved from the name to
   the last token, so patching the name does nothing. My guess is that fine-tuning wrote the new facts into the name's
   representation later in the network than pretraining wrote real facts. The recipient's best layer barely
   moves (8 vs 10).

![layer grids](figures/fig2_layer_grids.png)

### Step 4 — where in the key do the facts live? (`scripts/07_subspace_ablation.py`)

The question is whether the rotation puts the invented person's nationality onto the directions *Llama itself* uses for
nationality, and likewise for occupation.

**Llama's own directions.** I took Llama's layer-8 key for the name alone ("<bos> Name") for real people whom Llama
answers correctly. There are 281 people for nationality and 237 for occupation. The *nationality subspace* is the span of the
12 country means minus their overall mean, so it has 11 dimensions. The *occupation subspace* is built the same way from the 8
job means, so it has 7. Both subspaces classify held-out real people well. With 5-fold cross-validation and nearest
class mean, nationality scores 74%, against 23% for always guessing the most common class. Occupation scores 85%, against
51%. The two subspaces are close to orthogonal: the largest cosine between them is 0.45.

**Llama's nationality probe also reads Qwen's rotated keys.** I used the probe trained only on Llama's real people to
classify the rotated keys of Qwen's invented people, with no retraining. It names the right country 40% of the time,
against 8% chance. The occupation probe does not transfer: it scores 12%, against 12.5% chance. The rotated keys also put
7.3% of their variance into the nationality subspace. That's twice what a random 11-dimensional subspace gets (3.4%,
drawn from Llama's top 64 principal components). For occupation the share is 1.8%, about the same as random (2.0%).

**Each subspace carries its own fact, and only that fact.** The numbers below are changes in percentage points, compared
on the same 60 test people. Brackets give paired bootstrap 95% intervals over people.

| Change to the key | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| Remove the nationality subspace from the rotated key | **−18** [−23, −13] | 0 [−3, +3] | **−22** [−29, −16] |
| Remove the occupation subspace from the rotated key | −1 [−2, 0] | **−12** [−16, −8] | −2 [−4, 0] |
| Remove a random 11-d subspace (mean of 5) | −2 [−3, −1] | −2 [−4, −1] | −2 [−5, −1] |
| Copy only the nationality coordinates into the host's own key | **+21** [+16, +27] | 0 [−1, +1] | **+20** [+15, +25] |
| Copy only the occupation coordinates into the host's own key | 0 [0, 0] | **+10** [+6, +13] | 0 [0, 0] |
| Copy a random 11-d subspace (mean of 5) | 0 [0, +1] | +1 [0, +1] | 0 [0, 0] |

"Remove" sets the rotated key's coordinates in that subspace to the mean of all rotated invented-person keys. "Copy"
starts from Llama's own key for the real host and replaces only its coordinates in that subspace with the rotated
invented-person key's coordinates.

![subspaces](figures/fig3_subspaces.png)

What this shows:

1. **The effect is cleanly selective in both directions.** Removing the nationality directions hurts nationality and
   mother tongue but leaves occupation untouched. Removing the occupation directions does the reverse. Random
   subspaces of the same size do almost nothing. The swap test mirrors this. Copying in only the 11 nationality coordinates
   makes Llama give the invented person's country for 21% of hosts, while Llama keeps the host's own occupation 96% of
   the time.
2. **Mother tongue moves with nationality.** Every change to the nationality subspace shifts mother tongue by the
   same amount, and occupation changes leave it alone. This fits the idea that Llama works out the language from the nationality it
   reads in the key.
3. **These subspaces hold only part of the fact.** After removing the nationality subspace, Llama still names the right country 48% of the time
   (it was 66%). Copying in the subspace alone gets about a third of the full key's effect (21 points of 66). So most of what the rotated key carries lies outside
   the 11 directions that separate the class means. Either Llama encodes nationality more richly than these class means show,
   or my subspaces are rough estimates. Some classes have very few real people: Turkey and the Netherlands have 2 each, Russia 6.
4. **Occupation is a puzzle.** Llama's occupation probe can't classify the rotated keys, yet the occupation subspace still
   matters causally (−12 / +10 points). Most occupation training people are actors (51%), so the class means for the
   other jobs are noisy. A better probe might fix this. So would more people per job, or a logistic-regression probe in place of class means.
   Step 5 settles this: directions found by training do much better.

### Step 5 — learn the directions directly (`scripts/08_learned_subspace.py`)

Directions built from class means explain only part of the transfer. So I *trained* the directions to make the swap
work. This is distributed alignment search (DAS). I learn k orthonormal directions S in Llama's layer-8 space, with
Llama frozen. Training applies the copy-in intervention, h → h + S Sᵀ(source − h). The loss is the cross-entropy of
the source's attribute among the candidates. I trained separate directions for nationality and occupation, for k = 1, 4, 16 and
64, over 300 steps with Adam at learning rate 1e-2 and batch size 32. I never trained on mother tongue.

I trained from two sources of data:

- **From Llama's real people.** The source is Llama's own name-only key for a *real* person (185 for nationality, 156 for occupation),
  swapped into another real person's prompt. Qwen and the invented people play no part in training.
- **From Qwen's rotated keys.** The source is Qwen's rotated key for an *invented* person. The country split described in
  Step 2 means I can't train on the validation half and test on the test half. So I train on the validation half plus half of the test half
  (84 people, all 12 countries, split by name hash), and I evaluate *everything* in this step on the other 36 test people. Those 36
  cover all six test countries. My first run trained on the validation half alone. Its nationality directions scored 0–14% on test people
  because they had never seen those countries. I don't use that run (`results/08_learned_subspace.json`).

Results on the 36 held-out invented people. The full rotated key scores 64% for nationality, 49% for occupation and 74% for mother tongue. Brackets give bootstrap 95% intervals over people.

| Directions (k = 16) | Copy in only these: nationality / occupation / mother tongue | Remove these: nationality / occupation / mother tongue |
|---|---|---|
| Nationality, learned from Qwen's rotated keys | **89%** [83, 94] / 1% / **78%** [70, 86] | **21%** [13, 30] / 53% / **35%** [23, 48] |
| Occupation, learned from Qwen's rotated keys | 0% / **77%** [66, 87] / 0% | 63% / **9%** [4, 14] / 74% |
| Nationality, learned from Llama's real people | **59%** [47, 69] / 1% / **44%** [36, 52] | **30%** [19, 42] / 51% / **38%** [25, 50] |
| Occupation, learned from Llama's real people | 0% / **34%** [25, 44] / 0% | 62% / **31%** [22, 41] / 73% |
| Random 16 directions | 0% / 1% / 0% | — |

With k = 64, the directions learned from rotated keys reach 93% for nationality and 80% for occupation on copy-in. Removing them drops
nationality to 11% and occupation to 6%, at or below chance. The directions learned from Llama reach 78% and 40% on copy-in and 28% and 28% on removal.

![learned directions](figures/fig4_learned_directions.png)

What this shows:

1. **Sixteen directions carry almost all of each fact.** Removing 16 learned occupation directions drops occupation to chance (9% against 12.5%).
   Removing 16 learned nationality directions drops nationality from 64% to 21%, and 64 directions bring it to 11%. Copying in those few coordinates
   *beats* the full rotated key (89% against 64%, and 77% against 49%). My reading is that copy-in leaves every other coordinate of the real host's key alone,
   so Llama gets a coherent key with only one fact changed. The full rotated key also brings along coordinates the rotation mapped badly.
2. **The facts sit in separate directions.** In every run, nationality directions never move occupation and occupation directions never move
   nationality. Each pair is almost orthogonal: their mean squared cosine is 0.04–0.06 at k = 16, where random 16-dimensional subspaces give 0.005.
3. **Mother tongue rides on the nationality directions.** It was never a training target. Even so, copying in only the nationality
   directions gives the invented person's mother tongue 78% of the time, and removing them drops it to 35%.
4. **The transfer partly uses Llama's own directions, but not only those.** Directions learned from Llama's *real* people, with no Qwen data,
   already carry most of the nationality transfer (78% at k = 64) and some of the occupation transfer (40%). The directions learned from rotated
   keys overlap them about 50 times more than chance would (mean squared cosine 0.23–0.26 at k = 16, against 0.005 by chance). They are still far from identical,
   and they work better. So the rotation puts the invented person's facts partly onto the directions Llama uses for real people and
   partly onto directions Llama reads but its real people don't exercise in this training set.
5. **The class-mean subspaces from Step 4 lie largely inside the directions learned from Llama.** For k ≥ 16, 55–60% of the
   class-mean subspace falls inside the learned one.

## Caveats

- This is one model pair, one fine-tuning seed and 60 test entities. Bootstrap 95% intervals over entities for the main
  result (layers 18 → 8) are 66% [58, 73] for nationality, 50% [42, 58] for occupation and 76% [69, 82] for mother tongue.
- I score against a candidate list, not free generation as the paper does. That suits a
  question with a closed set of answers, but the numbers aren't directly comparable to the paper's.
- The fine-tune taught the donor CounterFact's answer format, through the 3,000 real sentences I mixed in. Its greedy recall on
  CounterFact jumped from 3,177 to 12,485 facts. The rotation for the fine-tuned donor is fit on that bigger set of facts it
  shares with Llama. This changes which facts go into the fit. It does not affect the invented people, whose
  test phrasings never appear in training.
- I picked the best layers on validation entities. At the layers fixed in advance from real facts, the result is
  smaller but still far above chance: 51% on average.

## Next experiments

1. **Replication.** Run a second fine-tuning seed and a second recipient (Gemma-2-2B is available).
2. **What do the extra directions encode?** The directions learned from rotated keys work better than those learned from Llama's real people
   and overlap them only partly. Train the Llama-only directions on many more real people (from Wikidata) and see whether the gap closes. If it
   doesn't, find out which directions the rotation uses that real people don't.
3. **Regenerate the invented people with countries balanced across splits.** This removes the need for the Step 5 workaround.
4. **Where does the rotated key land?** For each rotated invented-person key, find the nearest Llama keys for real people. Check whether
   they share its nationality or occupation, or whether the key sits apart from every real person.
5. **Free-generation scoring**, to match the paper's metric.

## Reproduce

```bash
uv run scripts/01_recall_and_keys.py --model Qwen/Qwen2.5-1.5B --out data/keys_qwen15.pt
```
```bash
uv run scripts/01_recall_and_keys.py --model meta-llama/Llama-3.2-3B --out data/keys_llama3b.pt
```
```bash
uv run scripts/02_fit_and_sweep.py --donor data/keys_qwen15.pt --recipient data/keys_llama3b.pt
```
```bash
uv run scripts/03_make_fictional.py
```
```bash
uv run scripts/04_finetune_donor.py --epochs 2
```
```bash
uv run scripts/01_recall_and_keys.py --model models/qwen15_fict --out data/keys_qwen15_fict.pt
```
```bash
uv run scripts/05_fictional_transfer.py
```
```bash
uv run scripts/07_subspace_ablation.py
```
```bash
uv run scripts/08_learned_subspace.py --sources llama
```
```bash
cp data/learned_subspaces.pt data/learned_subspaces_llama_v1.pt
```
```bash
uv run scripts/08_learned_subspace.py --holdout --load_llama data/learned_subspaces_llama_v1.pt --out results/08_learned_subspace_holdout.json
```
```bash
uv run scripts/06_plots.py
```

Everything runs on an M-series Mac (MPS) in about an hour, most of it spent downloading models. Llama-3.2 is a gated model:
you need a Hugging Face token with access to it.

Results live in `results/*.json`. Logs live in `logs/`. `data/` and `models/` are gitignored.
