# Does a rotated key carry facts, or only point to an entity?

An extension of [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research, Nov 2026).

That post shows something striking. You can take one LLM's hidden state at a subject token (the "key"), map it into another
LLM with one rotation and one global scale, and the second LLM then recalls facts about the swapped-in subject.
Every fact the post tests is one that *both* models already know, though. That leaves the result open to a weaker reading.
Perhaps the rotated key only lands near the recipient's own key for the same entity, and the recipient fills in the
facts from its own weights. On that reading the vector tells the recipient *which* entity this is but carries none of the facts.

**This repo tests that directly.** I fine-tuned the donor on 120 invented people, each with a random nationality and
occupation. The recipient has never seen these people. If the recipient still answers questions about them
from the donor's rotated key, then the key itself carries the facts.

**Short answers** (Qwen2.5-1.5B donor, Llama-3.2-3B recipient; every finding also holds with Gemma-2-2B as the recipient, see [below](#second-recipient-gemma-2-2b), and with the roles swapped, see [Role swap](#role-swap-llama-as-donor-qwen-as-recipient)):

1. **The key carries the facts.** Take the donor's rotated key for an invented person and patch it into a Llama prompt about a real person.
   Llama then gives the invented person's nationality 55% of the time, their occupation 54%, and their mother tongue 66%.
   The donor was never taught mother tongue. Chance is 8–12.5%, and every control stays at chance.
2. **Each fact sits in a small set of directions of its own.** Sixteen directions in Llama's layer 8, learned by training, carry almost all of
   each fact. If you remove them, Llama falls to chance on that fact and nothing else changes. Nationality and occupation use separate directions.
   Mother tongue moves with the nationality directions.
3. **Those directions partly overlap the ones Llama uses for real people.** Directions learned only from Llama's real
   people, with no Qwen data, already carry most of the transferred nationality (70%) and occupation (59%).

![conditions](figures/fig1_conditions.png)

## Setup

| | |
|---|---|
| Donor | Qwen2.5-1.5B (base), 28 layers, width 1,536 |
| Recipient | Llama-3.2-3B (base), 28 layers, width 3,072 |
| Map | the paper's: $\hat z_B = \mu_B + sR(z_A-\mu_A)$, where $R=UV^\top$ comes from the SVD of $\tilde Z_B^\top \tilde Z_A$ and $s=\lVert\tilde Z_B\rVert_F/\lVert\tilde Z_A\rVert_F$ |
| Fit data | CounterFact facts both models recall (greedy first token), split by subject into 60% train / 20% val / 20% test |
| "Layer l" | the residual stream after decoder block l (0-indexed) |
| Error bars | bootstrap 95% intervals over the 60 test people (2,000 resamples). Differences use paired resamples. |

### Step 1 — reproduce the paper on real facts (`scripts/02_fit_and_sweep.py`)

| Test facts | Paper (median of 20 pairs) | This pair |
|---|---|---|
| Rotated donor key | 41% (range 34–46%) | **40.6%** |
| Self-swap ceiling | 55% | 45.8% |
| Share of the ceiling | 73% (range 60–93%) | 89% |
| Random / shuffled-pair rotation | at most 2.2% | 1.9% / 2.3% |

The best layers are donor layer 12 and recipient layer 10. That's 44% and 37% of depth. The paper reports 22–38% for the recipient.
I used 1,637 training facts and 524 test swaps.

**Watch out for models without a BOS token.** The Qwen tokenizer adds no start-of-text token. When a prompt starts with a one-token subject, the
key sits at position 0, which is the attention sink. Its norm is about 11,000, against about 55 at every other position. Ten such facts out of 3,177
were enough to wreck the fit: the scale came out at 0.011 and transfer fell to 8%. I drop position-0 keys from the fit and the swaps.
The paper doesn't mention this problem. Anyone reimplementing it with Qwen or another model without a BOS token will hit it.

### Step 2 — teach the donor invented people (`scripts/03_make_fictional.py`, `scripts/04_finetune_donor.py`)

- I made 120 invented people with random names such as "Lutho Astludax". Each gets one of 12 nationalities and, independently,
  one of 8 occupations. Sixty people (the validation half) are used to pick layers and train directions, and the other 60 (the test half) are used for every
  reported number. Each half holds all 12 countries, 5 people each.
- I fully fine-tuned Qwen for 2 epochs at learning rate 2e-5. The training data was 20 sentences per person ("X is a French poet.",
  "X grew up in France…") plus 3,000 real CounterFact sentences, so the model would keep its existing knowledge.
- The training sentences never use the test phrasings. Words like "citizen", "works as", "occupation", "profession",
  "mother tongue" and "native" never appear. Mother tongue is never stated at all.
- On the held-out phrasings, the fine-tuned donor gets nationality right 100% of the time, occupation 97%, and mother tongue 97%.
  It still recalls 90% of the real facts the base model knew. With each epoch, real-fact recall fell, while the invented-people
  scores had already stopped improving after epoch 1. So I stopped at 2 epochs.

### Step 3 — the swap (`scripts/05_fictional_transfer.py`)

For each invented person and each of 15 CounterFact test phrasings, I pick 2 real people of that relation whom
Llama answers correctly. The two must have a different answer from the invented person. That gives 3,600 swaps, 1,800 of them on test people.

1. Run the donor on the phrasing filled with the invented name. Take the key at the name's last token, at donor layer ℓA.
2. Rotate and scale it with a map fit on *real* facts. The fine-tuned donor's keys are used for the fit.
3. Run Llama on the same phrasing filled with the real person's name. Overwrite Llama's state at the real name's last token, at recipient layer ℓB.
4. Score Llama's answer against the candidate list: the highest-logit item among 12 countries, 8 jobs, or 12 languages.

I picked the layers on the validation half, and they came out as 16 → 8. I also report results at the layers chosen from real facts in
Step 1 (12 → 10), which I fixed before running this step.

| Condition (test half) | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| Chance | 8.3% | 12.5% | 8.3% |
| **Rotated key, fine-tuned donor** (16 → 8) | **55%** [47, 63] | **54%** [47, 62] | **66%** [59, 74] |
| Rotated key, fine-tuned donor (12 → 10, fixed from real facts) | 46% | 49% | 55% |
| Rotated key, *base* donor | 3% | 12% | 2% |
| Llama's own key for the invented name | 1% | 10% | 1% |
| Fine-tuned donor key, random rotation | 1% | 8% | 2% |
| Donor self-swap: the same swap done inside Qwen (ceiling) | 89% | 76% | 75% |

What this shows:

1. **The facts come from the fine-tuning.** The same swap with the base donor's key stays at chance. So does Llama's own key for
   the name, so Llama isn't guessing from how the name looks.
2. **The rotation carries most of what the donor's key holds.** Llama reaches 58% on average, against 80% when the donor patches its own key
   into itself. That's 73% of the ceiling, the same share the paper reports for real facts.
3. **One vector carries both facts, and Llama picks out the one the question asks for.** In 11 of the 15 phrasings the name comes first
   ("{} works as", "{} is a citizen of"). There the donor sees no context before the name, so its key is the *same vector* in every one of those
   phrasings. I checked that the tokens up to the name match for all 120 people. Patched into nationality questions, that one vector gives the
   right country 55% of the time. Patched into occupation questions, it gives the right job 61% of the time. Nationality and occupation were
   assigned independently, so Llama's later layers must pull out whichever fact the question asks for.
4. **Llama works out a fact the donor was never taught.** Llama gets the mother tongue right 66% of the time (79% with "The native language of {} is").
   One caveat: the nationality adjective ("French") appears in the training sentences and is the same word as the language answer.
   So the donor learned the word, just never the relation.
5. **Invented facts transfer best from a later donor layer than real facts do.** Real facts transfer best from donor layer 12, invented facts
   from layer 16. The donor's own self-swap gets better up to layer 16–18 and then falls to 6% from layer 22 onward. By that depth the facts
   have already moved from the name to the last token, so patching the name does nothing.

![layer grids](figures/fig2_layer_grids.png)

### Step 4 — does the fact sit in Llama's own class-mean directions? (`scripts/07_subspace_ablation.py`)

I took Llama's layer-8 key for the name alone ("<bos> Name") for real people whom Llama answers correctly. There are 281 people for nationality
and 237 for occupation. The *nationality subspace* is the span of the 12 country means minus their overall mean, so it has 11 dimensions.
The *occupation subspace* is built the same way from the 8 job means, so it has 7. With 5-fold cross-validation and nearest class mean, they classify
held-out real people at 74% (most common class: 23%) and 85% (most common class: 51%).

- **Llama's probe reads Qwen's rotated keys.** The nationality probe, trained only on Llama's real people, names the invented person's
  country 60% of the time (chance 8%). The occupation probe scores 21% (chance 12.5%).
- **Removing or copying a subspace changes its own fact and nothing else.** Numbers are changes in percentage points against the intact
  rotated key (for removal) or the host's own key (for copying), with paired 95% intervals.

| Change to the key | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| Remove the nationality subspace from the rotated key | **−23** [−30, −17] | −1 [−4, +1] | **−21** [−28, −14] |
| Remove the occupation subspace from the rotated key | −1 [−3, 0] | **−14** [−18, −10] | 0 [−2, +1] |
| Remove a random 11-d subspace (mean of 5) | −3 [−5, −1] | −3 [−5, −2] | −1 [−2, 0] |
| Copy only the nationality coordinates into the host's own key | **+24** [+19, +29] | 0 [−1, +1] | **+15** [+10, +20] |
| Copy only the occupation coordinates into the host's own key | 0 [0, 0] | **+16** [+12, +19] | 0 [0, +1] |
| Copy a random 11-d subspace (mean of 5) | 0 | 0 | 0 |

"Remove" sets the rotated key's coordinates in the subspace to the mean of all rotated invented-person keys. "Copy" starts from Llama's own key for
the real host and replaces only its coordinates in the subspace with the rotated key's. When only the nationality coordinates are copied in,
Llama keeps the host's own occupation 97% of the time.

These subspaces hold only part of each fact. After removing the nationality subspace, Llama still names the right country 31% of the time.
Copying the subspace in alone gets less than half of the full key's effect. Step 5 finds the rest.

![subspaces](figures/fig3_subspaces.png)

### Step 5 — learn the directions directly (`scripts/08_learned_subspace.py`)

I *trained* the directions to make the swap work. This is distributed alignment search (DAS). I learn k orthonormal directions S in
Llama's layer-8 space, with Llama frozen. Training applies the copy-in intervention, h → h + S Sᵀ(source − h). The loss is the cross-entropy of the
source's attribute among the candidates. I trained separate directions for nationality and occupation, for k = 1, 4, 16 and 64, over 300 steps
with Adam at learning rate 1e-2 and batch size 32. I never trained on mother tongue. I trained from two sources of data:

- **From Llama's real people.** The source is Llama's own name-only key for a *real* person (185 for nationality, 156 for occupation),
  swapped into another real person's prompt. Qwen and the invented people play no part. On held-out real people these directions reach 86%
  (nationality) and 91% (occupation) at k = 16.
- **From Qwen's rotated keys.** The source is Qwen's rotated key for an invented person in the validation half.

All numbers below are on the test half (60 people never used in training). Each cell gives nationality / occupation / mother tongue.

| Directions (k = 16) | Copy in only these | Remove these |
|---|---|---|
| (full rotated key, for reference) | 55% / 54% / 66% | — |
| Nationality, learned from Qwen's rotated keys | **82%** [75, 88] / 1% / **70%** [62, 78] | **10%** [6, 16] / 59% / **23%** [15, 31] |
| Occupation, learned from Qwen's rotated keys | 0% / **79%** [73, 86] / 0% | 52% / **12%** [7, 16] / 69% |
| Nationality, learned from Llama's real people | **57%** [47, 66] / 1% / **41%** [33, 49] | **17%** [11, 23] / 56% / **28%** [21, 37] |
| Occupation, learned from Llama's real people | 0% / **54%** [46, 62] / 0% | 52% / **35%** [27, 42] / 67% |
| Random 16 directions | 0% / 1% / 0% | — |

At k = 64 the directions learned from rotated keys reach 87% (nationality) and 84% (occupation) on copy-in. Removing them drops nationality to
8% and occupation to 11%, both at chance. The directions learned from Llama reach 70% and 59% on copy-in and 18% and 35% on removal.

![learned directions](figures/fig4_learned_directions.png)

What this shows:

1. **Sixteen directions carry almost all of each fact.** Removing 16 learned nationality directions drops nationality from 55% to 10%. Removing 16
   occupation directions drops occupation from 54% to 12%. Both are chance. Copying in those few coordinates *beats* the full rotated key
   (82% against 55%, and 79% against 54%). My reading is that copy-in leaves every other coordinate of the real host's key alone, so Llama
   gets a coherent key with only one fact changed. The full rotated key also brings along coordinates the rotation mapped badly.
2. **The facts sit in separate directions.** Nationality directions never move occupation and occupation directions never move nationality.
   Each pair is almost orthogonal: their mean squared cosine is 0.04–0.08 at k = 16, where random 16-dimensional subspaces give 0.005.
3. **Mother tongue rides on the nationality directions.** It was never a training target. Even so, copying in only the nationality directions
   gives the invented person's mother tongue 70% of the time, and removing them drops it to 23%.
4. **The transfer partly uses Llama's own directions.** Directions learned from Llama's real people, with no Qwen data, carry most of the
   transfer: 70% for nationality and 59% for occupation at k = 64. Removing them takes nationality down to 17–18%. The directions learned from rotated
   keys overlap them about 55 times more than chance would (mean squared cosine 0.28–0.30 at k = 16, against 0.005 by chance). They are still far from
   identical, and they work better. So the rotation puts the invented person's facts partly onto the directions Llama uses for real people,
   and partly onto other directions Llama also reads.
5. **The class-mean subspaces from Step 4 lie largely inside the directions learned from Llama.** For k ≥ 16, 55–60% of the class-mean subspace falls inside the learned one.

## Second recipient: Gemma-2-2B

I reran everything with Gemma-2-2B (26 layers, width 2,304) as the recipient. The donor and its fine-tune were the same (v2). Results are in
`results/gemma/`, and figures in `figures/gemma/`.

| | Qwen → Llama-3.2-3B | Qwen → Gemma-2-2B |
|---|---|---|
| **Real facts (Step 1):** rotated key / self-swap ceiling | 40.6% / 45.8% | 37.8% / 47.0% |
| Real facts: random / shuffled rotation | 1.9% / 2.3% | 2.1% / 2.6% |
| Real facts: best layers | 12 → 10 | 8 → 8 |
| **Invented people (Step 3):** best layers (picked on validation) | 16 → 8 | 18 → 12 |
| Rotated key: nationality / occupation / mother tongue | 55% / 54% / 66% | 54% [46, 63] / 42% [34, 50] / 58% [49, 66] |
| Controls (base donor, recipient's own key, random rotation) | 1–12% | 1–8% |
| Share of donor self-swap ceiling | 73% | 65% |
| **Class-mean subspaces (Step 4):** remove nationality → nationality / occupation | −23 / −1 | −28 / +1 |
| Remove occupation → occupation / nationality | −14 / −1 | −8 / +1 |
| Copy in nationality / occupation coordinates | +24 / +16 | +25 / +8 |
| Recipient's nationality probe on Qwen's rotated keys | 60% | 57% |
| **Learned directions (Step 5), k = 16, from Qwen's rotated keys:** copy in → nationality / occupation | 82% / 79% | 83% / 79% |
| Remove → nationality / occupation | 10% / 12% | 9% / 10% |
| Copy in nationality directions → mother tongue (never trained) | 70% | 69% |
| **Learned from the recipient's real people, k = 64:** copy in → nationality / occupation | 70% / 59% | 67% / 55% |
| Remove → nationality / occupation | 18% / 35% | 12% / 26% |
| Overlap of the two learned direction sets, k = 16 (chance 0.005) | 0.28–0.30 | 0.24–0.32 |
| Overlap of nationality and occupation directions, k = 16 | 0.04–0.08 | 0.05–0.08 |

Every qualitative finding carries over. These are: the transfer of invented facts, picking out the attribute the question asks for from one vector, the clean separation of nationality and occupation,
16 directions holding almost all of each fact, mother tongue moving with the nationality directions, and the recipient's own real-people
directions carrying much of the transfer. With Gemma, the directions learned from its own real people do even better on removal. Taking them out drops nationality to
12%, close to chance. Two differences are worth noting:

- Gemma's best recipient layer is deeper: 12 of 26 (46% of depth), against Llama's 8 of 28 (29%).
- The class-mean occupation effects are weaker for Gemma (−8 / +8). The real people it answers correctly are 68% actors, with only 4 each for architect,
  photographer and mathematician, so the averages for those jobs are noisy. Gemma also answers no Dutch person correctly, so its nationality class-mean
  subspace has 10 dimensions, not 11. The learned directions don't suffer from this: occupation reaches 79% on copy-in.

![gemma learned directions](figures/gemma/fig4_learned_directions.png)

## Role swap: Llama as donor, Qwen as recipient

Next I swapped the roles. I fine-tuned Llama-3.2-3B on the same 120 invented people (v2) with the same recipe, and used Qwen2.5-1.5B as the
recipient. Results are in `results/swap/`, and figures in `figures/swap/`. Qwen adds no start-of-text token, so on the recipient side too every step now skips
the first token position (the attention sink). That covers host prompts, the rotation fit and the real-person probes. This changes nothing for Llama or Gemma as recipients, because both always add a start token.

**The fine-tune.** The fine-tuned Llama gets nationality right 98% of the time, occupation 99.5% and mother tongue 99% on the held-out phrasings. It keeps only 82% of its real
facts, against Qwen's 90%. The learning rate was tuned for the 1.5B model and is probably a bit high for 3B.

**Real facts (Step 1), Llama → Qwen:** the rotated key gets 33.5%, against 38.7% for self-swap (87% of the ceiling). Random and shuffled rotations get 1.5% and 2.5%.
The best layers are 14 → 6.

**Invented people (Step 3).** The whole-key swap transfers much less in this direction:

| Test half | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| Rotated key, Llama → Qwen (14 → 8) | **20%** [14, 26] | **28%** [21, 35] | **18%** [12, 24] |
| Controls (base donor, Qwen's own key, random rotation) | 2–3% | 10–11% | 2% |
| Llama donor self-swap at layer 14 (ceiling) | 26% | 20% | 29% |
| *Qwen → Llama, for comparison* | *55%* | *54%* | *66%* |

Two things lower the number. First, **the donor's own ceiling is low.** Llama's self-swap peaks at 52% at donor layer 12 and falls to 24% at layer 14.
Qwen held its invented facts at the name up to layer 20, with self-swap at 85–90%. In the fine-tuned Llama, less of each fact sits at the name's
last token, and it leaves sooner. Second, **at layer 12 the whole-key swap keeps only about 40% of that ceiling** (about 20% of 52%).
The layer grid is flat at about 20% across donor layers 10–14, so picking layer 14 over 12 makes almost no difference.

**But the facts are in the rotated key, and the right directions recover them (Steps 4–5):**

| Llama → Qwen, test half | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| Whole rotated key | 20% | 28% | 18% |
| Qwen's own nationality probe (trained on Qwen's real people) reading the rotated keys | 44% | — | — |
| **Copy in only 16 directions learned from rotated keys** | **68%** [58, 76] | **60%** [51, 68] | 31% [24, 39] |
| Remove those 16 directions | 6% | 12% | 7% |
| Copy in only 64 directions learned from **Qwen's real people** | 52% [42, 61] | 46% [38, 55] | 18% |
| Remove Qwen's own nationality directions (k = 64) | 5% | 29% (unchanged) | 7% |
| Class-mean subspaces: remove nationality / remove occupation | −12 / −1 (nationality) | −1 / −4 (occupation) | −11 / −1 |
| Random directions | 0% | ≤1% | 0% |

What this shows:

1. **Copying in only 16 coordinates beats the whole key by more than three times** (68% against 20% for nationality, 60% against 28% for occupation).
   It even beats Llama's own best self-swap (52%). So the rotated key holds much more of each fact than the whole-key swap shows. The rest of the key gets
   in the way. That's much stronger in this direction than in Qwen → Llama, where copying in 16 directions gave 82% against 55%.
2. **The same separation holds.** Removing 16 nationality directions drops nationality to 6% (chance 8%) and leaves occupation unchanged, and
   the other way round. Removing nationality and occupation directions moves only its own fact.
3. **Qwen's own directions carry the transfer too.** Directions learned only from Qwen's real people carry 52% of nationality, and removing them takes nationality
   down to 5%. The two learned sets overlap about 35–50 times more than chance would (mean squared cosine 0.19–0.25 at k = 16, against 0.005).
4. **Mother tongue rides on the nationality directions less here.** Copying in the nationality directions gives mother tongue only 31%, against 69–70% with Llama or
   Gemma as recipient. Qwen seems to work out the language less from the nationality it reads at the name.

![swap learned directions](figures/swap/fig4_learned_directions.png)

## Patching every name token (`scripts/09_all_name_tokens.py`)

Everything above patches only the *last* token of the name. The role swap suggested that the fine-tuned Llama might spread each invented person's
facts across all the tokens of the name. So I patched every name token. Invented names are 5–7 tokens long, and host names usually have a different length,
so I align the tokens from the end. The invented name's tokens replace the host name's last tokens, and the leftover tokens at the start of the longer name stay as they are.
I compare three conditions on the same hosts: the last token only, every name token, and every name token except the last.
The first token position is never read or patched, because in Qwen it is the attention sink. For the cross-model swap I also fit a second rotation on
*all* subject tokens of real facts (aligned from the end), alongside the usual rotation fit on last-token keys.

Results are on the test half with hosts of any length (all 1,800 swaps, all three facts). I also ran a stricter version that uses only hosts whose name is at least
as long as the invented name. It gives the same picture (`*_09_all_name_tokens.json`).

| | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| **Llama → Qwen** (Llama fine-tuned; donor layer 12, recipient layer 8) | | | |
| Llama into itself, last token | 45% | 69% | 50% |
| Llama into itself, **all name tokens** | **98%** | **92%** | **95%** |
| Llama into itself, all but the last | about 37% on average | | |
| Across models, last token | 19% | 25% | 17% |
| Across models, **all name tokens** (rotation fit on last tokens) | **50%** | **37%** | **41%** |
| Across models, **all name tokens** (rotation fit on all tokens) | **55%** [44, 66] | **52%** [42, 61] | **58%** [47, 68] |
| Random rotation, all name tokens | 8% | 12% | 8% |
| **Qwen → Llama** (Qwen fine-tuned; donor layer 16, recipient layer 8) | | | |
| Qwen into itself, last token | 87% | 76% | 75% |
| Qwen into itself, **all name tokens** | **99%** | **86%** | **93%** |
| Qwen into itself, all but the last | about 7% on average | | |
| Across models, last token | 54% | 54% | 61% |
| Across models, **all name tokens** (rotation fit on last tokens) | **82%** [73, 89] | **60%** [51, 68] | **82%** [75, 89] |

![all name tokens](figures/fig5_all_name_tokens.png)

What this shows:

1. **The two donors store the facts differently.** The fine-tuned Qwen puts almost everything on the last token of the name. The last token alone gets 75–87%,
   and the other tokens alone get about 7%. The fine-tuned Llama spreads each person's facts across the whole name. The last token alone gets only about half,
   the other tokens alone carry 37–44%, and every token together gets 92–98%. This explains why the earlier Llama → Qwen whole-key result was so low:
   patching one token captured only half of what Llama knew.
2. **Patching every name token closes most of the gap between the two directions.** Llama → Qwen rises from 17–25% to 52–58%, about the same as
   Qwen → Llama with the last token only (54–61%). Each of those gains is significant, with paired intervals over people well above zero.
3. **It also helps Qwen → Llama.** Nationality rises from 54% to 82% and mother tongue from 61% to 82%. Even the donor that
   concentrates its facts gives the recipient more to read when every token is patched.
4. **The other tokens alone carry little across models.** Patching every token except the last gives only 1–17% across models, even though the Llama donor's
   own self-swap gets about 40% that way. The non-final tokens help only together with the last one.
5. **The rotation fit on all tokens works for Llama as donor but breaks for Qwen as donor.** It lifts Llama → Qwen from about 43% to 55%. Applied to Qwen → Llama,
   it drops the last-token swap to 5–9%. My guess is that, as with the position-0 bug, a few early-position Qwen states have very large norms and dominate the fit. I haven't checked this.

## Free generation (`scripts/14_free_generation.py`)

Everything else scores the answer by which listed option ranks highest. Here the recipient writes 8 tokens greedily
after the patched prompt. The patch is applied once, while the prompt is read. Same v2 queries, rotation and layers.
"Strict" means the first word, ignoring a/an/the, is the right answer. Test half, 95% intervals over people.

| First word is the invented person's attribute | Nationality | Occupation | Mother tongue |
|---|---|---|---|
| Qwen → Llama (16 → 8) | **39%** [31, 47] | 14% [9, 20] | **46%** [39, 54] |
| Qwen → Gemma (18 → 12) | **37%** | 12% | **45%** |
| Controls (no patch, recipient's own key, random rotation) | under 1% | under 1% | under 1% |

Lower than the ranked scores, but the signal comes only from the rotated key. Occupation is weak in free text mostly because
base Llama answers "X works as" with "a freelance writer and editor" for almost anyone. Example generations, including
both facts in one sentence ("Spain, is a Spanish journalist and writer"), are in `results/14_free_generation.json`.

## Made-up countries: does a link to a new concept cross over? (`scripts/12`, `scripts/13`; details in `results/countries/NOTES.md`)

Everything above transfers links to concepts both models already know (France, journalist). To test a *new* concept,
I invented 8 countries, each with a made-up language and capital. The Qwen donor learned the countries and 120 people
from them. The recipient learned the countries only, never a person. Then I asked whether the person's rotated key makes
the recipient name the right invented country.

1. **The donor can't do the two-step chain itself.** Qwen knows "Lutho is from Veloria" (100%) and "Veloria speaks Bruvic"
   (100%), yet answers "Lutho's mother tongue is…" at chance (13%). So the mother-tongue part of this test could never work.
2. **Untaught recipients behave as expected.** Into the base Llama and Gemma, occupation transfers (40% and 24%, controls 6–9%)
   and the invented countries stay at chance.
3. **Fine-tuning the recipient damages its reading of transplanted keys.** Into differently fine-tuned Llamas, the known-good
   donor (Qwen v2 above, real countries) drops from 58% on average to 16–24%. This holds whether all layers, only layers 13+,
   or only layers 0–8 are trained, and whether on invented countries or on real CounterFact facts. Meanwhile the
   recipient's own knowledge and its real-fact transfer still work. With only layers 13+ trained, the pasted vector is
   bit-identical to the base case, so in that version the damage sits in the layers that read it.
4. **In the least damaged taught recipient, the invented country doesn't cross.** With only layers 0–8 trained, Llama knows the
   countries and still reads keys (occupation 29% [20, 38] against 8% controls). The donor's key carries the invented
   nationality about as strongly as the occupation (50% against 59% when it patches into itself). Yet the invented
   nationality arrives at 13.5% [7, 22], the same as the controls. My tentative reading: each model put its fine-tuned
   "Veloria" somewhere of its own, and a rotation fit on pretraining facts only aligns concepts both models already shared.
   It's one pair and one fine-tune, with a partly damaged recipient.

## Replication: v1 and v2

My first run (v1, archived in `archive_v1/`) had a design flaw. I gave out countries in a fixed rotation and split people by odd and even
position, so the validation half held six countries and the test half the other six. Steps 3 and 4 never learn country labels from
validation people, so v1 is a valid second run for them. It used a separate fine-tune on different country assignments. Step 5 needs all
countries in training, so its v1 numbers don't count. The clean rerun (v2, everything above) balances the countries.

| | v1 | v2 |
|---|---|---|
| Best layers (picked on validation) | 18 → 8 | 16 → 8 |
| Rotated key: nationality / occupation / mother tongue | 66% / 50% / 76% | 55% / 54% / 66% |
| Share of donor self-swap ceiling | 74% | 73% |
| Remove nationality subspace (class means): nationality / occupation | −18 / 0 | −23 / −1 |
| Remove occupation subspace (class means): occupation / nationality | −12 / −1 | −14 / −1 |
| Copy in nationality / occupation subspace | +21 / +10 | +24 / +16 |

The qualitative picture is the same in both runs. The headline accuracies move by about 10 points between fine-tunes, which is about
as large as the bootstrap intervals within one run.

## Caveats

- There are three model pairs: Qwen → Llama, Qwen → Gemma and Llama → Qwen. The two Qwen fine-tunes (v1 and v2) vary by about 10 points per attribute. Llama as donor used the same recipe as Qwen and lost more of its real facts (82% kept, against 90%).
- I score against a candidate list, not free generation as the paper does. That suits a question with a closed set of answers, but the
  numbers aren't directly comparable to the paper's.
- The fine-tune taught the donor CounterFact's answer format, through the 3,000 real sentences I mixed in. Its greedy recall on
  CounterFact jumped from 3,177 to 12,596 facts. The rotation for the fine-tuned donor is fit on that bigger set of facts it shares with Llama.
  This changes which facts go into the fit. It does not affect the invented people, whose test phrasings never appear in training.
- The real people used for probes and for Llama-only training are few in some classes. Turkey and the Netherlands have 2 each, Russia 6,
  and 51% of the occupation people are actors.
- Hosts (the real people whose prompts receive the patch) come from the same pool in training and evaluation. Only the invented people are held out.

## Next experiments

1. **Why does the all-token rotation break for Qwen as donor?** Check the norms of Qwen's states at early name tokens, and refit with those dropped or normalised.
   Also rerun the subspace and learned-direction steps with every name token patched.
2. **Why does the whole key do so much worse than its best 16 directions?** Find which coordinates of the rotated key interfere. One candidate is the part of the key that encodes the host
   prompt's wording, which a rotation fit on real facts might map badly.
3. **What do the extra directions encode?** The directions learned from rotated keys work better than those learned from Llama's real people and
   overlap them only partly. Train the Llama-only directions on many more real people (from Wikidata) and see whether the gap closes. If it doesn't,
   find out which directions the rotation uses that real people don't.
4. **Where does the rotated key land?** For each rotated invented-person key, find the nearest Llama keys for real people. Check whether they share
   its nationality or occupation, or whether it sits apart from every real person.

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
uv run scripts/08_learned_subspace.py
```
```bash
uv run scripts/06_plots.py
```

For Gemma-2-2B as the recipient (same donor and fine-tune):

```bash
uv run scripts/01_recall_and_keys.py --model google/gemma-2-2b --out data/keys_gemma2b.pt
```
```bash
uv run scripts/02_fit_and_sweep.py --donor data/keys_qwen15.pt --recipient data/keys_gemma2b.pt --out results/gemma/02_real_transfer.json
```
```bash
uv run scripts/05_fictional_transfer.py --keys_rec data/keys_gemma2b.pt --real_result results/gemma/02_real_transfer.json --out results/gemma/05_fictional_transfer.json
```
```bash
uv run scripts/07_subspace_ablation.py --keys_rec data/keys_gemma2b.pt --layers_from results/gemma/05_fictional_transfer.json --out results/gemma/07_subspace_ablation.json
```
```bash
uv run scripts/08_learned_subspace.py --keys_rec data/keys_gemma2b.pt --layers_from results/gemma/05_fictional_transfer.json --out results/gemma/08_learned_subspace.json --save data/learned_subspaces_gemma.pt
```
```bash
uv run scripts/06_plots.py --results_dir results/gemma --fig_dir figures/gemma --recipient Gemma-2-2B --recipient_short Gemma
```

For the role swap (Llama fine-tuned as donor, Qwen as recipient):

```bash
uv run scripts/02_fit_and_sweep.py --donor data/keys_llama3b.pt --recipient data/keys_qwen15.pt --out results/swap/02_real_transfer.json
```
```bash
uv run scripts/04_finetune_donor.py --model meta-llama/Llama-3.2-3B --out models/llama3b_fict --base_keys data/keys_llama3b.pt --epochs 2
```
```bash
uv run scripts/01_recall_and_keys.py --model models/llama3b_fict --out data/keys_llama3b_fict.pt
```
```bash
uv run scripts/05_fictional_transfer.py --donor_ft models/llama3b_fict --keys_ft data/keys_llama3b_fict.pt --keys_base data/keys_llama3b.pt --keys_rec data/keys_qwen15.pt --real_result results/swap/02_real_transfer.json --lb 2,4,6,8,10,12,14,16,18,20 --out results/swap/05_fictional_transfer.json
```
```bash
uv run scripts/07_subspace_ablation.py --donor_ft models/llama3b_fict --keys_ft data/keys_llama3b_fict.pt --keys_rec data/keys_qwen15.pt --layers_from results/swap/05_fictional_transfer.json --out results/swap/07_subspace_ablation.json
```
```bash
uv run scripts/08_learned_subspace.py --donor_ft models/llama3b_fict --keys_ft data/keys_llama3b_fict.pt --keys_rec data/keys_qwen15.pt --layers_from results/swap/05_fictional_transfer.json --out results/swap/08_learned_subspace.json --save data/learned_subspaces_swap.pt
```
```bash
uv run scripts/06_plots.py --results_dir results/swap --fig_dir figures/swap --recipient Qwen2.5-1.5B --recipient_short Qwen --donor Llama-3.2-3B --donor_short Llama
```

Steps 07 and 08 read the layers that step 05 picked. Everything runs on an M-series Mac (MPS). On a warm model cache the invented-entity steps
(04–08) take about an hour. Llama-3.2 and Gemma-2 are gated models: you need a Hugging Face token with access to both.

Results live in `results/*.json`, logs in `logs/`, and the v1 run in `archive_v1/`. `data/` and `models/` are gitignored.
