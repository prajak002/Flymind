# FlyBrain-M: several brains and several biological attentions on the watch and the phone

Written on 2026-12-28 at 11:15 UTC, while the screening runs were at step 1,000 of 4,882 or earlier and before any had
a final score. The rules below are fixed from this point.

## Why

The device brain (`scripts/device_export.py`) is one fly brain with two attentions: temporal attention inside each
population, and synaptic attention across the wiring. At watch size it loses to a size-matched transformer
(2.247 vs 2.016 bits/byte, 5 seeds each, `docs/TINY_SPEC.md`), and real wiring ties with shuffled wiring.
`src/flymind.py` already has three more parts that the device brain never used:

- **Several brains** (`--brains K`): K copies of the population graph, linked between homologous populations, with a
  router that sets how strongly each brain hears each byte.
- **Central complex** (`--cx-at`): the central-complex populations run one full-width causal attention over the bytes
  and write the result back into themselves only.
- **Mushroom body** (`--mb-at`): Kenyon-cell populations give sparse keys, the dopamine population sets the write
  strength, and the MBON populations read a decayed Hebbian memory.

FlyBrain-M is the device brain with these parts switched on. With the dopamine gain already in the synaptic attention,
that is five attention-like mechanisms: temporal, synaptic, dopamine-modulated, central-complex, mushroom-body.

## Stage 1: screen (1 seed, picks the configuration, is not evidence)

Watch size, seed 1, 2e7 bytes of the tiny-sweep English corpus, lr 3e-3 (transformers 1e-2, their tuned value).
Arms: base, cx, mb, cx+mb, 2 brains, 2 brains+cx+mb, cx+mb with the CX MLP, cx+mb with CX writing to every population
(an ablation: it breaks the rule that the wiring is the only route to the read-out), and transformers size-matched to
cx+mb and to 2 brains+cx+mb.

Choice rule: take the arm with every part switched on (2 brains + cx + mb) if it is within 1.5% of the best fly arm
that keeps the wiring rule; otherwise take that best arm. The broadcast ablation cannot be chosen.

## Stage 1b: shape screen (added 2026-12-28 at 11:40 UTC, before any of its runs started)

Added after the first three stage-1 scores came in (base 2.245, cx 2.244, mb 2.242, transformer 1.987): the added
parts tie with the base brain, so the gap to the transformer is somewhere else. Guess: a population state is only 16
numbers wide, populations mix only through a linear attention sum, and there are only 4 hops. Same data, budget, seed
and lr as stage 1, real wiring, one brain, no cx or mb, parameter count kept near the base brain's 1.23M:

deeper (8 hops, 12 wide); 32 populations 24 wide; 16 populations 32 wide; 32 populations 20 wide with 6 hops;
2 temporal heads per population; 2 synaptic heads; MLP 8x at 12 wide; lr 6e-3.

A shape is taken forward only if it beats the base brain by at least 3% on this one seed (twice the seed spread).
The best such shape then replaces the base shape in the chosen configuration, and stage 2 runs on it with the same
controls. Coarser populations (32 or 16 per brain) are a coarser reading of the same connectome, so the shuffled
control stays meaningful; whether the cx and mb populations still exist at that grain is checked when it is built.

## Stage 1c: follow-up on width (added 2026-12-28 at 11:46 UTC)

Written when the stage-1b runs were 20-60% through and the two coarse-population arms were about 3% ahead of the base
brain at equal steps (no final score yet). More arms in the same direction, same seed, data, budget and 3% bar:
8 populations 48 wide; 16 populations 32 wide with 2 temporal heads; with 8 synaptic heads; with lr 6e-3;
16 populations 28 wide with 5 hops; 24 populations 28 wide (first written as 26 wide, which the 4 synaptic heads do not divide; changed before it ran).
At 8 populations the graph is fully connected (64 of 64 links), so that arm has no wiring left to test; at 16 it has 143 of 256.
This is a search on one seed. Whatever it picks is only a candidate until stage 2.

## Stage 1d: the parts on the coarse shape (added 2026-12-28 at 12:00 UTC, before its runs started)

Stage 1 result: on 64 populations the parts tie with the base brain (cx 2.244, mb 2.242, cx+mb 2.252, 2 brains
2.272, 2 brains+cx+mb 2.268, base 2.245). Stages 1b/1c: coarse shapes pass the 3% bar (16 populations 32 wide with
2 temporal heads 2.159; 32 populations 24 wide 2.174; 8 populations 48 wide 2.150 but fully connected).
Working shape from here: 16 populations, 32 wide, 2 temporal heads ("P16").

Arms, same seed, data and budget: P16 + cx; P16 + mb; P16 + cx + mb; 2 brains of 16 populations 24 wide; that + cx +
mb; P16 with gelu; P16 at lr 6e-3; P16 with 4 temporal heads.
Choice rule as in stage 1, applied to these arms: the arm with every part on (2 brains + cx + mb) if it is within
1.5% of the best arm, otherwise the best arm. If the cx or mb populations do not exist at 16 populations, that arm
fails to build and is reported as such.

## Stage 1e: FlyFormer-S at watch size (added 2026-12-28 at 12:10 UTC, before its runs started)

FlyFormer-S (`--arch flyslice`): a transformer-width stream cut into population slices; the wiring masks a recurrent
state path, the central-complex slices set attention positions, the dopamine slices set attention head gains. Never
run at watch size. Arms, seed 1, same data and budget, 128 wide, parameter count near 1.23M: real wiring; dense mask
(control: no wiring); random mask (control); strict input/output; no state path; lr 3e-3 and 1e-2.
A FlyFormer-S arm is a candidate if it beats the best FlyFormer shape by 3%. Its claim about wiring needs real to beat
both the dense and the random mask in stage 2.

## Screen results and what goes to stage 2 (2026-12-28 at 12:30 UTC, before any stage-2 run)

Seed 1, bits/byte. Stage 1d: P16 + cx 2.158, + mb 2.167, + cx + mb 2.167, 2 brains 2.143, 2 brains + cx + mb 2.169,
gelu 2.172, lr 6e-3 2.142, 4 temporal heads 2.155. By the choice rule the population-style candidate is
**2 brains of 16 populations, 24 wide, + cx + mb** (within 1.5% of the best arm, 2.142).
Stage 1e: FlyFormer-S real 2.009, no state path 2.007, lr 1e-2 about 2.02, strict about 2.06, dense and random masks
still running when this was written (dense 2.000 and random 2.046 at step 4,392). FlyFormer-S passes its 3% bar
against the best FlyFormer shape, so it is the **second candidate**, at 5 layers, MLP 2.5x, lr 3e-3.

Stage 2 runs both candidates. For FlyFormer-S the arms are: real wiring, neuron-shuffled wiring, dense mask, random
mask, and a transformer matched to its parameter count. M1-M3 apply to each candidate; for FlyFormer-S, M3 needs real
to beat shuffled, dense and random by 1.5% on every seed. The device brain is the candidate with the lower 3-seed mean.

## Stage 2: confirmation (3 seeds: 1, 2, 3)

Same data and budget. Arms: the chosen configuration with real wiring, the same with shuffled wiring, and a
transformer matched to its parameter count. The base brain is rerun on seeds 1-3 in the same batch.

Seed spread at this scale is about 1.5% of bits/byte, so a gap counts only if it holds on every seed.

- **M1 stronger than the base brain.** Chosen configuration is at least 1.5% lower in bits/byte than the base brain on
  each of the 3 seeds. It has more parameters than the base brain, so M1 alone does not say the parts are efficient.
- **M2 against the transformer.** "Matches" if the 3-seed mean is within 1.5% of the size-matched transformer;
  "beats" only if at least 1.5% lower on every seed. Otherwise it is reported as behind, with the gap.
- **M3 wiring (report only).** Real against shuffled, with the seed count. A claim needs 1.5% on every seed.

## Stage 3: the pretrained device brains

The chosen configuration at watch and phone size, pretrained together on the code-mixed corpus of `docs/DUET_SPEC.md`
(the phone brain teaches the watch brain), then exported with `scripts/apple_export.py` / `apple_pretrained.py`.
The Swift model (`apple/Sources/FlyBrainCore`) must pass its self-test against PyTorch for this configuration.

## Stage 2 results (read 2026-12-28 at 12:35 UTC, box clock; 3 seeds each, watch size, 2e7 bytes English, valid bits/byte)

| arm | params | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| FlyFormer-S real wiring | 1,307,591 | 2.0097 | 2.0241 | 2.0169 | 2.0169 |
| FlyFormer-S shuffled connectome | 1,307,591 | 2.0065 | 2.0215 | 2.0145 | 2.0142 |
| FlyFormer-S random mask, same density | 1,307,591 | 2.0092 | 2.0137 | 2.0069 | 2.0099 |
| FlyFormer-S dense (no mask) | 1,307,591 | 1.9640 | 1.9664 | 1.9683 | 1.9662 |
| transformer matched to FlyFormer-S | 1,314,305 | 1.9994 | 2.0019 | 2.0024 | 2.0012 |
| 2 brains (16 pops x 24) + cx + mb, real | 1,598,497 | 2.1691 | 2.1626 | 2.1654 | 2.1657 |
| same, shuffled | 1,598,497 | 2.1703 | 2.1672 | 2.1658 | 2.1678 |
| transformer matched to it | 1,609,217 | 1.9810 | 1.9856 | 1.9880 | 1.9849 |
| base FlyFormer (64 pops x 16) | 1,226,641 | 2.2452 | 2.2445 | 2.2485 | 2.2461 |

Reading: FlyFormer-S is 10.2% better than the base and 0.8% behind its transformer; real, shuffled and random wiring are
within seed spread of each other; the dense mask is 2.5% better than real wiring and 1.7% better than the transformer.
The multi-brain model is 3.6% better than the base, with no wiring effect, and 9.1% behind its transformer.

## Stage 3L: large trilingual brains (added 2026-12-28 at 12:36 UTC, as its runs were started)

The user asked for stronger brains that can chat in English, Hindi, Bangla and the code-mixed forms, and gave the second
box for it. The 1.3M / 6.2M sizes cannot do that, so stage 3L trains inference-size brains; on-device training is not a
goal at this size.

- Model: FlyFormer-S. Watch d_emb 256, 8 layers (8,207,321 parameters); phone d_emb 512, 12 layers (48,935,045);
  mlp_mult 2.5; window 512 bytes; byte vocabulary.
- Training: scripts/duet.py, phone teaches watch (alpha 1), 6e8 bytes of the duet corpus (335 MB: en 25%, hi 20%, bn 20%,
  Hinglish 20%, Banglish 4% real + 11% rule-romanised), batch 256, no activation checkpointing, TF32 matmul,
  checkpoint every 200 steps. lr 2e-3 for FlyFormer-S, 1.5e-3 for the transformer: neither is tuned at this size.
- Runs, 1 seed each (seed 1): L-real, L-dense (fs_mask=dense) on box 2; L-shuf (shuffled connectome) and L-tf
  (size-matched transformer) on box 1.
- What it can show: one seed per arm, so a gap under about 1.5% between arms is noise, and the untuned learning rates
  make the transformer comparison soft. The numbers decide which weights ship; they are not evidence about wiring.
- Shipping rule, fixed now: ship L-real unless L-dense is more than 1.5% better on the mean of the six valid sets for the
  phone brain; in that case report both and let the user choose, since the dense model has no connectome in it.
- Not covered: dialogue. The corpus is web text, so these brains continue text; replying in a conversation needs a
  dialogue dataset, which is not chosen yet.

## Stage 3F: full-resolution brains (added 2026-12-28 at 12:48 UTC, before its runs started)

The user asked for full-resolution brains, not the population summary. `--arch moe` (FlyMoE) is that model: each expert
is the whole connectome, 166,700 neurons and 6,242,085 connections with a learned strength per connection.

- Model: 6 expert brains, top-2 routing, 3 synaptic hops, 2 layers, d_emb 256, byte vocabulary: 91,493,581 parameters.
- Measured before the run: about 250 bytes/s of training on a GPU shared with two stage-3L runs; 47 ms per byte forward
  on one server CPU thread. Every byte passes through 6.24M connections 12 times, so two GPUs cannot close the gap to
  stage 3L (about 97,000 bytes/s).
- Runs: F-real (box 2) and F-shuf (shuffled connectome, box 1), seed 1, 1e7 bytes of the duet corpus, window 128,
  batch 32, lr 1e-3 (untuned), state saved every 100 steps.
- What it can show: bits/byte of a full-resolution model after 1e7 bytes, real against shuffled on one seed (a gap
  under about 1.5% is noise). It has seen 60 times less text than the stage-3L brains, so it is not comparable to them
  and will not be able to chat. No device port exists for this model.
- Change at 13:02 UTC, before either run had logged a step or saved state: sharing a GPU with the full-resolution
  run slowed the stage-3L runs to well under half speed, so F-real and F-shuf were stopped and are queued to start by
  themselves when both stage-3L runs on their box have written result.json (`scripts/afterL.sh` on the boxes).

## Stage 4: chitchat fine-tune (added 2026-12-28 at 13:42 UTC, before any stage-3L run had finished)

- Start: the L-real watch and phone brains (fly-wired; the model the user wants on the watch), whatever L-dense scores.
- Data (scripts/dialogue_corpus.py, corpus v3, romanised and code-mixed first as the user instructed):
  `data3` 117.9 MB, permissive licences only: Hinglish 49% (IndicTalk romanised 25.5%, Gooftagoo 15.3%, Samvaad Latin
  8.1%), Banglish 35.6% (IndicTalk romanised only), native-script Hindi / Bengali / mixed 12.4%, English 3.2% (not
  repeated). `data3r` 126.3 MB = the same plus the research-only branch: EmpatheticDialogues (CC BY-NC, 4.9 MB) and
  DailyDialogue-bn (CC BY-NC-SA, translated, 3.6 MB). Weights from `data3r` must not be released.
  About 77% of `data3` is synthetic or generated; Banglish has no human-written source.
- Runs: C-real (data3) and Cr-real (data3r), each 2.4e8 bytes, batch 256, window 512, lr 5e-4 (untuned), phone teaches
  watch as before, seed 1. Then the queued full-resolution run.
- Measures: held-out bits/byte per source (conversations never in training), and the spelling-variation benchmark
  (evalsets/spelling_variants.json, 40 groups written by the assistant, not native-speaker reviewed; scripts/score_spelling.py):
  spread of reply bits/byte across spellings of one message, and the margin over a wrong message. Scored for L-real
  (before) and C-real / Cr-real (after), watch and phone.
- What it can show: one seed; whether fine-tuning lowers held-out dialogue bits/byte and whether replies depend on the
  message. It does not show that the brains hold a conversation: that needs people reading generated replies.

## Stage 3L results (read 2026-12-29; 1 seed each, 6e8 bytes, mean valid bits/byte over the six sets)

| arm | watch (8.2M) | phone (48.9M) |
|---|---|---|
| L-real, FlyFormer-S real wiring | 1.4482 | 1.3232 |
| L-shuf, shuffled connectome | 1.4511 | 1.3218 |
| L-dense, no mask | 1.4207 | 1.3015 |
| L-tf, size-matched transformer | 1.4333 | 1.3142 |

Reading: real and shuffled wiring tie (0.1% on the phone brain, one seed). The dense model is 1.64% better than real
wiring on the phone brain and 1.9% on the watch brain; the transformer is 0.7% and 1.0% better. Shipping rule: 1.64% is
over the 1.5% line, so both are reported and the choice is the user's; stage 4 started from L-real as fixed in advance.

## Stage 3F results (read 2026-12-29; 1 seed, 1e7 bytes, 1024 windows)

F-real 1.9605 bits/byte (91,493,581 parameters), F-shuf 1.9704 (91,352,449): a 0.5% gap on one seed, inside noise.
About 824 to 853 bytes/s of training with the GPU to itself.

## Stage 4 results (read 2026-12-29; 1 seed)

Mean held-out bits/byte over each run's own sets (10 for C-real, 12 for Cr-real, so the two means are not comparable):
C-real watch 1.1156, phone 0.9812; Cr-real watch 1.1333, phone 0.9982.

Spelling-variation benchmark, reply bits/byte (margin over a wrong message):

| | L-real (before) | C-real | Cr-real |
|---|---|---|---|
| watch, Hinglish | 3.604 (2.0%) | 2.775 (0.6%) | 2.484 (3.4%) |
| watch, Banglish | 3.506 (3.1%) | 3.424 (3.0%) | 3.101 (3.5%) |
| phone, Hinglish | 3.519 (3.7%) | 2.443 (5.8%) | 2.210 (5.5%) |
| phone, Banglish | 3.551 (1.9%) | 3.279 (3.8%) | 2.946 (3.6%) |

Reading: fine-tuning lowers reply bits/byte, more for Hinglish than Banglish. The margins stay small, so the reply
depends only weakly on the message; replies sampled from the exported C-real brains read as fluent Hinglish or Banglish
but are mostly off-topic. Spread across spellings is 7.5% to 9.3% after fine-tuning. Nobody has rated generated replies.

## Android chat app (2026-12-29)

`android/chat` (FlyBrain Chat, ai.flymind.chat) runs the C-real watch and phone brains offline through ExecuTorch 1.5.1.
`scripts/chat_export.py` writes one program per brain with a method per window length (64, 128, 256, 512 bytes); the
synaptic state scan is exported in an exact block-wise form because ExecuTorch has no logcumsumexp kernel. Checked on
the box against the PyTorch model: max logit error 1.6e-4 (watch) and 1.1e-3 (phone); 48 to 130 ms per byte (watch) and
131 to 373 ms per byte (phone) for windows up to 256 on 4 server CPU threads. The app keeps 256 bytes of conversation.
Not yet run on a phone: nothing is claimed for a device until it has.

## Caveats

- English bytes at 2e7 for stages 1-2; the device brains train on code-mixed bytes at 2e8.
- The central complex is a standard attention layer placed on 5 populations. If it closes the gap, the honest reading
  is that global attention was the missing part, not that fly wiring helps.
- Nothing is claimed for a device until the app has run on that device.
