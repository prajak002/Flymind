# FlyBrain Duet: two connected brains for offline code-mixed chat on watch and phone

Pre-registered on 2026-12-24, before any Duet result existed. Part of FlyBrain Watch.

## Idea

An offline assistant split across a watch and a phone has two brains of very different size, and the only link between
them is a slow, sometimes absent Bluetooth connection, which carries text and not hidden states. Duet trains both
brains *together* in one pretraining run so that they work as one system:

1. **Teaching.** The phone brain (6.7M parameters) teaches the watch brain (1.2M) online during pretraining (KL to the
   phone brain's next-byte distribution, teacher detached). The watch brain must stand alone when the phone is away.
2. **Dopamine gate.** A linear head on the watch brain predicts its own surprise (bits) on the next byte. Chunks or
   turns with high predicted surprise go to the phone brain; the rest stay on the watch. This is the cascade.
3. **Speculative drafting.** When both brains are on the phone, the watch brain drafts bytes and the phone brain checks
   them. Teaching should raise how often the two agree, and so how many bytes each phone pass yields.

Both brains are byte-level (vocabulary 256, no tokenizer on device; Hindi and Bangla characters are 3 bytes), at the
device sizes the iPhone/Watch apps already run (`scripts/device_export.py`).

## Data (`scripts/chat_corpus.py`, ODC-By 1.0)

320 MB: English 25% (FineWeb-Edu), Hindi 20% and Bangla 20% (FineWeb-2 native script), Hinglish 20% (FineWeb-2
hin_Latn, real), Banglish 4% real (ben_Latn) + 11% rule-romanised Bangla from other documents (synthetic, `bnR`).
Non-English documents pass an adult-content blocklist, a spam filter and de-duplication. Validation sets: en, hi, bn,
hiL, bnL (real) and bnR (synthetic, reported separately). The main score `real5` is the mean over en, hi, bn, hiL, bnL.

## Runs (`scripts/run_duet.sh`, `scripts/duet.py`)

2e8 training bytes per run, batch 48 x 256 bytes, AdamW lr 3e-3 (best lr of both FlyFormer sizes in the tiny sweep),
cosine schedule, beta 0.1 (gate), tau 1.

| arm | brains | alpha (teaching) | seeds |
|---|---|---|---|
| fly-duet | FlyFormer, real male-CNS wiring | 1 | 1, 2 |
| fly-solo | FlyFormer, real wiring | 0 | 1, 2 |
| tf-duet | size-matched transformers | 1 | 1, 2 |
| tf-solo | size-matched transformers | 0 | 1, 2 |
| shuf-duet | FlyFormer, shuffled-connectome wiring | 1 | 1 |

Solo runs train the same two brains in one process with no teaching, so each pair sees identical data in identical
order (data order depends only on the seed).

## Pass rules (fixed now)

Seed spread at this scale is taken as 1.5% of bits/byte (CLAUDE.md); a gap counts only if it holds for both seeds.

- **H1 teaching.** Watch-brain `real5` bits/byte is lower with teaching than without, by at least 1.5%, for both seeds,
  separately for fly and for tf brains.
- **H2 gate.** At 20% of 64-byte chunks sent to the phone, the gate closes at least 30% of the gap between random and
  oracle choice (`gap_closed_at_0.2` >= 0.3), mean over the real sets, both seeds.
- **H3 drafting.** Greedy drafting with gamma 4 yields at least 2.5 bytes per phone pass on Hinglish and Banglish
  (hiL, bnL), and teaching raises the watch/phone agreement rate over solo for both seeds.
- **Wiring (report only).** fly-duet vs shuf-duet (1 seed) and fly vs tf are reported with their seed counts. No claim
  about the fly wiring is made from this batch. The tiny sweep already found transformers ahead at these sizes
  (tuned watch 2.00 vs 2.23, phone 1.94 vs 2.08 bits/byte on English).

## Caveats stated up front

- Drafting is measured teacher-forced on real text, a proxy for acceptance during generation.
- The cascade is scored per 64-byte chunk; a chat turn is a longer unit.
- This is pretraining only. Chitchat needs a dialogue fine-tune on data not yet approved.
- No on-device claim until the brains run on the iPhone and Watch (the apps in `apple/` already run these sizes on a Mac).
