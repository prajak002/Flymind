# Wiring multiple task heads to fly circuits

Written 2026-12-22, before any result. Code: `src/flytasks.py --head-wiring`, `tests/test_heads.py`.
Runs on the healthcare backbones of `docs/HEALTH_SPEC.md` once they finish pretraining.

## Question

FlyFormer-S's 768-dim stream is cut into slices that belong to fly populations, and every population has a job:
sensory (240 dims), descending (192), central complex (37), mushroom body (22), dopamine neurons (8) and
interneurons (269). Three classification heads share the backbone: ICD-10 coding, specialty and sentiment.
Summarisation keeps the language-model head. The question is whether connecting each head to the circuit that
biology suggests for its job works better than connecting it to random dims of the same width. A second question is
which circuits a head picks when it is free to choose.

## Head wirings

| wiring | ICD-10 head reads | specialty head reads | sentiment head reads |
|---|---|---|---|
| full | the whole stream (768); current default | whole stream | whole stream |
| desc | descending (192) | descending | descending |
| bio | mushroom body + descending (214): associative memory of many sparse codes, plus output | interneurons + descending (461): broad integration | dopamine + mushroom body (30): dopamine neurons signal valence, mushroom-body output neurons read it |
| rand | 214 random dims | 461 random dims | 30 random dims (same widths as bio, fixed seed) |
| learned | whole stream, times a learned weight per subcircuit (6 weights, all 1 at start) | same | same |

## Runs

- **Backbones:** the 3 real-wiring FlyFormer-S models (fsr-s1234, s2, s3) and, for bio and rand only, the 3
  shuffled-wiring ones (fss). The population assignment is identical in both; only the synapses differ.
- **Fine-tuning:** `flytasks train`, 4000 steps, task seeds 0, 1, 2 per backbone.
- **Count:** real backbones 4 wirings (desc, bio, rand, learned) × 3 × 3 = 36 fine-tunes. Shuffled backbones bio and
  rand × 3 × 3 = 18. The full wiring runs come from the healthcare batch itself (9 + 9).

## Pass rules

Metrics: ICD-10 micro-F1 and specialty accuracy on the dev/test splits, and SST-2 accuracy for the sentiment head.

1. **Bio wiring beats random wiring:** on real backbones, bio is higher than rand on all 3 backbone seeds (mean over
   the 3 task seeds), for the task's metric, with a mean gap larger than the larger range over the 3 backbone seeds.
   Scored per task; a pass on one task is reported as exactly that.
2. **The circuit role depends on the real wiring:** rule 1 passes on real backbones and fails on shuffled ones.
3. **Against full:** reported, not a pass rule (bio heads are narrower, so they may lose to full and still pass rule 1).
4. **Learned gates:** reported descriptively, as the final weight per subcircuit for each head, mean and range over
   the 9 fine-tunes. "Picks a circuit" only if that subcircuit has the highest weight in all 9.

All runs are reported. A crashed run is rerun with the same seeds.
