# Gate 1: does FlyFormer-S beat tuned dense and generic sparse models? (pre-registered 2026-12-23)

This is the last GPU sprint of the 103M line. Its question: does fly-inspired population-sliced computation give a real
advantage over a properly tuned conventional model of the same size? It runs no new real-vs-shuffled experiments.

## Why

In the healthcare batch, FlyFormer-S beat a 7-layer transformer by 7.5% PMC bits/byte (1.191 vs 1.288, 3 seeds).
Every arm ran at lr 1e-3, which was not tuned for the transformer. The literature says a sparse model should help
least at about 3 tokens per parameter, which is where this batch was (Frantar et al. 2023).
FlyFormer-S is the transformer plus a gated linear recurrence whose matrices are masked by the population graph,
plus central-complex positions and dopamine head gains. So the result could come from an untuned baseline, from adding
a recurrence, or from the fly structure. This gate separates the three.

## Arms (all about 103-105M parameters, same protocol as docs/HEALTH_SPEC.md)

| Arm | Model | Parameters |
|---|---|---|
| fsr | FlyFormer-S, real wiring, d 768, 6 layers | 103.3M |
| tf | Transformer, d 768, 7 layers | 103.9M |
| tfdeep | Deep-thin transformer, d 512, 19 layers | 104.9M |
| bsr | FlyFormer-S skeleton with generic block sparsity: as many population links as the real mask, placed at random, no strengths or Dale signs, no central-complex positions, no dopamine gains (`--fs-mask random --fs-cx 0 --fs-dan 0`) | 103.3M |
| dns | Same skeleton with a dense recurrence: no mask (`--fs-mask dense --fs-cx 0 --fs-dan 0`) | 103.3M |

Protocol: 300M tokens of PMC 70% / FineWeb-Edu 30%, smol49k vocabulary, batch 16 x 512, bf16, distillation from
SmolLM2-1.7B (0.5 CE + 0.5 KL), cosine schedule with 1% warm-up.

## Phase 1: learning rate, tuned per arm (seed 0, never a test seed)

Each arm runs at lr 5e-4, 1e-3 and 2e-3 for 50M tokens, with the full schedule at that length. The best lr is the one
with the lowest held-out PMC bits/byte at the end. If the best value is at the edge of the grid, one more value one
step beyond it (2.5e-4 or 4e-3) is run, and the best of the four is used.

## Phase 2: test (seeds 1234, 2, 3 at each arm's best lr)

If fsr's best lr is 1e-3, the healthcare fsr runs, which used the same protocol and seeds, count as its test runs.

## Pass rule (primary measure: held-out PMC bits/byte at 300M tokens)

**FlyFormer-S advantage:** fsr has lower PMC bits/byte than EACH of tf, tfdeep, bsr and dns on all 3 paired seeds,
and its mean gap to the best of them is larger than the larger seed range (max - min over the 3 seeds).

- If it passes against tf and tfdeep but not against bsr or dns, the advantage comes from a recurrence or from generic
  sparsity, not from fly structure.
- If it fails against tf or tfdeep, the healthcare win was an untuned baseline.

**Decision:** pass, and FlyFormer-S is kept as the architecture contribution. Fail, and claims of a special FlyFormer
advantage stop; the simplest arm within the seed range of the best one is carried into FlyMind Edge.

## Reported, not part of the pass

- FineWeb bits/byte, and ICD-10 micro-F1, specialty and SST-2 accuracy from flytasks fine-tunes (3 task seeds per test
  backbone), with the TF-IDF reference 0.357 / 0.848 / 0.812.
- Cost: training tokens per second and peak GPU memory from `train_stats.json`.

A crashed run is rerun with the same seed. No run is dropped because of its result. After this gate the 103M line
stops, whatever the outcome.
