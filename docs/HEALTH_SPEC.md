# Healthcare FlyFormer: biomedical pretraining with distillation, then clinical tasks

Written 2026-12-22, before any run of this batch. Script: `scripts/run_health.sh`; runs in `/workspace/health/runs_health`.

## Why this recipe

The earlier clinical results (`reports/RESULTS.md`, 1 seed) used the older FlyFormer, 99.8M parameters and 300M tokens with
8% Hindi, and FlyFormer trailed both TF-IDF and the transformer on every task. Since then:

- FlyFormer-S matched the size-matched transformer at 10M tokens on 3 seeds.
- Distillation from SmolLM2-1.7B gave every model 3–5% lower bits/byte on every seed.

This batch combines the two, with a mostly biomedical mix.

## Arms (3 pretraining seeds each: 1234, 2, 3)

| name | model | parameters |
|---|---|---|
| fsr | FlyFormer-S, real male-CNS wiring, d_emb 768, 6 layers | 103.3M |
| fss | FlyFormer-S, shuffled wiring (connectome control; neuron-level shuffle, see GATE0_SPEC.md 2.2) | 103.3M |
| tf | transformer, d_emb 768, 7 layers (size-matched control) | 103.9M |

All arms use the same setup:

- **Data:** 300M tokens, PubMed Central open access 70% and FineWeb-Edu 30%.
- **Tokenizer and precision:** SmolLM2 49k vocabulary, bf16.
- **Batch:** 16 × 512.
- **Distillation:** loss = 0.5 CE + 0.5 KL against frozen SmolLM2-1.7B, temperature 1.

## Clinical tasks

`src/flytasks.py train` on each backbone with task seeds 0, 1, 2, so 9 fine-tunes per arm. TF-IDF + logistic
regression is the reference. Public data only:

- ICD-10 coding: CodiEsp-en, 500 training and 250 dev cases, 393 categories.
- Specialty: MTSamples.
- Sentiment: SST-2.
- Summarisation: MTSamples.

## What is reported (all runs, whatever the outcome)

1. Held-out bits/byte per corpus (PMC, FineWeb), mean and range over the 3 pretraining seeds.
2. Per task: mean and range over all 9 fine-tunes of each arm, and per pretraining seed (mean of its 3 task seeds).

## Pass rules

- **Wiring effect:** fsr beats fss on all 3 pretraining seeds, both on held-out PMC bits/byte and on ICD-10 micro-F1
  (mean over task seeds), with a mean gap larger than the larger seed range.
- **Healthcare FlyFormer is competitive:** on ICD-10 micro-F1 and specialty accuracy, fsr's mean is within the
  transformer's seed range or above it. "Beats TF-IDF" only if fsr's mean minus its range is above TF-IDF.

A crashed run is rerun with the same seed. No run is dropped because of its result.
