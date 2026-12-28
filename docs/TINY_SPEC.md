# Tiny-model sweep: does the fly wiring help at watch and phone size?

Written 2026-12-22, before any test-seed run. Script: `scripts/tiny_sweep.py`; runs in `runs_tiny/` on the box.

## Question

At the sizes the watch and phone apps train (byte-level FlyFormer, 1.23M and 6.70M parameters), does the real
male-CNS population graph give lower held-out bits/byte than the same architecture on control graphs, and how does it
compare with a transformer of the same size?

## Arms (same byte corpus, data order, optimizer, schedule and token budget per seed)

| arm | model | graph |
|---|---|---|
| real | FlyFormer (1 brain, 64 populations) | real male CNS |
| shuffled | FlyFormer | neuron-level shuffle of postsynaptic targets, shuffle_seed = seed (required control; known to give a hub-dominated population graph, see GATE0_SPEC.md 2.2) |
| rewired | FlyFormer | degree-preserving rewiring of the real population graph, rewire_seed = seed (the fair random graph) |
| tf | decoder-only transformer, d_emb as FlyFormer | none; layers 5 / mlp 3.5 (watch, 1,223,681 params) and layers 7 / mlp 3.5 (phone, 6,725,377), within 0.3% of FlyFormer |

Sizes: watch (pop_dim 16, 4 layers, d_emb 128, seq 128) and phone (pop_dim 32, 6 layers, d_emb 256, seq 256), as in
`scripts/device_export.py`. Vocabulary 256 bytes. fp32. AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, warmup 2%,
cosine to 10%. Batch 32 sequences.

Data: FineWeb-Edu sample/10BT. Train: 256 MiB of file 001. Held-out: 4 MiB of file 000 (the file flymind.py also
holds out). Score: bits/byte on 1024 fixed evenly spaced windows of the held-out bytes at the end of training.

## Procedure

1. **Tuning (seed 0 only):** for every arm and size, learning rate in {1e-3, 3e-3, 1e-2} at the full budget; each arm
   uses its own best rate. Seed 0 is never used in the test. (A 2M-byte speed benchmark on seed 0 was looked at before
   this was written: watch real 2.917, rewired 3.040, shuffled 3.074, tf 2.855. It is not part of any result.)
2. **Test:** seeds 1, 2, 3, 4, 5 for every arm and size at the tuned rate. The budget is the one in the last section,
   fixed before the tuning runs.
3. All runs are reported, both sizes, whatever the outcome. A crashed run is rerun with the same seed; no run is
   dropped for its result.

## Pass rule (per size)

**Wiring effect (the positive result):** real has lower bits/byte than BOTH shuffled and rewired on all 5 paired seeds,
AND the mean gap to the closer of the two controls is larger than the larger seed range (max - min over the 5 seeds)
of real and that control.

**Against the transformer (reported, not part of the pass):** mean real - tf with both seed ranges. "Matches the
transformer" only if |mean gap| is smaller than tf's seed range; "beats" only if real is lower on all 5 paired seeds
with a mean gap larger than the larger seed range.

The wiring effect counts as found at a size only if that size passes; passing at one size and not the other is
reported as exactly that.

## Budget

20M bytes per run at both sizes (watch: 4,882 steps x 32 x 128; phone: 2,441 steps x 32 x 256). 4 arms x 2 sizes x
(3 tuning + 5 test) = 64 runs.
