# Gate 0: review of the plan and experiment spec (draft for approval)

Response to "FlyMind review: findings and the topology gate" (Vaiebhav, 2026-12-18). No training has been run yet.
The controls are implemented and unit-tested on the laptop (`tests/test_gate0.py`); the run script is `scripts/run_gate0a.sh`.
Numbers below come from `reports/RESULTS.md` (Track A: 10M tokens, SmolLM2 49k vocabulary, 3 seeds unless marked).
At 10M tokens the seeds differ by about 1.5% bits/byte.

## 1. What the review gets right

- The efficiency (linear recurrence plus dyadic block summaries) does not depend on the fly, so it cannot be the
  novelty. The only new claim is that the fly graph is a better structure than other graphs.
- Mamba-2 and Gated DeltaNet hybrids are missing as baselines. G3 and G4 should be measured against them.
- Long-context recall is untested, and FlyMind-5 has no full-attention layer.
- 10M to 300M tokens is short; these runs mostly measure how fast learning starts.

## 2. What is unfair, missing or wrong in the controls

**2.1 Part of Gate 0 has already run, and the review leaves those results out.**

| FlyMind-5 at 10M tokens, 3 seeds | bits/byte | vs real |
|---|---|---|
| real wiring | 2.198 | |
| no cross-brain router | 2.194 | -0.2% |
| routing prior learned from zero | 2.197 | 0.0% |
| one brain (no partition) | 2.205 | +0.3% |
| random 5-way partition | 2.210 | +0.5% |
| shuffled wiring | 2.251 | +2.4% |

The review treats "fly 5-way partition + fly 5×5 routing prior" as the fly claim (its model 4). In our runs that part
already shows no effect: removing the router costs nothing, and the partition controls are within noise. The only gap
larger than the seed spread is the shuffled wiring, which acts on the **64-population graph inside each brain** (masks,
Dale signs, log-synapse prior). Gate 0 must test that graph, not only the 5 × 5 table.

The review's evidence also leaves out FlyFormer-S, where real wiring equals shuffled (2.108 vs 2.114) and ignoring the
wiring is best (2.084). That counts against the fly, and the gate should state it up front.

**2.2 Our shuffled control is weak.** This has to be fixed whatever else changes.
- There is only one random graph. `load_graph` shuffles with `default_rng(0)` (`src/flymind.py:118`), so the three
  "shuffled" seeds are one graph trained three times. The review is right to ask for 3 or more graphs.
- It shuffles at the neuron level and then collapses to 64 populations. A random neuron graph collapses to a
  population matrix of about out-degree × in-degree (close to rank 1), so the top-k mask probably gives every
  population the same hub inputs. That is a degenerate graph, not "a random graph with the same links", and it may
  explain the 2.4% gap. Before spending GPU time, check this on the cached population graphs (CPU only, about 1 minute).
- **Checked on 2026-12-20 (`scripts/check_shuffle_degeneracy.py`, full male CNS): the shuffle is degenerate.**

  | graph | links | inputs shared between populations (Jaccard) | links from the 5 biggest hubs | modularity | top singular share |
  |---|---|---|---|---|---|
  | real | 521 | 0.10 | 19% | 0.58 | 0.47 |
  | neuron-level shuffle, seeds 0/1/2 | 622 | 0.80 | 50% | 0.00 | 0.70 |
  | population rewiring, graphs 1–5 | 521 | 0.09 | 19% | 0.38–0.40 | 0.34–0.42 |

  Every shuffled population takes nearly the same hub inputs, and the community split puts 60 of the 64
  populations in one brain. The old "real beats shuffled by 2.4%" compares against this hub graph, not a fair random
  graph. Arm G keeps it only for continuity; the decision rests on C (rewired) and D (random partition).

**2.3 Model 5 must say at which level the graph is rewired.** The graph the model uses is the 64-node population mask
(about 521 links). Rewire **that** graph: keep each population's in-degree and out-degree, the excitatory/inhibitory
sign carried by each edge, and the distribution of synapse weights. Also keep the sensory and descending roles, and
report the number of hops from sensory to descending populations, because the strict input/output bottleneck makes
depth depend on it.

**2.4 Model 6 (random partition) changes the link count.** In FlyMind-5 the mask inside a brain is the population
mask restricted to that brain. Fly communities maximise links inside brains, so a random partition removes many of
them. Model 6 then tests "fewer links" as much as "wrong communities". Measured on the 64-population graph shipped
with the app: the real partition keeps 346 of the 520 links inside brains, a random partition about 100, and a rewired
graph 156 to 182 (its communities are weaker: modularity about 0.34 against 0.58). So the existing "random 5-way
partition" result (2.210) came from a model with 70% fewer links. The fix, for the random partition and for the
rewired graphs, is to add random links inside the brains until the count is 346 again.

**2.5 Model 8 is not defined.** "Random mask, fly starting weights" has no meaning, because fly weights exist only on
fly edges. Redefine it as **all links allowed, starting from the fly log-synapse prior**. This is the `--fs-mask prior`
idea already in FlySlice. Model 7 (fly mask, starting weights not from the fly) needs the prior inside each brain set to
zero as well as the 5 × 5 one (`--f5-prior zero` covers only the 5 × 5 prior).

**2.6 The host model is not defined.** "Model 2 (Mamba-2 hybrid) + fly 5-way partition" is a new architecture nobody
has specified: partition its channels, its heads or its layers? If the fly graph cannot beat random graphs in the
model it was built for, it will not beat them inside a host model. So run the gate in two steps:
**0a** swaps the graph inside FlyMind-5 (cheap, mostly existing flags, decides any fail), and
**0b**, only if 0a passes, puts the 64-population graph in as block-sparse channel mixing in the recurrent layers of
the matched hybrid, against the same controls.

**2.7 The pass rule needs exact statistics.**
- "Best of models 3, 5 and 6" should mean the control arm with the lowest mean. Comparisons are paired by seed: the
  same seed sets both the data order and the starting weights in every arm.
- Random graphs vary from graph to graph as well as seed to seed. With 3 graphs, "fly beats all 3" happens by chance
  1 time in 4 (p ≈ 0.25). That cannot carry a claim. Use 5 rewired graphs (p ≈ 1/6) and report fly's rank among them.
- The effects seen so far (0.3% to 2.4%) are about the size of the seed spread at 10M tokens. Gate 0a must therefore
  train longer than 10M tokens, and the spread is measured on the real arm.

**2.8 The token budget versus "one cheap test".** 20 tokens per parameter at about 47M parameters is about 1B tokens
per run. About 25M of the 47M parameters are the 49k × 512 embedding, so 20 tokens per non-embedding parameter would
be about 450M. Measured single-lane training speed: Transformer-5L about 22k tok/s, FlyFormer about 15k tok/s.
FlyMind-5's forward pass is about 3× slower than FlyFormer's (104.5 ms against 36.1 ms), so it probably trains at
roughly 5k tok/s; this needs measuring. At that speed a 1B-token FlyMind-5 run takes about 2 days, and the full grid
would take weeks. Proposal: Gate 0a at **100M tokens** (10× the existing runs). 1B tokens only in 0b, for the finalists.

**2.9 Smaller points.**
- Recall: FlyMind-5 trains at 512 tokens, so recall at 8k means nothing without a long-context stage. In Gate 0, use
  in-context key-value recall at the training length as the recall check. The 8k–32k tests belong to G4,
  after the same long-context stage for every model.
- The "exact answers from a discharge note" test must use public notes (MTSamples, CodiEsp), never MIMIC (repo rule).
  The default `--mix` includes `mimic=0.15`; every run must pass the Track A mix explicitly.
- Our transformer baseline already has RoPE and SwiGLU but uses LayerNorm. Switching to RMSNorm is a small change
  for G3.
- The hybrid baseline needs `mamba_ssm` or `fla` (flash-linear-attention) installed on the box; check this first.

## 3. Gate 0a: experiment spec

Common to every run: `--preset s-flymind5` (9 layers, 64 populations × 48, about 47M parameters, the same for every
graph arm because graph swaps do not change parameter shapes), `--tokenizer smol49k`,
`--mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264`, `--seq-len 512`, `--amp bf16`,
`--pretrain-tokens 1e8`, milestones `1e7,2.5e7,5e7,1e8`. Seeds 1234, 2, 3. Each run logs its graph statistics
(links, excitatory share, links kept inside brains, modularity, hops from sensory to descending) to `eval.json`.

| # | Arm | Flags (new ones marked *) | Runs |
|---|---|---|---|
| A | fly (real) | default | 3 |
| B | no graph: 5 equal brains, all links inside each brain, no 5 × 5 prior | `--f5-partition equal`* `--f5-mask dense`* `--f5-prior zero` | 3 |
| C1–C5 | fly graph rewired at the population level, keeping degrees, signs and weights (5 graphs), link count inside brains matched | `--wiring rewired`* `--rewire-seed k`* `--f5-match-links 1`* | 5 graphs × 1 seed + graph 1 × 2 more seeds = 7 |
| D | random partition, same brain sizes (a new partition per seed), link count matched | `--f5-partition random` `--f5-match-links 1`* | 3 |
| E | fly mask, no fly starting weights | `--f5-syn-prior zero`* `--f5-prior zero` | 3 |
| F | all links allowed, fly starting weights | `--f5-mask prior`* | 3 |
| G | old neuron-level shuffle, a new graph per seed, for continuity | `--wiring shuffled --shuffle-seed s`* | 3 |

Total: 25 runs × 100M tokens = 2.5B tokens. Measured on the H200 (2026-12-20): one lane trains at 7.5k tok/s, and four
lanes together at about 13–14k tok/s with the GPU at 100%, so the grid takes about 50 hours. The script runs one
queue (deciding arms first) with `LANES` workers. On the real graph every arm has 47,854,520 parameters, and the
link-matched arms have 336 links inside brains, the same as real (the app's graph gives 346).

**Evaluation:** FineWeb bits/byte (headline); in-context recall without extra training (64 random key-value token
pairs, then each key again; accuracy and the log-likelihood of the right value, written to `eval.json` with the graph
statistics); peak memory and tokens/s on the same GPU. If recall is at chance in every arm at 100M tokens, rule 5 is
reported as "not measurable" and a trained MQAR task is added in Gate 0b.

**Code (written, 57 tests pass on CPU, not yet run on the box):** `rewire_population_graph`, `brain_links` and
`recall_eval` in `src/flymind.py`; flags `--wiring rewired`, `--rewire-seed`, `--shuffle-seed`, `--f5-partition equal`,
`--f5-mask`, `--f5-syn-prior`, `--f5-match-links`, `--recall-pairs`. Every graph arm has exactly the same parameter
count. `TOKENS=1e7 scripts/run_gate0a.sh` rehearses the whole grid at the old 10M budget.

## 4. Decision rule (fixed before any result)

**PASS 0a** only if all of these hold:
1. A has the lowest mean bits/byte of A to G.
2. On every paired seed, A is lower than B, C1, D, E, F and G.
3. A is lower than all 5 rewired graphs C1–C5.
4. The gap from A to the best control is larger than A's spread between seeds.
5. A's in-context recall accuracy is no more than 1 point below the best control.

**Diagnosis:** if A beats C but E is as good as A, the benefit comes from the mask. If A beats C only when F is close
to A, it comes from the starting weights, which is a weaker claim.

**FAIL:** anything else. Stop the fly line and write up the negative result, including FlyFormer-S (real = shuffled,
dense best) and the FlyMind-5 router ablation. Continue for efficiency only if the plain hybrid is also beaten in G4.

**If 0a passes → Gate 0b:** a matched hybrid (Gated DeltaNet or Mamba-2, one full-attention layer every 4–8 layers)
at about 50M parameters, in four versions: plain, fly graph, best rewired graph, and dense. Plus a modern transformer.
3 seeds each at 1B tokens. The same rule applies, then G3 and G4.
