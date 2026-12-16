# FlyMind research proposal: from "a fly-wired LM" to "what the fly connectome's circuits buy"

Status: draft, 2026-12-16. Target: NeurIPS (main track) rather than ICML; a workshop paper is the fallback.

## 1. Where we stand (honest summary of the evidence)

### 1.1 Language modelling, 10M tokens (Track A protocol, bits/byte, lower is better, 3 seeds each)

| Model | fineweb | dolma | pmc | sangraha |
|---|---|---|---|---|
| FlyFormer-S, real wiring | 2.108 | 2.221 | 1.937 | 1.406 |
| FlyFormer-S, shuffled wiring | 2.114 | 2.227 | 1.936 | 1.421 |
| FlyFormer-S, dense state (wiring ignored) | 2.084 | 2.199 | 1.911 | 1.287 |
| FlyFormer-S, real wiring + distillation | **2.030** | **2.136** | **1.840** | **1.358** |
| FlyFormer-S, shuffled wiring + distillation | 2.033 | 2.138 | 1.851 | 1.371 |
| Transformer 5L + distillation (46.2M params; FlyFormer-S 49.5M) | 2.038 | 2.143 | 1.846 | 1.366 |

Distillation: frozen teacher HuggingFaceTB/SmolLM2-1.7B (same 49k tokenizer), loss = 0.5 CE + 0.5 KL(teacher || student),
temperature 1 (`--distill-teacher`, `scripts/run_distill_10m.sh`).

What this shows:

- Distillation helps by 3.4-5% bits/byte with every seed on every domain, but it helps the shuffled wiring just as much.
  It is a training improvement, not evidence for the connectome.
- Real vs shuffled: 0.1-1.0% apart, with and without distillation. That is under the ~1.5% seed spread at 10M tokens:
  no wiring effect can be claimed with 3 seeds.
- Dense beats real by about 0.024 bits/byte on fineweb with every seed: the hard connectome mask costs performance.
  `--fs-mask prior` (all connections trainable, initialised from the wiring) is added to test whether wiring works better
  as a prior than as a constraint.

### 1.2 Clinical and NLP tasks (one run each, `tasks/*/metrics.json`)

| Task | TF-IDF | Transformer 5L | FlyFormer |
|---|---|---|---|
| ICD-10 micro-F1 (CodiEsp-en) | **0.357** | 0.285 | 0.193 |
| ICD-10 macro-F1 | 0.132 | **0.148** | 0.098 |
| ICD-10 P@5 | **0.386** | 0.322 | 0.186 |
| Specialty accuracy (MTSamples) | **0.848** | 0.835 | 0.798 |
| Sentiment accuracy (SST-2) | **0.812** | 0.705 | 0.646 |
| Summarisation ROUGE-L (MTSamples; lead-1 = 0.291) | n/a | **0.344** | 0.309 |

FlyFormer is last on every task and 4-5x slower than the transformer (36-40 ms vs 8 ms per 512 tokens).
A paper claiming the connectome helps clinical coding is not supported today.

## 2. The change of claim

From: "a fly-connectome-constrained LM is a better LM" (contradicted by the data).

To: **"specific circuits of the real connectome confer specific capabilities that transformers lack, and removing those
circuits removes those capabilities."** That is a claim about neural architecture itself, testable with lesions,
and it does not require winning a perplexity race at scale.

## 3. Directions

### 3.1 Mushroom body: one-shot, non-forgetting learning (lead direction)

The fly mushroom body expands sensory input into a large sparse Kenyon-cell code and learns associations in one shot
through dopamine-gated plasticity at the KC -> MBON synapses; flies learn new odours without overwriting old ones.

- Build a memory module from the real MaleCNS KC / MBON / DAN wiring (the FlyFormer-2 `ff2` runs already have a
  mushroom-body memory to start from).
- Test: few-shot and class-incremental continual learning against a size-matched transformer, adapters / LoRA,
  replay, and FlyHash-style random expansion.
- Clinical hook: **rare ICD-10 codes**. The long tail (macro-F1 0.098 today) is where transformers fail and
  one-shot association could win: per-code F1 binned by training frequency, and codes held out then added one at a time.
- Prior work to cite and beat: Dasgupta, Stevens, Navlakha, "A neural algorithm for a fundamental computing problem",
  Science 2017 (FlyHash); Shen, Dasgupta, Navlakha, "Algorithmic insights on continual learning from fruit flies",
  PNAS 2023. The new step: the measured wiring rather than random expansion, shown to matter by controls.

### 3.2 Central complex: the neurosymbolic angle

The central complex holds a ring attractor for heading and performs vector computation (path integration): a
biological circuit for structured variables.

- Test whether central-complex wiring improves variable binding, relational reasoning and systematic generalisation:
  SCAN, COGS, CLUTRR, length generalisation.
- Transformers are known to be weak here; a clear win would be a strong result.

### 3.3 In-silico lesions that reproduce in-vivo lesions (mechanistic section)

Every unit of the model belongs to a named cell type with a known neurotransmitter, which no transformer has.

- Silence one cell type (or one neuropil) and test whether the model loses the capability the fly loses when that
  type is silenced (mushroom-body output -> associative memory; central complex -> heading / integration).
- A match between model lesions and published fly lesions is a result neither ML nor neuroscience readily produces,
  and it makes the model interpretable by construction: the neurosymbolic claim made concrete.

## 4. Requirements for any claim

| Requirement | Why |
|---|---|
| Degree-preserving rewired control as well as fully shuffled | Shows the specific wiring matters, not just its statistics (degrees, sparsity) |
| Size-matched transformer and a strong published baseline | "Beats our own small transformer" is not enough |
| 10+ seeds wherever the effect is under ~2% | 3 seeds cannot resolve a gap under the 1.5% seed spread |
| Ablate motifs, modules, recurrence | A fundamental result needs the "why", not only the "that" |
| A curve over data or model size | Does the advantage grow or shrink with scale |
| Public data only (CodiEsp-en, MTSamples, SST-2, FineWeb, Dolma, PMC, Sangraha) | Project rule; no MIMIC |

## 5. Plan

1. Done: distillation batch finished (2026-12-16); FlyFormer-S + distillation and Transformer 5L + distillation are within 0.4-0.6% (noise). Add it to the run tracker.
2. `--fs-mask prior`, 3 seeds, against real / shuffled / dense: is the wiring better as a prior?
3. Pilot for 3.1 (about one box-day): mushroom-body module on rare ICD-10 codes,
   real wiring vs degree-preserving rewired vs random expansion vs transformer, 5 seeds.
4. Decide on the paper from the pilot: if real wiring beats both controls by more than the seed spread, add the lesion
   study (3.3) as the mechanistic section and build toward NeurIPS; otherwise write up the current architecture and
   controls honestly for a neuro-AI workshop.

Each box run is approved before it starts (the box bills while running).

Connectome: MaleCNS v1.0 (Janelia, CC-BY 4.0). Research use only; not a medical device.
