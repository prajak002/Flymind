<div align="center">

# FlyMind

### Connectome-Constrained Language Models on the Complete Male *Drosophila* Central Nervous System

[![version](https://img.shields.io/badge/version-v0.1.0-blue)](CHANGELOG.md)
[![connectome](https://img.shields.io/badge/connectome-MaleCNS%20v1.0-teal)](https://male-cns.janelia.org)
[![neurons](https://img.shields.io/badge/neurons-166%2C700-informational)](#2-the-connectome-substrate)
[![synapses](https://img.shields.io/badge/connections-6.24M-informational)](#2-the-connectome-substrate)
[![python](https://img.shields.io/badge/python-%E2%89%A53.10-yellow)](pyproject.toml)
[![pytorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.3-orange)](pyproject.toml)
<br/>
[![tests](https://img.shields.io/badge/tests-pytest-brightgreen)](tests)
[![data](https://img.shields.io/badge/data-public%20only-success)](#12-acknowledgements-and-data-sources)
[![seeds](https://img.shields.io/badge/claims-3%2B%20seeds%20%C2%B7%20shuffled%20%26%20transformer%20controls-lightgrey)](#0-latest-results-december-2026)
[![status](https://img.shields.io/badge/status-active%20research-purple)](docs/RESEARCH_PROPOSAL.md)
[![weights](https://img.shields.io/badge/%F0%9F%A4%97%20weights-Hugging%20Face-ffd21e)](https://huggingface.co/Pras13/flymind-10m-benchmark)

**Can the real wiring diagram of an insect brain serve as the computational core of a language model?<br/>Which neuron model works inside it, and does biological wiring beat random wiring at equal size?**

[Latest](#0-latest-results-december-2026) · [Abstract](#abstract) · [Architecture](#3-system-architecture) · [Models](#4-model-family) · [Protocol](#5-experimental-protocol) · [Results](#6-results-v010) · [Reproduce](#8-reproducibility) · [Roadmap](#10-roadmap) · [Proposal](docs/RESEARCH_PROPOSAL.md) · [Cite](#11-citation)

<br/>

<img src="figures/flyformer_architecture.png" alt="FlyFormer architecture: the fruit-fly connectome as a Transformer's residual stream" width="760"/>

<sub><b>FlyFormer</b>: 166,700 MaleCNS neurons coarse-grained to 64 populations; cross-population mixing is restricted to the 521 real, Dale-signed pathways.</sub>

</div>

---

> [!NOTE]
> **News, December 2026**
> - 🧪 **Pretraining distillation** from SmolLM2-1.7B: −3.4 to −5.0% bits/byte for FlyFormer-S on every domain and every seed, but the shuffled wiring gains just as much ([results](#0-latest-results-december-2026)).
> - 🧭 **New research direction**: from "a fly-wired LM" to *which circuits of the connectome buy which capabilities* (mushroom-body one-shot memory, central-complex binding, in-silico lesions): [`docs/RESEARCH_PROPOSAL.md`](docs/RESEARCH_PROPOSAL.md).
> - 🧬 **`--fs-mask prior`**: the wiring as an initialisation rather than a hard mask.
> - 🩺 **Clinical tasks** on public data (CodiEsp-en ICD-10, MTSamples, SST-2) and a Streamlit playground ([`deploy/`](deploy)).

---

## 0. Latest results (December 2026)

FlyFormer-S, 10M pretraining tokens, Track A protocol, **bits/byte (lower is better), mean of 3 seeds**.
Seed spread at this budget is about 1.5%, so smaller gaps are not claimed.

| Model | FineWeb | Dolma | PMC | Sangraha (hi) |
|---|---:|---:|---:|---:|
| Real wiring | 2.108 | 2.221 | 1.937 | 1.406 |
| Shuffled wiring (control) | 2.114 | 2.227 | 1.936 | 1.421 |
| Dense state, wiring ignored (control) | 2.084 | 2.199 | 1.911 | 1.287 |
| **Real wiring + distillation** | **2.030** | **2.136** | **1.840** | **1.358** |
| Shuffled wiring + distillation (control) | 2.033 | 2.138 | 1.851 | 1.371 |
| Transformer 5L + distillation (control, 46.2M vs 49.5M params) | 2.038 | 2.143 | 1.846 | 1.366 |

**Reading.** Distillation is a clear training win (every seed, every domain), but real and shuffled wiring stay within
noise of each other, with or without a teacher, and the dense state beats the hard mask. The connectome's value has to
be shown on capabilities its circuits are known for, not on perplexity: see the [research proposal](docs/RESEARCH_PROPOSAL.md).

<details>
<summary><b>Clinical and NLP tasks</b> (public data, one run each)</summary>

| Task | TF-IDF | Transformer 5L | FlyFormer |
|---|---:|---:|---:|
| ICD-10 micro-F1 (CodiEsp-en) | **0.357** | 0.285 | 0.193 |
| ICD-10 P@5 | **0.386** | 0.322 | 0.186 |
| Specialty accuracy (MTSamples) | **0.848** | 0.835 | 0.798 |
| Sentiment accuracy (SST-2) | **0.812** | 0.705 | 0.646 |
| Summarisation ROUGE-L (MTSamples; lead-1 = 0.291) | n/a | **0.344** | 0.309 |

Full table, costs and the distillation setup: [`reports/RESULTS.md`](reports/RESULTS.md).

</details>

---

## Abstract

FlyMind is a research framework for language models whose central computation is constrained to the synapse-level connectome of the adult male fruit fly (MaleCNS v1.0: 166,700 neurons and 6,242,085 connections of at least 5 synapses). Tokens enter the network only through its 18,926 sensory and ascending neurons, travel only along biologically observed connections with Dale's-law signs, and are read out only from its 1,314 descending neurons. We implement six neuron models on this fixed graph: recurrent rate, recurrent connectome-attention, spiking, feed-forward, mixture-of-experts and attention-feed-forward. We compare them under one training, data and evaluation protocol against two controls. The first is a **topology control** that keeps every neuron, in-degree, out-degree and weight distribution but randomises connection targets. The second is a **standard transformer** at matched parameter count.

In the v0.1.0 benchmark (10M pretraining tokens, one seed per run), the best connectome model (*attnff*, 96.9M parameters) reaches a FineWeb-Edu perplexity of 1,262. A size-matched transformer (98.8M) reaches 1,043, about 21% lower. In the feed-forward model, the biological wiring beats the shuffled wiring on every held-out corpus and on the downstream probe, but only by 0.4–3.4% in perplexity on the English and biomedical corpora (10% on Hindi), from one seed. At this budget (about 0.1 tokens per parameter), every model, including the transformers, is still pre-linguistic. We release the code, exact launch scripts, per-run logs, probe curves, held-out samples and SHA-256 manifests. All 40 checkpoints are archived separately.

---

## Contents

0. [Latest results (December 2026)](#0-latest-results-december-2026)
1. [Research questions and hypotheses](#1-research-questions-and-hypotheses)
2. [The connectome substrate](#2-the-connectome-substrate)
3. [System architecture](#3-system-architecture)
4. [Model family](#4-model-family)
5. [Experimental protocol](#5-experimental-protocol)
6. [Results (v0.1.0)](#6-results-v010)
7. [Analysis and threats to validity](#7-analysis-and-threats-to-validity)
8. [Reproducibility](#8-reproducibility)
9. [Repository layout and artifact versioning](#9-repository-layout-and-artifact-versioning)
10. [Roadmap](#10-roadmap)
11. [Citation](#11-citation)
12. [Acknowledgements and data sources](#12-acknowledgements-and-data-sources)

---

## 1. Research questions and hypotheses

| ID | Question | Hypothesis | Test | Status at v0.1.0 |
|---|---|---|---|---|
| **RQ1** | Can a language model whose core computation is restricted to a real connectome learn next-token prediction at all? | H1: every connectome model reduces held-out perplexity and probe answer NLL substantially relative to random initialisation | Held-out perplexity on 4 corpora; teachability-probe NLL at 0 vs 10M tokens | **Supported.** Probe NLL falls from 11.06 to 3.15–3.85 for all fly models |
| **RQ2** | Which neuron model makes best use of the wiring? | H2: neurons that attend over their presynaptic partners beat fixed-weight propagation | attnff vs ff vs moe at matched data | **Supported.** attnff beats ff by 38% in FineWeb perplexity |
| **RQ3** | Does the *biological topology* matter, beyond degree and weight statistics? | H3: real wiring beats degree-preserving shuffled wiring | ff vs ff-shuffled (attnff-shuffled pending) | **Weak or inconclusive.** Same direction on all 5 metrics, 0.4–10%, one seed |
| **RQ4** | How does a connectome model compare with a standard architecture of equal size? | H4 (null): a size-matched transformer is at least as good | attnff vs transformer-5L | **Transformer better by 21%** |

---

## 2. The connectome substrate

| Property | Value |
|---|---|
| Dataset | MaleCNS v1.0 (Janelia, 2026), CC-BY 4.0 |
| Regions | Central brain, optic lobes and ventral nerve cord |
| Neurons | 166,700 |
| Connections kept | 6,242,085 (pairs with ≥ 5 synapses) |
| Input neurons | 18,926 live sensory and ascending neurons |
| Output neurons | 1,314 descending neurons |
| Signs | Dale's law, from the predicted neurotransmitter of each presynaptic cell |
| Preprocessing | `src/prepare_male_flybrain.py`: download, filter, CSR build, sign assignment, I/O neuron selection (about 1.4 GB on disk) |

**Synaptic weight parameterisation.** The graph is fixed. Only the strength of each existing edge is learned:

$$
w_{ij} \;=\; \operatorname{sign}_j \cdot \frac{n_{ij}}{\sum_{j'} n_{ij'}} \cdot \bigl(0.1 + 4.9\,\sigma(\rho_{ij})\bigr)
$$

Here $n_{ij}$ is the observed synapse count, $\operatorname{sign}_j \in \{-1,+1\}$ comes from Dale's law, and $\rho_{ij}$ is a learned scalar per edge. The multiplier is bounded to $[0.1, 5.0]$, so learning can rescale a connection but can neither delete it nor flip its sign.

**Topology control (`--wiring shuffled`).** The edge list is rewired at random. Every neuron keeps its in-degree, out-degree, input/output role and its multiset of synapse counts and signs, but presynaptic partners are drawn uniformly. Any difference between real and shuffled wiring is therefore due to *who connects to whom*, not to degree, weight or sign statistics.

---

## 3. System architecture

### 3.1 End-to-end system

```mermaid
flowchart LR
    subgraph DATA["Data layer (streamed)"]
        direction TB
        D1["PMC Open Access<br/>35.3%"]
        D2["FineWeb-Edu<br/>26.5%"]
        D3["Sangraha (Hindi)<br/>26.4%"]
        D4["Dolma 3<br/>11.8%"]
        D5["Clinical tasks (public)<br/>CodiEsp-en · MTSamples · SST-2"]
    end
    subgraph CONN["Connectome layer"]
        direction TB
        C1["MaleCNS v1.0 dump"] --> C2["prepare_male_flybrain.py<br/>filter ≥5 syn · Dale signs · CSR"]
        C2 --> C3[("data/male_cns<br/>graph tensors")]
    end
    subgraph TRAIN["Training layer: flymind.py"]
        direction TB
        T0["Qwen2.5 tokenizer<br/>151,665 tokens"] --> T1["Model factory<br/>--preset / --arch / --neuron / --wiring"]
        T1 --> T2["Pretrain loop<br/>AdamW · cosine LR · DDP-ready"]
        T2 --> T3["Checkpointer<br/>latest / step / milestone / final"]
    end
    subgraph EVAL["Evaluation layer"]
        direction TB
        E1["Held-out perplexity<br/>4 corpora"]
        E2["Teachability probe<br/>chaii-hi → XQuAD-hi"]
        E3["Generation samples"]
    end
    subgraph REL["Release layer"]
        direction TB
        R1["bench_report.py<br/>ranked table"] --> R2["assemble: summary.csv · manifest.json (SHA-256)"]
        R2 --> R3["GitHub: code, results,<br/>dist/*.tar.gz, tag vX.Y.Z"]
        R2 --> R4["Hugging Face Hub (private):<br/>checkpoints + full run dirs, tag vX.Y.Z"]
    end
    DATA --> T2
    C3 --> T1
    T3 --> E1 & E2 & E3
    E1 & E2 & E3 --> R1
```

### 3.2 Shared model skeleton

Every connectome model shares this skeleton. Only the block marked **brain core** changes between architectures.

```mermaid
flowchart TB
    TOK["token ids  (B × L)"] --> EMB["token embedding<br/>151,665 × d  (tied with output)"]
    EMB --> SA1["causal self-attention over tokens"]
    SA1 --> RT{"router<br/>top-2 brains per token"}
    RT --> IN["projection onto 18,926<br/>sensory + ascending neurons"]
    subgraph CORE["brain core: one of 6 neuron models on the fixed 166,700-neuron graph"]
        IN --> G(("synaptic propagation<br/>along 6.24M real edges"))
        G --> DN["1,314 descending neurons"]
    end
    DN --> MSG["brain message  (B × L × d)"]
    MSG --> SA2["causal self-attention over brain messages"]
    SA2 --> HEAD["LM head (tied) + output bias"]
    HEAD --> P["next-token distribution"]
```

**The information bottleneck is enforced, not assumed.** The *bypass test* (section 8.3) silences the brain core and checks that the output distribution no longer depends on the input. So no path from input to output avoids the connectome.

### 3.3 Where the parameters live

With a 151,665-token vocabulary and $d = 512$, the tied embedding alone has 77.7M parameters. The table separates it from the computation that actually differs between models.

| Model | Total | Embedding + head | Non-embedding | of which: connectome edges (1 per edge) |
|---|---|---|---|---|
| ff / attnff (1 brain) | 96.7M / 96.9M | 77.7M | ≈ 19M | 6.24M |
| moe (2 layers) | 114.5M | 77.7M | ≈ 37M | 6.24M × experts |
| transformer, 5 layers | 98.8M | 77.7M | ≈ 21M | n/a |
| transformer, 16 layers | 144.9M | 77.7M | ≈ 67M | n/a |

Matching total parameters between attnff and transformer-5L therefore also matches non-embedding parameters to within about 10%.

---

## 4. Model family

| # | Model | `--arch` / `--neuron` | State across tokens | Parallel over tokens | Relative cost / token |
|---|---|---|---|---|---|
| 1 | Recurrent rate (GNCA gates) | `colony` / `state` | ✔ | ✘ | 7–24× |
| 2 | Recurrent connectome-attention | `colony` / `attn` | ✔ | ✘ | 36× |
| 3 | Spiking (LIF, surrogate grad.) | `colony` / `spiking` | ✔ | ✘ | 9× |
| 4 | Feed-forward | `colony` / `ff` | ✘ | ✔ | **1×** |
| 5 | Mixture of expert brains | `moe` | ✘ | ✔ | ≈ 2.3× |
| 6 | Attention + feed-forward | `colony` / `attnff` | ✘ | ✔ | 12× |
| C1 | Transformer control | `transformer` | n/a | ✔ | n/a |
| C2 | GRU control | `gru` | ✔ | ✘ | n/a |

**Feed-forward (ff).** Each token's activity makes $P = 3$ synaptic hops:

$$
a^{(0)} = \tanh(\operatorname{relu}(u)),\qquad
a^{(p)}_i = \tanh\Bigl(\operatorname{relu}\bigl(\textstyle\sum_{j \to i} w_{ij}\, a^{(p-1)}_j + \theta_i + u_i\bigr)\Bigr)
$$

**Attention + feed-forward (attnff).** At every hop each neuron applies a softmax over *its own presynaptic partners only*. The connectome decides whom a neuron *can* listen to; attention decides whom it listens to *now*:

$$
\alpha_e = \operatorname*{softmax}_{e:\,j\to i}\Bigl(\beta^\top z_e + b_0 \;+\; z_e^\top W_m\, x_{\text{tok}} \;+\; \eta\,(Q_{\tau(i)} a_i)^\top (K_{\tau(j)} a_j)\Bigr),
\qquad
a_i \leftarrow \tanh\Bigl(\operatorname{relu}\bigl(\textstyle\sum_e \alpha_e\, \operatorname{sign}_j\, m_e\, a_j + \theta_i + u_i\bigr)\Bigr)
$$

Here $z_e$ is a learned edge code built from transmitter, pre- and post-synaptic cell type, and synapse count; $\tau(\cdot)$ is the cell type.

**Mixture of expert brains (moe).** Stacked residual layers of $x \leftarrow x + \operatorname{Attn}(\operatorname{LN} x)$, followed by $x \leftarrow x + \sum_{k\in\text{top-2}} \hat\pi_k\,\operatorname{Brain}_k(\operatorname{LN} x)$, with a load-balancing loss. Each expert is a complete feed-forward fly brain.

Full equations for all six models (GNCA gating, neuromodulatory state, selective retention, LIF dynamics) are in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

---

## 5. Experimental protocol

All v0.1.0 runs share every setting below. Only the model differs.

| Component | Setting |
|---|---|
| Tokenizer | `Qwen/Qwen2.5-32B-Instruct`, 151,665 tokens (151,643 regular + 22 special) |
| Embedding init | Random (`--emb-init random`), tied input/output, with output bias |
| Budget | 4,882 steps × batch 4 × 512 tokens = **9,998,336 tokens** |
| Optimiser | AdamW (weight decay 0.1 on matrices), peak LR 1e-3, 1% linear warm-up, cosine decay to 10% of peak |
| Data mix (streamed, one pass) | PMC OA 35.3% · FineWeb-Edu 26.5% · Sangraha-verified Hindi 26.4% · Dolma 3 11.8% |
| Excluded | MIMIC-IV (needs PhysioNet credentialing); Dolma adult and code folders |
| Held-out evaluation | Perplexity on a held-out file of each corpus (never streamed for training), every 250 steps and at the end |
| Teachability probe | Copy weights → 150 steps on 669 chaii-hi QA pairs (lr 3e-4, batch 4) → test on 300 fixed XQuAD-hi questions → restore weights. Reports EM, F1 and **answer NLL**. Run at 0, 1M, 2.5M, 5M, 7.5M and 10M tokens |
| Seeds | One per configuration (see section 7) |
| Hardware | 1 × A100-SXM4-80GB per run (attnff: 1 GPU, model not logged) |

**Why the probe reports NLL.** At 10M tokens, exact-match and F1 are at floor for every model. Answer NLL stays sensitive and separates the models where EM and F1 cannot.

---

## 6. Results (v0.1.0)

### 6.1 Main table

Held-out perplexity (lower is better) and teachability probe after 10M tokens. Sorted by FineWeb-Edu perplexity.

| Run | Model | Params | FineWeb-Edu | PMC | Dolma | Sangraha (hi) | Probe NLL ↓ | Probe F1 | Throughput (tok/s) | GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|
| `s-transformer-5L` | Transformer, 5 layers (size-matched) | 98.8M | **1,043.5** | **436.1** | **1,167.5** | **12.6** | **3.054** | 0.33 | 10,508 | 0.26 |
| `s-transformer` | Transformer, 16 layers | 144.9M | 1,091.6 | 482.4 | 1,209.3 | 13.8 | 3.103 | 0.00 | 6,517 | 0.43 |
| `s-attnff-1` | **Fly: attention + feed-forward** | 96.9M | 1,261.8 | 594.8 | 1,406.8 | 15.0 | 3.145 | 0.00 | 146 | 19.07 |
| `s-ff-1` | Fly: feed-forward, real wiring | 96.7M | 2,022.0 | 1,073.5 | 2,259.1 | 23.8 | 3.457 | 0.00 | 1,617 | 1.72 |
| `s-ff-1-shuffled` | Fly: feed-forward, **shuffled** wiring | 96.7M | 2,046.6 | 1,111.6 | 2,268.8 | 26.5 | 3.585 | 0.00 | 1,530 | 1.82 |
| `s-moe-1` | Fly: mixture of expert brains | 114.5M | 2,566.0 | 1,425.5 | 2,803.9 | 38.7 | 3.854 | 0.00 | 815 | 3.41 |

Probe NLL at random initialisation is 11.06 for every model. Machine-readable version: [`results/10m-benchmark/v0.1.0/summary.csv`](results/10m-benchmark/v0.1.0/summary.csv).

### 6.2 Controlled comparisons

| Comparison | Controls for | FineWeb Δ | PMC Δ | Hindi Δ | Probe NLL Δ | Reading |
|---|---|---|---|---|---|---|
| attnff vs transformer-5L | Parameter count | +20.9% | +36.4% | +19.0% | +0.091 | Transformer clearly better (RQ4) |
| ff (real) vs ff (shuffled) | Degree, weight and sign statistics | −1.2% | −3.4% | −10.2% | −0.128 | Real better on all metrics (Dolma −0.4%), small, n = 1 (RQ3) |
| attnff vs ff | Neuron model, same graph | −37.6% | −44.6% | −37.0% | −0.312 | Synaptic attention helps strongly (RQ2) |
| transformer-5L vs 16L | Depth at fixed data | −4.4% | −9.6% | −8.7% | −0.049 | Data-limited: extra depth does not pay at 10M tokens |

### 6.3 Learning dynamics (probe answer NLL vs pretraining tokens)

| Tokens | transformer-5L | transformer-16L | attnff | ff | ff-shuffled | moe |
|---|---|---|---|---|---|---|
| 0 | 11.06 | 11.06 | 11.06 | 11.06 | 11.06 | 11.06 |
| 10M | **3.05** | 3.10 | 3.15 | 3.46 | 3.59 | 3.85 |

Full curves at 1M, 2.5M, 5M and 7.5M are in each run's `probe/curve.md`.

---

## 7. Analysis and threats to validity

**Findings.**

1. **Connectome-constrained models learn.** All four fly models cut probe NLL by 65–72% from random initialisation. That holds even though every input-to-output path is forced through 1,314 descending neurons.
2. **The neuron model matters more than the wiring.** Letting neurons attend over their presynaptic partners (attnff) improves on fixed-weight propagation (ff) by 38% on FineWeb, an effect about 30× larger than the measured real-vs-shuffled gap.
3. **Biological topology gives at most a small advantage at this scale.** The direction is consistent across 5 of 5 metrics and largest on the Hindi corpus (−10%). The magnitude is within plausible seed variance.
4. **A size-matched transformer wins** on every corpus. attnff comes closest on the probe (Δ 0.09 nats), less so on perplexity.
5. **All models are pre-linguistic at 10M tokens.** Perplexities above 1,000 correspond to incoherent text for every architecture, including both transformers. This reflects the budget (about 0.1 tokens per parameter), not a failure specific to the connectome.

**Threats to validity.**

| Threat | Effect | Mitigation (planned) |
|---|---|---|
| One seed per run | Real-vs-shuffled gap (0.4–10%) not separable from noise | 3 seeds of ff and ff-shuffled; report mean ± s.d. and a paired test |
| Topology control only on ff | Wiring effect may differ for attnff, the best model | attnff-shuffled run (about 19 GPU-h) |
| Very small budget | Rankings may change with more data; transformers usually gain most with scale | 100M- and 1B-token replications of the top 3 configurations |
| Vocabulary dominates parameters | 80% of every model is embedding, so architectural capacity is small | 32k-token tokenizer variant; report bits-per-byte so results are tokenizer-independent |
| Perplexity is tokenizer-dependent | Cross-paper comparisons are not meaningful | Add bits-per-byte |
| Throughput not tuned | attnff (146 tok/s) runs an unfused sparse softmax kernel | Fused kernel; report FLOPs per token alongside wall-clock |
| Hardware for attnff not logged | GPU-h not strictly comparable | Log device in `train_stats.json` (fixed for later runs) |

---

## 8. Reproducibility

### 8.1 Install

```bash
git clone https://github.com/prajak002/Flymind.git && cd Flymind
git checkout v0.1.0
pip install -e .
export HF_TOKEN=<your token>              # for streaming the datasets
python src/prepare_male_flybrain.py data/male_cns
```

### 8.2 Reproduce one run

```bash
COMMON="--data-dir data/male_cns --mix fineweb=0.265,dolma=0.118,pmc=0.353,sangraha=0.264 \
        --pretrain-tokens 1e7 --milestones 1e6,2.5e6,5e6,7.5e6,1e7 --eval-every 250"

python src/flymind.py pretrain --preset s-attnff-1                      --out runs_bench/s-attnff-1        $COMMON
python src/flymind.py pretrain --preset s-ff-1 --wiring shuffled        --out runs_bench/s-ff-1-shuffled   $COMMON
python src/flymind.py pretrain --preset s-transformer --batch 4 --layers 5 --out runs_bench/s-transformer-5L $COMMON
python src/flymind.py eval     --preset <same> --out runs_bench/<run> $COMMON
python src/bench_report.py runs_bench/*/
```

The exact command for each published run is in the `command` column of `summary.csv`. The launch scripts actually used are in `scripts/`.

### 8.3 Built-in verification

| Check | Result |
|---|---|
| Exact gradient checks of the three synapse kernels (sigmoid-gated, softmax-attention, sparse feed-forward) | ✔ |
| Every parameter receives gradient, for all 6 architectures and both controls | ✔ |
| Bypass test: silencing the brain core removes all input dependence | ✔ for every fly model |
| moe routes each token to exactly top-k expert brains | ✔ |
| Spiking neurons emit exact 0/1 spikes, with finite gradients over 448 tokens | ✔ |
| Parameter counts of all 52 presets match `flymind.py params` | ✔ |

### 8.4 Artifacts

| Artifact | Where | Integrity |
|---|---|---|
| Code, scripts, per-run results, reports | This repository, tag `v0.1.0` | `results/.../manifest.json` (SHA-256 per file, including the code used) |
| Packaged result set | `dist/flymind-10m-benchmark-v0.1.0.tar.gz` | `.sha256` beside it: `sha256sum -c` |
| Checkpoints (40 × `.pt`: milestone, step and final for 5 runs), full run directories, processed connectome (19.1 GB) | Hugging Face Hub, [`Pras13/flymind-10m-benchmark`](https://huggingface.co/Pras13/flymind-10m-benchmark), tag `v0.1.0` | File sizes verified 1:1 against the source machine before it was decommissioned |

---

## 9. Repository layout and artifact versioning

```
Flymind/
├── src/                          # library and CLI
│   ├── flymind.py                #   6 architectures + 2 controls, 52 presets, train / eval / probe / generate
│   ├── prepare_male_flybrain.py  #   connectome download and preprocessing
│   ├── bench_report.py           #   ranked comparison table
│   ├── bench.sh                  #   phase-by-phase benchmark driver
│   ├── flytasks.py               #   multi-task heads (ICD-10, specialty, sentiment, summarisation), TF-IDF baseline
│   ├── flyqira.py                #   QIRA-Fly
│   ├── flybrain_distill.py       #   Experiment 1: distillation into the female FlyWire brain
│   └── flycolony*.py             #   large-colony entry points (XL presets)
├── scripts/                      # exact launch scripts of published runs (run_*.sh), run tracker, HF upload
├── tests/                        # python -m pytest tests
├── deploy/ · app/                # Streamlit app and NLP playground (token-protected)
├── figures/                      # architecture figure, equations and their generators
├── results/
│   └── <benchmark>/v<X.Y.Z>/     # immutable once tagged
│       ├── summary.md / .csv     #   main table + exact commands
│       ├── manifest.json         #   setup, code SHA-256, result SHA-256
│       └── runs/<run>/           #   eval.json · probe/ · train.log · train_stats.json
├── dist/                         # packaged result sets + .sha256
├── reports/                      # slide decks and HTML reports
├── docs/                         # ARCHITECTURES.md (full equations) · RESEARCH_PROPOSAL.md · FlyMind-5 proposal
├── CHANGELOG.md · VERSION · pyproject.toml
```

**Versioning policy.** Semantic versions. A new benchmark or a change to the protocol bumps the minor version. Added seeds or runs under an unchanged protocol bump the patch version. A tagged `results/<benchmark>/vX.Y.Z/` directory is never edited afterwards; corrections are released as a new version. The same tag is applied on GitHub and on the Hugging Face artifact repository.

---

## 10. Roadmap

| | Experiment | Answers |
|---|---|---|
| ✅ | FlyFormer / FlyFormer-S, 3 seeds, shuffled, dense and size-matched transformer controls; bits-per-byte with the 49k tokenizer | RQ3 with 3 seeds: real ≈ shuffled within noise |
| ✅ | Clinical tasks on public data: CodiEsp-en ICD-10, MTSamples specialty and summarisation, SST-2 | Domain relevance: FlyFormer currently trails TF-IDF and the transformer |
| ✅ | Pretraining distillation from SmolLM2-1.7B (real, shuffled, transformer; 3 seeds) | Distillation helps; wiring effect still within noise |
| 🔄 | Wiring as a prior (`--fs-mask prior`) vs hard mask vs dense | Is the connectome better as an initialisation than as a constraint? |
| 🔜 | Mushroom-body pilot: one-shot learning of rare ICD-10 codes, real vs degree-preserving rewired vs random expansion | Does the measured memory circuit beat random expansion and transformers on the long tail? |
| 🔜 | Central-complex wiring on SCAN, COGS, CLUTRR | Variable binding and systematic generalisation |
| 🔜 | In-silico lesions of named cell types vs published fly lesion phenotypes | A mechanistic, interpretable account of what each circuit does |
| Exploratory | Use the trained connectome models to predict recorded fly neural activity | Whether the connectome prior helps where biology, not language, is the target |

Details and requirements for each claim: [`docs/RESEARCH_PROPOSAL.md`](docs/RESEARCH_PROPOSAL.md).

---

## 11. Citation

```bibtex
@software{flymind_2026,
  title   = {FlyMind: Connectome-Constrained Language Models on the Male Drosophila Central Nervous System},
  author  = {{FlyMind contributors}},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/prajak002/Flymind}
}
```

Please also cite the connectome: Berg et al., *MaleCNS v1.0*, Janelia Research Campus, 2026.

---

## 12. Acknowledgements and data sources

**Contributors.** Prajak (ff, moe, shuffled-wiring and transformer runs; benchmark infrastructure), Priyanshi (attnff run), Atharva (50M-token runs, [`reports/flymind_50M_ff_vs_moe_results.html`](reports/flymind_50M_ff_vs_moe_results.html)).

**Connectomes.** MaleCNS v1.0, Berg et al. 2026 (CC-BY 4.0) · FlyWire v783, Dorkenwald et al. 2024 and Schlegel et al. 2024 (Experiment 1).

**Data.** HuggingFaceFW/fineweb-edu · allenai/dolma3_mix-6T · common-pile/pubmed (PMC OA) · ai4bharat/sangraha · nirantk/chaii-hindi-and-tamil-question-answering · google/xquad. MIMIC-IV-Note is supported by the code but excluded from all released runs because of its licence.

**Methods.** Gated Neuromodulatory Connectome Attention (GNCA) · Bellec et al. 2018/2020 (surrogate gradients for recurrent spiking networks) · Hoffmann et al. 2022 (compute-optimal scaling, for interpreting the token budget).

---

<div align="center">

<sub>Built on the MaleCNS v1.0 connectome (Janelia, CC-BY 4.0) · Research use only, not a medical device · Public data only</sub>

<sub>If FlyMind is useful to you, please ⭐ the repository and cite it (GitHub's <i>Cite this repository</i> button reads <a href="CITATION.cff"><code>CITATION.cff</code></a>).</sub>

</div>
