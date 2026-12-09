# FlyMind — language models built on the male fruit-fly brain

> **Can the real wiring of the male fruit-fly brain be the computational core of a language model — which neuron architecture works best inside it, how many connected brains help, and does the real wiring beat random wiring?**

FlyMind compares **six architectures**, all built on the **complete male fruit-fly connectome** (MaleCNS v1.0, 166,700 neurons), each in **1, 10 and 50-brain** versions and **short, long and XL** sizes. **Every architecture contains attention.** The four-week schedule is in **`FlyMind_Plan.docx`**.

| # | Architecture | `--arch` / `--neuron` | Neuron keeps state? | In one line |
|---|---|---|---|---|
| 1 | **State** | `colony` / `state` | Yes | Recurrent rate neuron; synapses gated per token (GNCA) |
| 2 | **Attention (recurrent)** | `colony` / `attn` | Yes | Each neuron attends (softmax) over its own presynaptic partners, with a state |
| 3 | **Spiking** | `colony` / `spiking` | Yes | Leaky integrate-and-fire, exactly 0/1 spikes |
| 4 | **Feed-forward** | `colony` / `ff` | No | Each token's signal makes 3 hops through the wiring, like a normal network layer |
| 5 | **Mixture of experts** | `moe` | No | Stacked layers of attention + a mixture of expert fly brains with feed-forward neurons |
| 6 | **Attention + feed-forward** | `colony` / `attnff` | No | Feed-forward neurons that attend (softmax) over their presynaptic partners at every hop |

| Connectome | Sex | Neurons | Connections used | Used by |
|---|---|---|---|---|
| **MaleCNS v1.0** (Janelia, 2026) | **Male** | **166,700** — brain, optic lobes, ventral nerve cord | **6,242,085** (≥ 5 synapses) | **all six architectures** |
| FlyWire v783 (2024) | Female | 139,248 (brain only) | 2,700,429 | Experiment 1 only (section 10) |

---

## Contents
1. [Files](#1-files) · 2. [Quick start](#2-quick-start) · 3. [Shared framework](#3-shared-framework) · 4. [The six architectures](#4-the-six-architectures) · 5. [Attention in every architecture](#5-attention-in-every-architecture) · 6. [Parameters](#6-parameters) · 7. [Training time](#7-training-time) · 8. [Data, checkpoints, probe](#8-data-checkpoints-and-the-teachability-probe) · 9. [Commands and verification](#9-commands-flags-and-verification) · 10. [Experiment 1](#10-experiment-1--distillation-into-a-female-fly-brain-completed) · 11. [Limitations and sources](#11-limitations-and-sources)

---

## 1. Files

```
FlyMind_Plan.docx          Four-week plan: what runs each week, budgets, decision rule, risks
README.md                  This document
prepare_male_flybrain.py   Downloads and converts the male connectome (166,700 neurons)
flymind.py                 All six architectures x 1/10/50 brains x short/long/XL + 2 non-fly control baselines
flycolony.py               Same code; default = xl-state-50, the original 50-brain ~1.5B colony
flycolony_10b.py           Same code; default = xl-state-10, the original 10-brain colony
bench.sh                   Runs the plan phase by phase
bench_report.py            Ranks all runs in one table (bench_report.md)
flybrain_distill.py        Experiment 1 (female brain, distillation)
```

## 2. Quick start

```bash
pip install torch transformers huggingface_hub zstandard pyarrow pandas safetensors datasets
export HF_TOKEN=<your token>
python prepare_male_flybrain.py data/male_cns         # ~1.1 GB, a few minutes
python flymind.py params --preset s-attnff-10         # exact parameter table of any variant
bash bench.sh smoke                                   # speed test of every short variant
bash bench.sh k1                                      # architectures 1-4 and 6 with 1 brain
bash bench.sh moe                                     # architecture 5 with 1 / 10 / 50 expert brains
python bench_report.py runs_bench/*/                  # comparison table
```

**Preset names:** `s-<arch>-<N>` (short, one H100), `l-<arch>-<N>` (long, multi-GPU), `xl-<arch>-<N>` (XL, N = 10 or 50), where `<arch>` ∈ `state, attn, spiking, ff, moe, attnff` and `N` is the number of brains (for `moe`: expert brains per layer). Controls: `s-/l-transformer`, `s-/l-gru`.

---

## 3. Shared framework

Every architecture uses the same wiring, input, output and attention:

```mermaid
flowchart TB
    TOK["tokens"] --> EMB["token embedding"] --> IA["causal self-attention over tokens"]
    IA --> RT{"router: each token → its top-2 brains"}
    RT --> B1["male brain 1<br/>166,700 neurons"] & B2["male brain 2"] & BK["… male brain N"]
    B1 & B2 & BK -- "descending neurons" --> MSG(("Σ brain messages"))
    MSG --> MA["causal self-attention over brain messages"] --> OUT["next-token probabilities"]
```

- **Wiring.** Only real connections exist, with Dale's-law signs and one learned multiplier per connection:
$$ w_{ij} = \text{sign}_j \cdot \frac{n_{ij}}{\sum_{j'} n_{ij'}} \cdot \big(0.1 + 4.9\,\sigma(\rho_{ij})\big) $$
- **Input and output.** Tokens enter only through the 18,926 live sensory and ascending neurons; predictions come only from the 1,314 descending neurons. The **bypass test** confirms it for every architecture: silence the brains and the predictions no longer depend on the input.
- **Between brains.** Brains exchange messages through the shared stream. For the recurrent types (1–3), neuron *i* is also linked to neuron *i* of the other brains (all other brains for 10, the two neighbours for 50).
- **Learning.** Backpropagation only — no Hebbian or three-factor plasticity.

The `moe` architecture (5) differs in layout: instead of one stage of brains it stacks several layers of [self-attention → expert brains] (section 4.5).

---

## 4. The six architectures

### 4.1 State — recurrent rate neuron with GNCA gates

Each neuron keeps a state $h_i$ (4 numbers short, 8 long) and fires at $r_i = \tanh(\mathrm{relu}(v_{\tau(i)}^\top h_i))$. Every synapse is gated per token:

$$
g_e = \sigma\big(\underbrace{\beta^\top z_e + b_0}_{\text{biological prior}} + \underbrace{z_e^\top W_m\, m(t)}_{\text{neuromodulation}} + \underbrace{q_i^\top k_j}_{\text{content}}\big),\qquad
d_i = \tanh\Big(\sum_{e:\,j\to i} g_e w_e r_j + \text{links}_i + u_i + \theta_i\Big)
$$

$z_e$ is a learned code of the synapse (transmitter, pre/post cell type, synapse count); $m(t)$ is the neuromodulator state from the dopamine, serotonin and octopamine neurons plus the token context. Selective retention then updates the state:

$$
\gamma_i = 0.9 + 0.1\,\sigma(a_i + s_i d_i + w^r_\tau\!\cdot h_i + D^r_\tau\!\cdot m),\qquad
h_i \leftarrow \gamma_i h_i + \sqrt{1-\gamma_i^2}\,\tanh(U_\tau h_i + w_\tau d_i + b_\tau)
$$

### 4.2 Attention (recurrent) — softmax over presynaptic partners, with a state

Same state and retention as 4.1, but inputs are combined by **attention over the neuron's own presynaptic partners** (connectome-masked attention):

$$
\alpha_e = \operatorname{softmax}_{e:\,j\to i}\big(\beta^\top z_e + z_e^\top W_m m + q_i^\top k_j\big),\qquad
\text{input}_i = \sum_{e:\,j\to i}\alpha_e\, \text{sign}_j\, m_e\, r_j
$$

The wiring decides whom a neuron *can* listen to; attention decides whom it listens to *now*.

### 4.3 Spiking — leaky integrate-and-fire

$$
v_i \leftarrow 4\tanh\!\Big(\tfrac14\big(\beta_i v_i + \textstyle\sum_e g_e w_e s_j + \text{links}_i + u_i + \theta_i - s_i\vartheta_i\big)\Big),\qquad s_i = \mathbf 1[v_i > \vartheta_i]
$$

Spikes are exactly 0/1. Training uses a dampened sigmoid surrogate gradient (×0.3) and truncated backpropagation every 16 tokens (`--tbptt 16`), which keep gradients stable over long texts; attention and memory still span the whole sequence. 4 micro-steps per token.

### 4.4 Feed-forward — a normal neural-network neuron

No state between tokens. Each token's signal makes 3 synaptic hops through its top-2 brains:

$$
a^{(0)} = \tanh(\mathrm{relu}(u)),\qquad a^{(p)} = \tanh\!\Big(\mathrm{relu}\big(\textstyle\sum_j w_{ij} a^{(p-1)}_j + \theta_i + u_i\big)\Big),\quad p = 1,2,3
$$

A standard network layer whose connections are exactly the fly's. Each brain only processes the tokens routed to it, so 50 brains cost about as much per token as 2.

### 4.5 Mixture of experts — stacked layers of expert fly brains (feed-forward neurons)

```mermaid
flowchart LR
    T["tokens"] --> E["embedding"] --> A1["self-attention"] --> R1{"top-2 of E<br/>expert brains"} --> X1["expert brains<br/>(ff neurons)"]
    X1 -- "+ residual" --> A2["self-attention"] --> R2{"top-2 of E"} --> X2["expert brains"] --> MA["self-attention over<br/>last brain messages"] --> O["output"]
```

$$
x \leftarrow x + \mathrm{Attn}(\mathrm{LN}\,x),\qquad
m = \sum_{k \in \text{top-2}(\pi)} \hat\pi_k\, \mathrm{Brain}_k(\mathrm{LN}\,x),\qquad x \leftarrow x + m
$$

Each expert is a complete male brain with the feed-forward neuron of 4.4. A load-balancing loss keeps all experts used. The last layer's brain messages go only to the output, so predictions still come from fly brains. Compute grows with layers (2 short, 4 long/XL), not with the number of experts.

### 4.6 Attention + feed-forward — attending neurons without state

The feed-forward neuron of 4.4, but at every hop each neuron **attends over its own presynaptic partners**:

$$
\alpha_e = \operatorname{softmax}_{e:\,j\to i}\Big(\underbrace{\beta^\top z_e + b_0}_{\text{synapse code}} + \underbrace{z_e^\top W_m\, x_{\text{token}}}_{\text{token context}} + \underbrace{\eta\,(Q_{\tau(i)} a_i)(K_{\tau(j)} a_j)}_{\text{both activities}}\Big),\qquad
a_i \leftarrow \tanh\!\Big(\mathrm{relu}\big(\textstyle\sum_e \alpha_e\, \text{sign}_j\, m_e\, a_j + \theta_i + u_i\big)\Big)
$$

The same softmax kernel as 4.2, but stateless and parallel over all tokens, with brains acting as experts as in 4.4.

### 4.7 Relative cost per token (measured on the same real subgraph, 1 brain)

| ff | moe (2 layers, 10 experts) | state, no content | spiking | attnff | state, with content | attn |
|---|---|---|---|---|---|---|
| **1×** | ≈2.3× (vs 10-brain ff) | 7× | 9× | 12× | 24× | 36× |

Recurrent types (state, attn, spiking) also process tokens one after another; ff, moe and attnff process the whole sequence in parallel, which suits GPUs.

---

## 5. Attention in every architecture

| Attention | state | attn | spiking | ff | moe | attnff |
|---|---|---|---|---|---|---|
| Causal self-attention over tokens | ✔ | ✔ | ✔ | ✔ | ✔ (every layer) | ✔ |
| Causal self-attention over brain messages | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| Attention over each neuron's synapses | sigmoid gates | **softmax** | sigmoid gates | — | — | **softmax** |
| Linear-attention memory | ✔ | ✔ | ✔ | — | — | — |
| Router over brains | ✔ | ✔ | ✔ | ✔ | ✔ (every layer) | ✔ |

---

## 6. Parameters

Exact counts from `python flymind.py params --preset <name>` on the full male connectome. Brain counts are connected brains (for `moe`: expert brains per layer).

| Architecture | short 1 | short 10 | short 50 | long 1 | long 10 | long 50 | XL 10 | XL 50 |
|---|---|---|---|---|---|---|---|---|
| 1 state | 99.5M | 182.1M | 484.0M | 214.8M | 303.7M | 633.9M | 563.8M | **1,543.6M** |
| 2 attn | 99.5M | 182.1M | 484.0M | 214.8M | 303.7M | 633.9M | 563.8M | 1,543.6M |
| 3 spiking | 98.4M | 180.9M | 482.9M | 212.9M | 301.8M | 632.0M | 561.9M | 1,541.7M |
| 4 ff | 96.7M | 160.4M | 443.7M | 191.0M | 260.8M | 571.1M | 474.1M | 838.3M |
| 5 moe | 114.5M | 242.0M | 808.6M | 285.0M | 564.2M | 1,805.2M | 913.9M | **2,370.5M** |
| 6 attnff | 96.9M | 160.7M | 444.1M | 191.2M | 261.1M | 571.7M | 474.5M | 839.3M |
| transformer / gru (controls) | 144.9M / 140.7M | | | 424.0M / 424.0M | | | | |

Sizes: **short** = 512-wide stream, 1 attention block in / out; **long** = 1,024-wide, 1 SwiGLU block; **XL** = the original large colonies — 2,048-wide, every neuron linked to its counterpart in all other brains, full GNCA, 5 (50 brains) or 1 (10 brains) SwiGLU blocks. `xl-state-50` has exactly the brain core (891.7M) of the original 1.5B `flycolony.py` model.

---

## 7. Training time

**Short runs on one H100** (budgets: 50M tokens for 1 brain, 10M for 10, 1M for 50; `moe` 50M at every size; every run probes at 0 and 1M tokens):

| Architecture | 1 brain | 10 brains | 50 brains |
|---|---|---|---|
| 1 state | 15–40 h | 1.3–3.6 days | 1–3 days |
| 2 attn | 22–60 h | 2–5.5 days | 1.5–4 days |
| 3 spiking | 6–16 h | 12–34 h | 10–26 h |
| 4 ff | 1–3 h | 0.5–1.5 h | < 0.5 h |
| 5 moe (50M tokens each) | 2–7 h | 3–13 h | 4–35 h |
| 6 attnff | 9–36 h | 4–18 h | 1–3 h |

**Long runs** (3B pretraining + 100M mid-training + 100M SFT) on 8 × H100 — divide by about 8 for 64 × H100:

| Architecture | long 1 | long 10 | long 50 | XL 10 | XL 50 |
|---|---|---|---|---|---|
| 1 state | 6–17 days | 2–5.5 months | 3–8 months | 7–19 weeks | 10 months – 2.5 years |
| 2 attn | 9–25 days | 3–8 months | 4–12 months | 10–28 weeks | 1.3–3.8 years |
| 3 spiking | 2.3–6.6 days | 3–9.5 weeks | 4–11 months | 2.6–7 weeks | 4–11 months |
| 4 ff | 7–28 h | 14–56 h | 14–56 h | 1–3 days | 1–3 days |
| 5 moe | 1.2–4.6 days | 2.3–9 days | 3–25 days | 3–12 days | 4–33 days |
| 6 attnff | 3.5–14 days | 7–28 days | 7–28 days | 12–36 days | 12–36 days |
| controls | transformer 2–3 h · gru 7–22 h | | | | |

All times are estimates scaled from the measured relative costs; week 1 of the plan measures real speeds. Each GPU holds a full copy of the model; XL runs may need `--batch 2` or `--batch 1`.

---

## 8. Data, checkpoints and the teachability probe

**Pretraining mix:** FineWeb-Edu 22.5% · Dolma 3 mix 10% (adult and code folders excluded) · PMC Open Access 30% · Sangraha Verified Hindi 22.5% · MIMIC ICD coding 15% (discharge note + ICD-10 codes). Long runs continue with mid-training (Dolmino) and instruction tuning (Dolci-Instruct-SFT). All data is streamed.

> ⚠ **MIMIC licensing.** MIMIC-IV-Note is licensed by PhysioNet only to credentialed researchers; the public `rntc/mimic-icd-visit` copy has no license and models trained on it normally cannot be released publicly. The code refuses MIMIC unless `--mimic-dua-ack` is given; `bench.sh` leaves it out unless `MIMIC=1`.

| Checkpoint | When |
|---|---|
| `latest.pt` | every 200 steps (weights + optimizer; automatic resume) |
| `step_*.pt` | every 2,000 steps (permanent) |
| `milestone_*.pt` + probe | 1M / 10M / 50M tokens (short) · 100M / 1B / 3B (long, XL) |
| `final.pt`, `train_stats.json`, `probe/curve.md`, `eval.json` | end of each stage / run |

**Teachability probe** (identical for every run): copy the weights → 150 training steps on 669 native Hindi QA pairs (chaii) → test on 300 fixed XQuAD-hi questions → restore the weights. The 0-token probe is the "taught from scratch" baseline.

---

## 9. Commands, flags and verification

| Command | What it does |
|---|---|
| `params` | exact parameter table (meta device, no memory needed) |
| `pretrain` · `midtrain` · `sft` · `all` | train one stage / all stages (resumes automatically) |
| `probe` · `eval` · `generate` | probe saved milestones · held-out perplexity · sample text |

| Flag | Meaning |
|---|---|
| `--preset` | any name from section 6 (default `s-state-1`; `flycolony.py`: `xl-state-50`; `flycolony_10b.py`: `xl-state-10`) |
| `--arch` / `--neuron` | `colony` with `state, attn, spiking, ff, attnff`; or `moe`; controls `transformer`, `gru` |
| `--brains`, `--layers` | brains (moe: experts per layer); moe layers |
| `--wiring shuffled` | topology control (same neurons, degrees, weights; random targets) |
| `--qk-rank`, `--cross-links`, `--tbptt` | content term · brain links · gradient truncation |
| `--batch`, `--ckpt-tokens` | lower if GPU memory runs out |

Multi-GPU: `torchrun --nproc_per_node 8 flymind.py all --preset l-moe-10`.

| Verified | Result |
|---|---|
| Exact gradient checks of all three synapse kernels (sigmoid-gated, softmax-attention, sparse feed-forward) | ✔ |
| All six architectures (and both controls): every parameter learns, uniform start, document reset = fresh model, streaming = single pass, attention present | ✔ |
| Bypass test for every fly architecture | ✔ |
| attnff: content, token-modulation and edge-code parts all receive gradient | ✔ |
| moe: each token visits exactly its top-k expert brains | ✔ |
| Spiking: exact 0/1 spikes; finite gradients on 448-token texts | ✔ |
| Exact parameter counts of all 52 presets | ✔ |
| End to end on real data (pretrain, milestones, probes, evaluation, report row) for every architecture | ✔ (small configurations) |

Not yet verified: full-size GPU speed and memory (week 1 of the plan), and any trained result.

---

## 10. Experiment 1 — distillation into a female fly brain (completed)

### 10.1 Idea

A large teacher model is fine-tuned on three tasks, then its output probabilities are used to train a small student whose recurrent core is the fly connectome. Two controls answer whether the *biology* matters: the same brain with **shuffled wiring**, and an ordinary **GRU** of similar size.

```mermaid
flowchart LR
    subgraph Data["Datasets"]
        SQ["SQuAD<br/>87.6k train / 10.6k test"]
        SS["SST-2<br/>67.3k train / 872 test"]
        LB["LongBench-v2<br/>251 train / 252 test"]
    end
    Data --> T["Teacher<br/>Qwen2.5-32B-Instruct<br/>4-bit QLoRA, 1 epoch"]
    T --> L["Soft labels<br/>top-20 token probabilities<br/>at every answer token"]
    L --> FB["Student: fly brain<br/>(real wiring)"]
    L --> SH["Control: fly brain<br/>(shuffled wiring)"]
    L --> GR["Control: GRU"]
    FB & SH & GR --> EV["Evaluation<br/>accuracy / EM / F1 / perplexity"]
```

### 10.2 How distillation works

For every training example the teacher reads the prompt plus the correct answer and records, at each answer token, its 20 most likely next tokens. The student reads its own (shorter) prompt and is trained with

$$
\mathcal{L} = 0.7\,T^2\,\mathrm{CE}\big(p^{T}_{\text{teacher}},\, p^{T}_{\text{student}}\big) + 0.3\,\mathrm{CE}\big(y,\, p_{\text{student}}\big), \qquad T = 2 .
$$

All tasks are cast as *prompt → answer tokens* with the same Qwen tokenizer, so perplexity is directly comparable between teacher and student.

### 10.3 The student fly brain

```mermaid
flowchart LR
    W["word tokens"] --> E["embedding<br/>(256 numbers per token)"]
    E --> S["sensory + ascending<br/>neurons (input)"]
    S --> B["fly connectome<br/>(fixed wiring, learned strengths,<br/>Dale's law signs)"]
    B --> D["descending neurons<br/>(output)"]
    D --> O["next-token<br/>probabilities"]
```

Each neuron keeps a state $h_i$ and fires at rate $r_i = \tanh(\mathrm{relu}(h_i))$. Per micro-step (2 per token):

$$
d_i = g_i\sum_j w_{ij} r_j + b_i + u_i,\qquad
\gamma_i = 0.8 + 0.2\,\sigma(a_i + s_i d_i),\qquad
h_i \leftarrow \gamma_i h_i + \sqrt{1-\gamma_i^2}\, d_i .
$$

### 10.4 Results

**v1 — central brain** (53,145 neurons; optic lobe removed):

| Model | SQuAD EM | SQuAD F1 | SQuAD PPL | SST-2 Acc | SST-2 PPL | LongBench Acc | LongBench PPL |
|---|---|---|---|---|---|---|---|
| Teacher Qwen2.5-32B + LoRA | 90.8 | 96.1 | 1.20 | 97.5 | 1.05 | 40.9 | 1.88 |
| Fly brain (real wiring) | 0.1 | 1.7 | 5,063 | 77.4 | 1.37 | 27.0 | 15.2 |
| GRU | 1.8 | 3.7 | 1,997 | 81.1 | 1.27 | 27.4 | 2.27 |
| Fly brain (shuffled wiring) | 0.1 | 1.5 | 5,397 | 73.1 | 1.41 | 26.2 | 26.5 |

**v2 — whole brain** (139,248 neurons) with question-first prompts, Qwen-initialised embeddings and task-balanced loss:

| Model | SQuAD EM | SQuAD F1 | SQuAD PPL | SST-2 Acc | SST-2 PPL | LongBench Acc | LongBench PPL |
|---|---|---|---|---|---|---|---|
| Fly brain, whole (real) | 0.0 | 0.1 | 4,081 | **81.7** | 1.30 | 28.2 | 7.41 |
| GRU v2 | 0.7 | 2.4 | 597 | 86.7 | 1.20 | 29.8 | 2.65 |
| Fly brain, whole (shuffled) | 0.0 | 0.5 | 4,671 | 80.4 | 1.34 | 25.8 | 10.24 |

### 10.5 What Experiment 1 taught us

- **Sentiment transfers, reading comprehension does not.** SST-2 reached 81.7% (above a bag-of-words baseline), but SQuAD stayed near 0 EM: a recurrent reader with no way to look back cannot copy an exact span, and LongBench documents are far longer than the 512-token student window.
- **Real vs shuffled wiring:** +4.3 accuracy points in v1, +1.3 in v2 (within noise). Perplexity favoured real wiring on every task in both versions. One training run each — **multi-seed replication is required** before any claim.
- **Two bugs found and fixed along the way:** a dense 11 GB gradient in PyTorch's sparse backward (replaced by an edge-only gradient), and 64% of v1's input neurons being dead ends once the optic lobe was removed.
- **The central lesson** (also the starting point of the FlyMind plan): distillation alone gives the student almost no language foundation. Experiment 2 therefore **pretrains first**.

---


---

## 11. Limitations and sources

**Limitations.** No trained results yet. Recurrent architectures are slow on GPUs because tokens are processed one after another through millions of synapses. Even the largest variants are far smaller than frontier models. Hindi chat distillation from teachers and benchmark decontamination are not implemented. Biological simplifications: rate or simplified spiking neurons, fixed transmitter signs, connections below 5 synapses excluded.

**Sources.** MaleCNS v1.0 — Berg et al. 2026 (male-cns.janelia.org, CC-BY 4.0) · FlyWire v783 — Dorkenwald et al. 2024, Schlegel et al. 2024 · *Attention in the Connectome: Gated Neuromodulatory Connectome Attention* (GNCA) · Bellec et al. 2018/2020 (surrogate gradients in recurrent spiking networks) · FlyMind Student Execution Plan (Pragya Lab) · Data: HuggingFaceFW/fineweb-edu, allenai/dolma3_mix-6T, common-pile/pubmed, ai4bharat/sangraha, rntc/mimic-icd-visit, allenai/dolma3_dolmino_mix-100B-1125, allenai/Dolci-Instruct-SFT, nirantk/chaii-hindi-and-tamil-question-answering, google/xquad.
