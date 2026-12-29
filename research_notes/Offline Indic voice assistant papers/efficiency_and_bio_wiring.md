# Efficiency techniques for tiny LMs on wearables, and connectome-inspired sparse architectures

Verification note: items marked [verified this session] were checked against a fetched page or search result on 2026-12-24. Items marked [from prior knowledge] are well-known papers whose arXiv IDs and headline numbers come from memory and were NOT re-fetched; check the exact figures before quoting them in a paper. Anything marked UNVERIFIED should not be stated as fact.

## A1. 4-bit / int8 PTQ and QAT for small LMs: how much do small models lose?

### Takeaway
At 8 bits small models lose almost nothing. At 4 bits post-training quantisation, small models (around 1B and below) lose noticeably more than large ones, and the method matters. Below 4 bits, small models need quantisation-aware training. ParetoQ (NeurIPS 2025) shows 2-bit, ternary and 3-bit QAT models beat 4-bit ones on the size-accuracy frontier, starting from MobileLLM at 125M to 600M parameters.

### Cited Findings
- ParetoQ (Liu et al., NeurIPS 2025, arXiv 2502.02631) is a unified QAT framework that compares 1, 1.58, 2, 3 and 4 bits. Ternary, 2-bit and 3-bit models "generally exceed 4-bit and binary" on the size-accuracy trade-off. A 600M ternary model scores 58.7 average accuracy and beats earlier ternary 3B models. The 3B ternary model's gap to full-precision LLaMA-3 3B is 4.1 points, against drops above 11.7 points for earlier methods. [verified this session] — [arXiv](https://arxiv.org/abs/2502.02631); [NeurIPS 2025](https://neurips.cc/virtual/2025/poster/118224)
- Meta and PyTorch released ParetoQ-quantised MobileLLM models. The smallest is a 1-bit 125M model of about 16 MB, and the method is in torchao. [verified this session] — [PyTorch blog](https://pytorch.org/blog/paretoq-scaling-laws-in-extremely-low-bit-llm-quantization/)
- A large evaluation of instruction-tuned LLMs from 1B to 405B (4 methods, 13 datasets) found that 4-bit quantisation can cause significant accuracy drops in smaller LLMs, especially with GPTQ. 70B models usually hold up at 4 bits, and FP8 was the most reliable format at every size. [verified this session, from search snippet] — [IJCAI 2025](https://www.ijcai.org/proceedings/2025/0902.pdf) / [arXiv 2409.11055](https://arxiv.org/pdf/2409.11055v3)
- A GGUF study of sub-2B models found that Q4_K_M keeps lexical competence for models of 1B and above. Q4_K_S already causes significant 3–6% losses in some models, and at Q3_K_S Granite-4.0-H-350M loses 60%. [verified this session, snippet only; 2026 arXiv, not peer reviewed] — [arXiv 2610.04403](https://arxiv.org/pdf/2610.04403)
- SLMQuant (arXiv 2511.13023) is a benchmark dedicated to small-language-model quantisation. Its results were not retrieved. — [arXiv](https://arxiv.org/pdf/2511.13023v1)
- GPTQ (Frantar et al., ICLR 2023, arXiv 2210.17323) is one-shot second-order weight quantisation to 3–4 bits. Its own tables show perplexity loss growing as models shrink: small OPT/BLOOM models degrade more at 4 bits. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2210.17323)
- AWQ (Lin et al., MLSys 2024 best paper, arXiv 2306.00978) protects about 1% of salient weight channels, chosen by activation magnitude, through per-channel scaling. It needs no backpropagation and is the standard 4-bit weight-only choice for edge deployment (TinyChat). [from prior knowledge] — [arXiv](https://arxiv.org/abs/2306.00978)
- SmoothQuant (Xiao et al., ICML 2023, arXiv 2211.10438) moves activation outliers into the weights so that W8A8 int8 works without training. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2211.10438)
- LLM.int8() (Dettmers et al., NeurIPS 2022, arXiv 2208.07339) found that large-magnitude activation outlier features emerge at about 6.7B parameters, which is why naive int8 breaks at scale. Small models have fewer systematic outliers, so plain int8 is usually safe for them. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2208.07339)
- LLM-QAT (Liu et al., 2023, arXiv 2305.17888) is data-free QAT using text the model generates itself, and it enables 4-bit weights, activations and KV cache. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2305.17888)
- The Apple Intelligence Foundation Models report (2024, arXiv 2407.21075) describes an on-device model of about 3B parameters, compressed to about 3.5 bits per weight on average with mixed 2/4-bit palettisation plus accuracy-recovery LoRA adapters. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2407.21075)

### Inferences
- For FlyMind at 10–300M parameters, int8 weight-only PTQ is the safe default. Treat 4-bit PTQ as needing per-model validation, and plan on QAT (ParetoQ or LLM-QAT style, via torchao) for anything at or below 4 bits.
- A sparse connectome mask stacks with quantisation, but it is untested whether masked or sparse matrices have different outlier statistics. Measure that rather than assume it.

### Gaps
- No peer-reviewed study isolates 4-bit PTQ loss on models of 100M parameters or fewer. SLMQuant may fill this; its results were not retrieved.
- No quantisation results exist for byte-level or connectome-masked models.

## A2. Knowledge distillation into very small students (10–300M)

### Takeaway
At this scale the recipes that matter most are (1) logit KD from a strong teacher during pretraining, as Gemma 2 does for its small models, (2) matching intermediate layers or attention relations (MiniLM, TinyBERT) for encoder-style task models, and (3) on-policy or reverse-KL distillation (GKD, MiniLLM) for generative students. Sequence-level KD (Kim and Rush 2016, a seminal pre-2019 paper) is the simplest baseline.

### Cited Findings
- DistilBERT (Sanh et al., NeurIPS 2019 EMC2 workshop, arXiv 1910.01108) is 40% smaller and 60% faster than BERT-base while keeping 97% of its GLUE performance, trained with a triple loss (soft-target KD, MLM and cosine embedding). [from prior knowledge] — [arXiv](https://arxiv.org/abs/1910.01108)
- TinyBERT (Jiao et al., Findings of EMNLP 2020, arXiv 2002.10351) distils embeddings, hidden states, attention and logits in two stages, general and then task-specific with data augmentation. Its 4-layer model is 7.5x smaller than BERT-base and about 9.4x faster, and keeps about 96% of its performance. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2002.10351)
- MiniLM (Wang et al., NeurIPS 2020, arXiv 2002.10957) distils only the teacher's last-layer self-attention distributions and value relations. It is architecture-agnostic about the student's hidden size, which suits very thin students. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2002.10957)
- Sequence-level KD (Kim and Rush, EMNLP 2016, arXiv 1606.07947; seminal, pre-2019) trains the student on the teacher's beam outputs, and it was very effective for small NMT students. [from prior knowledge] — [arXiv](https://arxiv.org/abs/1606.07947)
- MiniLLM (Gu et al., ICLR 2024, arXiv 2306.08543) uses reverse KL for generative students, which avoids mass-covering and gives better long-form generation than forward-KL KD. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2306.08543)
- GKD, generalised knowledge distillation (Agarwal et al., ICLR 2024, arXiv 2306.13649), trains the student on its own samples (on-policy) with teacher feedback, which fixes the train/inference mismatch. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2306.13649)
- Gemma 2 (Gemma Team, 2024, arXiv 2408.00118) trains its 2B and 9B models with token-level teacher distributions in place of next-token targets, and reports that distillation beats training from scratch at the same token count. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2408.00118)

### Inferences
- FlyMind's health batch already does distillation (see memory). The cheapest strong recipe is offline teacher top-k logits stored once, plus a forward-KL or reverse-KL loss mixed with cross-entropy. For the sentiment and classification heads, TinyBERT-style task distillation with augmentation is the proven path.
- For code-mixed or Indic text, distillation data quality (teacher-generated code-mixed text) likely matters more than the loss choice. This is an inference and was not tested in the papers above.

### Gaps
- No head-to-head study of KD losses at 10–50M parameters for byte-level models was found.

## A3. Small-model training recipes (MobileLLM, SmolLM2, Qwen2.5-0.5B, TinyLlama, BabyLM)

### Takeaway
Below 1B parameters, depth beats width (MobileLLM). Embedding sharing and GQA are nearly free parameter savings, data quality and long over-training dominate (SmolLM2, TinyLlama, Qwen2.5), and in data-limited regimes (BabyLM) architecture and objective tweaks help more than scale.

### Cited Findings
- MobileLLM (Liu et al., ICML 2024, arXiv 2402.14905) uses deep-and-thin shapes, embedding sharing and grouped-query attention, and beats the previous best 125M and 350M models by 2.7 and 4.3 points of zero-shot commonsense accuracy. Block-wise layer sharing (MobileLLM-LS) adds 0.7 and 0.8 points with no size increase. [verified this session] — [PMLR](https://proceedings.mlr.press/v235/liu24ce.html); [arXiv](https://arxiv.org/abs/2402.14905)
- In MobileLLM, sharing input and output embeddings saves 16M parameters (about 11.8%) on a 30-layer 125M model for a 0.2-point accuracy drop, which is recovered by adding layers. [verified this session, via InfoQ summary] — [InfoQ](https://www.infoq.com/news/2024/11/meta-mobilellm)
- SmolLM2 (Allal et al., 2025, arXiv 2502.02737) trains 135M, 360M and 1.7B models on about 11T tokens with multi-stage data mixing and custom datasets (FineMath, Stack-Edu, SmolTalk). The finding is that data curation and over-training drive small-model quality. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2502.02737)
- TinyLlama (Zhang et al., 2024, arXiv 2401.02385) trains a 1.1B model on about 3T tokens, far past Chinchilla-optimal, and keeps improving. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2401.02385)
- The Qwen2.5 technical report (arXiv 2412.15115) covers 0.5B models pretrained on 18T tokens. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2412.15115)
- MiniCPM (Hu et al., 2024, arXiv 2404.06395) introduces the warmup-stable-decay (WSD) learning-rate schedule and model wind-tunnel experiments to tune small models cheaply. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2404.06395)
- BabyLM Challenge findings (Warstadt et al., CoNLL 2023; 2024 edition arXiv 2412.05149) cover training on 10M or 100M words. LTG-BERT/ELC-BERT-style architecture changes and curriculum or objective tweaks gave the largest gains; curriculum learning on its own was mostly ineffective. [from prior knowledge; check exact claims] — [ACL Anthology 2023](https://aclanthology.org/2023.conll-babylm.1/); [arXiv 2024](https://arxiv.org/abs/2412.05149)

### Inferences
- FlyMind runs at about 10M tokens, which is the BabyLM regime, so the BabyLM baselines (LTG-BERT/ELC-BERT strict-small) are the right external yardstick, not SmolLM.
- Use a WSD schedule so that one run gives checkpoints at several token budgets.

### Gaps
- Speech: no small-ASR recipe papers were retrieved this session. Whisper-tiny (39M) and Moonshine (arXiv 2410.15608) are the obvious candidates [from prior knowledge, not verified].

## A4. On-device inference and training on phones and wearables; energy measurement

### Takeaway
On-device fine-tuning of sub-1B LMs on commodity phones is now demonstrated (MobileFineTuner, 2025/26; PockEngine, 2023). Tiny-memory training relies on bias-only or sparse-layer updates (TinyTL, the 256KB training paper), and flash-resident weights (LLM in a Flash) let models exceed DRAM. Energy should be measured with external power monitors or OS counters following MELT's methodology.

### Cited Findings
- MobileFineTuner (Geng, Zhao, Lu, Luo; arXiv 2512.08211; stated as submitted to MobiSys 2026) is a C++ framework for full and PEFT fine-tuning of GPT-2, Gemma 3 and Qwen 2.5 on real phones. It uses parameter sharding, gradient accumulation, activation checkpointing, memory-efficient attention and energy-aware scheduling, and its GPT-2-small loss and perplexity match PyTorch. [verified this session] — [arXiv](https://arxiv.org/abs/2512.08211v1)
- MobiLLM (arXiv 2502.20421) instead splits fine-tuning between phone and server (side-tuning). [verified this session] — [arXiv](https://arxiv.org/pdf/2502.20421)
- MELT, Mobile Evaluation of Language Transformers (Laskaridis et al., MobiCom 2024, arXiv 2403.12844), benchmarks LLM inference on phones and edge devices, including energy measured with hardware power monitors, and reports thermal throttling and memory as key limits. [search hit verified; details from prior knowledge] — [arXiv](https://arxiv.org/pdf/2403.12844)
- PockEngine (Zhu et al., MICRO 2023, arXiv 2310.17752) does compile-time sparse backpropagation and graph pruning for on-device fine-tuning, with reported speedups of up to about 15x over TensorFlow on edge devices. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2310.17752)
- TinyTL (Cai et al., NeurIPS 2020, arXiv 2007.11622) freezes the weights and trains only biases plus a lite residual module, cutting training memory by up to 6.5x. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2007.11622)
- On-Device Training Under 256KB Memory (Lin et al., NeurIPS 2022, arXiv 2206.15472) combines quantisation-aware scaling with sparse updates on microcontrollers. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2206.15472)
- LLM in a Flash (Alizadeh et al., Apple, ACL 2024, arXiv 2312.11514) streams weights from flash using windowing and row-column bundling, so it can run models up to 2x DRAM size. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2312.11514)

### Inferences
- FlyMind's watch and phone apps (Kotlin AdamW or ExecuTorch SGD) match the MobileFineTuner design space. Report tokens/s, J/token measured with an external meter or Android BatteryManager counters, peak RSS and throttling curves, the metrics MELT uses.
- Sparse connectome masks are a natural fit for PockEngine-style sparse backpropagation: update only the unmasked or task-head parameters.

### Gaps
- No peer-reviewed paper on LM training on a smartwatch was found. MobileFineTuner and PockEngine are phone and edge-board results.

## A5. Apple Watch hardware limits (documented vs reported)

### Takeaway
Apple does not publish RAM sizes or per-app memory limits for watchOS. The only reliable public data points are third-party reports. Treat every watch-memory number as UNVERIFIED until measured with Xcode's memory gauge on the target device.

### Cited Findings
- Apple's documentation says the memory limit that triggers termination "depends on the device" and gives no watchOS figure. — [Apple: Reducing your app's memory use](https://developer.apple.com/documentation/xcode/reducing-your-app-s-memory-use.md)
- One developer forum report gives a watchOS complication extension a limit of 15 MB. This is one report for extensions, not for apps. UNVERIFIED as a general limit. — [Apple Developer Forums](https://developer.apple.com/forums/thread/744726)
- Reported: the Apple Watch Series 6 has 1 GB RAM. Using llama.cpp (GGUF, patched for arm64_32), Falcon-H1 90M ran at 24.8 tok/s and SmolLM2-135M at 14.7 tok/s on short queries, and long generation dropped from about 20 to under 10 tok/s as the KV cache grew. Core ML was rejected because it lacks SSM scan ops and needs static graphs. RAM, not compute, was the binding constraint. [blog source, not peer reviewed; quantisation level not stated] — [Better Stack](https://betterstack.com/community/guides/ai/llm-on-apple-watch/)
- No source was found confirming RAM for the S9/S10 SiP (Series 9/10, Ultra 2). Teardowns report the S9 SiP doubled storage to 64 GB and shares design with the A16, but give no RAM figure. A widely repeated "2 GB" figure is UNVERIFIED. — [TechRepublic](https://www.techrepublic.com/article/apple-watch-series-9-and-apple-watch-ultra-2/); [Notebookcheck](https://www.notebookcheck.net/Apple-Watch-Series-9-and-Watch-Ultra-2-chipset-based-on-A16-Bionic-silicon-powering-iPhone-15.778635.0.html); [iFixit](https://www.ifixit.com/News/83225/apple-watch-series-9-and-ultra-2-teardowns)
- watchOS uses the arm64_32 ABI (32-bit pointers on older watches), which needs patches for llama.cpp. [blog source] — [Better Stack](https://betterstack.com/community/guides/ai/llm-on-apple-watch/); [Apple forum on watchOS architectures](https://developer.apple.com/forums/thread/810101)

### Inferences
- Plan for a working budget of about 100–300 MB per app on the watch (unverified, conservative). A 30M-parameter model at int8 (about 30 MB) or 4-bit (about 15 MB) plus a small KV cache fits easily. Memory-map the weights so they count as clean, purgeable pages.

### Gaps
- No official per-app memory limit for watchOS, and no RAM figures for current watch SiPs, were found.

## B1. Connectome-constrained models (fly visual system, FlyWire, MANC/male CNS, mushroom body/FlyHash)

### Takeaway
The strongest evidence that wiring matters comes from neuroscience prediction, not ML benchmarks. Lappalainen et al. (Nature 2024) show that connectivity alone, with learned single-neuron parameters, predicts neural activity across the fly visual system. For ML, fly-inspired work (FlyHash, BioHash, FlyVec) uses the mushroom-body motif (sparse random expansion plus winner-take-all), not the measured wiring.

### Cited Findings
- Lappalainen et al., "Connectome-constrained networks predict neural activity across the fly visual system" (Nature 634:1132–1140, 2024). The model fixes connectivity for 64 cell types of the optic-lobe motion pathway and trains only neuron and synapse parameters on a motion task. It predicts ON/OFF channel separation and T4/T5 direction selectivity, agrees with measurements from 26 studies, and the authors report the strategy works better when connectivity is sparse. Code: github.com/TuragaLab/flyvis. [verified this session] — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11525180/); [MPI-IS](https://is.mpg.de/publications/lappalainennature24)
- FlyWire whole-brain connectome (Dorkenwald et al., Nature 2024; Schlegel et al., Nature 2024): about 139,000 neurons and about 50M synapses in an adult female brain. [from prior knowledge] — [Nature](https://www.nature.com/articles/s41586-024-07558-y)
- Shiu et al., "A Drosophila computational brain model reveals sensorimotor processing" (Nature 2024): a leaky integrate-and-fire model of the whole FlyWire brain predicts feeding and grooming circuit activations. [from prior knowledge] — [Nature](https://www.nature.com/articles/s41586-024-07763-9)
- MANC male ventral nerve cord (Takemura et al., eLife 2024) and the male CNS connectome (Janelia/FlyEM, 2025 preprint). Exact neuron counts and venue status are UNVERIFIED. [from prior knowledge]
- Dasgupta, Stevens and Navlakha, "A neural algorithm for a fundamental computing problem" (Science 2017; seminal, pre-2019): FlyHash, a sparse binary random expansion plus winner-take-all, beats LSH for similarity search. [from prior knowledge] — [Science](https://www.science.org/doi/10.1126/science.aam9868)
- BioHash (Ryali et al., ICML 2020, arXiv 2001.04907) learns the expansion with local Hebbian rules and improves over FlyHash. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2001.04907)
- "Can a fruit fly learn word embeddings?" (Liang et al., ICLR 2021, arXiv 2101.06887): a mushroom-body network learns sparse binary word embeddings competitive with GloVe/word2vec on some tasks at much lower compute. This is the closest fly-to-language ML result. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2101.06887)
- FlyModel (Shen, Dasgupta and Navlakha, Neural Computation 2023, "Reducing catastrophic forgetting with associative learning: a lesson from fruit flies"): a sparse expansion plus partial-freezing associative readout reduces forgetting in class-incremental learning. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2110.00924)

### Inferences
- The claim that wiring works for prediction does not transfer automatically to language modelling. In FlyHash, FlyVec and FlyModel the random sparse expansion is the active ingredient, so the honest framing for FlyMind is to test whether the measured wiring adds anything beyond its density, degree and modularity statistics.

### Gaps
- No peer-reviewed language model built on a measured connectome was found, so FlyMind would be first or near-first. That raises the bar on controls.

## B2. Does real wiring beat random or shuffled sparse wiring of equal density?

### Takeaway
The evidence is mixed and mostly negative. Damicelli et al. (PLOS CB 2022) found that connectome reservoirs perform as well as random echo state networks, and worse when the real weight ranks are kept. Suárez et al. (NMI 2021) found a topology effect that depends on dynamics, best near criticality. In deep learning, random sparse masks with the right layer-wise density match pruned or "found" masks (random tickets, mask shuffling, random pruning), and random hash routing is competitive in MoE. Any connectome advantage must therefore beat density-matched, degree-preserving and shuffled controls.

### Cited Findings
- Damicelli, Hilgetag and Goulas, "Brain connectivity meets reservoir computing" (PLOS Comput Biol 18(11):e1010639, 2022). Tested on macaque, marmoset and human connectomes, against random (density-matched), random (k=10), random (full), Bio-no-rank and Bio-rank, on memory-capacity and sequence-recall tasks. Bio-no-rank equalled random. Bio-rank (real weight ordering) was worse, and the authors write "a certain level of randomization is actually necessary to reach a better performance". [verified this session] — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710781)
- Suárez, Richards, Lajoie and Misic, "Learning function from structure in neuromorphic networks" (Nature Machine Intelligence 3:771–786, 2021): human diffusion-MRI connectome reservoirs perform best at critical dynamics, and modular intrinsic-network organisation is computationally relevant. The exact null-model margins were not retrieved this session. [partially verified] — [Nature MI](https://www.nature.com/articles/s42256-021-00376-1); [bioRxiv](https://www.biorxiv.org/content/10.1101/2020.11.10.350876.full.pdf)
- conn2res toolbox (Suárez et al., Nature Communications 2024) is a standard framework for connectome reservoir computing with built-in null models. [verified exists] — [Nat Commun](https://www.nature.com/articles/s41467-024-44900-4.pdf)
- Connectome reservoirs from 8 species compared against Erdős–Rényi, configuration-model and stochastic-block-model nulls (arXiv 2211.00161) conclude that connectome topological features can support efficient networks. [search snippet only] — [arXiv](https://arxiv.org/pdf/2211.00161)
- A connectome reservoir with nulls that change sparsity, redraw weights or permute weight positions (arXiv 2206.02094) found that some connectome features, such as higher clustering, increased variance and could degrade performance. [search snippet only] — [arXiv](https://arxiv.org/abs/2206.02094)
- Earlier connectome-vs-random reservoir studies disagree, with some reporting worse and some equal performance. [search snippet only] — [arXiv 2406.19201](https://arxiv.org/pdf/2406.19201)
- Human functional sub-circuit ESNs outperformed bipartite and feed-forward-style nulls on some tasks (arXiv 2412.14999, 2024). These nulls are weaker than density-matched random. [search snippet only] — [arXiv](https://arxiv.org/html/2412.14999v1)
- Frankle et al., "Pruning Neural Networks at Initialization: Why are we missing the mark?" (ICLR 2021, arXiv 2009.08576): randomly shuffling pruning-at-init masks within each layer, or reinitialising them, does not hurt accuracy. Only layer-wise density matters. This is the direct precedent for a shuffled-connectome control. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2009.08576)
- Su et al., "Sanity-Checking Pruning Methods: Random Tickets can Win the Jackpot" (NeurIPS 2020, arXiv 2009.11094): random masks with good layer-wise ratios match pruning-at-init methods. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2009.11094)
- Liu et al., "The Unreasonable Effectiveness of Random Pruning" (ICLR 2022, arXiv 2202.02643): static random sparse training from scratch matches dense for wide networks with suitable layer-wise ratios (ERK). [from prior knowledge] — [arXiv](https://arxiv.org/abs/2202.02643)
- Lottery tickets (Frankle and Carbin, ICLR 2019, arXiv 1803.03635) and RigL (Evci et al., ICML 2020, arXiv 1911.11134): sparse subnetworks or dynamic sparse training match dense. RigL is the standard learned-sparsity baseline at equal density. [from prior knowledge] — [arXiv LTH](https://arxiv.org/abs/1803.03635); [arXiv RigL](https://arxiv.org/abs/1911.11134)
- Hash Layers (Roller et al., NeurIPS 2021, arXiv 2106.04426): fixed, non-learned hash routing of tokens to experts is competitive with or better than learned Switch/BASE routing, a strong baseline against any "structured routing" claim. [from prior knowledge] — [arXiv](https://arxiv.org/abs/2106.04426)
- Achterberg et al., "Spatially embedded recurrent neural networks reveal widespread links between structural and functional neuroscience findings" (Nature Machine Intelligence 2023): wiring-cost regularisation produces brain-like modularity. Structure emerges from constraints, which is an alternative to importing a connectome. [from prior knowledge] — [Nature MI](https://www.nature.com/articles/s42256-023-00748-9)

### Inferences
- The prior is that density and degree, not identity of connections, explain most of the performance. FlyMind's shuffled-connectome control (CLAUDE.md rule 2) is necessary but not sufficient.

### Gaps
- No study found tests measured connectome wiring against matched random wiring on language modelling.

## B3. Controls a top-venue reviewer would require

### Takeaway
Show the connectome effect survives against a ladder of nulls, with multiple seeds and confidence intervals, at matched parameters, FLOPs and density, and at more than one scale and token budget.

### Cited Findings (basis for each control)
- Density-matched Erdős–Rényi random mask: used as the baseline in Damicelli 2022 and in arXiv 2211.00161. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710781); [arXiv](https://arxiv.org/pdf/2211.00161)
- Degree-preserving rewiring (configuration model) and block-preserving rewiring (SBM): used in arXiv 2211.00161 and conn2res. — [arXiv](https://arxiv.org/pdf/2211.00161); [Nat Commun](https://www.nature.com/articles/s41467-024-44900-4.pdf)
- Weight-rank shuffle (keep topology, permute weights) vs keep ranks: Damicelli's Bio-rank vs Bio-no-rank. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9710781)
- Layer-wise mask shuffle at identical per-layer density: Frankle et al. ICLR 2021. — [arXiv](https://arxiv.org/abs/2009.08576)
- ERK random static sparse, and RigL learned sparse at equal density: Liu et al. ICLR 2022; Evci et al. ICML 2020. — [arXiv](https://arxiv.org/abs/2202.02643); [arXiv](https://arxiv.org/abs/1911.11134)
- Hash-routing MoE baseline for any routing or module claim: Roller et al. NeurIPS 2021. — [arXiv](https://arxiv.org/abs/2106.04426)
- Size-matched dense transformer tuned with a MobileLLM-style deep-thin shape. — [PMLR](https://proceedings.mlr.press/v235/liu24ce.html)

### Inferences
- Minimum package: 3 or more seeds (5 preferred, since the seed spread is about 1.5% bits/byte at 10M tokens), mean and 95% CI, and an equal hyperparameter search budget per arm. Matched non-zero parameter count and FLOPs. Two token budgets and two model sizes to show the gap does not vanish with scale. An ablation showing which connectome statistic (degree, modularity, reciprocity) carries any gain, built by graded randomisation. Pre-registration of the pass rule, as FlyMind already does in its SPEC docs.

### Gaps
- No published reviewer guideline specific to connectome ML exists. The list above is assembled from the controls used in the cited papers.
