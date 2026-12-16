# FlyMind results (as of 2026-12-16)

Language models whose computation is constrained to the male *Drosophila* CNS connectome (MaleCNS v1.0), compared
with a size-matched transformer and a shuffled-connectome control. Code: https://github.com/prajak002/Flymind.
Full per-run metrics, logs and checkpoints: `Pras13/flymind-runs` (private for now).

## Language modelling, Track A (10M tokens, SmolLM2 49k vocabulary, bf16), FineWeb bits/byte (lower is better)

Mean ± spread over **3 seeds** (1234, 2, 3) unless marked. The seed spread at 10M tokens is about 1.5%, so gaps
smaller than that are noise.

| Model | Variant | bits/byte | seeds |
|---|---|---|---|
| Transformer 5L | size-matched control | 2.116 ± 0.014 | 3 |
| FlyFormer-S (sliced stream) | real wiring | 2.108 | 3 |
| FlyFormer-S | shuffled wiring (control) | 2.114 | 3 |
| FlyFormer-S | dense state (wiring ignored) | 2.084 | 3 |
| FlyFormer-S | no recurrent state | 2.120 | 3 |
| FlyFormer-FF | real wiring | 2.170 | 3 |
| FlyFormer-FF | shuffled wiring (control) | 2.189 | 3 |
| FlyFormer-2 (central complex variants) | real wiring | 2.166 to 2.189 | 3 |
| FlyMind-5 | full model, real wiring | 2.198 | 3 |
| FlyMind-5 | shuffled wiring (control) | 2.251 | 3 |
| FlyMind-5 | one brain | 2.205 | 3 |
| FlyMind-5 | random 5-way partition | 2.210 | 3 |
| FlyMind-5 | no cross-brain router | 2.194 | 3 |
| FlyMind-5 | routing prior learned from zero | 2.197 | 3 |

Reading: FlyFormer-S matches the transformer (2.108 vs 2.116), but its shuffled-wiring control is just as good
(2.114), and ignoring the wiring is best (2.084). At this scale the real connectome does not beat its controls in
FlyFormer-S. In FlyMind-5 the real wiring beats shuffled by about 2.4% (above the seed spread), but the whole model
trails the transformer by about 4%.

Reruns in progress (stopped by a full disk on 2026-12-15): FlyFormer-S strict encoder/decoder and lean MLP;
FlyMind-5 fixed gates and no predictive loss; 3 seeds each.

## Scale (1 seed)

| Setting | FlyFormer | Transformer 5L |
|---|---|---|
| 300M tokens, Qwen 151k vocabulary | 1.805 | 1.694 |
| 10M tokens, Qwen 151k vocabulary | 2.210 | 2.137 |

## Clinical and NLP tasks (1 seed, held-out dev)

| Task | TF-IDF | Transformer 5L | FlyFormer |
|---|---|---|---|
| ICD-10 micro-F1 (CodiEsp) | 0.357 | 0.285 | 0.193 |
| ICD-10 P@5 | 0.386 | 0.322 | 0.186 |
| Specialty accuracy (MTSamples, 10 classes) | 0.848 | 0.835 | 0.798 |
| Sentiment accuracy (SST-2) | 0.812 | 0.705 | 0.646 |
| Summarisation ROUGE-L (MTSamples) | n/a | 0.344 | 0.309 |
| 10-NN specialty accuracy on FAISS index (n=78) | n/a | 0.821 | 0.795 |

## Cost (512 tokens, one shared GPU, rough)

Transformer 8.3 ms, FlyFormer-FF 36.1 ms, FlyFormer-S 39.9 ms, FlyMind-5 without router 59.6 ms, FlyMind-5 104.5 ms.

## Next: pretraining distillation

Frozen teacher HuggingFaceTB/SmolLM2-1.7B (same 49k tokenizer); loss = 0.5 cross-entropy + 0.5 KL(teacher ‖ student),
teacher sees the same document-blocked packed batches. Runs: FlyFormer-S real, FlyFormer-S shuffled and Transformer 5L,
3 seeds each, Track A protocol. Question: does a teacher close the gap, and does the real wiring matter under it?

Research use only. Not a medical device. Data: public only (FineWeb, Dolma, PMC, Sangraha, CodiEsp, MTSamples, SST-2).
Connectome: MaleCNS v1.0 (Janelia, CC-BY 4.0).
