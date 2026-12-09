# FlyMind 10M-token benchmark, v0.1.0

All runs: 10M pretraining tokens (4,882 steps x 4 x 512), lr 1e-3, data mix PMC 35.3% / FineWeb-Edu 26.5% / Sangraha 26.4% / Dolma 11.8%, Qwen2.5 tokenizer (151,665 tokens), random init, one seed. Perplexity is the final full held-out evaluation (lower is better). Probe: 150 steps on 669 chaii-hi pairs, tested on 300 XQuAD-hi questions.

| Run | Model | Params (M) | FineWeb ppl | PMC ppl | Dolma ppl | Hindi ppl | Probe NLL @10M | Probe F1 @10M | tok/s | GPU-h |
|---|---|---|---|---|---|---|---|---|---|---|
| `s-transformer-5L` | Transformer baseline, 5 layers (size-matched to attnff) | 98.8 | 1,043.5 | 436.1 | 1,167.5 | 12.6 | 3.054 | 0.33 | 10,508 | 0.26 |
| `s-transformer` | Transformer baseline, 16 layers | 144.9 | 1,091.6 | 482.4 | 1,209.3 | 13.8 | 3.103 | 0.0 | 6,517 | 0.43 |
| `s-attnff-1` | attnff (fly, attention + feed-forward neurons) | 96.9 | 1,261.8 | 594.8 | 1,406.8 | 15.0 | 3.145 | 0.0 | 146 | 19.07 |
| `s-ff-1` | FF (fly, feed-forward neurons), real wiring | 96.7 | 2,022.0 | 1,073.5 | 2,259.1 | 23.8 | 3.457 | 0.0 | 1,617 | 1.72 |
| `s-ff-1-shuffled` | FF, shuffled wiring (topology control) | 96.7 | 2,046.6 | 1,111.6 | 2,268.8 | 26.5 | 3.585 | 0.0 | 1,530 | 1.82 |
| `s-moe-1` | MoE (fly, 2 attention layers + expert fly brain) | 114.5 | 2,566.0 | 1,425.5 | 2,803.9 | 38.7 | 3.854 | 0.0 | 815 | 3.41 |
