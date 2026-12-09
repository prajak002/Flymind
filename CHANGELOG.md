# Changelog

All result sets are versioned under `results/<benchmark>/v<version>/` and packaged in `dist/` with a SHA-256 checksum.
Every result set has a `manifest.json` that records the setup, the SHA-256 of each code file used, and the SHA-256 of every result file.

## v0.1.0 (2026-12-09): 10M-token benchmark

Six pretraining runs at 10M tokens with identical data, schedule, tokenizer and probe.

- Fly architectures: `s-attnff-1`, `s-ff-1`, `s-moe-1`
- Controls: `s-ff-1-shuffled` (shuffled wiring), `s-transformer` (16 layers), `s-transformer-5L` (size-matched to attnff)
- Package: `dist/flymind-10m-benchmark-v0.1.0.tar.gz`

Findings:
- A size-matched transformer (98.8M params) beats the best fly model, attnff (96.9M), by about 21% on FineWeb perplexity (1,043 vs 1,262).
- Real wiring beats shuffled wiring in FF on every metric, but only by 0.4 to 3.4% on English and biomedical perplexity (10% on Hindi) (one seed each, so not yet conclusive).
- All models, the transformers included, still produce incoherent text and 0% probe F1 at 10M tokens: the budget is about 0.1 tokens per parameter.
