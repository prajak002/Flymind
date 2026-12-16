# FlyMind: context for the team demo (2026-12-16)

## What FlyMind is
Language models whose computation runs through a coarse-grained copy of the male fruit-fly CNS connectome
(166,700 neurons → 64 populations, 521 strongest real connections). Repo: prajak002/Flymind, branch flymind5-proposal.

## Results (run tracker, data 2026-12-16 06:10 UTC; FineWeb bits/byte, lower is better)
Track A: 10M tokens, ~47M parameters, mean of 3 seeds; seed spread ≈ ±0.015 (gaps under ~1.5% are noise).
- Transformer 5L (control): 2.116
- FlyFormer-S real wiring 2.108 (tie, −0.4%); shuffled wiring 2.114; dense, no wiring 2.084 (best, but 3.3M more trainable params)
- FlyFormer-FF 2.170 (shuffled 2.189); FlyFormer-2 ≈ 2.17
- FlyMind-5 2.198 (+3.9%); shuffled 2.251 (2.4% worse, but also changes the 5-brain partition); one brain / random partition / no router ≈ same
- 300M tokens, 1 seed: FlyFormer 1.805 vs transformer 1.694 (+6.6%; +3.4% at 10M)
- Clinical tasks (1 seed): ICD micro-F1 TF-IDF 0.357 / transformer 0.285 / FlyFormer 0.193; specialty 0.848 / 0.835 / 0.798;
  SST-2 0.812 / 0.705 / 0.646; summary ROUGE-L – / 0.344 / 0.309
- Cost (H200, 512 tokens, shared GPU): transformer 8 ms, FlyFormer-S 40 ms (~5×), FlyMind-5 105 ms (~12×)

## Built today
- Results page with the animated brain trace (real recorded activations, FAISS vector memory, results, next steps):
  https://claude.ai/artifact/Hzu7fVxSwRv4KswYVtCGn1  (source: reports/brain_trace/, scripts/build_brain_trace.py)
- Demo teleprompter (15 steps, ~11 min, Q&A cheat sheet): https://claude.ai/artifact/W1TWGtAAbVpxGcRk9bnH5w
- FlyBrain NLP Playground (Streamlit, deploy/playground/): sentiment, summarize, clinical specialty, ICD-10,
  similar notes (FAISS over 1,860 MTSamples notes), brain view, batch CSV; FlyFormer and transformer side by side.
  Runs on the laptop at port 8501 behind an access token, shared through a VS Code dev tunnel.
- FAISS 10-NN specialty accuracy (78 dev notes): FlyFormer embedding 79.5%, transformer 82.1%.

## Hosting notes
- ngrok.exe is blocked by Windows security on the laptop. Hugging Face Docker/Gradio Spaces need PRO for this account.
- The GPU box is running (billing), GPU idle, disk 100% full; nothing was changed there.

## Next steps
1. Rerun the 12 runs lost when the box disk filled (FlyFormer-S lean MLP and strict slices, FlyMind-5 fixed gates and
   no predictive loss), 3 seeds each.
2. FlyMind-5 shuffled wiring with the real 5-brain partition kept.
3. Best fly model and transformer at 50M and 300M tokens.
4. Fine-tune FlyFormer-S on the clinical tasks; test the vector memory as a second opinion.
5. Baselines: size-matched GRU, Mamba-style SSM, linear attention. Idle-GPU cost profile.

## Rules
Public data only (CodiEsp-en, MTSamples, SST-2). Report seed counts and the shuffled and size-matched controls.
Research prototype, not a medical device.
