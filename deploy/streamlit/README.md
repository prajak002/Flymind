---
title: FlyMind Clinical
colorFrom: blue
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
license: cc-by-4.0
short_description: Clinical coding with a fruit-fly-connectome language model
---

# FlyMind Clinical

This app suggests ICD-10-CM categories, a medical specialty, the tone and a one-line summary for a clinical note.
It uses **FlyFormer**, a ~100M-parameter language model whose core compute is wired like the male *Drosophila*
connectome (64 populations, 521 real projections). A size-matched transformer is included as a control.

- Code: https://github.com/prajak002/Flymind
- Weights: https://huggingface.co/Pras13/flymind-clinical

Research prototype, not a medical device. Every suggested code needs review by a certified coder.
