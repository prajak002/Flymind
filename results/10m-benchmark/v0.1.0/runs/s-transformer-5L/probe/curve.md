Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 11.026 | 61464.0 |
| 1M | 0.0 | 0.0 | 4.012 | 55.3 |
| 2.5M | 0.0 | 0.0 | 3.308 | 27.3 |
| 5M | 0.0 | 0.0 | 3.125 | 22.8 |
| 7.5M | 0.0 | 0.0 | 3.069 | 21.5 |
| 10M | 0.3 | 0.3 | 3.054 | 21.2 |
