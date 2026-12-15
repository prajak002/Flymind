Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 9.637 | 15323.5 |
| 1M | 0.0 | 0.0 | 3.124 | 22.7 |
| 2.5M | 0.0 | 0.0 | 2.784 | 16.2 |
| 5M | 0.0 | 0.0 | 2.720 | 15.2 |
| 7.5M | 0.0 | 0.0 | 2.658 | 14.3 |
| 10M | 0.0 | 0.0 | 2.659 | 14.3 |
