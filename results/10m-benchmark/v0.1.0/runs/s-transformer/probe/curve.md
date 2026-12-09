Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 11.028 | 61576.1 |
| 1M | 0.0 | 0.0 | 4.054 | 57.6 |
| 2.5M | 0.0 | 0.0 | 3.251 | 25.8 |
| 5M | 0.0 | 0.0 | 3.159 | 23.5 |
| 7.5M | 0.0 | 0.0 | 3.090 | 22.0 |
| 10M | 0.0 | 0.0 | 3.103 | 22.3 |
