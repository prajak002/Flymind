Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 11.026 | 61463.9 |
| 10M | 0.0 | 0.0 | 3.364 | 28.9 |
| 100M | 2.3 | 3.3 | 2.729 | 15.3 |
| 300M | 2.3 | 5.5 | 2.116 | 8.3 |
