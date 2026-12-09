Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.1 | 11.045 | 62658.6 |
| 1M | 0.0 | 0.0 | 4.459 | 86.4 |
| 2.5M | 0.0 | 0.0 | 3.487 | 32.7 |
| 5M | 0.0 | 0.0 | 3.203 | 24.6 |
| 7.5M | 0.3 | 0.3 | 3.113 | 22.5 |
| 10M | 0.0 | 0.0 | 3.145 | 23.2 |
