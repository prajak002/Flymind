Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 9.641 | 15390.4 |
| 1M | 0.0 | 0.0 | 3.129 | 22.9 |
| 2.5M | 0.0 | 0.0 | 2.758 | 15.8 |
| 5M | 0.0 | 0.0 | 2.664 | 14.4 |
| 7.5M | 0.0 | 0.0 | 2.608 | 13.6 |
| 10M | 0.0 | 0.0 | 2.617 | 13.7 |
