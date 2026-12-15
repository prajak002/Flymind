Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 9.628 | 15186.8 |
| 1M | 0.0 | 0.0 | 3.100 | 22.2 |
| 2.5M | 0.0 | 0.0 | 2.755 | 15.7 |
| 5M | 0.0 | 0.0 | 2.612 | 13.6 |
| 7.5M | 0.0 | 0.0 | 2.594 | 13.4 |
| 10M | 0.0 | 0.0 | 2.587 | 13.3 |
