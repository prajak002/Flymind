Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.1 | 11.058 | 63442.1 |
| 1M | 0.0 | 0.0 | 4.988 | 146.6 |
| 2.5M | 0.0 | 0.0 | 4.276 | 72.0 |
| 5M | 0.0 | 0.0 | 3.595 | 36.4 |
| 7.5M | 0.0 | 0.0 | 3.508 | 33.4 |
| 10M | 0.0 | 0.0 | 3.457 | 31.7 |
