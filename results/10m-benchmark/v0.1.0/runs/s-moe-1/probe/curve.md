Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.1 | 11.064 | 63844.9 |
| 1M | 0.0 | 0.0 | 5.159 | 174.0 |
| 2.5M | 0.0 | 0.0 | 4.543 | 94.0 |
| 5M | 0.0 | 0.0 | 4.108 | 60.8 |
| 7.5M | 0.0 | 0.0 | 3.866 | 47.7 |
| 10M | 0.0 | 0.0 | 3.854 | 47.2 |
