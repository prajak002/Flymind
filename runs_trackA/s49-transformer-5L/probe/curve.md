Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.0 | 9.631 | 15225.7 |
| 1M | 0.0 | 0.0 | 3.105 | 22.3 |
| 2.5M | 0.0 | 0.0 | 2.796 | 16.4 |
| 5M | 0.0 | 0.0 | 2.677 | 14.5 |
| 7.5M | 0.0 | 0.0 | 2.645 | 14.1 |
| 10M | 0.0 | 0.0 | 2.618 | 13.7 |
