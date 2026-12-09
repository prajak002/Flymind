Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.1 | 11.092 | 65647.2 |
| 1M | 0.0 | 0.0 | 5.200 | 181.3 |
| 2.5M | 0.0 | 0.0 | 4.302 | 73.9 |
| 5M | 0.0 | 0.0 | 3.618 | 37.3 |
| 7.5M | 0.0 | 0.0 | 3.556 | 35.0 |
| 10M | 0.0 | 0.0 | 3.585 | 36.1 |
