Fixed Hindi-QA teachability probe (train: chaii-hi, test: 300 XQuAD-hi; identical recipe at every checkpoint)

| Pretraining tokens | EM % | F1 % | answer NLL | answer PPL |
|---|---|---|---|---|
| 0 (random init) | 0.0 | 0.1 | 11.066 | 63937.2 |
| 10M | 0.0 | 0.0 | 3.321 | 27.7 |
| 100M | 2.7 | 6.8 | 1.877 | 6.5 |
| 300M | 2.3 | 5.4 | 2.064 | 7.9 |
