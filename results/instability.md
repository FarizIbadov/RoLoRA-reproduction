# Loss spikes and RoLoRA's A and B updates (Table 1 runs)

Written by `code/make_figures.py` from the JSON logs. A spike is a rise of the training loss of more than 0.2 from one round to the next. "A update / B update" is the median client update norm in RoLoRA's A rounds over the median in its B rounds.

| task | clients | method | loss spikes per seed (seeds 0, 1, 2) | A update / B update per seed |
|:--|--:|:--|:--|:--|
| RTE | 3 | FedAvg-LoRA | 2, 0, 1 | - |
| RTE | 3 | FFA-LoRA | 0, 0, 0 | - |
| RTE | 3 | RoLoRA | 0, 0, 0 | 0.29, 0.31, 0.28 |
| RTE | 20 | FedAvg-LoRA | 0, 0, 0 | - |
| RTE | 20 | FFA-LoRA | 0, 0, 0 | - |
| RTE | 20 | RoLoRA | 0, 0, 0 | 0.28, 0.21, 0.29 |
| RTE | 50 | FedAvg-LoRA | 0, 0, 0 | - |
| RTE | 50 | FFA-LoRA | 0, 0, 0 | - |
| RTE | 50 | RoLoRA | 0, 0, 0 | 0.33, 0.20, 0.42 |
| MRPC | 3 | FedAvg-LoRA | 2, 1, 1 | - |
| MRPC | 3 | FFA-LoRA | 0, 0, 0 | - |
| MRPC | 3 | RoLoRA | 1, 0, 1 | 0.49, 0.37, 0.55 |
| MRPC | 20 | FedAvg-LoRA | 0, 0, 0 | - |
| MRPC | 20 | FFA-LoRA | 0, 0, 0 | - |
| MRPC | 20 | RoLoRA | 0, 0, 0 | 0.27, 0.30, 0.39 |
| MRPC | 50 | FedAvg-LoRA | 0, 0, 0 | - |
| MRPC | 50 | FFA-LoRA | 0, 0, 0 | - |
| MRPC | 50 | RoLoRA | 0, 0, 0 | 0.39, 0.41, 0.47 |
| MNLI | 3 | FedAvg-LoRA | 0, 0, 0 | - |
| MNLI | 3 | FFA-LoRA | 0, 0, 0 | - |
| MNLI | 3 | RoLoRA | 1, 5, 1 | 0.61, 0.55, 0.33 |
| MNLI | 20 | FedAvg-LoRA | 0, 0, 0 | - |
| MNLI | 20 | FFA-LoRA | 0, 0, 0 | - |
| MNLI | 20 | RoLoRA | 0, 0, 0 | 0.26, 0.19, 0.17 |
| MNLI | 50 | FedAvg-LoRA | 0, 0, 0 | - |
| MNLI | 50 | FFA-LoRA | 0, 0, 0 | - |
| MNLI | 50 | RoLoRA | 0, 0, 0 | 0.16, 0.16, 0.17 |
