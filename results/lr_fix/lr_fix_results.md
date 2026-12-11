# Reruns at corrected learning rates

Tesla T4, 15 GB; Python 3.13.16, PyTorch 2.14.1+cu130, transformers 5.24.1

| task | clients | seed | method | earlier run: rate, test | rerun: rate, test | paper | one answer |
|:--|--:|--:|:--|--:|--:|--:|--:|
| MRPC | 50 | 0 | FedAvg-LoRA | 0.02, 71.08 | not rerun | – | 68.4 |
| MRPC | 50 | 0 | FFA-LoRA | 0.002, 68.38 | 0.01, 69.61 | – | 68.4 |
| MRPC | 50 | 0 | RoLoRA | 0.005, 68.38 | 0.02, 69.36 | – | 68.4 |
| MRPC | 20 | 0 | FedAvg-LoRA | 0.02, 72.55 | not rerun | – | 68.4 |
| MRPC | 20 | 0 | FFA-LoRA | 0.002, 68.38 | 0.01, 70.83 | – | 68.4 |
| MRPC | 20 | 0 | RoLoRA | 0.005, 68.38 | 0.02, 71.32 | – | 68.4 |
| MRPC | 3 | 0 | FedAvg-LoRA | 0.02, 85.54 | not rerun | – | 68.4 |
| MRPC | 3 | 0 | FFA-LoRA | 0.002, 71.32 | 0.01, 85.78 | – | 68.4 |
| MRPC | 3 | 0 | RoLoRA | 0.005, 83.58 | 0.02, 87.75 | – | 68.4 |
| RTE | 20 | 0 | FedAvg-LoRA | 0.01, 58.84 | 0.1, 47.29 | 51.87 | 52.7 |
| RTE | 20 | 0 | FedAvg-LoRA | 0.01, 58.84 | 0.05, 47.29 | 51.87 | 52.7 |
| RTE | 20 | 0 | FFA-LoRA | 0.005, 53.07 | 0.1, 54.87 | 57.16 | 52.7 |
| RTE | 20 | 0 | FFA-LoRA | 0.005, 53.07 | 0.05, 55.60 | 57.16 | 52.7 |
| RTE | 20 | 0 | RoLoRA | 0.01, 52.35 | 0.1, 52.71 | 78.82 | 52.7 |
| RTE | 20 | 0 | RoLoRA | 0.01, 52.35 | 0.05, 58.12 | 78.82 | 52.7 |
