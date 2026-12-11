# Results tables of the final runs

Every result as a table, written by the last cell of `colab/RoLoRA_final_colab.ipynb` from the JSON logs. The logs of the runs added for the final report are in [`glue`](glue), next to this file, and the earlier ones in [`../glue`](../glue) and [`../lr_fix/glue`](../lr_fix/glue). Accuracy is in %, and "a ± b" is the mean and sample standard deviation over seeds.

Written on 2026-12-11 at 15:58 from the results in `/content/drive/MyDrive/rolora_results`; this session ran on Tesla T4, 15 GB; Python 3.13.18, PyTorch 2.14.1+cu130, transformers 5.24.1.

**Where each experiment stands** (hours: the sum over its finished runs)

| experiment | runs finished | hours |
|:--|--:|--:|
| `rte_tune` | 24 of 24 | 5.8 |
| `rte_table1` | 27 of 27 | 13.2 |
| `mrpc_tune` | 9 of 9 | 1.4 |
| `mrpc_table1` | 27 of 27 | 8.5 |
| `mnli_tune` | 9 of 9 | 8.4 |
| `mnli_table1` | 9 of 27 | 15.3 |
| `mnli_dirichlet` | 3 of 3 | 5.2 |
| `rte_partial` | 12 of 12 | 5.7 |
| `mnli_partial` | 3 of 12 | 5.1 |
| `dp_try` | 3 of 3 | 2.8 |
| `rte_steps` | 3 of 3 | 5.0 |
| `toy` | 28 of 28 | 1.2 |
| `rank1` | done | - |
| `bench` | 3 of 3 tasks on Tesla T4, 15 GB | - |

**Where the RoBERTa-Large runs ran**

| GPU | precision | attention | padding | cached layers | PyTorch | transformers | tasks |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Tesla T4 | fp16 mixed precision | sdpa | batch | 0-15 | 2.14.1+cu130 | 5.24.0 | MRPC, RTE |
| Tesla T4 | fp16 mixed precision | sdpa | batch | 0-15 | 2.14.1+cu130 | 5.24.1 | MRPC, RTE |
| Tesla T4 | fp16 mixed precision | sdpa | batch | none | 2.14.1+cu130 | 5.24.0 | MNLI |
| Tesla T4 | fp16 mixed precision | sdpa | batch | none | 2.14.1+cu130 | 5.24.1 | MNLI |

**The last check** passed on 2026-12-08 22:12 in 1.3 min on Tesla T4, 15 GB; Python 3.13.16, PyTorch 2.14.1+cu130, transformers 5.24.1. The privacy accountant gave epsilon 14.23 for 60 rounds at 20% participation and noise multiplier 1; LoRA has 65,536 numbers in A and 65,536 in B on RTE; the frozen-layer cache was on (0.36 GB, computed in 5 s; with it the top layer output differs from the full model by a relative 0.001); a paused and resumed run differed from one without a pause by 0.0e+00 in the training loss. The short RTE runs:

| run | kB per client and round | test accuracy (96 examples) | seconds |
|:--|--:|--:|--:|
| `rte_c3_fedavg_lr0.01_rounds2_steps3_evalcap96_s0` | 786.4 | 53.12 | 6 |
| `rte_c3_ffa_lr0.01_rounds2_steps3_evalcap96_s0` | 393.2 | 53.12 | 10 |
| `rte_c3_rolora_lr0.01_rounds2_steps3_evalcap96_s0` | 393.2 | 48.96 | 6 |
| `rte_c3_rolora_lr0.01_mom0.9_slr0.1_prox0.01_rounds2_steps3_evalcap96_s0` | 393.2 | 48.96 | 7 |
| `rte_c3_fedavg_lr0.01_cdp0.5-0.5_rounds2_steps3_evalcap96_s0` | 786.4 | 51.04 | 7 |
| `rte_c3_rolora_lr0.01_rdp1-0.5_rounds2_steps3_evalcap96_s0` | 393.2 | 48.96 | 9 |

**RTE: learning-rate tuning** (20 clients, seed 0, half the rounds; validation accuracy, the mean of the last three evaluations; the chosen rate in bold)

| method | lr 0.0005 | lr 0.001 | lr 0.002 | lr 0.005 | lr 0.01 | lr 0.02 | lr 0.05 | lr 0.1 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| FedAvg-LoRA | 52.21 | 50.20 | 50.87 | 54.62 | **54.89** | 52.34 | 49.13 | 47.39 |
| FFA-LoRA | 51.94 | 51.14 | 51.14 | **55.42** | 54.35 | 53.41 | 50.74 | 54.62 |
| RoLoRA | 50.74 | 51.81 | 50.20 | 54.08 | **55.69** | 54.62 | 48.59 | 52.61 |

**MRPC: learning-rate tuning** (20 clients, seed 0, half the rounds; validation accuracy, the mean of the last three evaluations; the chosen rate in bold)

| method | lr 0.002 | lr 0.005 | lr 0.01 | lr 0.02 |
|:--|--:|--:|--:|--:|
| FedAvg-LoRA | - | 70.30 | 70.30 | **72.66** |
| FFA-LoRA | 70.30 | 70.30 | **70.30** | - |
| RoLoRA | - | 70.30 | 70.30 | **70.30** |

**MNLI: learning-rate tuning** (20 clients, seed 0, half the rounds; validation accuracy, the mean of the last three evaluations; the chosen rate in bold)

| method | lr 0.002 | lr 0.005 | lr 0.01 | lr 0.02 |
|:--|--:|--:|--:|--:|
| FedAvg-LoRA | - | 38.47 | 61.62 | **72.05** |
| FFA-LoRA | 33.62 | 34.53 | **40.00** | - |
| RoLoRA | - | 34.12 | 36.60 | **51.48** |

**RTE: test accuracy after the last round, IID split, every client joins** (the paper's Table 1); always answering the most common label scores 52.7

| clients | method | learning rate | ours | seeds | paper | kB per client and round | minutes per run |
|:--|:--|--:|--:|--:|--:|--:|--:|
| 3 | FedAvg-LoRA | 0.01 | 78.46 ± 0.55 | 3 | 81.46 | 1046.0 | 30 |
| 3 | FFA-LoRA | 0.005 | 71.36 ± 8.31 | 3 | 81.10 | 523.0 | 29 |
| 3 | RoLoRA | 0.01 | 80.75 ± 0.75 | 3 | 82.43 | 523.0 | 29 |
| 20 | FedAvg-LoRA | 0.01 | 53.67 ± 4.90 | 3 | 51.87 | 1031.1 | 29 |
| 20 | FFA-LoRA | 0.005 | 51.62 ± 1.65 | 3 | 57.16 | 515.5 | 29 |
| 20 | RoLoRA | 0.01 | 51.14 ± 1.04 | 3 | 78.82 | 515.5 | 29 |
| 50 | FedAvg-LoRA | 0.01 | 49.82 ± 4.52 | 3 | 52.23 | 1004.9 | 29 |
| 50 | FFA-LoRA | 0.005 | 50.54 ± 3.08 | 3 | 55.72 | 502.4 | 29 |
| 50 | RoLoRA | 0.01 | 51.99 ± 2.25 | 3 | 75.57 | 502.4 | 29 |

**MRPC: test accuracy after the last round, IID split, every client joins** (not in the paper); always answering the most common label scores 68.4

| clients | method | learning rate | ours | seeds | paper | kB per client and round | minutes per run |
|:--|:--|--:|--:|--:|--:|--:|--:|
| 3 | FedAvg-LoRA | 0.02 | 85.05 ± 0.42 | 3 | - | 1046.0 | 19 |
| 3 | FFA-LoRA | 0.01 | 86.03 ± 0.25 | 3 | - | 523.0 | 19 |
| 3 | RoLoRA | 0.02 | 83.01 ± 6.39 | 3 | - | 523.0 | 19 |
| 20 | FedAvg-LoRA | 0.02 | 72.22 ± 0.57 | 3 | - | 1031.1 | 19 |
| 20 | FFA-LoRA | 0.01 | 69.36 ± 1.36 | 3 | - | 515.5 | 19 |
| 20 | RoLoRA | 0.02 | 71.00 ± 0.37 | 3 | - | 515.5 | 19 |
| 50 | FedAvg-LoRA | 0.02 | 70.67 ± 0.37 | 3 | - | 1004.9 | 19 |
| 50 | FFA-LoRA | 0.01 | 68.79 ± 0.71 | 3 | - | 502.4 | 19 |
| 50 | RoLoRA | 0.02 | 68.71 ± 0.57 | 3 | - | 502.4 | 19 |

**MNLI: test accuracy after the last round, IID split, every client joins** (the paper's Table 1)

| clients | method | learning rate | ours | seeds | paper | kB per client and round | minutes per run |
|:--|:--|--:|--:|--:|--:|--:|--:|
| 3 | FedAvg-LoRA | 0.02 | 85.53 | 1 | 86.20 | 1178.5 | 103 |
| 3 | FFA-LoRA | 0.01 | 83.58 | 1 | 84.58 | 589.2 | 102 |
| 3 | RoLoRA | 0.02 | 84.35 | 1 | 85.70 | 589.2 | 102 |
| 20 | FedAvg-LoRA | 0.02 | 82.32 | 1 | 78.55 | 1171.8 | 102 |
| 20 | FFA-LoRA | 0.01 | 70.91 | 1 | 80.99 | 585.9 | 101 |
| 20 | RoLoRA | 0.02 | 70.89 | 1 | 85.28 | 585.9 | 101 |
| 50 | FedAvg-LoRA | 0.02 | 61.80 | 1 | 52.64 | 1160.0 | 102 |
| 50 | FFA-LoRA | 0.01 | 35.60 | 1 | 69.97 | 580.0 | 101 |
| 50 | RoLoRA | 0.02 | 34.67 | 1 | 82.98 | 580.0 | 103 |

**MNLI, Dirichlet(0.5) split over 10 clients: test accuracy after the last round** (the paper's Table 2)

| method | ours | seeds | paper |
|:--|--:|--:|--:|
| FedAvg-LoRA | 83.28 | 1 | 81.19 |
| FFA-LoRA | 77.51 | 1 | 75.60 |
| RoLoRA | 35.45 | 1 | 82.60 |

**RTE: partial participation, 50 clients: test accuracy after the last round** (the rounds are divided by the participation, so the expected client work stays the same; without momentum, the first column is the 50-client run of Table 1)

| method | every client | 50% join | 20% join |
|:--|--:|--:|--:|
| FedAvg-LoRA | 54.51 | 51.26 | 77.26 |
| FFA-LoRA | 50.90 | 52.71 | 57.40 |
| RoLoRA | 52.71 | 55.23 | 49.10 |
| RoLoRA + server momentum | 51.99 | 49.82 | 48.38 |

**MNLI: partial participation, 50 clients: test accuracy after the last round** (the rounds are divided by the participation, so the expected client work stays the same; without momentum, the first column is the 50-client run of Table 1)

| method | every client | 50% join | 20% join |
|:--|--:|--:|--:|
| FedAvg-LoRA | 61.80 | - | - |
| FFA-LoRA | 35.60 | - | - |
| RoLoRA | 34.67 | - | - |
| RoLoRA + server momentum | - | - | - |

**Differential privacy, RoBERTa-Large, 50 clients** (epsilon at delta = 1e-06; the run without privacy sets the clip of the client-level run)

| task | method | privacy | clip | noise multiplier | participation | test accuracy | epsilon | median client update norm |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|
| RTE | RoLoRA | none | - | - | 0.2 | 49.10 | - | 0.0835 |
| RTE | RoLoRA | client-level | 0.084 | 1 | 0.2 | 54.51 | 14.23 | 0.0617 |
| MNLI | RoLoRA | record-level | 1 | 1 | 0.2 | 46.53 | 1.27 | 0.759 |

**RTE, 20 clients: 20 or 70 local steps per round** (test accuracy after the last of 30 rounds, the seeds in `EXTRA_SEEDS`; the runs with 20 steps are the 20-client runs of Table 1)

| method | 20 local steps | 70 local steps | paper |
|:--|--:|--:|--:|
| FedAvg-LoRA | 58.84 | 77.98 | 51.87 |
| FFA-LoRA | 53.07 | 74.01 | 57.16 |
| RoLoRA | 52.35 | 68.95 | 78.82 |

**Speed benchmark on Tesla T4, 15 GB; Python 3.13.16, PyTorch 2.14.1+cu130, transformers 5.24.0** (one local step; each row adds one technique to the row above; speed-up against the first row)

| task | setup | ms per step | speed-up | peak GPU memory (GB) | one evaluation (s) | hours per run |
|:--|:--|--:|--:|--:|--:|--:|
| RTE | fp32, standard attention, padded to 128 | 963 | 1.00× | 3.8 | 11.6 | 3.26 |
| RTE | + mixed precision | 312 | 3.09× | 2.4 | 3.2 | 1.05 |
| RTE | + fused attention (SDPA) | 269 | 3.58× | 2.0 | 2.7 | 0.91 |
| RTE | + dynamic padding (DCP idea) | 274 | 3.51× | 2.0 | 2.8 | 0.93 |
| RTE | + cached frozen layers (PEFT lecture) | 143 | 6.72× | 1.9 | 1.0 | 0.48 |
| MRPC | fp32, standard attention, padded to 128 | 1028 | 1.00× | 3.8 | 18.3 | 3.51 |
| MRPC | + mixed precision | 313 | 3.28× | 2.4 | 4.7 | 1.07 |
| MRPC | + fused attention (SDPA) | 263 | 3.91× | 2.0 | 3.9 | 0.89 |
| MRPC | + dynamic padding (DCP idea) | 172 | 6.00× | 1.8 | 2.3 | 0.58 |
| MRPC | + cached frozen layers (PEFT lecture) | 93 | 11.03× | 1.8 | 0.8 | 0.31 |
| MNLI | fp32, standard attention, padded to 128 | 1075 | 1.00× | 4.2 | 269.2 | 10.16 |
| MNLI | + mixed precision | 323 | 3.32× | 2.8 | 69.9 | 3.01 |
| MNLI | + fused attention (SDPA) | 272 | 3.96× | 2.3 | 57.8 | 2.52 |
| MNLI | + dynamic padding (DCP idea) | 187 | 5.74× | 2.3 | 21.6 | 1.66 |

**Toy model runs** (test accuracy averaged over the last five evaluations; "worst" is the lowest of the last 20 evaluations over the seeds)

**Toy model: dp_p20** (50 clients, participation 0.2, 500 rounds, 990 examples and 75 local steps per client and round; cuda)

| configuration | seed 0 | seed 1 | seed 2 | mean ± std | worst | round reaching 95% of the all-clients accuracy, per seed | epsilon |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `fedavg:0.1` | 77.78 | 82.07 | 79.71 | 79.86 ± 2.15 | 59.7 | 150, 160, 125 | - |
| `ffa:0.1` | 63.67 | 65.16 | 61.24 | 63.36 ± 1.98 | 59.4 | 95, 75, 120 | - |
| `rolora:0.1` | 80.07 | 82.37 | 81.19 | 81.21 ± 1.15 | 61.2 | 120, 180, 120 | - |
| `fedavg:0.1:cdp=0.1/0` | 61.13 | 60.76 | 65.35 | 62.41 ± 2.55 | 50.8 | - | ∞ |
| `ffa:0.1:cdp=0.1/0` | 56.96 | 60.79 | 52.38 | 56.71 ± 4.21 | 51.9 | - | ∞ |
| `rolora:0.1:cdp=0.1/0` | 67.83 | 64.64 | 74.17 | 68.88 ± 4.85 | 55.6 | - | ∞ |
| `fedavg:0.1:cdp=0.1/1` | 50.48 | 49.66 | 48.94 | 49.69 ± 0.77 | 42.0 | - | 45.67 |
| `ffa:0.1:cdp=0.1/1` | 51.10 | 58.01 | 48.47 | 52.52 ± 4.93 | 47.6 | - | 45.67 |
| `rolora:0.1:cdp=0.1/1` | 65.02 | 56.69 | 61.86 | 61.19 ± 4.20 | 47.5 | - | 45.67 |
| `fedavg:0.1:cdp=0.1/2` | 38.37 | 33.12 | 35.80 | 35.76 ± 2.63 | 27.2 | - | 14.84 |
| `ffa:0.1:cdp=0.1/2` | 42.73 | 49.19 | 41.41 | 44.44 ± 4.16 | 38.8 | - | 14.84 |
| `rolora:0.1:cdp=0.1/2` | 53.96 | 44.41 | 44.70 | 47.69 ± 5.43 | 38.4 | - | 14.84 |
| `fedavg:0.1:cdp=0.1/3` | 28.51 | 21.15 | 26.56 | 25.41 ± 3.82 | 20.3 | - | 8.73 |
| `ffa:0.1:cdp=0.1/3` | 38.36 | 42.70 | 29.99 | 37.01 ± 6.46 | 27.0 | - | 8.73 |
| `rolora:0.1:cdp=0.1/3` | 34.75 | 31.96 | 34.73 | 33.81 ± 1.60 | 27.4 | - | 8.73 |
| `fedavg:0.1:cdp=1/0` | 76.03 | 83.17 | 77.65 | 78.95 ± 3.74 | 56.9 | - | ∞ |
| `ffa:0.1:cdp=1/0` | 59.77 | 64.22 | 56.70 | 60.23 ± 3.78 | 54.4 | - | ∞ |
| `rolora:0.1:cdp=1/0` | 83.41 | 85.16 | 79.41 | 82.66 ± 2.95 | 63.6 | - | ∞ |
| `fedavg:0.1:cdp=1/1` | 45.81 | 45.01 | 37.69 | 42.84 ± 4.47 | 33.1 | - | 45.67 |
| `ffa:0.1:cdp=1/1` | 57.40 | 61.33 | 53.17 | 57.30 ± 4.08 | 52.1 | - | 45.67 |
| `rolora:0.1:cdp=1/1` | 44.11 | 50.70 | 45.45 | 46.75 ± 3.48 | 35.9 | - | 45.67 |
| `fedavg:0.1:cdp=1/2` | 39.08 | 33.51 | 35.57 | 36.05 ± 2.82 | 28.3 | - | 14.84 |
| `ffa:0.1:cdp=1/2` | 45.73 | 53.62 | 45.75 | 48.37 ± 4.55 | 43.6 | - | 14.84 |
| `rolora:0.1:cdp=1/2` | 30.80 | 35.00 | 31.08 | 32.29 ± 2.35 | 23.6 | - | 14.84 |
| `fedavg:0.1:cdp=1/3` | 22.26 | 24.99 | 28.64 | 25.30 ± 3.20 | 19.2 | - | 8.73 |
| `ffa:0.1:cdp=1/3` | 40.91 | 46.72 | 37.20 | 41.61 ± 4.80 | 33.1 | - | 8.73 |
| `rolora:0.1:cdp=1/3` | 27.59 | 27.03 | 34.77 | 29.80 ± 4.32 | 23.2 | - | 8.73 |
| `fedavg:0.1:rdp=1/1` | 63.59 | 60.66 | 63.29 | 62.51 ± 1.61 | 39.2 | - | 66.09 |
| `ffa:0.1:rdp=1/1` | 63.64 | 65.13 | 61.26 | 63.34 ± 1.95 | 59.4 | - | 66.09 |
| `rolora:0.1:rdp=1/1` | 85.81 | 85.43 | 87.46 | 86.23 ± 1.08 | 72.2 | - | 66.09 |
| `fedavg:0.1:rdp=1/2` | 61.15 | 59.46 | 61.69 | 60.77 ± 1.17 | 38.0 | - | 19.55 |
| `ffa:0.1:rdp=1/2` | 63.60 | 65.21 | 61.26 | 63.36 ± 1.99 | 59.6 | - | 19.55 |
| `rolora:0.1:rdp=1/2` | 84.59 | 81.60 | 87.05 | 84.42 ± 2.73 | 65.8 | - | 19.55 |
| `fedavg:0.1:rdp=1/3` | 54.95 | 54.82 | 59.16 | 56.31 ± 2.47 | 33.7 | - | 11.33 |
| `ffa:0.1:rdp=1/3` | 63.60 | 65.13 | 61.20 | 63.31 ± 1.98 | 59.8 | - | 11.33 |
| `rolora:0.1:rdp=1/3` | 85.14 | 84.91 | 85.32 | 85.12 ± 0.21 | 72.4 | - | 11.33 |

**Toy model: fig2_c10** (10 clients, participation 1, 100 rounds, 4953 examples and 385 local steps per client and round; cuda)

| configuration | seed 0 | seed 1 | seed 2 | mean ± std | worst |
|:--|--:|--:|--:|--:|--:|
| `fedavg:0.0005` | 78.74 | 79.09 | 81.65 | 79.83 ± 1.59 | 77.7 |
| `ffa:0.1` | 63.84 | 64.83 | 61.26 | 63.31 ± 1.84 | 61.0 |
| `rolora:0.05` | 87.73 | 86.85 | 87.33 | 87.31 ± 0.44 | 85.9 |
| `fedavg:0.0002` | 74.32 | 73.15 | 68.28 | 71.92 ± 3.20 | 61.3 |
| `fedavg:0.0001` | 47.18 | 53.64 | 43.12 | 47.98 ± 5.31 | 39.2 |
| `ffa:0.2` | 64.58 | 65.63 | 61.47 | 63.89 ± 2.16 | 61.1 |

**Toy model: fig2_c5** (5 clients, participation 1, 100 rounds, 10274 examples and 800 local steps per client and round; cuda)

| configuration | seed 0 | seed 1 | seed 2 | mean ± std | worst |
|:--|--:|--:|--:|--:|--:|
| `fedavg:0.0005` | 86.02 | 84.40 | 86.38 | 85.60 ± 1.05 | 83.4 |
| `ffa:0.1` | 65.30 | 66.45 | 62.33 | 64.69 ± 2.12 | 62.1 |
| `rolora:0.005` | 88.81 | 88.53 | 88.88 | 88.74 ± 0.18 | 87.9 |
| `fedavg:0.0002` | 82.90 | 81.87 | 83.15 | 82.64 ± 0.68 | 80.2 |
| `fedavg:0.0001` | 72.39 | 71.82 | 68.95 | 71.05 ± 1.84 | 63.3 |
| `ffa:0.2` | 65.33 | 67.16 | 62.05 | 64.85 ± 2.59 | 61.8 |

**Toy model: high_c10** (10 clients, participation 1, 100 rounds, 4953 examples and 385 local steps per client and round; cuda)

| configuration | seed 1 | seed 2 | mean ± std | worst |
|:--|--:|--:|--:|--:|
| `fedavg:0.5` | 84.24 | 84.55 | 84.39 ± 0.22 | 78.6 |
| `rolora:0.5` | 88.38 | 83.34 | 85.86 ± 3.57 | 75.5 |

**Toy model: high_c5** (5 clients, participation 1, 100 rounds, 10274 examples and 800 local steps per client and round; cuda)

| configuration | seed 1 | seed 2 | mean ± std | worst |
|:--|--:|--:|--:|--:|
| `fedavg:0.5` | 89.16 | 88.63 | 88.89 ± 0.37 | 75.9 |
| `rolora:0.5` | 84.03 | 84.90 | 84.46 ± 0.62 | 69.2 |

**Toy model: pp_p100** (50 clients, participation 1, 100 rounds, 990 examples and 75 local steps per client and round; cuda)

| configuration | seed 0 | seed 1 | seed 2 | mean ± std | worst |
|:--|--:|--:|--:|--:|--:|
| `fedavg:0.1` | 81.75 | 81.52 | 83.52 | 82.27 ± 1.09 | 80.1 |
| `ffa:0.1` | 60.82 | 58.88 | 57.91 | 59.20 ± 1.48 | 57.4 |
| `rolora:0.1` | 87.71 | 87.13 | 88.02 | 87.62 ± 0.45 | 86.2 |
| `rolora_block2:0.1` | 87.94 | 87.25 | 88.05 | 87.75 ± 0.43 | 86.5 |
| `rolora:0.1:mom=0.9:slr=0.1` | 86.98 | 86.02 | 86.48 | 86.49 ± 0.48 | 83.8 |
| `fedavg:0.1:mom=0.9:slr=0.1` | 82.65 | 82.40 | 83.78 | 82.94 ± 0.74 | 80.7 |
| `rolora:0.1:prox=0.1` | 86.24 | 85.35 | 86.68 | 86.09 ± 0.68 | 83.5 |
| `fedavg:0.1:prox=0.1` | 77.06 | 75.58 | 78.11 | 76.92 ± 1.27 | 74.2 |
| `fedavg:0.5` | 87.16 | 86.89 | 87.87 | 87.31 ± 0.51 | 84.9 |
| `rolora:0.5` | 86.92 | 85.56 | 82.03 | 84.84 ± 2.53 | 75.2 |

**Toy model: pp_p20** (50 clients, participation 0.2, 500 rounds, 990 examples and 75 local steps per client and round; cuda)

| configuration | seed 0 | seed 1 | seed 2 | mean ± std | worst | round reaching 95% of the all-clients accuracy, per seed |
|:--|--:|--:|--:|--:|--:|--:|
| `fedavg:0.1` | 77.78 | 82.07 | 79.71 | 79.86 ± 2.15 | 59.7 | 150, 160, 125 |
| `ffa:0.1` | 63.67 | 65.16 | 61.24 | 63.36 ± 1.98 | 59.4 | 95, 75, 120 |
| `rolora:0.1` | 80.07 | 82.38 | 81.18 | 81.21 ± 1.15 | 61.2 | 120, 180, 120 |
| `rolora_block2:0.1` | 79.02 | 80.81 | 81.86 | 80.56 ± 1.44 | 61.6 | 125, 200, 120 |
| `rolora:0.1:mom=0.9:slr=0.1` | 86.17 | 83.73 | 86.13 | 85.34 ± 1.40 | 67.2 | 100, 175, 120 |
| `fedavg:0.1:mom=0.9:slr=0.1` | 86.06 | 86.75 | 85.19 | 86.00 ± 0.78 | 76.9 | 105, 180, 165 |
| `rolora:0.1:prox=0.1` | 82.63 | 83.36 | 83.34 | 83.11 ± 0.41 | 65.2 | 120, 170, 150 |
| `fedavg:0.1:prox=0.1` | 72.67 | 75.92 | 74.15 | 74.25 ± 1.63 | 54.3 | 215, 255, 175 |
| `fedavg:0.5` | 85.37 | 90.21 | 89.49 | 88.36 ± 2.61 | 62.7 | 65, 55, 80 |
| `rolora:0.5` | 82.86 | 84.57 | 73.77 | 80.40 ± 5.80 | 65.4 | 90, 80, 45 |

**Toy model: pp_p50** (50 clients, participation 0.5, 200 rounds, 990 examples and 75 local steps per client and round; cuda)

| configuration | seed 0 | seed 1 | seed 2 | mean ± std | worst | round reaching 95% of the all-clients accuracy, per seed |
|:--|--:|--:|--:|--:|--:|--:|
| `fedavg:0.1` | 78.79 | 73.91 | 82.87 | 78.52 ± 4.48 | 60.3 | 132, 114, 96 |
| `ffa:0.1` | 61.88 | 62.49 | 59.56 | 61.31 ± 1.55 | 58.4 | 38, 64, 58 |
| `rolora:0.1` | 85.85 | 87.26 | 88.33 | 87.15 ± 1.24 | 78.1 | 60, 62, 60 |
| `rolora_block2:0.1` | 87.46 | 86.45 | 88.48 | 87.46 ± 1.02 | 67.7 | 56, 96, 56 |
| `rolora:0.1:mom=0.9:slr=0.1` | 87.73 | 86.81 | 87.99 | 87.51 ± 0.62 | 84.8 | 64, 88, 98 |
| `fedavg:0.1:mom=0.9:slr=0.1` | 84.22 | 84.83 | 84.81 | 84.62 ± 0.35 | 81.5 | 76, 90, 70 |
| `rolora:0.1:prox=0.1` | 84.72 | 86.50 | 87.42 | 86.21 ± 1.37 | 82.4 | 70, 62, 68 |
| `fedavg:0.1:prox=0.1` | 75.37 | 74.63 | 78.76 | 76.25 ± 2.20 | 58.7 | 100, 112, 132 |
| `fedavg:0.5` | 88.14 | 87.48 | 89.28 | 88.30 ± 0.91 | 75.8 | 52, 40, 46 |
| `rolora:0.5` | 87.10 | 88.93 | 88.11 | 88.04 ± 0.92 | 76.4 | 54, 42, 34 |

**Toy model: sweep_c10** (10 clients, participation 1, 100 rounds, 4953 examples and 385 local steps per client and round; cuda)

| configuration | seed 0 | mean ± std | worst |
|:--|--:|--:|--:|
| `fedavg:0.0005` | 78.74 | 78.74 | 77.7 |
| `fedavg:0.001` | 77.35 | 77.35 | 76.5 |
| `fedavg:0.002` | 75.36 | 75.36 | 74.2 |
| `fedavg:0.005` | 73.52 | 73.52 | 72.4 |
| `fedavg:0.01` | 72.62 | 72.62 | 71.3 |
| `fedavg:0.02` | 72.06 | 72.06 | 70.4 |
| `fedavg:0.05` | 77.34 | 77.34 | 75.1 |
| `fedavg:0.1` | 72.93 | 72.93 | 69.5 |
| `ffa:0.0005` | 14.80 | 14.80 | 13.1 |
| `ffa:0.001` | 25.27 | 25.27 | 21.9 |
| `ffa:0.002` | 39.39 | 39.39 | 35.6 |
| `ffa:0.005` | 53.15 | 53.15 | 51.2 |
| `ffa:0.01` | 58.07 | 58.07 | 57.2 |
| `ffa:0.02` | 60.85 | 60.85 | 60.3 |
| `ffa:0.05` | 62.94 | 62.94 | 62.4 |
| `ffa:0.1` | 63.84 | 63.84 | 63.5 |
| `rolora:0.0005` | 72.63 | 72.63 | 65.9 |
| `rolora:0.001` | 81.09 | 81.09 | 79.4 |
| `rolora:0.002` | 82.98 | 82.98 | 81.5 |
| `rolora:0.005` | 85.20 | 85.20 | 83.6 |
| `rolora:0.01` | 86.05 | 86.05 | 84.8 |
| `rolora:0.02` | 86.51 | 86.51 | 85.3 |
| `rolora:0.05` | 87.73 | 87.73 | 86.7 |
| `rolora:0.1` | 83.48 | 83.48 | 73.7 |

**Toy model: sweep_c10_high** (10 clients, participation 1, 100 rounds, 4953 examples and 385 local steps per client and round; cuda)

| configuration | seed 0 | mean ± std | worst |
|:--|--:|--:|--:|
| `fedavg:0.2` | 75.01 | 75.01 | 70.6 |
| `fedavg:0.5` | 87.90 | 87.90 | 67.4 |
| `rolora:0.2` | 76.96 | 76.96 | 70.4 |
| `rolora:0.5` | 87.07 | 87.07 | 80.3 |
| `ffa:0.5` | 64.03 | 64.03 | 63.9 |

**Toy model: sweep_c50** (50 clients, participation 1, 100 rounds, 990 examples and 75 local steps per client and round; cuda)

| configuration | seed 0 | mean ± std | worst |
|:--|--:|--:|--:|
| `fedavg:0.0005` | 46.61 | 46.61 | 42.3 |
| `fedavg:0.001` | 73.60 | 73.60 | 66.8 |
| `fedavg:0.002` | 79.00 | 79.00 | 77.9 |
| `fedavg:0.005` | 77.58 | 77.58 | 76.7 |
| `fedavg:0.01` | 75.58 | 75.58 | 74.5 |
| `fedavg:0.02` | 74.92 | 74.92 | 73.7 |
| `fedavg:0.05` | 78.44 | 78.44 | 76.6 |
| `fedavg:0.1` | 81.75 | 81.75 | 80.5 |
| `ffa:0.0005` | 8.24 | 8.24 | 8.1 |
| `ffa:0.001` | 9.40 | 9.40 | 8.9 |
| `ffa:0.002` | 12.57 | 12.57 | 11.4 |
| `ffa:0.005` | 24.84 | 24.84 | 21.3 |
| `ffa:0.01` | 39.10 | 39.10 | 35.2 |
| `ffa:0.02` | 50.81 | 50.81 | 48.3 |
| `ffa:0.05` | 57.98 | 57.98 | 57.2 |
| `ffa:0.1` | 60.82 | 60.82 | 60.4 |
| `rolora:0.0005` | 36.41 | 36.41 | 33.9 |
| `rolora:0.001` | 45.91 | 45.91 | 41.6 |
| `rolora:0.002` | 64.26 | 64.26 | 58.8 |
| `rolora:0.005` | 81.00 | 81.00 | 79.3 |
| `rolora:0.01` | 83.07 | 83.07 | 81.5 |
| `rolora:0.02` | 84.83 | 84.83 | 83.2 |
| `rolora:0.05` | 86.79 | 86.79 | 85.6 |
| `rolora:0.1` | 87.71 | 87.71 | 87.0 |

**Toy model: sweep_c50_high** (50 clients, participation 1, 100 rounds, 990 examples and 75 local steps per client and round; cuda)

| configuration | seed 0 | mean ± std | worst |
|:--|--:|--:|--:|
| `fedavg:0.2` | 78.62 | 78.62 | 76.2 |
| `ffa:0.2` | 62.37 | 62.37 | 61.9 |
| `rolora:0.2` | 80.58 | 80.58 | 76.0 |
| `fedavg:0.5` | 87.16 | 87.16 | 85.4 |
| `ffa:0.5` | 63.90 | 63.90 | 63.5 |
| `rolora:0.5` | 86.92 | 86.92 | 79.2 |

**Toy model: sweep_c5** (5 clients, participation 1, 100 rounds, 10274 examples and 800 local steps per client and round; cuda)

| configuration | seed 0 | mean ± std | worst |
|:--|--:|--:|--:|
| `fedavg:0.0005` | 86.02 | 86.02 | 85.3 |
| `fedavg:0.001` | 86.26 | 86.26 | 85.6 |
| `fedavg:0.002` | 85.20 | 85.20 | 84.8 |
| `fedavg:0.005` | 84.49 | 84.49 | 83.8 |
| `fedavg:0.01` | 83.52 | 83.52 | 83.0 |
| `fedavg:0.02` | 82.31 | 82.31 | 81.9 |
| `fedavg:0.05` | 81.62 | 81.62 | 80.9 |
| `fedavg:0.1` | 81.87 | 81.87 | 81.2 |
| `ffa:0.0005` | 26.88 | 26.88 | 23.5 |
| `ffa:0.001` | 40.15 | 40.15 | 36.1 |
| `ffa:0.002` | 49.95 | 49.95 | 47.9 |
| `ffa:0.005` | 58.22 | 58.22 | 57.0 |
| `ffa:0.01` | 60.69 | 60.69 | 60.0 |
| `ffa:0.02` | 62.41 | 62.41 | 62.0 |
| `ffa:0.05` | 64.58 | 64.58 | 64.1 |
| `ffa:0.1` | 65.30 | 65.30 | 65.0 |
| `rolora:0.0005` | 83.97 | 83.97 | 82.3 |
| `rolora:0.001` | 86.82 | 86.82 | 85.7 |
| `rolora:0.002` | 88.02 | 88.02 | 87.4 |
| `rolora:0.005` | 88.81 | 88.81 | 88.3 |
| `rolora:0.01` | 88.91 | 88.91 | 88.4 |
| `rolora:0.02` | 88.59 | 88.59 | 88.1 |
| `rolora:0.05` | 85.53 | 85.53 | 84.8 |
| `rolora:0.1` | 82.43 | 82.43 | 80.2 |

**Toy model: sweep_c5_high** (5 clients, participation 1, 100 rounds, 10274 examples and 800 local steps per client and round; cuda)

| configuration | seed 0 | mean ± std | worst |
|:--|--:|--:|--:|
| `fedavg:0.2` | 85.38 | 85.38 | 83.9 |
| `fedavg:0.5` | 89.43 | 89.43 | 86.6 |
| `rolora:0.2` | 77.06 | 77.06 | 64.6 |
| `rolora:0.5` | 81.56 | 81.56 | 59.4 |
| `ffa:0.5` | 65.08 | 65.08 | 64.8 |

**Rank-1 model, Algorithm 2 with partial participation** (simulation: 50 clients; a in R^64; heads b_i* in R^10, whose mean has length 1 and whose client variance is gamma^2; step size 0.1; 300 iterations; 20 repetitions; a random group of k clients does the b-step and another the a-step; excess loss: the global loss above its minimum gamma^2, mean over the last 100 iterations)

| gamma | group size k | largest relative error of the angle formula | iterations until sin(angle) < 1e-6 (median) | shrink factor per iteration near the end | full participation: 1 - 2 eta ‖mean head‖² | iterations where the angle grew (%) | excess loss, RoLoRA | gamma^2 (N-k) / (k (N-1)) | excess loss, FFA-LoRA (a frozen) | FFA-LoRA formula |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 50 of 50 | 2.1e-11 | 76 | 0.8000 | 0.8000 | 0.0 | -0.0000 | 0.0000 | 0.9816 | 0.9816 |
| 1 | 25 of 50 | 2.9e-11 | 75 | 0.7990 | 0.8000 | 0.0 | 0.0204 | 0.0204 | 0.9766 | 0.9767 |
| 1 | 10 of 50 | 2.5e-11 | 77 | 0.7960 | 0.8000 | 0.0 | 0.0820 | 0.0816 | 0.9912 | 0.9912 |
| 1 | 5 of 50 | 3.4e-11 | 74 | 0.7900 | 0.8000 | 0.0 | 0.1819 | 0.1837 | 0.9873 | 0.9874 |
| 3 | 50 of 50 | 2.4e-11 | 75 | 0.8000 | 0.8000 | 0.0 | -0.0000 | 0.0000 | 0.9867 | 0.9867 |
| 3 | 25 of 50 | 2.9e-11 | 72 | 0.7906 | 0.8000 | 0.0 | 0.1839 | 0.1837 | 0.9853 | 0.9853 |
| 3 | 10 of 50 | 4.0e-11 | 64 | 0.7590 | 0.8000 | 0.9 | 0.7370 | 0.7347 | 0.9963 | 0.9962 |
| 3 | 5 of 50 | 2.8e-10 | 47 | 0.6565 | 0.8000 | 9.8 | 1.6841 | 1.6531 | 1.0136 | 1.0139 |
