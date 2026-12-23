# AdamW on the clients, and clients in a chain

These runs belong to Sections 4.5 and 5.1 of the report (Tables 5 and 16). [`25_adamw_chain.ipynb`](../../notebooks/25_adamw_chain.ipynb) repeats them. They ran on a Colab A100 in fp16, with the code, data split, seeds and rounds of the runs in Table 3.

**Clients in a chain (tag `leak<N>`).** The code the authors released keeps one model in memory for the server and all clients (`share_local_model: True`), and the server sends only the matrix that was trained last. The matrix that a client trains now is not in the message, so it is still as the client before left it. From round 2 on RoLoRA's clients therefore train one after another. The tag repeats this in our code, with SGD at the rate 0.005 of the authors' configuration. [`authors_code/`](authors_code) shows it in the authors' own program.

**AdamW on the clients (tag `adam`).** This is our change. The clients train in parallel, with AdamW instead of SGD. The rate is 0.0005 for every method and task, the first value we tried. The averages of AdamW restart for every client and round, so the clients keep nothing between rounds, the messages stay the same and the server still averages exactly.

Test accuracy (%) after the last round:

| Setting | Method | SGD, parallel (Table 3) | AdamW, parallel | SGD, chain | Paper |
|:--|:--|--:|--:|--:|--:|
| RTE, 20 clients, 30 rounds | FedAvg-LoRA | 53.67 | 76.90 ± 1.08 | – | 51.87 ± 3.24 |
| RTE, 20 clients, 30 rounds | FFA-LoRA | 51.62 | 78.10 ± 2.35 | – | 57.16 ± 1.46 |
| RTE, 20 clients, 30 rounds | RoLoRA | 51.14 | 78.34 ± 1.57 | 79.30 ± 1.27 | 78.82 ± 1.70 |
| RTE, 50 clients, 12 rounds | FedAvg-LoRA | 49.82 | 70.64 ± 2.56 | 54.15 (seed 0) | 52.23 ± 1.10 |
| RTE, 50 clients, 12 rounds | FFA-LoRA | 50.54 | 64.50 ± 6.89 | 77.38 ± 1.99 | 55.72 ± 1.99 |
| RTE, 50 clients, 12 rounds | RoLoRA | 51.99 | 68.23 ± 1.91 | 77.26 ± 1.08 | 75.57 ± 2.88 |
| MNLI, 50 clients, 30 rounds | FedAvg-LoRA | 48.03 | 83.30 ± 0.88 | – | 52.64 ± 15.07 |
| MNLI, 50 clients, 30 rounds | FFA-LoRA | 34.76 | 75.56 ± 2.28 | – | 69.97 ± 5.57 |
| MNLI, 50 clients, 30 rounds | RoLoRA | 33.62 | 78.52 ± 1.23 | 84.35 (seed 0) | 82.98 ± 3.36 |

When each client joins a round with probability 0.2 (Section 5.2, Table 12 and Figure 6):

| Setting | Method | SGD | AdamW |
|:--|:--|--:|--:|
| RTE, 50 clients, 60 rounds | FedAvg-LoRA | 62.5 ± 13.0 | 76.05 ± 3.62 |
| RTE, 50 clients, 60 rounds | RoLoRA | 53.1 ± 5.1 | 79.42 ± 2.60 |
| MNLI, 50 clients, 150 rounds | FedAvg-LoRA | 84.6 ± 0.4 | 86.37 (seed 0) |
| MNLI, 50 clients, 150 rounds | RoLoRA | 67.7 ± 23.5 | 85.70 ± 0.34 |

Two more settings, MNLI with the non-IID labels of Section 4.3 and MNLI with 20 clients (Table 16):

| Setting | Method | SGD | AdamW | Paper |
|:--|:--|--:|--:|--:|
| MNLI, 10 clients, non-IID labels, 150 rounds | FedAvg-LoRA | 83.59 ± 1.08 | 85.30 (seed 0) | 81.19 ± 0.23 |
| MNLI, 10 clients, non-IID labels, 150 rounds | RoLoRA | 60.73 ± 22.73 (rate 0.02), 78.67 ± 1.92 (rate 0.01) | 83.37 ± 0.97 | 82.60 ± 0.69 |
| MNLI, 20 clients, 75 rounds | FFA-LoRA | 55.17 ± 16.91 | 81.83 (seed 0) | 80.99 ± 1.74 |
| MNLI, 20 clients, 75 rounds | RoLoRA | 64.46 ± 5.64 | 84.40 (seed 0) | 85.28 ± 1.04 |

Which part of AdamW helps? RoLoRA on RTE with 20 clients, where SGD reaches 51.14 and AdamW at the rate 0.0005 78.34 ± 1.57 (Appendix I):

| Clients train with | Test accuracy |
|:--|--:|
| AdamW without momentum (β1 = 0), rate 0.0005 (tag `rms`) | 76.05 ± 2.73 |
| SGD with momentum 0.9, rate 0.01 (tag `sgdm`) | 57.28 ± 5.22 |
| AdamW, rate 0.001 (tag `adam`) | 80.87 (seed 0) |
| AdamW, rate 0.0002 (tag `adam`) | 78.70 (seed 0) |

RoLoRA with AdamW on RTE with 20 clients and half the rounds (seed 0) reaches 52.7% at the rate 0.0001. RoLoRA with AdamW on RTE with 20 clients and half the rounds (seed 0) reaches 63.5% at the rate 0.0002. The chain at the rate 0.01 ends at 47.29 (seed 0) on RTE with 50 clients, so it is less stable at a larger rate. FedAvg-LoRA in a chain reaches 82.31 in round 8 at the rate 0.005 before it falls back, and at the rate 0.002 it ends at 78.34 (seed 0), both on RTE with 50 clients.

We do not know which version of the code gave the numbers in the paper, so the chain is a likely reason for the gap between the paper and our runs, not a proven one. AdamW helps all three methods, not only RoLoRA.
