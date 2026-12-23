# The authors' released program

The authors published their code as the supplementary file of the paper on [OpenReview](https://openreview.net/). It is built on FederatedScope-LLM. We do not copy it here. These two scripts run it.

## Where does every client start? (`check_chain.py`)

The script runs the program on a CPU with a very small RoBERTa and 4 clients. It prints a checksum of all *A* and of all *B* matrices when a client starts and when it ends its training.

* [`checksums_released.txt`](checksums_released.txt), the program as released: in round 1 all clients start from the same matrices. From round 2 on, client 2 starts with the matrix that client 1 ended with, client 3 with the one of client 2, and so on.
* [`checksums_parallel.txt`](checksums_parallel.txt), with `federate.share_local_model False`: all clients start from the same matrices in every round.
* [`checksums_fedavg.txt`](checksums_fedavg.txt), FedAvg-LoRA: all clients start from the same matrices in every round, because both matrices are in the message.

## The program with its own configuration (`run_qnli.py`)

QNLI, 50 clients, 20 local steps, SGD at 0.005, LoRA with rank 8 in all 24 layers, fp32, one seed (the program's own). We run it as released, and once more with `share_local_model` turned off, so that the clients train in parallel. The accuracy is the average over the 50 clients' parts of the QNLI validation set (5,463 questions).

| After round | As released (chain) | Parallel clients |
|--:|--:|--:|
| 5 | 80.12 | 48.42 |
| 10 | 87.79 | 48.62 |
| 15 | – | 50.74 |
| 20 | – | 52.83 |
| 25 | – | 54.91 |
| 30 | – | 55.10 |

Always giving the most common answer scores 50.5%. The paper reports 90.00% for RoLoRA with 50 clients on QNLI.

The run as released ended after round 10, because the GPU, which it shared with our other runs, was out of memory. [`qnli_chain_log.txt`](qnli_chain_log.txt) holds its evaluation lines, and [`qnli_parallel_log.txt`](qnli_parallel_log.txt) those of the run with parallel clients, which finished.

## What the runs need

* The authors' code in one folder. Its Python files are the public [FederatedScope](https://github.com/alibaba/FederatedScope), branch `llm`, commit `7f086944c57f85c7594bde44d4f6b981f0de6845`, plus the authors' changes.
* `sst2/qnli.json` in that folder. The authors' `sst2/qnli2json.py` writes it: first the QNLI training set, then the validation set.
* Python 3.10 with torch 2.0.1 (CUDA 11.8), transformers 4.29.2, peft 0.3.0, accelerate 0.20.3, numpy 1.23.5, pandas 2.0.3, scikit-learn 1.7.2, protobuf 3.20.3, yacs 0.1.8, fvcore 0.1.5, iopath 0.1.10, pympler 1.1, tensorboardX 2.6.2.2, sentencepiece 0.2.3 and setuptools 69.5.1.
