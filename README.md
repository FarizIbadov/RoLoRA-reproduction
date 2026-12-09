# RoLoRA reproduction

Fariz Ibadov and Egemen Ayraç · Scalable Learning Systems course project

We reproduce and extend **RoLoRA** ([Chen et al., NeurIPS 2025](https://arxiv.org/abs/2502.01755)), a method for federated fine-tuning with LoRA. When clients train LoRA adapters, the server averages the two adapter matrices *A* and *B* separately, and the product of the averages is not the average of the products. RoLoRA avoids this error by training one matrix per round while the other stays frozen.

We test the paper's main claim: RoLoRA stays accurate as the number of clients grows, while FedAvg-LoRA and FFA-LoRA get worse. We use the paper's MNIST toy model and RoBERTa-Large on RTE and MNLI, plus MRPC, a dataset the paper does not use. Then we extend the method to clients that skip rounds (partial participation, with server momentum), to differential privacy, and to a faster training setup for one GPU.

## Results so far

RoBERTa-Large results are for seed 0 and may change as more seeds finish.

- **MNIST toy model (3 seeds):** the paper's ranking holds. With 5 and 10 clients, RoLoRA reaches 88.7% and 87.3%, FedAvg-LoRA 85.6% and 79.8%, and FFA-LoRA 64.7% and 63.3%. RoLoRA's messages are exactly half the size of FedAvg-LoRA's. With a learning rate above the paper's grid, FedAvg-LoRA catches up.
- **RTE, 3 clients:** all three methods come within 1.3 to 3.5 points of the paper, and RoLoRA is the best (80.5%).
- **RTE, 20 and 50 clients:** not reproduced. Within the paper's number of rounds, no method gets above 58.8%; always giving the majority answer scores 52.7%. The paper reports 78.8% and 75.6% for RoLoRA. MRPC behaves the same way. Our logs point to too few rounds (30 and 12) as the cause, not aggregation error, which is only 0.7% to 2.8% of the update.
- **MNLI, 3 clients:** all three methods come within 0.7 to 1.4 points of the paper, in the paper's order: FedAvg-LoRA 85.5%, RoLoRA 84.4%, FFA-LoRA 83.6%.
- **MNLI, 20 and 50 clients:** not reproduced, as on RTE. RoLoRA reaches 70.9% with 20 clients and stays near chance (34.7%) with 50; the paper reports 85.3% and 83.0%. With 20 clients it is still improving when the rounds run out. FedAvg-LoRA reaches 82.3% and 61.8%, above the paper's 78.6% and 52.6%.
- **Partial participation (toy model, 50 clients, 20% of them each round, 3 seeds):** RoLoRA drops from 87.6% to 81.2%. Server momentum recovers most of it (85.3%), but it helps FedAvg-LoRA just as much (86.0% instead of 79.9%).
- **Privacy (toy model, same setting, 3 seeds):** with record-level privacy (DP-SGD, clip 1), RoLoRA keeps 84.4% to 86.2% for ε from 66 down to 11 (81.2% without privacy), while FedAvg-LoRA falls to 56.3% to 62.5%. Client-level privacy costs much more: at ε = 8.7 no method stays above 42%.
- **Rank-1 model (simulation of the paper's Algorithm 2, 50 clients):** when only some clients join each step, RoLoRA still finds the right direction, and its loss above the minimum matches γ²(N−k)/(k(N−1)) to within 2%. FFA-LoRA, whose *A* stays at its random start, stays about 1 above the minimum.
- **Speed:** mixed precision, fused attention, dynamic padding and caching the frozen lower layers make a RoBERTa-Large training step 5.7 to 11 times faster on a Colab T4. An RTE run takes 29 minutes instead of about 3.3 hours.

![Test accuracy after the last round on RTE, MRPC and MNLI with 3, 20 and 50 clients; the diamonds are the paper's numbers](figures/glue_accuracy.png)

Every result as a table: [`results/README.md`](results/README.md). Not run yet: seeds 1 and 2, the Dirichlet split, and partial participation and privacy on RoBERTa-Large.

## What is where

| Folder | Contents |
|:--|:--|
| `colab/` | `RoLoRA_colab.ipynb`, one notebook for every experiment: the toy model, RTE, MRPC, MNLI, the benchmark and the extensions. `make_notebook.py` builds it from `rolora_colab.py`. |
| `code/` | The MNIST toy model (`toy_mnist.py`), a queue that runs one experiment after another (`run_queue.py`) and the toy-model figures (`make_figures.py`) |
| `queues/` | The toy-model runs, one command per line |
| `tests/` | Unit tests for the toy model |
| `results/` | One JSON log per run, and every result as a table in `README.md`. `glue/` holds the RoBERTa-Large runs (on a Colab T4); a name gives the task, the number of clients, the method, the learning rate and the seed, and `frac0.5` marks the shorter learning-rate tuning runs. `toy_colab/` holds the 28 toy-model runs of the notebook (on a Colab T4). `toy/` holds the first 15 on a laptop (Apple M1 Pro); they agree with Colab to within 0.01 points, except at learning rates of 0.1 and above, where training is unstable (up to 3.5 points). `rank1.json` holds the rank-1 simulation, `check/summary.json` the notebook's last self-test, and `bench_Tesla_T4.json` the time per training step with each speed-up. |
| `figures/` | The notebook's figures (accuracy and training curves on GLUE, learning-rate tuning, partial participation, privacy, the rank-1 simulation and the speed-ups), and two toy-model figures from `make_figures.py` (`toy_fig2_curves`, `toy_lr_sensitivity`) |

## How to run

**RoBERTa-Large and all other experiments (Google Colab)**

1. Open `colab/RoLoRA_colab.ipynb` in Colab (*File > Open notebook > GitHub*, or upload it).
2. Choose *Runtime > Change runtime type > T4 GPU*.
3. Set `RUN` in the first code cell. Start with `RUN = ['check']`, which tests every part in about 3 minutes. The Settings cell lists every entry and its time on a T4.
4. Choose *Runtime > Run all* and allow access to Google Drive.

The notebook downloads GLUE and MNIST itself. It saves results and checkpoints to `MyDrive/rolora_results`. If Colab stops, choose *Run all* again with the same `RUN`: finished runs are skipped, and the run in progress continues from its last checkpoint, at most 2 minutes back. The notebook also runs on other NVIDIA GPUs.

After changing `colab/rolora_colab.py`, rebuild the notebook with `python colab/make_notebook.py`.

**MNIST toy model on your own machine**

Put the four MNIST files (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`, for example from <https://ossci-datasets.s3.amazonaws.com/mnist/>) in `data/mnist/`. Then run:

```
pip install -r requirements.txt
cd code
python run_queue.py ../queues/toy_fig2.txt --minutes 60   # Figure 2: 3 seeds with 5 and 10 clients
python make_figures.py                                    # writes figures/ and results/summary.json
```

`run_queue.py` skips finished runs and resumes a paused one, so run it again to continue. `python toy_mnist.py --help` lists the options: methods, learning rates, partial participation, server momentum, FedProx and privacy.

**Tests:** `python -m pytest tests`

## Reference

S. Chen, Y. Guo, Y. Ju, H. Dalal, Z. Zhu and A. Khisti. Robust Federated Finetuning of LLMs via Alternating Optimization of LoRA. NeurIPS 2025. [arXiv:2502.01755](https://arxiv.org/abs/2502.01755).
