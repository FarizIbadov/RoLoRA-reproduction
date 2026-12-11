# RoLoRA reproduction

Fariz Ibadov and Egemen Ayraç · Scalable Learning Systems course project, Sabancı University

We reproduce and extend **RoLoRA** ([Chen et al., NeurIPS 2025](https://arxiv.org/abs/2502.01755)), a method for federated fine-tuning with LoRA. When clients train LoRA adapters, the server averages the two adapter matrices *A* and *B* separately, and the product of the averages is not the average of the products. RoLoRA avoids this error by training one matrix per round while the other stays frozen.

We test the paper's main claim that RoLoRA stays accurate as the number of clients grows, while FedAvg-LoRA and FFA-LoRA get worse. We use the paper's MNIST toy model and RoBERTa-Large on RTE and MNLI, plus MRPC, a dataset the paper does not use. Then we extend the method to clients that skip rounds (partial participation, with server momentum and FedProx), to differential privacy, to the paper's rank-1 convergence analysis, and to a faster training setup for one GPU.

## Results

Every number below is computed from the JSON logs in [`results/`](results). The toy model uses three seeds, RTE and MRPC on RoBERTa-Large use seeds 0, 1 and 2, and MNLI and the tests that change one setting use seed 0 so far.

- **MNIST toy model, three seeds.** The paper's ranking holds. With 5 and 10 clients RoLoRA reaches 88.7% and 87.3%, FedAvg-LoRA 85.6% and 79.8%, and FFA-LoRA 64.7% and 63.3%. RoLoRA's messages are exactly half the size of FedAvg-LoRA's (589.8 kB against 1,179.6 kB per client and round on MNLI with 50 clients). At the learning rate 0.5, above the paper's grid, FedAvg-LoRA comes close to RoLoRA (89.1% against 88.7% with 5 clients).
- **RoBERTa-Large, 3 clients.** We reproduce the paper by our criterion (the same ranking, and RoLoRA within 3 points or one reported standard deviation). On RTE RoLoRA is the best method (80.8% against the paper's 82.4%). On MNLI all three methods are 0.7 to 1.4 points below the paper and in its order. On MRPC, our new dataset, FFA-LoRA is the best on average (86.0%), and RoLoRA reaches 87.7% and 85.5% with two seeds, while the third drops to 75.7% in its last five rounds.
- **RoBERTa-Large, 20 and 50 clients.** Not reproduced. On MNLI FedAvg-LoRA, the weakest method in the paper, is the best in our runs (82.3% and 61.8%, against 78.6% and 52.6% in the paper), while RoLoRA reaches only 70.9% and 34.7% (85.3% and 83.0% in the paper). On RTE and MRPC every method ends on average within 4 points of always giving the most common answer (52.7% on RTE, 68.4% on MRPC), while the paper's RoLoRA reaches 78.8% and 75.6% on RTE. The aggregation error that the paper blames for FedAvg-LoRA's decline is small at our tuned rates, a median of 0.7% to 3.8% of the update. Every run starts on a plateau at the level of always giving the most common answer, and our settings give too few rounds to leave it, above all to the methods that train one matrix per round. The paper's RoLoRA learns within the same rounds, so some setting must still differ from ours.
- **One setting changed at a time, seed 0.** With 70 local steps per round instead of 20, every method learns RTE with 20 clients, but in the reverse of the paper's order (FedAvg-LoRA 78.0%, FFA-LoRA 74.0%, RoLoRA 69.0%). With 50 clients and 20% participation, which gives 60 rounds instead of 12, FedAvg-LoRA reaches 77.3% on RTE, while FFA-LoRA ends at 57.4% and RoLoRA at 49.1%. Larger learning rates (0.05 and 0.1 on RTE with 20 clients) did not close the gap.
- **Non-IID MNLI, seed 0.** With the labels split over 10 clients by Dirichlet(0.5), as in the paper's Table 2, FedAvg-LoRA reaches 83.3% and FFA-LoRA 77.5%, 2.1 and 1.9 points above the paper. RoLoRA learns until round 90 (72.8%), then its update grows to about five times the usual size and it falls back to always giving the most common answer (35.45% at the end, against 82.6% in the paper).
- **Partial participation, toy model, 50 clients, three seeds.** When each client joins a round with probability 0.2, RoLoRA drops from 87.6% to 81.2% but stays ahead of FedAvg-LoRA (79.9%) and FFA-LoRA (63.4%). Server momentum recovers about two thirds of the loss (85.3%), but it helps FedAvg-LoRA even more (86.0%), and FedProx helps RoLoRA a little (83.1%). On RoBERTa-Large (RTE, 50 clients, seed 0) RoLoRA does not leave the plateau at 50% or 20% participation, with or without momentum.
- **Privacy, toy model, 50 clients, 20% participation, three seeds.** With record-level privacy (DP-SGD) RoLoRA keeps 84.4% to 86.2% for ε from 66.1 down to 11.3, while FedAvg-LoRA falls from 79.9% to between 56.3% and 62.5%. Client-level privacy (DP-FedAvg) costs every method far more, and at ε = 8.7 every method is below 42%. On RoBERTa-Large (MNLI, 50 clients, 20% participation) RoLoRA with record-level privacy reaches 46.5% at ε = 1.27.
- **Rank-1 model, a simulation of the paper's Algorithm 2 with 50 clients.** When only some clients join each step, RoLoRA still finds the shared direction, and its loss above the minimum matches γ²(N−k)/(k(N−1)) to within 2%. FFA-LoRA, whose *a* stays at its random start, stays about 1 above the minimum.
- **Speed.** Mixed precision, fused attention, dynamic padding and caching the frozen lower layers make a RoBERTa-Large training step 5.7 to 11 times faster on a Colab T4. An RTE run takes 29 minutes instead of an estimated 3.3 hours, and the 27 seed-0 runs of the paper's Table 1 setting took 22 T4-hours instead of an estimated 152.

![Test accuracy after the last round on RTE, MRPC and MNLI with 3, 20 and 50 clients, and on MNLI with a Dirichlet(0.5) split over 10 clients. The bars on RTE and MRPC are means over three seeds with one standard deviation, and the diamonds are the paper's numbers.](figures/notebook/glue_accuracy.png)

Every result as a table is in [`results/final/final_results.md`](results/final/final_results.md), and the earlier tables in [`results/README.md`](results/README.md).

**Still to run.** The final report still needs 30 runs, about 46 hours on a T4. These are seeds 1 and 2 of MNLI with 3, 20 and 50 clients (18 runs), and three runs each of RTE with a trained classifier head, RTE with 150 rounds, MNLI with 50 clients at the next larger learning rate, and FedAvg-LoRA with server momentum under partial participation on RTE. [`colab/RoLoRA_final_colab.ipynb`](colab/RoLoRA_final_colab.ipynb) runs exactly these ([open it in Colab](https://colab.research.google.com/github/FarizIbadov/RoLoRA-reproduction/blob/main/colab/RoLoRA_final_colab.ipynb)).

## What is where

| Folder | Contents |
|:--|:--|
| `colab/` | `RoLoRA_colab.ipynb`, one notebook for every experiment (the toy model, RTE, MRPC, MNLI, the benchmark and the extensions), built by `make_notebook.py` from `rolora_colab.py`. `RoLoRA_lr_fix.ipynb` (built by `make_lr_fix_notebook.py` from `rolora_lr_fix.py`, with the same training code) reran MRPC for FFA-LoRA and RoLoRA at corrected learning rates and RTE with 20 clients at 0.05 and 0.1. `RoLoRA_final_colab.ipynb` (built by `make_final_notebook.py` from `rolora_colab.py`) runs the experiments added for the final report, and its `RUN` now holds only the runs still missing. |
| `code/` | The MNIST toy model (`toy_mnist.py`), a queue that runs one experiment after another (`run_queue.py`), and `make_figures.py`, which draws the report's figures and `results/summary.json` from the logs |
| `queues/` | The toy-model runs, one command per line |
| `tests/` | Unit tests for the toy model |
| `results/` | One JSON log per run. `glue/` holds the first RoBERTa-Large runs (seed 0 and the learning-rate tuning, where `frac0.5` marks the shorter tuning runs), `lr_fix/` the twelve reruns of `RoLoRA_lr_fix.ipynb`, and `final/` the runs added for the final report, with their tables in `final/final_results.md`. A name gives the task, the number of clients, the method, the learning rate, any changed setting and the seed. `toy_colab/` holds the 28 toy-model runs of the notebook (on a Colab T4), and `toy/` the first 15 on a laptop (Apple M1 Pro), which agree with Colab to within 0.01 points except at learning rates of 0.1 and above, where training is unstable (up to 3.5 points). `rank1.json` holds the rank-1 simulation, `check/summary.json` the notebook's last self-test, and `bench_Tesla_T4.json` the time per training step with each speed-up. |
| `figures/` | The report's figures, drawn by `code/make_figures.py` (the `_col` versions are one column wide, as in the final report), and in `notebook/` the notebook's own figures (accuracy and training curves on GLUE, learning-rate tuning, partial participation, privacy, the rank-1 simulation and the speed-ups) |

## How to run

**RoBERTa-Large and all other experiments (Google Colab)**

1. Open `colab/RoLoRA_colab.ipynb` in Colab (*File > Open notebook > GitHub*, or upload it).
2. Choose *Runtime > Change runtime type > T4 GPU*.
3. Set `RUN` in the first code cell. Start with `RUN = ['check']`, which tests every part in about 3 minutes. The Settings cell lists every entry and its time on a T4.
4. Choose *Runtime > Run all* and allow access to Google Drive.

The notebook downloads GLUE and MNIST itself and saves results and checkpoints to `MyDrive/rolora_results`. Keep the tab open and the computer awake while it runs. If Colab stops, choose *Run all* again with the same `RUN`. Finished runs are skipped, and the run in progress continues from its last checkpoint, at most 2 minutes back. The notebook also runs on other NVIDIA GPUs.

After changing `colab/rolora_colab.py`, rebuild the notebooks with `python colab/make_notebook.py` and `python colab/make_final_notebook.py`.

**MNIST toy model on your own machine**

Put the four MNIST files (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`, for example from <https://ossci-datasets.s3.amazonaws.com/mnist/>) in `data/mnist/`. Then run these commands.

```
pip install -r requirements.txt
cd code
python run_queue.py ../queues/toy_fig2.txt --minutes 60   # Figure 2: 3 seeds with 5 and 10 clients
python make_figures.py                                    # writes figures/ and results/summary.json
```

`run_queue.py` skips finished runs and resumes a paused one, so run it again to continue. `python toy_mnist.py --help` lists the options, namely the methods, learning rates, partial participation, server momentum, FedProx and privacy.

**Tests.** Run `python -m pytest tests`.

## Reference

S. Chen, Y. Guo, Y. Ju, H. Dalal, Z. Zhu and A. Khisti. Robust Federated Finetuning of LLMs via Alternating Optimization of LoRA. NeurIPS 2025. [arXiv:2502.01755](https://arxiv.org/abs/2502.01755).
