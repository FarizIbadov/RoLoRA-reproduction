# RoLoRA reproduction

Fariz Ibadov and Egemen Ayraç · Scalable Learning Systems course project, Sabancı University

We reproduce and extend **RoLoRA** ([Chen et al., NeurIPS 2025](https://arxiv.org/abs/2502.01755)), a method for federated fine-tuning with LoRA. When clients train LoRA adapters, the server averages the two adapter matrices *A* and *B* separately, and the product of the averages is not the average of the products. RoLoRA avoids this error by training one matrix per round while the other stays frozen.

We test the paper's main claim that RoLoRA stays accurate as the number of clients grows, while FedAvg-LoRA and FFA-LoRA get worse. We use the paper's MNIST toy model and RoBERTa-Large on RTE and MNLI, plus MRPC, a dataset the paper does not use. Then we extend the method to clients that skip rounds (partial participation, with server momentum and FedProx), to differential privacy, to the paper's rank-1 convergence analysis, and to a faster training setup for one GPU.

## Tests

Every test of our report has its own Colab notebook in [`notebooks/`](notebooks). Each notebook holds only the cells its test needs, runs that one test (`RUN` in its first code cell), and shows our results so far in its first text cell, read from the logs in [`results/`](results). [`colab/RoLoRA_colab.ipynb`](colab/RoLoRA_colab.ipynb) still holds every test in one notebook. All notebooks save to the same folder on Google Drive, so a finished run is never repeated. The RoBERTa-Large tests after the tuning use the learning rates the tuning chose, so run the tuning notebooks first, or keep their runs in that folder.

| # | Notebook | What it runs | In the report | Status |
|--:|:--|:--|:--|:--|
| 1 | [`01_check`](notebooks/01_check.ipynb) | a quick test of every part on the real model | Appendix B | done, passed |
| 2 | [`02_bench`](notebooks/02_bench.ipynb) | the time of one training step as each course technique is added | Section 5.4, Table 6 | done |
| 3 | [`03_toy`](notebooks/03_toy.ipynb) | the paper's MNIST toy model: learning rates, Figure 2, partial participation and privacy | Sections 4.1, 5.1 and 5.2 | done, 31 runs |
| 4 | [`04_rank1`](notebooks/04_rank1.ipynb) | the rank-1 simulation under partial participation | Section 5.3, Appendix F | done |
| 5 | [`05_rte_tune`](notebooks/05_rte_tune.ipynb) | RTE learning-rate tuning | Appendix A | done, 24 runs |
| 6 | [`06_rte_table1`](notebooks/06_rte_table1.ipynb) | RTE with 3, 20 and 50 clients, the paper's Table 1 | Section 4.2, Table 3 | done, seeds 0, 1 and 2 (27 runs) |
| 7 | [`07_mrpc_tune`](notebooks/07_mrpc_tune.ipynb) | MRPC learning-rate tuning | Appendix A | done, 9 runs |
| 8 | [`08_mrpc_table1`](notebooks/08_mrpc_table1.ipynb) | MRPC, our new dataset, with 3, 20 and 50 clients | Section 4.2, Table 3 | done, seeds 0, 1 and 2 (27 runs) |
| 9 | [`09_mnli_tune`](notebooks/09_mnli_tune.ipynb) | MNLI learning-rate tuning | Appendix A | done, 9 runs |
| 10 | [`10_mnli_table1`](notebooks/10_mnli_table1.ipynb) | MNLI with 3, 20 and 50 clients, the paper's Table 1 | Section 4.2, Table 3 | done, three seeds (27 runs, seeds 1 and 2 on an A100) |
| 11 | [`11_mnli_dirichlet`](notebooks/11_mnli_dirichlet.ipynb) | MNLI over 10 clients with a Dirichlet(0.5) split, the paper's Table 2, with RoLoRA also at the next smaller learning rate | Section 4.3, Table 4 | done, seeds 0, 1 and 2 (12 runs, on an L4) |
| 12 | [`12_rte_partial`](notebooks/12_rte_partial.ipynb) | RTE with 50 clients that join with probability 1, 0.5 or 0.2, with and without server momentum | Section 5.1, Table 11 | done, seeds 0, 1 and 2 (45 runs, the 24 new ones of seeds 1 and 2 on an A100) |
| 13 | [`13_mnli_partial`](notebooks/13_mnli_partial.ipynb) | the same on MNLI | Section 5.1, Table 11 | done, seeds 0, 1 and 2 (45 runs, the 36 new ones on an A100) |
| 14 | [`14_dp`](notebooks/14_dp.ipynb) | RoLoRA with client-level privacy on RTE, and on MNLI the three methods with record-level privacy and RoLoRA with clipping alone | Section 5.2, Table 13 | done, seeds 0, 1 and 2 (18 runs, 3 of them shared with test 12, the 13 new ones on an L4) |
| 15 | [`15_rte_head`](notebooks/15_rte_head.ipynb) | RTE with 20 clients that also train the classifier head | Section 4.4, Table 10 | done, 3 runs |
| 16 | [`16_rte_steps`](notebooks/16_rte_steps.ipynb) | RTE with 20 clients and 70 local steps per round instead of 20 | Section 4.4, Table 10 | done, 3 runs |
| 17 | [`17_rte_rounds`](notebooks/17_rte_rounds.ipynb) | RTE with 20 clients and 150 rounds instead of 30 | Section 4.4, Table 10 | done, 3 runs (RoLoRA repeated on a T4) |
| 18 | [`18_mnli_lr`](notebooks/18_mnli_lr.ipynb) | MNLI with 50 clients at the next larger learning rate | Section 4.4, Table 10 | done, 3 runs |
| 19 | [`19_mnli_authors`](notebooks/19_mnli_authors.ipynb) | MNLI with 50 clients and the LoRA of the authors' code (all 24 layers, rank 8), fp16 | Section 4.4 | done, seeds 0, 1 and 2 (9 runs, on an A100) |
| 20 | [`20_mnli_authors_lr`](notebooks/20_mnli_authors_lr.ipynb) | the same at the next larger learning rate | Section 4.4 | done, seeds 0, 1 and 2 (9 runs, on an A100), and seed 0 with 60 rounds for all three methods (3 runs) |
| 21 | [`21_mnli_authors_fp32`](notebooks/21_mnli_authors_fp32.ipynb) | the same as test 20 in fp32, as the authors' code runs | Section 4.4 | done, seed 0 (3 runs, on an A100) |
| 22 | [`22_block_partial`](notebooks/22_block_partial.ipynb) | RoLoRA with the order B, B, A, A on RTE and MNLI, 50 clients, 20% participation | Section 5.1 | done, seeds 0, 1 and 2 (6 runs, on an A100) |
| 24 | [`19_mnli_authors`](notebooks/19_mnli_authors.ipynb) | RTE with 20 clients and the LoRA of the authors' code, at the tuned rates and at the next larger ones, run with the code of test 19 | Section 4.4 | done, seeds 0, 1 and 2 at the tuned rates, seed 0 at the larger ones (12 runs, on an A100) |
| 23 | [`RoLoRA_lr_fix`](colab/RoLoRA_lr_fix.ipynb) | MRPC reruns at the corrected learning rates, and RTE with 20 clients at 0.05 and 0.1 | Appendix D | done, 12 runs |

## Results

Every number below is computed from the JSON logs in [`results/`](results). The toy model uses three seeds, RTE, MRPC and MNLI on RoBERTa-Large use seeds 0, 1 and 2, and the tests that change one setting use seed 0.

- **MNIST toy model, three seeds.** The paper's ranking holds. With 5 and 10 clients RoLoRA reaches 88.7% and 87.3%, FedAvg-LoRA 85.6% and 79.8%, and FFA-LoRA 64.7% and 63.3%. RoLoRA's messages are exactly half the size of FedAvg-LoRA's (589.8 kB against 1,179.6 kB per client and round on MNLI with 50 clients). At the learning rate 0.5, above the paper's grid, FedAvg-LoRA comes close to RoLoRA (89.1% against 88.7% with 5 clients).
- **RoBERTa-Large, 3 clients.** We reproduce the paper by our criterion (the same ranking, and RoLoRA within 3 points or one reported standard deviation) on RTE, and on MNLI with two of three seeds. On RTE RoLoRA is the best method (80.7% against the paper's 82.4%). On MNLI FedAvg-LoRA and FFA-LoRA end within 0.7 points of the paper on average, and RoLoRA reaches 84.4% and 85.4% with two seeds, in the paper's order, but with the third it falls back to giving one answer for every pair after round 115 (32.7%). On MRPC, our new dataset, FFA-LoRA is the best on average (86.0%), and RoLoRA reaches 87.7% and 85.5% with two seeds, while the third drops to 75.7% in its last five rounds.
- **RoBERTa-Large, 20 and 50 clients.** Not reproduced. On MNLI FedAvg-LoRA, the weakest method in the paper, is the best in our runs (81.4% and 48.0%, against 78.6% and 52.6% in the paper), while RoLoRA reaches only 64.5% and 33.6% (85.3% and 83.0% in the paper). On RTE and MRPC every method ends on average within 4 points of always giving the most common answer (52.7% on RTE, 68.4% on MRPC), while the paper's RoLoRA reaches 78.8% and 75.6% on RTE. The aggregation error that the paper blames for FedAvg-LoRA's decline is small at our tuned rates, a median of 0.7% to 3.8% of the update. Every run starts on a plateau at the level of always giving the most common answer, and our settings give too few rounds to leave it, above all to the methods that train one matrix per round. The paper's RoLoRA learns within the same rounds, so some settings must still differ from ours.
- **One setting changed at a time, seed 0.** With 70 local steps per round instead of 20, every method learns RTE with 20 clients, but in the reverse of the paper's order (FedAvg-LoRA 78.0%, FFA-LoRA 74.0%, RoLoRA 69.0%). With 150 rounds instead of 30 every method learns it too, and they end in the paper's order (78.3%, 79.4% and 80.1%). With 50 clients and 20% participation, which gives 60 rounds instead of 12, FedAvg-LoRA reaches 77.3% on RTE, while FFA-LoRA ends at 57.4% and RoLoRA at 49.1%. Larger learning rates did not close the gap. On RTE with 20 clients (0.05 and 0.1) RoLoRA reaches at most 58.1%, and on MNLI with 50 clients the next rate of the grid lifts FedAvg-LoRA to 63.9%, FFA-LoRA to 51.3% and RoLoRA to 44.6%, in the same order as before. At 0.1, three seeds with seeds 1 and 2 on an A100, FFA-LoRA reaches 65.7% ± 7.7%, while FedAvg-LoRA falls to 33.3% ± 1.8% and RoLoRA to 39.2% ± 5.4%. A trained classifier head does not help either. With it, no method leaves the plateau on RTE with 20 clients (54.9%, 54.2% and 53.1%), while each client sends and receives 9 to 17 times as much per round.
- **Non-IID MNLI, three seeds.** With the labels split over 10 clients by Dirichlet(0.5), as in the paper's Table 2, FedAvg-LoRA reaches 83.6% and FFA-LoRA 77.6%, 2.4 and 2.0 points above the paper. RoLoRA is unstable at its tuned rate, 0.02 (60.7% ± 22.7%). One seed never leaves the plateau, one leaves it only at round 110 and ends at 65.8%, and one reaches 80.5%. At the next smaller rate, 0.01, every seed learns steadily, to 78.7% ± 1.9%, which validation accuracy alone also picks. That is 3.9 points below the paper's 82.6% and 4.9 points below FedAvg-LoRA, so we reproduce the paper's non-IID result for FedAvg-LoRA and FFA-LoRA, but not RoLoRA's lead.
- **Partial participation, toy model, 50 clients, three seeds.** When each client joins a round with probability 0.2, RoLoRA drops from 87.6% to 81.2% but stays ahead of FedAvg-LoRA (79.9%) and FFA-LoRA (63.4%). Server momentum recovers about two thirds of the loss (85.3%), but it helps FedAvg-LoRA even more (86.0%), and FedProx helps RoLoRA a little (83.1%). On RoBERTa-Large with 50 clients and three seeds, FedAvg-LoRA learns MNLI at 50% and 20% participation in every seed (78.2% and 84.6%), and RoLoRA learns it at 20% in two of three seeds (81.5% and 80.9%, but 40.6% in the third). On RTE only one run leaves the plateau (FedAvg-LoRA at 20% participation, 77.3%), and server momentum helps no method reliably.
- **Privacy, toy model, 50 clients, 20% participation, three seeds.** With record-level privacy (DP-SGD) RoLoRA keeps 84.4% to 86.2% for ε from 66.1 down to 11.3, while FedAvg-LoRA falls from 79.9% to between 56.3% and 62.5%. Most of this gap comes from the per-example clipping alone, which lifts RoLoRA to 85.8% and drops FedAvg-LoRA to 63.9%. Client-level privacy (DP-FedAvg) costs every method far more, and at ε = 8.7 every method is below 42%. On RoBERTa-Large (MNLI, 50 clients, 20% participation, three seeds) record-level privacy at ε = 1.27 keeps every method near the plateau. FedAvg-LoRA falls from 84.6% to 39.1% (only one seed leaves the plateau), FFA-LoRA from 78.4% to 34.8% and RoLoRA from 67.7% to 35.5%. For RoLoRA clipping alone already gives 38.6%, so the clipping causes most of the loss, and at this strict ε no method is more robust, unlike on the toy model.
- **Rank-1 model, a simulation of the paper's Algorithm 2 with 50 clients.** When only some clients join each step, RoLoRA still finds the shared direction, and its loss above the minimum matches γ²(N−k)/(k(N−1)) to within 2%. FFA-LoRA, whose *a* stays at its random start, stays about 1 above the minimum.
- **Speed.** Mixed precision, fused attention, dynamic padding and caching the frozen lower layers make a RoBERTa-Large training step 5.7 to 11 times faster on a Colab T4. An RTE run takes 29 minutes instead of an estimated 3.3 hours, and the 27 seed-0 runs of the paper's Table 1 setting took 22 T4-hours instead of an estimated 152.
- **The authors' LoRA and the block schedule, three seeds (tests 19 to 22 and 24, on an A100).** With the LoRA of the authors' code (all 24 layers, rank 8) on MNLI with 50 clients, FedAvg-LoRA reaches 79.1% ± 3.8% at the next larger rate of the grid, while FFA-LoRA reaches 52.7% ± 24.3% and RoLoRA 50.8% ± 15.1% (83.0% in the paper). At the tuned rates FedAvg-LoRA reaches 63.9% ± 26.4%, FFA-LoRA 41.8% ± 13.0% and RoLoRA 47.1% ± 21.7%, and five of the nine runs stay on the plateau. So the authors' LoRA helps FedAvg-LoRA most and does not explain the gap to the paper. In fp32 RoLoRA reaches 60.2% at round 28 and ends at 32.8%, FedAvg-LoRA ends at 62.8% (79.2% in fp16, same seed) and FFA-LoRA at 42.6% (43.9% in fp16). With 60 rounds instead of 30 (seed 0), FedAvg-LoRA reaches 85.9%, FFA-LoRA 83.6% and RoLoRA 81.8%, so the extra rounds help every method and keep the same order. On RTE with 20 clients RoLoRA stays near the 52.7% of always giving the most common answer at every seed and rate (50.4% ± 0.9% at the tuned rate), and only FedAvg-LoRA learns, in one seed (76.5%). With the order B, B, A, A at 20% participation RoLoRA ends at 52.7% ± 1.4% on RTE and 53.7% ± 23.0% on MNLI, against 67.7% ± 23.5% on MNLI with alternating rounds, so the block schedule does not help. Two of its MNLI runs reach 74.5% and 77.5% and then fall back to the plateau.
- **More rounds, equal megabytes and a larger rate for A, seed 0 (on an A100).** With the authors' LoRA at the rate 0.05 and 60 rounds instead of 30, RoLoRA reaches 81.8% (the paper reports 83.0% after 30 rounds) and FedAvg-LoRA 85.9%. RoLoRA's 60 rounds send and receive as many megabytes as FedAvg-LoRA's 30 (79.2%). At equal megabytes the two methods also tie in our three-seed runs (MNLI with 20 clients, non-IID MNLI and RTE with 150 rounds, `figures/equal_bytes.png`, drawn by `python code/make_figures.py equal_bytes`). With a four times larger rate in RoLoRA's A rounds (run tag `lra4`, see `colab/rolora_colab.py`), its A rounds move the model 0.55 instead of 0.17 times as much as its B rounds on MNLI, but it ends at 58.0% (57.1% without), and at 54.2% on RTE with 20 clients (52.4%), so the slow A rounds are not what keeps RoLoRA on the plateau.
- **Schedules for A, three seeds (Section 5.5, on an A100, runs in `results/pilot_dec22` and `results/final/glue`).** On MNLI with 20 clients at the rate 0.02 we test how much RoLoRA needs to train A, with the run tags of `colab/rolora_colab.py`: `stall0.01` trains both matrices and freezes A once the training loss stalls (the switch rule of ReverseAdaptive), `sw45` trains both matrices until the validation accuracy reaches 45% and then alternates, and `swf45` freezes A from then on. After all 75 rounds FFA-LoRA ends at 73.7% ± 2.7%, `stall0.01` at 75.0% ± 1.6%, `swf45` at 77.1% ± 0.3% and `sw45` at 60.2% ± 23.8%. The report compares them at equal megabytes per client (Table 14), where FFA-LoRA, which never trains A, is as good as the best schedule.

![Test accuracy after the last round on RTE, MRPC and MNLI with 3, 20 and 50 clients, and on MNLI with a Dirichlet(0.5) split over 10 clients, where the hatched bar is RoLoRA at the learning rate 0.01. The bars are means over three seeds with one standard deviation, and the diamonds are the paper's numbers.](figures/glue_accuracy_wide.png)

Every run of a test is listed with its result in the first text cell of the test's notebook. The tables the notebook wrote before the last runs are in [`results/final/final_results.md`](results/final/final_results.md), and the earlier tables in [`results/README.md`](results/README.md).

**A100 and L4 runs.** Seeds 1 and 2 of MNLI (test 10), the new runs with partial participation (tests 12 and 13, apart from seed 0 on RTE), the 150-round RoLoRA run (test 17) and the three toy runs with record-level clipping alone ran on a Colab A100. The non-IID runs (test 11), the privacy runs with seeds 1 and 2, the MNLI runs with clipping alone and the privacy runs of FedAvg-LoRA and FFA-LoRA (test 14) ran on a Colab L4. They use the same code, seeds and fp16 mixed precision. Within each seed of a table all methods use the same GPU. To measure the effect of the GPU we repeated four seed-0 runs of the T4 on an L4 (FedAvg-LoRA, FFA-LoRA and RoLoRA on non-IID MNLI, and RoLoRA with record-level privacy) and the 150-round RoLoRA run of the A100 on a T4. Runs that train normally end within 1.5 points, while a run near the plateau can end very differently, like another seed. The tables use the repeats, which are in `results/gpu_check/`, and the report's Appendix B lists the GPU of every experiment. [`colab/RoLoRA_final_colab.ipynb`](colab/RoLoRA_final_colab.ipynb) holds the runs added for the final report.

**Loss spikes.** [`results/instability.md`](results/instability.md) counts, for every run of the Table 1 setting, the rounds where the training loss rises by more than 0.2, and gives RoLoRA's median client update in A rounds over its median in B rounds. On MNLI with 3 clients only RoLoRA has spikes (1, 5 and 1 over the three seeds). On RTE and MRPC with 3 clients FedAvg-LoRA also has them (2, 0, 1 and 2, 1, 1). RoLoRA's A rounds move the model 0.16 to 0.61 times as much as its B rounds, and least on MNLI with 50 clients (0.16 to 0.17).

![Top: training loss on MNLI with 3 clients, three seeds per method, with the spikes marked. Bottom: RoLoRA's median client update in A rounds over B rounds for each task and number of clients.](figures/instability_col.png)

## Our code and the authors' code

The authors' code (on OpenReview, built on FederatedScope-LLM) has only RoLoRA, not FedAvg-LoRA or FFA-LoRA. It agrees with ours in the optimizer (plain SGD), the frozen classifier head, training B in the first round and no gradient clipping. It differs in the LoRA:

| | Authors' code | Ours (tests 6 to 18) | Tests 19 to 21 |
|:--|:--|:--|:--|
| LoRA layers | all 24 | 16 to 23 (RTE, MRPC), 15 to 23 (MNLI) | all 24 |
| rank, scale α/r | 8, 32/8 = 4 | 4, 32/4 = 8 | 8, 32/8 = 4 |
| precision | fp32 | fp16 | fp16 (test 21: fp32) |
| frozen-layer cache | no | yes (RTE, MRPC) | no, as LoRA starts at the first layer |

`AUTHORS_LORA` in `colab/rolora_colab.py` holds these settings. Any run can also set `layers=[first, end]`, `rank` and `prec` on its own. These settings are added to the run's name only when they are set, so the names of the earlier runs do not change. The method `rolora_block2` trains B for two rounds, then A for two rounds (test 22).

## What is where

| Folder | Contents |
|:--|:--|
| `notebooks/` | One Colab notebook per test (see Tests above), built by `colab/make_test_notebooks.py` from `colab/rolora_colab.py`. Each shows our results so far in its first text cell. |
| `colab/` | `RoLoRA_colab.ipynb`, one notebook for every experiment (the toy model, RTE, MRPC, MNLI, the benchmark and the extensions), built by `make_notebook.py` from `rolora_colab.py`. `RoLoRA_lr_fix.ipynb` (built by `make_lr_fix_notebook.py` from `rolora_lr_fix.py`, with the same training code) reran MRPC for FFA-LoRA and RoLoRA at corrected learning rates and RTE with 20 clients at 0.05 and 0.1. `RoLoRA_final_colab.ipynb` (built by `make_final_notebook.py` from `rolora_colab.py`) runs the experiments added for the final report, and its `RUN` now holds only the runs still missing. |
| `code/` | `make_figures.py`, which draws the report's figures and `results/summary.json` from the logs |
| `results/` | One JSON log per run. `glue/` holds the first RoBERTa-Large runs (seed 0 and the learning-rate tuning, where `frac0.5` marks the shorter tuning runs), `lr_fix/` the twelve reruns of `RoLoRA_lr_fix.ipynb`, `final/` the runs added for the final report, with their tables in `final/final_results.md`, and `gpu_check/` the five runs repeated on another GPU. A name gives the task, the number of clients, the method, the learning rate, any changed setting and the seed. `toy_colab/` holds the 31 toy-model runs of the notebook (on a Colab T4, apart from the three runs with record-level clipping alone, which ran on an A100). `rank1.json` holds the rank-1 simulation, `check/summary.json` the notebook's last self-test, and `bench_Tesla_T4.json` the time per training step with each speed-up. |
| `figures/` | The report's figures, drawn by `code/make_figures.py` (the `_col` versions are one column wide, as in the final report), plus `schedules_A.png` for Section 5.5, and in `notebook/` the notebook's own figures (accuracy and training curves on GLUE, learning-rate tuning, partial participation, privacy, the rank-1 simulation and the speed-ups) |
| `presentation/` | Final project presentation slides (`RoLoRA_Presentation.pptx` and `RoLoRA_Presentation.pdf`) |

## How to run

**Every experiment, the toy model included (Google Colab)**

1. Open the notebook of a test from `notebooks/` in Colab (*File > Open notebook > GitHub*, or upload it). Start with `01_check.ipynb`, which tests every part in a few minutes. To run several tests in one notebook, open `colab/RoLoRA_colab.ipynb` instead and list them in `RUN` in its first code cell.
2. Choose *Runtime > Change runtime type > T4 GPU*.
3. Choose *Runtime > Run all* and allow access to Google Drive.

The notebook downloads GLUE and MNIST itself and saves results and checkpoints to `MyDrive/rolora_results`. Keep the tab open and the computer awake while it runs. If Colab stops, choose *Run all* again with the same `RUN`. Finished runs are skipped, and the run in progress continues from its last checkpoint, at most 2 minutes back. The notebook also runs on other NVIDIA GPUs.

After changing `colab/rolora_colab.py`, rebuild the notebooks with `python colab/make_notebook.py`, `python colab/make_final_notebook.py` and `python colab/make_test_notebooks.py`. The last one also refreshes the results in each test notebook from the logs. The builders lay out the code with black (`pip install black`), wrapped at 100 characters with a blank line around every block, and stop if the code itself changes.

**The figures from the logs**

```
pip install -r requirements.txt
cd code
python make_figures.py               # writes figures/ and results/summary.json
python make_figures.py instability   # only figures/instability_col and results/instability.md
```

## Reference

S. Chen, Y. Guo, Y. Ju, H. Dalal, Z. Zhu and A. Khisti. Robust Federated Finetuning of LLMs via Alternating Optimization of LoRA. NeurIPS 2025. [arXiv:2502.01755](https://arxiv.org/abs/2502.01755).
