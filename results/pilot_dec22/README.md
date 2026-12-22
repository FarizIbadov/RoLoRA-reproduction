# Schedules for A (22 December)

How much does RoLoRA need to train A? These runs belong to Section 5.6 and Appendix H of the report. They use one Colab A100, fp16 and our LoRA (rank 4). The training code is `colab/rolora_colab.py`; the run tag in each file name sets the schedule.

| Tag | Schedule |
|:--|:--|
| none | FedAvg-LoRA, FFA-LoRA or plain RoLoRA |
| `stall0.01` | the switch rule of ReverseAdaptive (arXiv 2609.13512): train both matrices, and after round 5 freeze A once the training loss improves by less than 1% in a round. We test only this rule, not the full method |
| `swf45` | train both matrices until the validation accuracy reaches 45%, then freeze A |
| `sw45` | the same start, then alternate as RoLoRA does |
| `warm15` | only B for 15 rounds, then alternate |
| `scl`, `sclf<floor>` | the gradient of the trained matrix is multiplied by the inverse Gram matrix of the frozen one |

## MNLI, 20 clients, 75 rounds, rate 0.02: test accuracy (%)

| A is trained in | After 43.9 MB per client, seeds 0 / 1 / 2 | Mean | After 75 rounds | MB in total |
|:--|:--|:--|:--|:--|
| never (FFA-LoRA) | 75.9 / 70.7 / 74.6 | 73.7 ± 2.7 | 73.7 ± 2.7 | 43.9 |
| the first 6 rounds (`stall0.01`) | 75.8 / 73.0 / 71.7 | 73.5 ± 2.1 | 75.0 ± 1.6 | 47.5 |
| the first 20 to 30 rounds (`swf45`) | 74.0 / 66.6 / 69.6 | 70.1 ± 3.7 | 77.1 ± 0.3 | 55.7 to 61.6 |
| the first 20 to 30 rounds, then every second (`sw45`) | 35.4 / 58.8 / 50.9 | 48.4 ± 11.9 | 60.2 ± 23.8 | 55.7 to 61.6 |
| every second round (RoLoRA) | 68.7 / 60.3 / 62.1 | 63.7 ± 4.4 | 63.7 ± 4.4 | 43.9 |
| every round (FedAvg-LoRA) | 70.9 / 58.3 / 63.4 | 64.2 ± 6.3 | 81.2 ± 0.7 | 87.9 |

- At equal megabytes never training A beats RoLoRA in every seed, by 7 to 13 points.
- `sw45` and `swf45` are the same run up to the switch. Freezing A then ends higher than alternating in every seed.
- At an equal number of rounds FedAvg-LoRA is still the best.
- FFA-LoRA's 55.2% in Table 3 of the report ran at the rate 0.01, the largest rate in its search. Validation accuracy also prefers 0.02.
- FedAvg-LoRA and RoLoRA with seeds 1 and 2 are in `results/final/glue/`.

## Non-IID MNLI, 10 clients, 150 rounds, rate 0.02

| Schedule | After 88 MB per client | At the end of `swf45` (105.9 / 111.8 / 105.9 MB) |
|:--|:--|:--|
| `swf45` | 79.3 ± 0.7 | 80.4 ± 0.7 |
| FedAvg-LoRA | 78.9 ± 1.2 | 80.9 ± 1.0 |
| FFA-LoRA, rate 0.01 (L4) | 77.6 ± 1.1 | |
| RoLoRA, rate 0.01 (L4) | 78.7 ± 1.9 | |
| RoLoRA, rate 0.02 (L4) | 60.7 ± 22.7 | |

Here the schedules tie, apart from RoLoRA at 0.02. FFA-LoRA at 0.02 was not run on this split. The L4 runs are in `results/final/glue/` and, for seed 0, in `results/gpu_check/`.

## Pilots with seed 0

`warm15`, `scl` and `sclf` on RTE (20 clients) and MNLI (50 clients) gave no reliable gain and were dropped.
