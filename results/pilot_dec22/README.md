# Schedules for A and B (22 December, in progress)

How long does RoLoRA need to train A? These runs use one Colab A100, fp16 and our LoRA (rank 4). The training code is `colab/rolora_colab.py`; the run tag in each file name sets the schedule.

| Tag | Schedule |
|:--|:--|
| none | plain RoLoRA (B, A, B, A, ...) or FedAvg-LoRA |
| `sw45` | train A and B together until the validation accuracy reaches 45%, then alternate as RoLoRA does |
| `swf45` | the same start, then freeze A and train only B |
| `stall0.01` | the switch rule of ReverseAdaptive (arXiv 2609.13512): after round 5, freeze A once the training loss improves by less than 1% in a round. We test only this rule, not the full method |
| `warm15` | only B for 15 rounds, then alternate |
| `scl`, `sclf<floor>` | the gradient of the trained matrix is multiplied by the inverse Gram matrix of the frozen one |

## MNLI, 20 clients, 75 rounds, rate 0.02: test accuracy (%), seeds 0 / 1 / 2

| Schedule | At 43.9 MB per client | At the end | MB at the end |
|:--|:--|:--|:--|
| FedAvg-LoRA | 70.7 / 57.9 / 63.1 | 81.5 / 80.4 / 81.6 | 87.9 |
| RoLoRA | 68.7 / 60.3 / 62.1 | 68.7 / 60.3 / 62.1 | 43.9 |
| `sw45` | 35.4 / 58.7 / 50.9 | 32.8 / 74.0 / 73.9 | 55.7 / 61.6 / 61.6 |
| `swf45` | 74.0 / 66.5 / 69.5 | 77.5 / 76.9 / 77.0 | 55.7 / 61.6 / 61.6 |
| `stall0.01` | 75.8 / 73.0 / running | 76.7 / 74.7 / running | 47.5 |

- `sw45` and `swf45` are the same run up to the switch. Freezing A then ends higher than alternating in all three seeds.
- `stall0.01`, which trains A in the first 6 rounds only, is ahead of `swf45` at equal megabytes in both finished seeds.
- At an equal number of rounds FedAvg-LoRA is still the best.
- FFA-LoRA (55.1% on average at 43.9 MB) ran at the rate 0.01, the largest rate in its search. Its runs at 0.02 are still missing, so it is not clear yet that training A at the start helps.
- FedAvg-LoRA and RoLoRA with seeds 1 and 2 are in `results/final/glue/`.

## Non-IID MNLI, 10 clients, 150 rounds, rate 0.02

`swf45` ends at 80.6 / 79.7 / 81.0% after 105.9 / 111.8 / 105.9 MB, without a collapse. At the same megabytes the earlier FedAvg-LoRA runs (L4) are about as good. FedAvg-LoRA on the same A100 is still running.

## Pilots with seed 0

`warm15`, `scl` and `sclf` on RTE (20 clients) and MNLI (50 clients) gave no reliable gain and were dropped.
