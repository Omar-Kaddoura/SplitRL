# N21: SplitRL, one framework, overlapping-cluster graphs

Graphs: planted overlapping clusters (size 5-10, overlap 0.2-0.4, 10-20% of in-cluster edges missing, 0.5-1.5 noise edges per vertex). Sizes: 60-120 (trained); 120-200 (not trained).
Gaps: % above the proven optimum, else above the best cost known. W/T/L = per graph, lower cost wins.
learned = one greedy run of the network; best-k = best of that run and k sampled runs.

| problem | vertices | graphs (exact solved) | learned | best-k | in-game greedy | baseline | learned vs baseline | best-k vs baseline | s/graph learned / best-k / baseline |
|---|---|---|---|---|---|---|---|---|---|
| cevs | 60-120 (trained) | 50 (10) | 0.834 | **0.834** (k=4) | 4.494 | 186.46 (GHCEVS) | 50/0/0 (p=0.0) | 50/0/0 (p=0.0) | 0.4609 / 8.8046 / 0.0189 |
| cevs | 120-200 (not trained) | 30 (2) | 7.633 | **5.36** (k=2) | 3.541 | 177.162 (GHCEVS) | 29/0/1 (p=0.0) | 30/0/0 (p=0.0) | 1.3681 / 7.9291 / 0.0437 |
| twoclub | 60-120 (trained) | 50 (0) | 0.44 | **0.44** (k=4) | 608.502 | 33.505 (2CCEDVS) | 46/1/3 (p=0.0) | 46/1/3 (p=0.0) | 1.4092 / 24.4176 / 0.0261 |
| twoclub | 120-200 (not trained) | 30 (0) | 0.0 | **0.0** (k=2) | 456.809 | 28.352 (2CCEDVS) | 30/0/0 (p=0.0) | 30/0/0 (p=0.0) | 11.4751 / 102.5525 / 0.065 |

## Split-only: randomised clique cover with the same time per graph as learned best-k


## Graphs the exact method did not solve within its limit (2-club: no exact method)

- cevs 60-120 (trained): 40 graphs; learned vs baseline 40/0/0 (p=1.82e-12); best-k vs baseline 40/0/0 (p=1.82e-12)
- cevs 120-200 (not trained): 28 graphs; learned vs baseline 27/0/1 (p=2.16e-07); best-k vs baseline 28/0/0 (p=7.45e-09)
- twoclub 60-120 (trained): 50 graphs; learned vs baseline 46/1/3 (p=6.98e-11); best-k vs baseline 46/1/3 (p=6.98e-11)
- twoclub 120-200 (not trained): 30 graphs; learned vs baseline 30/0/0 (p=1.86e-09); best-k vs baseline 30/0/0 (p=1.86e-09)

## Validation gap (%) during training at 60-120 (trained) (reference: best of greedy, random, baseline)

| eval | cevs | twoclub |
|---|---|---|
| 0 | 12.862 (min 0.0, 0 steps) | -15.69 (min 0.0, 0 steps) |
| 1 | 5.178 (min 20.0, 258608 steps) | -27.189 (min 20.0, 52240 steps) |
| 2 | 3.164 (min 40.0, 496688 steps) | -26.689 (min 40.0, 105312 steps) |
| 3 | 1.969 (min 60.0, 725584 steps) | -28.501 (min 60.0, 161824 steps) |
| 4 | 1.807 (min 80.0, 956560 steps) | -24.737 (min 80.0, 216544 steps) |
| 5 | 0.882 (min 100.0, 1186944 steps) | -28.985 (min 100.0, 273232 steps) |
| 6 | 2.908 (min 120.0, 1417312 steps) | -29.076 (min 120.01, 328848 steps) |
| 7 | -1.672 (min 140.0, 1645840 steps) | -28.246 (min 140.0, 381632 steps) |
| 8 | 0.964 (min 160.0, 1867856 steps) | -28.012 (min 160.0, 435328 steps) |
| 9 | 0.639 (min 180.0, 2089472 steps) | -27.023 (min 180.0, 485488 steps) |
| 10 | 1.676 (min 200.0, 2315632 steps) | -28.247 (min 200.0, 533648 steps) |
| 11 | -0.257 (min 210.0, 2429056 steps) | -26.852 (min 210.0, 558368 steps) |
