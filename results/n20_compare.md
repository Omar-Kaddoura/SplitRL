# N20: one RL framework, three problems, overlapping-cluster graphs

Graphs: planted overlapping clusters (size 5-10, overlap 0.2-0.4, 10-20% of in-cluster edges missing, 0.5-1.5 noise edges per vertex). Trained at 30-60 vertices; 60-120 = the same network, not trained at that size.
Gaps: % above the proven optimum, else above the best cost known. W/T/L = per graph, lower cost wins.
learned = one greedy run of the network; best-k = best of that run and k sampled runs.

| problem | vertices | graphs (exact solved) | learned | best-k | in-game greedy | baseline | learned vs baseline | best-k vs baseline | s/graph learned / best-k / baseline |
|---|---|---|---|---|---|---|---|---|---|
| cevs | 30-60 (trained) | 100 (48) | 1.666 | **1.666** (k=8) | 6.292 | 183.515 (GHCEVS) | 100/0/0 (p=0.0) | 100/0/0 (p=0.0) | 0.0896 / 1.9949 / 0.0065 |
| cevs | 60-120 (not trained) | 50 (10) | 9.373 | **6.176** (k=4) | 2.225 | 180.901 (GHCEVS) | 49/0/1 (p=0.0) | 50/0/0 (p=0.0) | 0.3645 / 2.7021 / 0.0176 |
| splitonly | 30-60 (trained) | 100 (86) | 27.562 | **27.562** (k=8) | 124.113 | 4.16 (greedy clique cover) | 0/0/100 (p=0.0) | 0/0/100 (p=0.0) | 0.4795 / 5.6915 / 0.0153 |
| splitonly | 60-120 (not trained) | 50 (23) | 30.441 | **30.405** (k=4) | 117.9 | 3.665 (greedy clique cover) | 0/0/50 (p=0.0) | 0/0/50 (p=0.0) | 2.3675 / 18.46 / 0.0662 |
| twoclub | 30-60 (trained) | 100 (0) | 2.063 | **1.475** (k=8) | 856.509 | 37.648 (2CCEDVS) | 85/5/10 (p=0.0) | 85/5/10 (p=0.0) | 0.2158 / 5.2739 / 0.0074 |
| twoclub | 60-120 (not trained) | 50 (0) | 2.832 | **2.832** (k=4) | 535.899 | 18.581 (2CCEDVS) | 36/2/12 (p=0.00072) | 36/2/12 (p=0.00072) | 2.1007 / 37.1209 / 0.025 |

## Split-only: randomised clique cover with the same time per graph as learned best-k

- 30-60 (trained): randomised cover 1.234% vs learned best-k 27.562%; best-k vs randomised cover 0/0/100 (p=0.0)
- 60-120 (not trained): randomised cover 1.813% vs learned best-k 30.405%; best-k vs randomised cover 0/0/50 (p=0.0)

## Graphs the exact method did not solve within its limit (2-club: no exact method)

- cevs 30-60 (trained): 52 graphs; learned vs baseline 52/0/0 (p=4.44e-16); best-k vs baseline 52/0/0 (p=4.44e-16)
- cevs 60-120 (not trained): 40 graphs; learned vs baseline 39/0/1 (p=7.46e-11); best-k vs baseline 40/0/0 (p=1.82e-12)
- splitonly 30-60 (trained): 14 graphs; learned vs baseline 0/0/14 (p=0.000122); best-k vs baseline 0/0/14 (p=0.000122)
- splitonly 60-120 (not trained): 27 graphs; learned vs baseline 0/0/27 (p=1.49e-08); best-k vs baseline 0/0/27 (p=1.49e-08)
- twoclub 30-60 (trained): 100 graphs; learned vs baseline 85/5/10 (p=5.76e-16); best-k vs baseline 85/5/10 (p=5.76e-16)
- twoclub 60-120 (not trained): 50 graphs; learned vs baseline 36/2/12 (p=0.000717); best-k vs baseline 36/2/12 (p=0.000717)

## Validation gap (%) during training at 30-60 vertices (reference: best of greedy, random, baseline)

| eval | cevs | splitonly | twoclub |
|---|---|---|---|
| 0 | 66.04 (min 0.0, 0 steps) | 123.898 (min 0.0, 0 steps) | 42.393 (min 0.0, 0 steps) |
| 1 | 14.943 (min 15.0, 283536 steps) | 41.103 (min 15.0, 155248 steps) | -21.152 (min 15.0, 173168 steps) |
| 2 | 11.374 (min 30.0, 553200 steps) | 33.248 (min 30.0, 305312 steps) | -17.845 (min 30.0, 342192 steps) |
| 3 | 8.052 (min 45.0, 816560 steps) | 31.9 (min 45.0, 463072 steps) | -21.644 (min 45.0, 506272 steps) |
| 4 | 4.278 (min 60.0, 1077632 steps) | 33.117 (min 60.0, 619040 steps) | -21.583 (min 60.0, 667600 steps) |
| 5 | 6.146 (min 75.0, 1339728 steps) | 31.589 (min 75.0, 783296 steps) | -24.803 (min 75.0, 828416 steps) |
| 6 | 2.844 (min 90.0, 1602784 steps) | 31.798 (min 90.0, 954848 steps) | -21.782 (min 90.0, 986096 steps) |
| 7 | 2.662 (min 105.0, 1866208 steps) | 27.414 (min 105.0, 1131408 steps) | -20.914 (min 105.0, 1143712 steps) |
| 8 | 2.357 (min 120.0, 2147472 steps) | 30.203 (min 120.0, 1299712 steps) | -21.528 (min 120.0, 1302224 steps) |
| 9 | -0.823 (min 135.0, 2395936 steps) | 30.093 (min 135.0, 1470656 steps) | -24.827 (min 135.0, 1458672 steps) |
| 10 | 0.897 (min 150.0, 2657168 steps) | 30.251 (min 150.0, 1642656 steps) | -21.916 (min 150.0, 1616080 steps) |
| 11 | 2.031 (min 165.0, 2916816 steps) | 31.739 (min 165.0, 1817120 steps) | -23.049 (min 165.0, 1771776 steps) |
| 12 | 0.683 (min 180.0, 3183648 steps) | 28.556 (min 180.0, 1998208 steps) | -24.155 (min 180.0, 1927008 steps) |
| 13 | 0.838 (min 195.0, 3435312 steps) | 37.85 (min 195.0, 2174416 steps) | -22.277 (min 195.0, 2080384 steps) |
| 14 | -1.576 (min 210.0, 3696576 steps) | 58.305 (min 210.0, 2349216 steps) | -24.378 (min 210.0, 2234032 steps) |
| 15 | 0.039 (min 225.0, 3955072 steps) | 34.106 (min 225.0, 2524208 steps) | -25.11 (min 225.0, 2384272 steps) |
| 16 | 0.377 (min 240.0, 4210448 steps) | 28.12 (min 240.0, 2699408 steps) | -22.891 (min 240.0, 2534160 steps) |
