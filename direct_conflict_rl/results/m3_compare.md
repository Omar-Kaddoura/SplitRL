# M3: bigger graphs (N19)

50-100: fine-tuned 75 min from the best earlier network. 100-200: that network as it is (no training at that size).
Gaps: % above the proven optimum, else above the best cost known (every player and the ILP's best solution).
W/T/L: learned vs the other player per test graph (lower cost wins); p = two-sided sign test.

| problem | vertices | graphs (proven) | learned | greedy | greedy best-2 | baseline | learned vs baseline W/T/L (p) | vs greedy W/T/L (p) | s/graph learned | s/graph baseline | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cevs | 50-100 (avg n 75.3, m 229.1) | 60 (54) | **3.395** | 4.903 | 4.462 | 37.138 (GHCEVS) | 60/0/0 (0.0) | 40/7/13 (0.00027) | 5.7026 | 0.0174 | True |
| cevs | 100-200 (avg n 147.2, m 520.0) | 40 (35) | **3.408** | 3.492 | 3.492 | 30.787 (GHCEVS) | 40/0/0 (0.0) | 23/0/17 (0.42959) | 30.4367 | 0.0612 | False |
| splitonly | 50-100 (avg n 75.3, m 229.1) | 60 (60) | **9.34** | 13.436 | 13.1 | 0.433 (greedy clique cover) | 1/11/48 (0.0) | 49/2/9 (0.0) | 14.9375 | 0.1001 | True |
| splitonly | 100-200 (avg n 147.2, m 520.0) | 40 (40) | **7.762** | 11.466 | 11.466 | 0.357 (greedy clique cover) | 0/2/38 (0.0) | 37/0/3 (0.0) | 58.209 | 0.3693 | True |
| twoclub | 50-100 (avg n 75.3, m 229.1) | 60 (0) | **3.902** | 39.899 | 37.882 | 11.341 (2CCEDVS) | 38/1/21 (0.03634) | 60/0/0 (0.0) | 8.9331 | 0.0405 | True |
| twoclub | 100-200 (avg n 147.2, m 520.0) | 40 (0) | **6.804** | 22.087 | 22.087 | 12.142 (2CCEDVS) | 24/0/16 (0.26819) | 35/1/4 (0.0) | 23.275 | 0.0986 | True |

## Validation gap (%) during fine-tuning at 50-100 vertices

| minute | cevs | splitonly | twoclub |
|---|---|---|---|
| 0 | 4.551 (min 0.0) | 11.221 (min 0.0) | -3.591 (min 0.0) |
| 1 | 6.591 (min 10.0) | 11.433 (min 10.03) | 12.994 (min 10.05) |
| 2 | 22.853 (min 20.0) | 17.394 (min 20.02) | 31.491 (min 20.04) |
| 3 | 9.132 (min 30.01) | 16.032 (min 30.0) | 23.161 (min 30.01) |
| 4 | 6.493 (min 40.01) | 19.726 (min 40.03) | 27.639 (min 40.05) |
| 5 | 5.408 (min 50.01) | 16.284 (min 50.0) | 17.349 (min 50.02) |
| 6 | 3.91 (min 60.01) | 14.422 (min 60.02) | 12.425 (min 60.0) |
| 7 | 9.46 (min 70.01) | 11.18 (min 70.02) | 26.65 (min 70.0) |
| 8 | 6.602 (min 75.01) | 11.505 (min 75.01) | 11.065 (min 75.02) |

## Learned vs baseline on the graphs without a proven optimum (where exact methods stop)

- cevs 50-100: 6 graphs unsolved by the exact method; learned vs baseline 6/0/0
- cevs 100-200: 5 graphs unsolved by the exact method; learned vs baseline 5/0/0
- twoclub 50-100: 60 graphs unsolved by the exact method; learned vs baseline 38/1/21
- twoclub 100-200: 40 graphs unsolved by the exact method; learned vs baseline 24/0/16
