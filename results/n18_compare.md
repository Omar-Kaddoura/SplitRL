# One agent design, three problems (N18)

Gaps: % above the proven optimum, else above the best cost known. W/T/L: learned vs the other player per test graph.

| problem | start | learned | greedy | greedy best-6 | baseline | vs greedy W/T/L (p) | vs best-6 | vs baseline | proven | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| cevs | random weights | 0.63 | 7.177 | 3.106 | 69.12 (GHCEVS) | 57/43/0 (0.0) | 27/71/2 | 98/2/0 | 100 | True |
| splitonly | random weights | 4.383 | 32.251 | 29.263 | 1.048 (greedy clique cover) | 81/16/3 (0.0) | 76/19/5 | 5/59/36 | 100 | True |
| splitonly | CEVS network | 2.796 | 32.251 | 29.263 | 1.048 (greedy clique cover) | 81/19/0 (0.0) | 78/21/1 | 4/68/28 | 100 | True |
| twoclub | random weights | 3.573 | 205.708 | 146.71 | 20.732 (2CCEDVS) | 93/7/0 (0.0) | 90/10/0 | 46/44/10 | 0 | True |
| twoclub | CEVS network | 2.833 | 207.191 | 147.886 | 21.047 (2CCEDVS) | 93/7/0 (0.0) | 91/9/0 | 55/35/10 | 0 | True |

## splitonly: validation gap (%) during training

| minute | random weights | from CEVS | greedy |
|---|---|---|---|
| 0.0 | 29.377 | 30.467 | 33.568 |
| 5.0 | 57.726 | 5.77 | 33.568 |
| 10.0 | 25.592 | 4.617 | 33.568 |
| 15.0 | 25.821 | 3.749 | 33.568 |
| 20.0 | 8.556 | 3.174 | 33.568 |
| 25.0 | 7.771 | 3.999 | 33.568 |
| 30.0 | 6.086 | 3.282 | 33.568 |
| 35.0 | 4.476 | 3.246 | 33.568 |
| 40.0 | 3.82 | 2.715 | 33.568 |
| 45.0 | 4.254 | 3.442 | 33.568 |
| 50.0 | 3.405 | 2.666 | 33.568 |
| 55.0 | 3.157 | 2.027 | 33.568 |
| 60.0 | 3.199 | 2.327 | 33.568 |

From CEVS vs random weights, per test graph: 24/61/15 (p=0.1996)

## twoclub: validation gap (%) during training

| minute | random weights | from CEVS | greedy |
|---|---|---|---|
| 0.0 | 126.129 | 38.587 | 41.879 |
| 5.0 | 37.496 | -37.135 | 41.879 |
| 10.0 | -29.325 | -38.048 | 41.879 |
| 15.0 | -36.772 | -39.623 | 41.879 |
| 20.0 | -39.673 | -40.56 | 41.879 |
| 25.0 | -39.857 | -41.86 | 41.879 |
| 30.0 | -40.898 | -42.371 | 41.879 |
| 35.0 | -40.744 | -43.152 | 41.879 |
| 40.0 | -39.087 | -42.414 | 41.879 |
| 45.0 | -40.517 | -42.383 | 41.879 |
| 50.0 | -43.165 | -43.949 | 41.879 |
| 55.0 | -43.957 | -44.239 | 41.879 |
| 60.0 | -40.843 | -43.059 | 41.879 |

From CEVS vs random weights, per test graph: 15/69/16 (p=1.0000)

