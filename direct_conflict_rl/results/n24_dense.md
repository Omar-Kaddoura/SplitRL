# N25: SplitRL N24 against the greedy on 5 big dense real graphs (121-160 vertices, never trained at this size)

CEVS on held-out real graphs, never used for training or for choosing anything (test set: the TEST half of the PACE 2021 graphs with 20-120 vertices + 4 social networks; training: crops of 21 train-half graphs; 6 other train-half graphs chose the checkpoint and the margin). Every game ran on one CPU core.
Gap = % above the proven optimum (ILP, 60 s), else above the best cost known among all players. W/T/L = per graph, lower cost wins; p = two-sided sign test. Base = the in-game greedy with an add penalty (tuned on the train half), the player SplitRL N24 learned to improve.

## Gap to the reference (mean over graphs)

| graphs | count | proven | GHCEVS (published) | in-game greedy | greedy best of 5 | greedy best of 10 | SplitRL N21 best of 5 (N22) | base greedy | base best of 5 | base best of 10 | base, same time as SplitRL best of 10 | greedy best of 5 + base best of 5 | **SplitRL N24 one run** | **SplitRL N24 best of 5** | **SplitRL N24 best of 10** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 5 | 0 | 374.74% | 110.55% | 26.31% | 26.28% | - | 29.00% | 28.41% | 25.90% | 25.46% | 26.31% | 15.04% | 10.33% | 9.63% |
| PACE action-seq | 2 | 0 | 355.38% | 69.21% | 65.70% | 65.70% | - | 68.50% | 67.11% | 60.93% | 60.93% | 65.70% | 32.81% | 22.32% | 20.64% |
| PACE jena | 3 | 0 | 387.65% | 138.12% | 0.05% | 0.00% | - | 2.66% | 2.60% | 2.54% | 1.82% | 0.05% | 3.19% | 2.33% | 2.29% |

## Total cost over the graphs (sum of operations)

| graphs | GHCEVS (published) | in-game greedy | greedy best of 5 | greedy best of 10 | SplitRL N21 best of 5 (N22) | base greedy | base best of 5 | base best of 10 | base, same time as SplitRL best of 10 | greedy best of 5 + base best of 5 | **SplitRL N24 one run** | **SplitRL N24 best of 5** | **SplitRL N24 best of 10** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 25861 | 23210 | 19402 | 19401 | - | 19848 | 19652 | 18788 | 18774 | 19402 | 11150 | 10820 | 10584 |
| PACE action-seq | 14843 | 17357 | 16876 | 16876 | - | 17267 | 17072 | 16210 | 16210 | 16876 | 8533 | 8231 | 7996 |
| PACE jena | 11018 | 5853 | 2526 | 2525 | - | 2581 | 2580 | 2578 | 2564 | 2526 | 2617 | 2589 | 2588 |

## Per graph wins / ties / losses (SplitRL N24 first)

| graphs | best10 vs base best10 | best10 vs base same time | best10 vs greedy best10 | best10 vs greedy+base 5+5 | best10 vs GHCEVS | best10 vs N21 best5 | one run vs base | one run vs greedy | one run vs GHCEVS |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 2/0/3 (p=1) | 2/0/3 (p=1) | 1/0/4 (p=0.38) | 1/0/4 (p=0.38) | 5/0/0 (p=0.062) | 0/0/0 (p=1) | 2/0/3 (p=1) | 2/0/3 (p=1) | 5/0/0 (p=0.062) |
| PACE action-seq | 1/0/1 (p=1) | 1/0/1 (p=1) | 1/0/1 (p=1) | 1/0/1 (p=1) | 2/0/0 (p=0.5) | 0/0/0 (p=1) | 1/0/1 (p=1) | 1/0/1 (p=1) | 2/0/0 (p=0.5) |
| PACE jena | 1/0/2 (p=1) | 1/0/2 (p=1) | 0/0/3 (p=0.25) | 0/0/3 (p=0.25) | 3/0/0 (p=0.25) | 0/0/0 (p=1) | 1/0/2 (p=1) | 1/0/2 (p=1) | 3/0/0 (p=0.25) |

## Time per graph (one CPU core)

GHCEVS 5.91 s, in-game greedy 1605.65 s, base 4411.74 s, base best of 10 41775.22 s, SplitRL N24 one run 429.44 s, best of 10 4764.25 s; base same time: 13 runs per graph on average. Invalid SplitRL episodes: 0.

## Per graph (cost = number of operations; * = proven optimum)

| graph | n | m | ILP | GHCEVS | greedy | greedy best10 | base | base best10 | base same time | N21 best5 | SplitRL one run | SplitRL best10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact059 (PACE jena) | 121 | 2174 | - | 2184 | 1093 | 1088 | 1092 | 1090 | 1090 |  | 1151 | 1123 |
| exact064 (PACE jena) | 129 | 3882 | - | 3951 | 4124 | 803 | 821 | 821 | 820 |  | 827 | 826 |
| exact068 (PACE jena) | 139 | 4513 | - | 4883 | 636 | 634 | 668 | 667 | 654 |  | 639 | 639 |
| exact074 (PACE action-seq) | 140 | 5550 | - | 5579 | 718 | 717 | 717 | 717 | 717 |  | 1146 | 1013 |
| exact087 (PACE action-seq) | 160 | 9200 | - | 9264 | 16639 | 16159 | 16550 | 15493 | 15493 |  | 7387 | 6983 |
