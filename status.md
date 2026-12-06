# N25 big dense graphs — 2026-12-06 22:21 (FINISHED, 647 min since start)

## Machine
```
 22:21:57 up 9 days, 10:19,  1 user,  load average: 1.01, 1.47, 2.62
               total        used        free      shared  buff/cache   available
Mem:              15           0          13           0           1          14
GPU: 0 %, 553 MiB, 20470 MiB, 23
python processes: 0
0
```

## results/n25_eval_greedy.log (last 15 lines)
```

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

```

## results/n25_eval_quick.log (last 15 lines)
```

## Time per graph (one CPU core)

GHCEVS 5.91 s, in-game greedy nan s, base 4411.74 s, base best of 10 41775.22 s, SplitRL N24 one run 429.44 s, best of 10 4764.25 s; base same time: 13 runs per graph on average. Invalid SplitRL episodes: 0.

## Per graph (cost = number of operations; * = proven optimum)

| graph | n | m | ILP | GHCEVS | greedy | greedy best10 | base | base best10 | base same time | N21 best5 | SplitRL one run | SplitRL best10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact059 (PACE jena) | 121 | 2174 | - | 2184 |  |  | 1092 | 1090 | 1090 |  | 1151 | 1123 |
| exact064 (PACE jena) | 129 | 3882 | - | 3951 |  |  | 821 | 821 | 820 |  | 827 | 826 |
| exact068 (PACE jena) | 139 | 4513 | - | 4883 |  |  | 668 | 667 | 654 |  | 639 | 639 |
| exact074 (PACE action-seq) | 140 | 5550 | - | 5579 |  |  | 717 | 717 | 717 |  | 1146 | 1013 |
| exact087 (PACE action-seq) | 160 | 9200 | - | 9264 |  |  | 16550 | 15493 | 15493 |  | 7387 | 6983 |

```

## results/n25_run.log (last 15 lines)
```
== [18:22] step 2: in-game greedy (log results/n25_eval_greedy.log) ==
exact087 n=160: GHCEVS 9264 greedy 16639 (best5 16159) | base 16550 best10 15493 same-time 15493 (10 runs) | N24 7387 best10 6983 (22236 s) | ILP 
exact074 n=140: GHCEVS 5579 greedy 718 (best5 717) | base 717 best10 717 same-time 717 (12 runs) | N24 1146 best10 1013 (554 s) | ILP 
exact068 n=139: GHCEVS 4883 greedy 636 (best5 635) | base 668 best10 667 same-time 654 (17 runs) | N24 639 best10 639 (409 s) | ILP 
exact064 n=129: GHCEVS 3951 greedy 4124 (best5 803) | base 821 best10 821 same-time 820 (14 runs) | N24 827 best10 826 (301 s) | ILP 
exact059 n=121: GHCEVS 2184 greedy 1093 (best5 1088) | base 1092 best10 1090 same-time 1090 (12 runs) | N24 1151 best10 1123 (322 s) | ILP 
| exact059 (PACE jena) | 121 | 2174 | - | 2184 | 1093 | 1088 | 1092 | 1090 | 1090 |  | 1151 | 1123 |
| exact064 (PACE jena) | 129 | 3882 | - | 3951 | 4124 | 803 | 821 | 821 | 820 |  | 827 | 826 |
| exact068 (PACE jena) | 139 | 4513 | - | 4883 | 636 | 634 | 668 | 667 | 654 |  | 639 | 639 |
| exact074 (PACE action-seq) | 140 | 5550 | - | 5579 | 718 | 717 | 717 | 717 | 717 |  | 1146 | 1013 |
| exact087 (PACE action-seq) | 160 | 9200 | - | 9264 | 16639 | 16159 | 16550 | 15493 | 15493 |  | 7387 | 6983 |
Created autostash: c8cecce
Applied autostash.
[22:21] results pushed
ALL DONE [22:21]
```

## results/n25_smoke.log (last 15 lines)
```
| graphs | best10 vs base best10 | best10 vs base same time | best10 vs greedy best10 | best10 vs greedy+base 5+5 | best10 vs GHCEVS | best10 vs N21 best5 | one run vs base | one run vs greedy | one run vs GHCEVS |
|---|---|---|---|---|---|---|---|---|---|---|
| all | 0/0/1 (p=1) | 0/0/1 (p=1) | 0/0/1 (p=1) | 0/0/1 (p=1) | 1/0/0 (p=1) | 0/0/0 (p=1) | 0/0/1 (p=1) | 0/0/1 (p=1) | 1/0/0 (p=1) |
| PACE jena | 0/0/1 (p=1) | 0/0/1 (p=1) | 0/0/1 (p=1) | 0/0/1 (p=1) | 1/0/0 (p=1) | 0/0/0 (p=1) | 0/0/1 (p=1) | 0/0/1 (p=1) | 1/0/0 (p=1) |

## Time per graph (one CPU core)

GHCEVS 0.40 s, in-game greedy 8.14 s, base 9.88 s, base best of 10 9.88 s, SplitRL N24 one run 6.62 s, best of 10 6.62 s; base same time: 1 runs per graph on average. Invalid SplitRL episodes: 0.

## Per graph (cost = number of operations; * = proven optimum)

| graph | n | m | ILP | GHCEVS | greedy | greedy best10 | base | base best10 | base same time | N21 best5 | SplitRL one run | SplitRL best10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| exact059 (PACE jena) | 121 | 2174 | - | 2184 | 1093 | 1093 | 1092 | 1092 | 1092 |  | 1151 | 1151 |

```

## Error lines (all watched files)
```
```
