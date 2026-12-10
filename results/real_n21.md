# SplitRL on real-world graphs (n21)

SplitRL was trained only on synthetic graphs and is used here as it is (no training on these graphs).
PACE = PACE 2021 Cluster Editing instances (built from real data); social = classic networks shipped with networkx.
Gap = % above the proven optimum, else above the best cost known. W/T/L = per graph, lower cost wins; p = sign test.

## cevs (heuristic: GHCEVS)

| graphs | count | exact solved | SplitRL | SplitRL best-k | heuristic | in-game greedy | SplitRL vs heuristic | best-k vs heuristic | s/graph SplitRL / best-k / heuristic |
|---|---|---|---|---|---|---|---|---|---|
| all | 59 | 10 | 167.75% | **88.97%** | 153.58% | 15.50% | 27/1/31 (p=0.694) | 33/1/25 (p=0.358) | 33.97 / 218.16 / 0.213 |
| PACE action-seq | 52 | 6 | 177.12% | **89.37%** | 164.41% | 17.25% | 24/1/27 (p=0.78) | 30/1/21 (p=0.262) | 29.68 / 193.52 / 0.216 |
| PACE jena | 3 | 0 | 193.68% | **165.42%** | 115.86% | 0.00% | 1/0/2 (p=1) | 1/0/2 (p=1) | 90.59 / 580.79 / 0.436 |
| social | 4 | 4 | 26.42% | **26.42%** | 41.09% | 4.28% | 2/0/2 (p=1) | 2/0/2 (p=1) | 47.37 / 266.50 / 0.002 |

Per graph (cost = number of edits; * = proven optimum):

| graph | n | m | exact | heuristic | SplitRL | best-k |
|---|---|---|---|---|---|---|
| exact002 (PACE action-seq) | 20 | 68 | 7* | 7 | 7 | 7 |
| exact003 (PACE action-seq) | 20 | 73 | 35* | 66 | 57 | 57 |
| exact004 (PACE action-seq) | 20 | 75 | 32* | 68 | 42 | 42 |
| exact005 (PACE action-seq) | 20 | 97 | 34* | 79 | 146 | 146 |
| exact006 (PACE action-seq) | 20 | 113 | 9* | 37 | 9 | 9 |
| exact007 (PACE action-seq) | 30 | 147 | 72* | 146 | 99 | 99 |
| exact008 (PACE action-seq) | 30 | 172 | - | 158 | 100 | 100 |
| exact009 (PACE action-seq) | 30 | 175 | - | 163 | 102 | 102 |
| exact010 (PACE action-seq) | 30 | 235 | - | 162 | 21 | 16 |
| exact011 (PACE action-seq) | 30 | 291 | - | 176 | 168 | 168 |
| exact012 (PACE action-seq) | 40 | 283 | - | 276 | 149 | 149 |
| exact013 (PACE action-seq) | 40 | 297 | - | 293 | 405 | 405 |
| exact014 (PACE action-seq) | 40 | 311 | - | 302 | 86 | 84 |
| exact015 (PACE action-seq) | 40 | 360 | - | 360 | 294 | 294 |
| exact016 (PACE action-seq) | 40 | 430 | - | 448 | 117 | 117 |
| exact017 (PACE action-seq) | 50 | 385 | - | 361 | 339 | 339 |
| exact018 (PACE action-seq) | 50 | 446 | - | 380 | 150 | 120 |
| exact019 (PACE action-seq) | 50 | 489 | - | 499 | 453 | 453 |
| exact020 (PACE action-seq) | 50 | 707 | - | 514 | 183 | 183 |
| exact021 (PACE action-seq) | 50 | 872 | - | 852 | 540 | 332 |
| exact022 (PACE action-seq) | 60 | 618 | - | 551 | 461 | 461 |
| exact023 (PACE action-seq) | 60 | 676 | - | 668 | 345 | 284 |
| exact024 (PACE action-seq) | 60 | 677 | - | 676 | 1105 | 1066 |
| exact025 (PACE action-seq) | 60 | 1053 | - | 1059 | 1334 | 1329 |
| exact026 (PACE action-seq) | 60 | 1221 | - | 969 | 2227 | 660 |
| exact027 (PACE action-seq) | 70 | 795 | - | 783 | 470 | 470 |
| exact028 (PACE action-seq) | 70 | 821 | - | 812 | 1589 | 1290 |
| exact029 (PACE action-seq) | 70 | 1011 | - | 978 | 1870 | 1319 |
| exact030 (PACE action-seq) | 70 | 1522 | - | 1539 | 287 | 287 |
| exact031 (PACE action-seq) | 70 | 1596 | - | 1296 | 588 | 547 |
| exact032 (PACE action-seq) | 80 | 865 | - | 847 | 1780 | 1301 |
| exact033 (PACE action-seq) | 80 | 1348 | - | 1335 | 2934 | 2524 |
| exact034 (PACE action-seq) | 80 | 1500 | - | 1507 | 2877 | 2503 |
| exact035 (PACE action-seq) | 80 | 1831 | - | 1833 | 3943 | 3065 |
| exact036 (PACE action-seq) | 80 | 2127 | - | 2119 | 4064 | 1023 |
| exact037 (PACE action-seq) | 90 | 1330 | - | 1348 | 1821 | 971 |
| exact038 (PACE action-seq) | 90 | 1410 | - | 1405 | 2806 | 2317 |
| exact039 (PACE action-seq) | 90 | 1456 | - | 1394 | 668 | 668 |
| exact040 (PACE action-seq) | 90 | 2182 | - | 2187 | 4969 | 3703 |
| exact041 (PACE action-seq) | 90 | 2319 | - | 2457 | 204 | 201 |
| exact042 (PACE action-seq) | 100 | 1563 | - | 1570 | 3018 | 2700 |
| exact043 (PACE action-seq) | 100 | 1624 | - | 1635 | 3058 | 2504 |
| exact044 (PACE action-seq) | 100 | 1829 | - | 1837 | 3506 | 2192 |
| exact045 (PACE action-seq) | 100 | 1981 | - | 1991 | 3793 | 2786 |
| exact046 (PACE action-seq) | 100 | 2423 | - | 2422 | 4840 | 1420 |
| exact047 (PACE action-seq) | 100 | 3274 | - | 3267 | 7036 | 2634 |
| exact048 (PACE jena) | 113 | 881 | - | 851 | 506 | 506 |
| exact049 (PACE jena) | 113 | 1896 | - | 1942 | 2240 | 2240 |
| exact050 (PACE jena) | 113 | 3848 | - | 3886 | 8182 | 6861 |
| exact051 (PACE action-seq) | 120 | 2251 | - | 2277 | 4477 | 3899 |
| exact052 (PACE action-seq) | 120 | 2448 | - | 2366 | 4578 | 3786 |
| exact053 (PACE action-seq) | 120 | 2588 | - | 2606 | 5202 | 4416 |
| exact054 (PACE action-seq) | 120 | 2899 | - | 2902 | 4143 | 4143 |
| exact055 (PACE action-seq) | 120 | 3723 | - | 3742 | 7947 | 6715 |
| exact056 (PACE action-seq) | 120 | 4877 | - | 4864 | 11445 | 2820 |
| karate club (social) | 34 | 78 | 46* | 61 | 50 | 50 |
| Les Miserables (social) | 77 | 254 | 83* | 173 | 91 | 91 |
| Florentine families (social) | 15 | 20 | 10* | 11 | 13 | 13 |
| Davis southern women (social) | 32 | 89 | 75* | 85 | 118 | 118 |

