# M2: fresh start vs start from M1 (N17)

## Validation gap during training (%, lower is better)

| minute | fresh | warm (from M1) | greedy |
|---|---|---|---|
| 0.0 | 119.062 | 5.578 | 7.953 |
| 10.0 | 125.796 | 3.545 | 7.953 |
| 20.0 | 107.623 | 2.409 | 7.953 |
| 30.0 | 67.113 | 3.627 | 7.953 |
| 40.0 | 50.688 | 0.899 | 7.953 |
| 50.0 | 38.018 | 1.787 | 7.953 |
| 60.0 | 25.256 | 1.049 | 7.953 |
| 70.0 | 18.046 | 0.156 | 7.953 |
| 80.0 | 12.224 | 0.755 | 7.953 |
| 90.0 | 8.225 | -0.3 | 7.953 |
| 100.0 | 9.076 | -0.282 | 7.953 |
| 110.0 | 8.098 | -0.134 | 7.953 |
| 120.0 | 13.067 | -0.834 | 7.953 |
| 130.0 | 11.631 | 0.161 | 7.953 |
| 140.0 | 12.008 | -0.256 | 7.953 |
| 150.0 | 10.218 | 0.347 | 7.953 |
| 160.0 | 5.937 | -0.336 | 7.953 |
| 170.0 | 4.986 | 3.939 | 7.953 |
| 180.0 | 5.043 | -0.287 | 7.953 |

- **fresh**: matches greedy on validation at 160.0 min; best val gap 4.986% at 170.0 min
- **warm**: matches greedy on validation at 0.0 min; best val gap -0.834% at 120.0 min

## Test (100 graphs, 20-40 vertices)

| arm | start | learned gap | greedy gap | greedy best-6 gap | GHCEVS gap | vs greedy W/T/L (p) | vs greedy best-6 | vs GHCEVS | proven optima | M2 pass |
|---|---|---|---|---|---|---|---|---|---|---|
| fresh | random weights | 8.009 | 8.41 | 5.414 | 55.44 | 65/10/25 (3e-05) | 47/17/36 | 97/0/3 | 88 | True |
| warm | warm checkpoints/m1/best.pt | 1.398 | 9.717 | 6.638 | 57.197 | 87/11/2 (0.0) | 70/27/3 | 100/0/0 | 88 | True |
| zeroshot | zero-shot checkpoints/m1/best.pt | 5.119 | 8.558 | 5.554 | 55.655 | 65/10/25 (3e-05) | 45/21/34 | 99/0/1 | 88 | True |

## Paired per test graph (W/T/L of the first arm; lower cost wins)

- warm vs fresh: 64/29/7 (p=0.0000)
- fresh vs zeroshot: 34/26/40 (p=0.5614)
- warm vs zeroshot: 52/38/10 (p=0.0000)
