# Convergence results

Seed 12345. 'Accurate to the cent' is taken to mean the 95% CI half-width (1.96 x SE) is below 0.005.

## Task 1: European put

Params: {'S0': 100, 'K': 100, 'T': 0.5, 'r': 0.04, 'q': 0.02, 'sigma': 0.2}

| N | Price | Std Error | 95% CI | Exact (BS) | Abs Error | CI covers? | Runtime (s) |
|---:|---:|---:|:---:|---:|---:|:---:|---:|
| 100 | 4.9606 | 0.74693 | (3.4966, 6.4246) | 5.0746 | 0.11407 | yes | 0.001 |
| 1,000 | 5.0472 | 0.21705 | (4.6218, 5.4727) | 5.0746 | 0.02740 | yes | 0.000 |
| 10,000 | 5.1545 | 0.07232 | (5.0127, 5.2962) | 5.0746 | 0.07984 | yes | 0.000 |
| 100,000 | 5.0868 | 0.02274 | (5.0422, 5.1313) | 5.0746 | 0.01214 | yes | 0.004 |
| 1,000,000 | 5.0650 | 0.00718 | (5.0509, 5.0791) | 5.0746 | 0.00962 | yes | 0.029 |
| 10,000,000 | 5.0761 | 0.00227 | (5.0716, 5.0805) | 5.0746 | 0.00143 | yes | 0.306 |

Estimated N for half-width < 0.005 with plain Monte Carlo: **7,932,994**

![put](put_convergence.png)

## Task 2: Asian call

Params: {'S0': 100, 'K': 100, 'T': 1, 'r': 0.1, 'q': 0, 'sigma': 0.2, 'm': 50}

Reference price (no closed form): 7.16476 (SE 0.00008). It comes from the geometric control-variate estimator with 10,000,000 paths and its own seed, so it is about 25x more precise than a plain run of the same size.

| N | Price | Std Error | 95% CI | Reference | Abs Error | CI covers? | Runtime (s) |
|---:|---:|---:|:---:|---:|---:|:---:|---:|
| 1,000 | 7.1275 | 0.28238 | (6.5741, 7.6810) | 7.1648 | 0.03723 | yes | 0.001 |
| 10,000 | 7.2358 | 0.08743 | (7.0644, 7.4071) | 7.1648 | 0.07102 | yes | 0.015 |
| 100,000 | 7.1891 | 0.02756 | (7.1350, 7.2431) | 7.1648 | 0.02431 | yes | 0.137 |
| 1,000,000 | 7.1580 | 0.00868 | (7.1410, 7.1751) | 7.1648 | 0.00671 | yes | 1.396 |
| 10,000,000 | 7.1633 | 0.00275 | (7.1579, 7.1687) | 7.1648 | 0.00149 | yes | 13.839 |

Estimated N for half-width < 0.005 with plain Monte Carlo: **11,593,248**

![asian](asian_convergence.png)
