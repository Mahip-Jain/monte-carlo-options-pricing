# Variance reduction results

Seed 12345. Efficiency gain = (plain variance x plain time) / (technique variance x technique time); it accounts for the extra work per path.

## Task 1a: antithetic variates, European put

| N | Plain SE | Antithetic SE | SE ratio | Plain time (s) | Antithetic time (s) | Efficiency gain | Plain price | Antithetic price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.07232 | 0.05015 | 1.4x | 0.000 | 0.000 | 3.6x | 5.1545 | 5.0781 |
| 100,000 | 0.02274 | 0.01608 | 1.4x | 0.003 | 0.002 | 3.3x | 5.0868 | 5.0966 |
| 1,000,000 | 0.00718 | 0.00509 | 1.4x | 0.027 | 0.018 | 3.1x | 5.0650 | 5.0673 |
| 10,000,000 | 0.00227 | 0.00161 | 1.4x | 0.273 | 0.192 | 2.8x | 5.0761 | 5.0743 |

| Method | Paths for half-width < 0.005 | Estimated time (s) |
|---|---:|---:|
| Plain Monte Carlo | 7,932,994 | 0.22 |
| Antithetic | 3,972,448 | 0.08 |

![put](put_antithetic.png)

## Task 2a: geometric control variate, Asian call

Control coefficient beta ~ 1.037, correlation(arithmetic, geometric payoff) ~ 0.99956.

| N | Plain SE | Control variate SE | SE ratio | Plain time (s) | Control variate time (s) | Efficiency gain | Plain price | Control variate price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.08743 | 0.00265 | 33.0x | 0.014 | 0.016 | 936.6x | 7.2358 | 7.1683 |
| 100,000 | 0.02756 | 0.00082 | 33.6x | 0.136 | 0.157 | 983.8x | 7.1891 | 7.1655 |
| 1,000,000 | 0.00868 | 0.00026 | 33.8x | 1.389 | 1.615 | 985.2x | 7.1580 | 7.1648 |

| Method | Paths for half-width < 0.005 | Estimated time (s) |
|---|---:|---:|
| Plain Monte Carlo | 11,584,850 | 16.09 |
| Control variate | 10,117 | 0.02 |

![asian](asian_control_variate.png)
