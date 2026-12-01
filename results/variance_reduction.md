# Variance reduction results

Seed 12345. Efficiency gain = (plain variance x plain time) / (technique variance x technique time); it accounts for the extra work per path.

## Task 1a: antithetic variates, European put

| N | Plain SE | Antithetic SE | SE ratio | Plain time (s) | Antithetic time (s) | Efficiency gain | Plain price | Antithetic price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.07232 | 0.05015 | 1.4x | 0.000 | 0.000 | 4.7x | 5.1545 | 5.0781 |
| 100,000 | 0.02274 | 0.01608 | 1.4x | 0.004 | 0.002 | 4.3x | 5.0868 | 5.0966 |
| 1,000,000 | 0.00718 | 0.00509 | 1.4x | 0.031 | 0.018 | 3.4x | 5.0650 | 5.0673 |
| 10,000,000 | 0.00227 | 0.00161 | 1.4x | 0.314 | 0.204 | 3.1x | 5.0761 | 5.0743 |

| Method | Paths for half-width < 0.005 | Estimated time (s) |
|---|---:|---:|
| Plain Monte Carlo | 7,932,994 | 0.25 |
| Antithetic | 3,972,448 | 0.08 |

![put](put_antithetic.png)

## Task 2a: geometric control variate, Asian call

Control coefficient beta ~ 1.037, correlation(arithmetic, geometric payoff) ~ 0.99956.

| N | Plain SE | Control variate SE | SE ratio | Plain time (s) | Control variate time (s) | Efficiency gain | Plain price | Control variate price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.08743 | 0.00265 | 33.0x | 0.014 | 0.016 | 930.7x | 7.2358 | 7.1683 |
| 100,000 | 0.02756 | 0.00082 | 33.6x | 0.139 | 0.159 | 991.1x | 7.1891 | 7.1655 |
| 1,000,000 | 0.00868 | 0.00026 | 33.8x | 1.408 | 1.604 | 1005.3x | 7.1580 | 7.1648 |

| Method | Paths for half-width < 0.005 | Estimated time (s) |
|---|---:|---:|
| Plain Monte Carlo | 11,584,850 | 16.31 |
| Control variate | 10,117 | 0.02 |

![asian](asian_control_variate.png)

## Task 2b: moment matching, Asian call

For each time step the random draws are rescaled (per independent batch) to have sample mean 0 and standard deviation 1. Paths inside a batch are dependent, so the standard error is computed from the spread of the batch means.

| N | Plain SE | Moment matching SE | SE ratio | Plain time (s) | Moment matching time (s) | Efficiency gain | Plain price | Moment matching price |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.08743 | 0.02788 | 3.1x | 0.014 | 0.015 | 9.0x | 7.2358 | 7.1541 |
| 100,000 | 0.02756 | 0.01408 | 2.0x | 0.138 | 0.161 | 3.3x | 7.1891 | 7.1644 |
| 1,000,000 | 0.00868 | 0.00392 | 2.2x | 1.414 | 1.592 | 4.4x | 7.1580 | 7.1667 |

| Method | Paths for half-width < 0.005 | Estimated time (s) |
|---|---:|---:|
| Plain Monte Carlo | 11,584,850 | 16.38 |
| Moment matching | 2,364,671 | 3.76 |

![asian mm](asian_moment_matching.png)

## Comparing all three Asian estimators, checked by repetition

Each method is run 200 times at N = 10,000. The spread of the 200 prices is the true standard error; it should match the SE a single run reports.

| Method | True SE (spread of runs) | Reported SE (avg) | Variance reduction vs plain | Bias (± its error) |
|---|---:|---:|---:|---:|
| Plain | 0.08762 | 0.08676 | 1.0x | -0.0033 ± 0.0062 |
| Moment matching | 0.03984 | 0.03480 | 4.8x | -0.0060 ± 0.0028 |
| Control variate | 0.00249 | 0.00256 | 1239.2x | -0.0001 ± 0.0002 |
