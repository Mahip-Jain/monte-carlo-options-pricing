# Monte Carlo Options Pricing

Monte Carlo simulation methods for pricing European, Asian, and American options, with convergence analysis and variance reduction techniques.

## Current Progress

- European put option pricing
- Black-Scholes benchmark comparison
- Standard error and 95% confidence intervals
- Asian arithmetic-average call option pricing (memory-safe chunked simulation)
- Convergence study with tables and plots for Tasks 1 and 2 (`results/`)
- Antithetic variates for the European put (Task 1a)
- Geometric-Asian control variate for the Asian call (Task 2a)
- Moment matching for the Asian call (Task 2b), with a batch-based standard error
- American put via Longstaff-Schwartz (Task 3): `american.py`, with a study of N, M and the
  number of regressors K in `american_study.py`
- BBSR binomial benchmark for the American put (Task 3a)

## Usage

```bash
pip install -r requirements.txt
python main.py                # one run of each pricer
python convergence.py         # convergence tables + plots -> results/ (~1 min)
python variance_reduction.py  # plain vs antithetic / control variate -> results/
python american_study.py      # Longstaff-Schwartz N, M, K study -> results/ (~5 min)
python poster_figures.py      # poster figures (PNG + SVG) -> poster_assets/
pytest                        # tests
```

## Accuracy note

Plain Monte Carlo needs about 2 million paths for the put's 95% CI half-width to fall under
1 cent (the cent-accuracy test uses 4 million for headroom), and about 8 million for half a
cent (see `results/convergence.md`). Variance reduction aims to reach this with fewer paths.
