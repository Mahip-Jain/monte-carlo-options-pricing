import math
import time

import numpy as np
import pytest

from main import (
    black_scholes_put,
    monte_carlo_put,
    monte_carlo_asian_call,
    monte_carlo_put_antithetic,
    geometric_asian_call_price,
    monte_carlo_asian_call_control_variate,
    monte_carlo_asian_call_moment_matching,
    ASIAN_REFERENCE_PRICE,
    ASIAN_REFERENCE_SE,
)


S0 = 100
K = 100
T = 0.5
r = 0.04
q = 0.02
sigma = 0.2

EXACT_PRICE = black_scholes_put(S0, K, T, r, q, sigma)


@pytest.fixture(autouse=True)
def fixed_seed():
    np.random.seed(12345)


def test_black_scholes_put_matches_known_values():
    assert black_scholes_put(42, 40, 0.5, 0.10, 0.0, 0.2) == pytest.approx(0.8086, abs=1e-4)

    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    call = (
        S0 * math.exp(-q * T) * 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
        - K * math.exp(-r * T) * 0.5 * (1 + math.erf(d2 / math.sqrt(2)))
    )
    parity = S0 * math.exp(-q * T) - K * math.exp(-r * T)
    assert call - EXACT_PRICE == pytest.approx(parity, abs=1e-10)


def test_monte_carlo_converges_as_n_increases():
    sample_sizes = [1_000, 10_000, 100_000, 1_000_000]
    results = [monte_carlo_put(S0, K, T, r, q, sigma, N) for N in sample_sizes]

    for i, (N, price, se, lower, upper, exact, abs_err, _) in enumerate(results):
        assert N == sample_sizes[i]
        assert exact == pytest.approx(EXACT_PRICE)
        assert abs_err == pytest.approx(abs(price - EXACT_PRICE))
        assert lower == pytest.approx(price - 1.96 * se)
        assert upper == pytest.approx(price + 1.96 * se)
        assert abs_err < 4 * se

    std_errors = [res[2] for res in results]
    for prev, curr in zip(std_errors, std_errors[1:]):
        assert prev / curr == pytest.approx(math.sqrt(10), rel=0.15)


@pytest.mark.parametrize("N", [10, 100, 1_000, 10_000, 100_000, 1_000_000])
def test_monte_carlo_different_sample_sizes(N):
    sample_size, price, se, lower, upper, _, abs_err, runtime = monte_carlo_put(
        S0, K, T, r, q, sigma, N
    )

    assert sample_size == N
    assert price >= 0
    assert se > 0
    assert lower < price < upper
    assert runtime >= 0
    assert price <= K * math.exp(-r * T)
    assert abs_err < 4 * se


def test_monte_carlo_accurate_to_the_cent():
    # SE ~ 0.0227 at N=100k, so N=4M gives SE ~ 0.0036 and a 95% CI
    # half-width under 1 cent (about 2M is the bare minimum; 4M leaves headroom)
    N = 4_000_000
    _, price, se, lower, upper, _, abs_err, _ = monte_carlo_put(S0, K, T, r, q, sigma, N)

    assert 1.96 * se < 0.01
    assert lower <= EXACT_PRICE <= upper
    assert abs_err < 0.01
    assert round(price, 2) == pytest.approx(round(EXACT_PRICE, 2), abs=0.01)


def test_computational_time():
    _, _, _, _, _, _, _, runtime_small = monte_carlo_put(S0, K, T, r, q, sigma, 100_000)
    _, _, _, _, _, _, _, runtime_large = monte_carlo_put(S0, K, T, r, q, sigma, 1_000_000)

    assert runtime_small > 0
    assert runtime_large > 0

    assert runtime_large < 10.0

    start = time.perf_counter()
    *_, reported = monte_carlo_put(S0, K, T, r, q, sigma, 1_000_000)
    wall = time.perf_counter() - start
    assert reported <= wall + 1e-3


# ---------------- Asian call (Task 2) ----------------

ASIAN = dict(S0=100, K=100, T=1, r=0.10, q=0, sigma=0.20)
M = 50
# High-accuracy control-variate reference (7.16476, SE 0.00008), defined in main.py
ASIAN_REFERENCE = ASIAN_REFERENCE_PRICE


def test_asian_zero_volatility_matches_closed_form():
    # With sigma ~ 0 the stock grows deterministically, so the price is exact:
    # e^{-rT} * max(mean_i S0 e^{(r-q) t_i} - K, 0)
    p = dict(ASIAN, sigma=1e-9)
    _, _, price, *_ = monte_carlo_asian_call(N=1_000, m=M, **p)
    dt = p["T"] / M
    avg = np.mean([p["S0"] * math.exp((p["r"] - p["q"]) * dt * i) for i in range(1, M + 1)])
    expected = math.exp(-p["r"] * p["T"]) * max(avg - p["K"], 0)
    assert price == pytest.approx(expected, abs=1e-6)


def test_asian_output_structure_and_ci():
    N, m, price, se, lower, upper, runtime = monte_carlo_asian_call(N=50_000, m=M, **ASIAN)
    assert (N, m) == (50_000, M)
    assert se > 0 and runtime >= 0
    assert lower == pytest.approx(price - 1.96 * se)
    assert upper == pytest.approx(price + 1.96 * se)


def test_asian_close_to_reference_price():
    _, _, price, se, *_ = monte_carlo_asian_call(N=1_000_000, m=M, **ASIAN)
    assert abs(price - ASIAN_REFERENCE) < 4 * se


def test_asian_standard_error_scales_like_one_over_root_n():
    _, _, _, se_small, *_ = monte_carlo_asian_call(N=10_000, m=M, **ASIAN)
    _, _, _, se_large, *_ = monte_carlo_asian_call(N=1_000_000, m=M, **ASIAN)
    assert se_small / se_large == pytest.approx(10.0, rel=0.15)


def test_asian_chunking_does_not_change_the_answer_statistically():
    _, _, price, se, *_ = monte_carlo_asian_call(N=200_000, m=M, chunk_size=7_001, **ASIAN)
    assert abs(price - ASIAN_REFERENCE) < 4 * se


def test_asian_is_cheaper_than_european_call_on_same_terms():
    # Averaging reduces volatility, so an Asian call is worth less than a European call.
    d1 = (math.log(1) + (ASIAN["r"] + 0.5 * ASIAN["sigma"] ** 2) * 1) / ASIAN["sigma"]
    d2 = d1 - ASIAN["sigma"]
    cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    european = 100 * cdf(d1) - 100 * math.exp(-ASIAN["r"]) * cdf(d2)
    _, _, price, *_ = monte_carlo_asian_call(N=200_000, m=M, **ASIAN)
    assert price < european


# ---------------- Variance reduction (Tasks 1a and 2a) ----------------

def test_antithetic_put_is_accurate_and_has_valid_outputs():
    N, price, se, lower, upper, exact, abs_err, runtime = monte_carlo_put_antithetic(
        S0, K, T, r, q, sigma, 1_000_000
    )
    assert N == 1_000_000
    assert exact == pytest.approx(EXACT_PRICE)
    assert lower == pytest.approx(price - 1.96 * se)
    assert upper == pytest.approx(price + 1.96 * se)
    assert abs_err < 4 * se
    assert runtime >= 0


def test_antithetic_reduces_standard_error_at_equal_path_count():
    N = 400_000
    _, _, se_plain, *_ = monte_carlo_put(S0, K, T, r, q, sigma, N)
    _, _, se_anti, *_ = monte_carlo_put_antithetic(S0, K, T, r, q, sigma, N)
    assert se_anti < 0.9 * se_plain


def test_antithetic_rejects_odd_sample_size():
    with pytest.raises(ValueError):
        monte_carlo_put_antithetic(S0, K, T, r, q, sigma, 1_001)


def test_geometric_asian_closed_form_zero_volatility():
    # sigma -> 0: G is deterministic, price is exact
    p = dict(ASIAN, sigma=1e-9)
    dt = p["T"] / M
    log_g = np.mean([math.log(p["S0"]) + (p["r"] - p["q"]) * dt * i for i in range(1, M + 1)])
    expected = math.exp(-p["r"] * p["T"]) * max(math.exp(log_g) - p["K"], 0)
    assert geometric_asian_call_price(m=M, **p) == pytest.approx(expected, abs=1e-6)


def test_geometric_asian_closed_form_matches_simulation():
    N = 400_000
    dt = ASIAN["T"] / M
    Z = np.random.normal(0, 1, (N, M))
    log_g = math.log(ASIAN["S0"]) + np.cumsum(
        (ASIAN["r"] - ASIAN["q"] - 0.5 * ASIAN["sigma"] ** 2) * dt
        + ASIAN["sigma"] * math.sqrt(dt) * Z, axis=1
    ).mean(axis=1)
    pay = math.exp(-ASIAN["r"] * ASIAN["T"]) * np.maximum(np.exp(log_g) - ASIAN["K"], 0)
    se = pay.std(ddof=1) / math.sqrt(N)
    assert abs(pay.mean() - geometric_asian_call_price(m=M, **ASIAN)) < 4 * se


def test_geometric_asian_is_below_arithmetic_asian():
    # AM-GM inequality: geometric average <= arithmetic average
    assert geometric_asian_call_price(m=M, **ASIAN) < ASIAN_REFERENCE


def test_control_variate_asian_is_unbiased_and_much_more_precise():
    N = 200_000
    _, m, price, se, lower, upper, runtime, beta, corr = monte_carlo_asian_call_control_variate(
        N=N, m=M, **ASIAN
    )
    assert m == M
    assert lower == pytest.approx(price - 1.96 * se)
    assert upper == pytest.approx(price + 1.96 * se)
    # the reference has its own (tiny) standard error
    assert abs(price - ASIAN_REFERENCE) < 4 * math.sqrt(se**2 + ASIAN_REFERENCE_SE**2)
    assert corr > 0.99
    assert 0.9 < beta < 1.2

    _, _, _, se_plain, *_ = monte_carlo_asian_call(N=N, m=M, **ASIAN)
    assert se < se_plain / 10


def test_control_variate_asian_chunking_consistent():
    _, _, price, se, *_ = monte_carlo_asian_call_control_variate(
        N=100_000, m=M, chunk_size=7_001, **ASIAN
    )
    assert abs(price - ASIAN_REFERENCE) < 4 * math.sqrt(se**2 + ASIAN_REFERENCE_SE**2)


# ---------------- Moment matching (Task 2b) ----------------

def test_moment_matching_output_structure_and_ci():
    N, m, price, se, lower, upper, runtime = monte_carlo_asian_call_moment_matching(
        N=100_000, m=M, **ASIAN
    )
    assert (N, m) == (100_000, M)
    assert se > 0 and runtime >= 0
    assert lower == pytest.approx(price - 1.96 * se)
    assert upper == pytest.approx(price + 1.96 * se)


def test_moment_matching_zero_volatility_matches_closed_form():
    p = dict(ASIAN, sigma=1e-9)
    dt = p["T"] / M
    avg = np.mean([p["S0"] * math.exp((p["r"] - p["q"]) * dt * i) for i in range(1, M + 1)])
    expected = math.exp(-p["r"] * p["T"]) * max(avg - p["K"], 0)
    _, _, price, *_ = monte_carlo_asian_call_moment_matching(N=1_000, m=M, **p)
    assert price == pytest.approx(expected, abs=1e-6)


def test_moment_matching_close_to_reference_price():
    _, _, price, se, *_ = monte_carlo_asian_call_moment_matching(N=1_000_000, m=M, **ASIAN)
    assert abs(price - ASIAN_REFERENCE) < 4 * se


def test_moment_matching_reduces_true_spread_and_reports_honest_se():
    # Repeat each estimator many times: the spread of the prices is the TRUE standard error.
    R, N = 40, 10_000
    plain = [monte_carlo_asian_call(N=N, m=M, **ASIAN)[2] for _ in range(R)]
    runs = [monte_carlo_asian_call_moment_matching(N=N, m=M, **ASIAN) for _ in range(R)]
    mm_prices = [x[2] for x in runs]
    mm_reported = np.mean([x[3] for x in runs])

    true_plain = np.std(plain, ddof=1)
    true_mm = np.std(mm_prices, ddof=1)
    assert true_mm < 0.7 * true_plain            # real variance reduction
    assert mm_reported == pytest.approx(true_mm, rel=0.4)   # and the reported SE is not misleading
