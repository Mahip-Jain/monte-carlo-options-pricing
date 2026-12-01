import math

import numpy as np
import pytest

from american import (
    basis_functions,
    bbs_american_put,
    bbsr_american_put,
    lsm_american_put,
)
from main import black_scholes_put

S0, K, T, r, q, sigma = 100, 100, 1 / 12, 0.04, 0.02, 0.2


@pytest.fixture(autouse=True)
def fixed_seed():
    np.random.seed(12345)


# ---------------- BBSR benchmark ----------------

def test_bbsr_is_converged():
    coarse = bbsr_american_put(S0, K, T, r, q, sigma, n=1000)
    fine = bbsr_american_put(S0, K, T, r, q, sigma, n=4000)
    assert coarse == pytest.approx(fine, abs=1e-4)


def test_bbsr_beats_plain_bbs_convergence():
    reference = bbsr_american_put(S0, K, T, r, q, sigma, n=8000)
    bbs_error = abs(bbs_american_put(S0, K, T, r, q, sigma, 200) - reference)
    bbsr_error = abs(bbsr_american_put(S0, K, T, r, q, sigma, 200) - reference)
    assert bbsr_error < bbs_error


def test_american_put_is_worth_at_least_european_put():
    american = bbsr_american_put(S0, K, T, r, q, sigma)
    european = black_scholes_put(S0, K, T, r, q, sigma)
    assert american > european
    assert american - european < 0.05   # early-exercise premium is small here


def test_bbsr_deep_in_the_money_is_intrinsic_value():
    # r > q and deep in the money: exercising immediately is optimal
    assert bbsr_american_put(50, 100, T, r, q, sigma) == pytest.approx(50, abs=1e-6)


def test_bbsr_rejects_odd_n():
    with pytest.raises(ValueError):
        bbsr_american_put(S0, K, T, r, q, sigma, n=999)


# ---------------- Basis functions ----------------

def test_monomial_basis():
    X = basis_functions(np.array([100.0, 200.0]), 100, 3, "monomial")
    assert X.shape == (2, 3)
    assert X[:, 0] == pytest.approx([1, 1])
    assert X[:, 1] == pytest.approx([1, 2])
    assert X[:, 2] == pytest.approx([1, 4])


def test_laguerre_basis_known_values_at_x_equal_one():
    # x = 1: e^{-1/2} * [L0, L1, L2, L3] = e^{-1/2} * [1, 0, -1/2, -2/3]
    X = basis_functions(np.array([100.0]), 100, 4, "laguerre")
    w = math.exp(-0.5)
    assert X[0] == pytest.approx([w, 0.0, -0.5 * w, -2 / 3 * w])


def test_unknown_basis_raises():
    with pytest.raises(ValueError):
        basis_functions(np.array([100.0]), 100, 3, "chebyshev")


# ---------------- Longstaff-Schwartz ----------------

def test_lsm_output_structure():
    N_, M_, K_, price, se, lower, upper, runtime = lsm_american_put(
        S0, K, T, r, q, sigma, N=20_000, M=20, num_regressors=3
    )
    assert (N_, M_, K_) == (20_000, 20, 3)
    assert price > 0 and se > 0 and runtime >= 0
    assert lower == pytest.approx(price - 1.96 * se)
    assert upper == pytest.approx(price + 1.96 * se)


def test_lsm_close_to_bbsr_benchmark():
    benchmark = bbsr_american_put(S0, K, T, r, q, sigma)
    _, _, _, price, se, *_ = lsm_american_put(S0, K, T, r, q, sigma, N=400_000, M=50)
    # LSM with M exercise dates is slightly below the true American price (fewer
    # chances to exercise), so allow a small allowance on top of sampling noise.
    assert abs(price - benchmark) < 4 * se + 0.005


def test_lsm_at_least_european_value_up_to_noise():
    european = black_scholes_put(S0, K, T, r, q, sigma)
    _, _, _, price, se, *_ = lsm_american_put(S0, K, T, r, q, sigma, N=400_000, M=50)
    assert price > european - 4 * se


def test_lsm_deep_in_the_money_returns_intrinsic_value():
    _, _, _, price, *_ = lsm_american_put(50, 100, T, r, q, sigma, N=20_000, M=20)
    assert price == pytest.approx(50, abs=0.05)


def test_lsm_never_below_immediate_exercise():
    _, _, _, price, *_ = lsm_american_put(90, 100, T, r, q, sigma, N=5_000, M=10)
    assert price >= 10 - 1e-12


def test_lsm_laguerre_and_monomial_agree():
    _, _, _, p1, se1, *_ = lsm_american_put(S0, K, T, r, q, sigma, N=200_000, M=50, basis="laguerre")
    _, _, _, p2, se2, *_ = lsm_american_put(S0, K, T, r, q, sigma, N=200_000, M=50, basis="monomial")
    assert abs(p1 - p2) < 4 * math.sqrt(se1**2 + se2**2)


def test_lsm_single_exercise_date_is_european():
    # M = 1: only exercise at maturity -> European put
    european = black_scholes_put(S0, K, T, r, q, sigma)
    _, _, _, price, se, *_ = lsm_american_put(S0, K, T, r, q, sigma, N=400_000, M=1)
    assert abs(price - european) < 4 * se
