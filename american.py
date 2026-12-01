"""Task 3: American put option.

  - lsm_american_put:  Longstaff-Schwartz least-squares Monte Carlo (Task 3)
  - bbsr_american_put: Binomial Black-Scholes with Richardson extrapolation
                       (Broadie-Detemple 1996), used as an accurate benchmark (3a)
"""
import math
import time

import numpy as np

from main import black_scholes_put, normal_cdf


# --------------------------------------------------------------------------
# Longstaff-Schwartz (Task 3)
# --------------------------------------------------------------------------

def basis_functions(S, K, num_regressors, basis="laguerre"):
    """Matrix of regressors evaluated at stock prices S, one column per regressor.

    We scale the stock price as x = S / K so the numbers stay near 1 (this keeps
    the regression numerically well-behaved).
      'monomial': 1, x, x^2, x^3, ...
      'laguerre': the weighted Laguerre polynomials used in the original paper:
                  e^(-x/2), e^(-x/2)(1-x), e^(-x/2)(1-2x+x^2/2), ...
    """
    x = S / K
    cols = []
    if basis == "monomial":
        for k in range(num_regressors):
            cols.append(x**k)
    elif basis == "laguerre":
        weight = np.exp(-x / 2)
        # Laguerre recurrence: (k+1) L_{k+1} = (2k+1-x) L_k - k L_{k-1}
        L_prev, L_curr = np.ones_like(x), 1 - x
        for k in range(num_regressors):
            if k == 0:
                L = L_prev
            elif k == 1:
                L = L_curr
            else:
                L_next = ((2 * (k - 1) + 1 - x) * L_curr - (k - 1) * L_prev) / k
                L_prev, L_curr = L_curr, L_next
                L = L_curr
            cols.append(weight * L)
    else:
        raise ValueError("basis must be 'monomial' or 'laguerre'")
    return np.column_stack(cols)


def lsm_american_put(S0, K, T, r, q, sigma, N, M, num_regressors=3, basis="laguerre"):
    """Price an American put by Longstaff-Schwartz.

    N = number of simulated paths, M = number of exercise dates (time step
    dt = T/M), num_regressors = number of basis functions in the regression.

    Returns (N, M, num_regressors, price, standard_error, lower, upper, runtime).
    """
    start_time = time.time()

    dt = T / M
    discount = math.exp(-r * dt)

    # 1) Simulate N stock-price paths observed at dt, 2dt, ..., M*dt = T
    Z = np.random.normal(0, 1, (N, M))
    growth = np.exp((r - q - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * Z)
    paths = S0 * np.cumprod(growth, axis=1)          # column j is the price at time (j+1)*dt

    # 2) Cash flow if we hold until maturity: the put payoff at T
    cash_flow = np.maximum(K - paths[:, -1], 0.0)    # value at time T of each path's plan

    # 3) Walk backwards. At each earlier date, discount the plan one step back, then
    #    decide for in-the-money paths whether exercising now beats continuing.
    for j in range(M - 2, -1, -1):
        cash_flow *= discount                        # now measured in time-(j+1)dt money
        S = paths[:, j]
        exercise_value = K - S
        in_the_money = exercise_value > 0

        if in_the_money.sum() > num_regressors:
            X = basis_functions(S[in_the_money], K, num_regressors, basis)
            y = cash_flow[in_the_money]
            # Regress "what we'd get by continuing" on the stock price
            coefficients, *_ = np.linalg.lstsq(X, y, rcond=None)
            continuation_value = X @ coefficients

            # Exercise now where it pays more than the estimated value of waiting
            exercise_now = exercise_value[in_the_money] > continuation_value
            idx = np.flatnonzero(in_the_money)[exercise_now]
            cash_flow[idx] = exercise_value[idx]

    # 4) Discount the plan from the first date back to today
    path_values = cash_flow * discount
    # (exercising immediately at time 0 is worth max(K - S0, 0))
    immediate = max(K - S0, 0.0)

    price = max(path_values.mean(), immediate)
    standard_error = path_values.std(ddof=1) / math.sqrt(N)
    lower = price - 1.96 * standard_error
    upper = price + 1.96 * standard_error

    runtime = time.time() - start_time
    return N, M, num_regressors, price, standard_error, lower, upper, runtime


# --------------------------------------------------------------------------
# BBSR benchmark (Task 3a)
# --------------------------------------------------------------------------

def black_scholes_put_vec(S, K, T, r, q, sigma):
    """Black-Scholes put price for an array of stock prices S."""
    sd = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    d2 = d1 - sd
    cdf = np.vectorize(normal_cdf)
    return K * math.exp(-r * T) * cdf(-d2) - S * math.exp(-q * T) * cdf(-d1)


def bbs_american_put(S0, K, T, r, q, sigma, n):
    """Binomial Black-Scholes (BBS): a CRR binomial tree with n steps, but at the
    last step before maturity the continuation value is the exact Black-Scholes
    European put price instead of one more binomial step. This smooths the tree's
    zig-zag convergence."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)

    # nodes at step n-1: j up-moves out of n-1
    j = np.arange(n)
    S = S0 * u ** (2 * j - (n - 1))
    value = np.maximum(K - S, black_scholes_put_vec(S, K, dt, r, q, sigma))

    for i in range(n - 2, -1, -1):
        j = np.arange(i + 1)
        S = S0 * u ** (2 * j - i)
        continuation = disc * (p * value[1:] + (1 - p) * value[:-1])
        value = np.maximum(K - S, continuation)

    return float(value[0])


def bbsr_american_put(S0, K, T, r, q, sigma, n=2000):
    """BBSR = BBS with Richardson extrapolation: 2 * BBS(n) - BBS(n/2).
    The tree's error shrinks roughly like 1/n, so combining two sizes cancels the
    leading error term. n must be even."""
    if n % 2:
        raise ValueError("n must be even")
    return 2 * bbs_american_put(S0, K, T, r, q, sigma, n) - bbs_american_put(
        S0, K, T, r, q, sigma, n // 2
    )
