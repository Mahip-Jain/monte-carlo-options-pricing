import numpy as np
import time
import math

#EUROPEAN

def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes_put(S0, K, T, r, q, sigma):
    d1 = (
        math.log(S0 / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * math.sqrt(T))

    d2 = d1 - sigma * math.sqrt(T)

    put_price = (
        K * math.exp(-r * T) * normal_cdf(-d2)
        - S0 * math.exp(-q * T) * normal_cdf(-d1)
    )

    return put_price


def monte_carlo_put(S0, K, T, r, q, sigma, N):
    start_time = time.time()

    Z = np.random.normal(0, 1, N)

    ST = S0 * np.exp(
        (r - q - 0.5 * sigma**2) * T
        + sigma * np.sqrt(T) * Z
    )

    payoffs = np.maximum(K - ST, 0)

    option_price = np.exp(-r * T) * np.mean(payoffs)

    standard_error = (
        np.exp(-r * T)
        * np.std(payoffs, ddof=1)
        / np.sqrt(N)
    )

    lower = option_price - 1.96 * standard_error
    upper = option_price + 1.96 * standard_error

    exact_price = black_scholes_put(
        S0, K, T, r, q, sigma
    )

    absolute_error = abs(option_price - exact_price)

    runtime = time.time() - start_time

    return (
        N,
        option_price,
        standard_error,
        lower,
        upper,
        exact_price,
        absolute_error,
        runtime
    )


#ASIAN

# Reference price for the Task 2 Asian call (S0=K=100, T=1, r=10%, q=0, sigma=20%, m=50).
# There is no closed form, so this is a high-accuracy run of the geometric control-variate
# estimator: N = 10,000,000 paths, seed 987654 (unused by any other run), about 16 s.
# 95% CI: (7.16460, 7.16492). It is an estimate, not an exact price.
ASIAN_REFERENCE_PRICE = 7.16476
ASIAN_REFERENCE_SE = 0.00008


def monte_carlo_asian_call(S0, K, T, r, q, sigma, N, m, chunk_size=100_000):
    # Paths are simulated in chunks of `chunk_size` so memory stays small
    # (an N x m array for N = 10 million would need gigabytes).
    start_time = time.time()

    dt = T / m
    payoffs = np.empty(N)

    for start in range(0, N, chunk_size):
        n = min(chunk_size, N - start)

        Z = np.random.normal(0, 1, (n, m))

        growth = np.exp(
            (r - q - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z
        )

        stock_paths = S0 * np.cumprod(growth, axis=1)

        average_prices = np.mean(stock_paths, axis=1)

        payoffs[start:start + n] = np.maximum(average_prices - K, 0)

    option_price = np.exp(-r * T) * np.mean(payoffs)

    standard_error = (
        np.exp(-r * T)
        * np.std(payoffs, ddof=1)
        / np.sqrt(N)
    )

    lower = option_price - 1.96 * standard_error
    upper = option_price + 1.96 * standard_error

    runtime = time.time() - start_time

    return (
        N,
        m,
        option_price,
        standard_error,
        lower,
        upper,
        runtime
    )


#VARIANCE REDUCTION

def monte_carlo_put_antithetic(S0, K, T, r, q, sigma, N):
    # Antithetic variates (Task 1a). For every random draw Z we also use -Z.
    # A high Z gives a high stock price (low put payoff) and -Z gives the
    # opposite, so the two payoffs are negatively correlated and their average
    # is much less noisy than two independent payoffs.
    # N is the total number of simulated paths (N/2 pairs), so the cost is
    # the same as plain Monte Carlo with N paths.
    if N < 4 or N % 2:
        raise ValueError("N must be an even number >= 4")

    start_time = time.time()

    pairs = N // 2
    Z = np.random.normal(0, 1, pairs)

    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)

    payoff_up = np.maximum(K - S0 * np.exp(drift + vol * Z), 0)
    payoff_down = np.maximum(K - S0 * np.exp(drift - vol * Z), 0)

    # Each pair is ONE independent observation: the average of its two payoffs.
    pair_payoffs = 0.5 * (payoff_up + payoff_down)

    option_price = np.exp(-r * T) * np.mean(pair_payoffs)

    standard_error = (
        np.exp(-r * T)
        * np.std(pair_payoffs, ddof=1)
        / np.sqrt(pairs)
    )

    lower = option_price - 1.96 * standard_error
    upper = option_price + 1.96 * standard_error

    exact_price = black_scholes_put(S0, K, T, r, q, sigma)
    absolute_error = abs(option_price - exact_price)

    runtime = time.time() - start_time

    return (
        N,
        option_price,
        standard_error,
        lower,
        upper,
        exact_price,
        absolute_error,
        runtime
    )


def geometric_asian_call_price(S0, K, T, r, q, sigma, m):
    # Exact price of the DISCRETE geometric-average Asian call.
    # The geometric average G = (S_t1 * ... * S_tm)^(1/m) is lognormal, so a
    # Black-Scholes-style formula exists. We use it as the control variate.
    dt = T / m

    mu_G = (
        math.log(S0)
        + (r - q - 0.5 * sigma**2) * dt * (m + 1) / 2
    )
    var_G = sigma**2 * dt * (m + 1) * (2 * m + 1) / (6 * m)
    sd_G = math.sqrt(var_G)

    d1 = (mu_G + var_G - math.log(K)) / sd_G
    d2 = d1 - sd_G

    return math.exp(-r * T) * (
        math.exp(mu_G + 0.5 * var_G) * normal_cdf(d1)
        - K * normal_cdf(d2)
    )


def monte_carlo_asian_call_control_variate(S0, K, T, r, q, sigma, N, m, chunk_size=100_000):
    # Control variate (Task 2a). On each path we compute BOTH the arithmetic
    # Asian payoff X (what we want) and the geometric Asian payoff Y (whose true
    # mean E[Y] we know exactly). X and Y are ~99.9% correlated, so
    #     X - beta * (Y - E[Y])
    # has the same mean as X but far less noise. beta = Cov(X,Y)/Var(Y).
    start_time = time.time()

    dt = T / m
    X = np.empty(N)
    Y = np.empty(N)

    for start in range(0, N, chunk_size):
        n = min(chunk_size, N - start)

        Z = np.random.normal(0, 1, (n, m))

        growth = np.exp(
            (r - q - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z
        )

        stock_paths = S0 * np.cumprod(growth, axis=1)

        arithmetic = np.mean(stock_paths, axis=1)
        geometric = np.exp(np.mean(np.log(stock_paths), axis=1))

        X[start:start + n] = np.maximum(arithmetic - K, 0)
        Y[start:start + n] = np.maximum(geometric - K, 0)

    discount = np.exp(-r * T)
    X *= discount
    Y *= discount

    exact_Y = geometric_asian_call_price(S0, K, T, r, q, sigma, m)

    cov = np.cov(X, Y, ddof=1)
    beta = cov[0, 1] / cov[1, 1]
    correlation = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])

    adjusted = X - beta * (Y - exact_Y)

    option_price = np.mean(adjusted)
    standard_error = np.std(adjusted, ddof=1) / np.sqrt(N)

    lower = option_price - 1.96 * standard_error
    upper = option_price + 1.96 * standard_error

    runtime = time.time() - start_time

    return (
        N,
        m,
        option_price,
        standard_error,
        lower,
        upper,
        runtime,
        beta,
        correlation
    )


def monte_carlo_asian_call_moment_matching(S0, K, T, r, q, sigma, N, m, batch_size=10_000):
    # Moment matching (Task 2b). A random sample of standard normals never has
    # mean exactly 0 and standard deviation exactly 1; that gap is part of the
    # Monte Carlo noise. For every time step we rescale the draws across the
    # paths of a batch so their sample mean is exactly 0 and sample std exactly 1.
    #
    # Paths inside a batch are no longer independent, so the usual
    # std(payoffs)/sqrt(N) standard error would be wrong (it badly overstates the
    # noise). Batches ARE independent of each other, so the standard error is
    # computed from the spread of the batch means instead.
    # Batches are at least 100 paths and there are at least ~10 of them.
    # The estimator is very slightly biased (rescaling draws is not exactly unbiased).
    start_time = time.time()

    dt = T / m
    batch_size = max(100, min(batch_size, N // 10))
    n_batches = max(N // batch_size, 1)

    payoffs = []
    batch_means = []

    for n in (len(b) for b in np.array_split(np.arange(N), n_batches)):
        Z = np.random.normal(0, 1, (n, m))
        Z = (Z - Z.mean(axis=0)) / Z.std(axis=0, ddof=1)

        growth = np.exp(
            (r - q - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z
        )

        stock_paths = S0 * np.cumprod(growth, axis=1)

        average_prices = np.mean(stock_paths, axis=1)

        batch_payoff = np.maximum(average_prices - K, 0)
        payoffs.append(batch_payoff.sum())
        batch_means.append(batch_payoff.mean())

    discount = np.exp(-r * T)
    option_price = discount * np.sum(payoffs) / N

    standard_error = (
        discount
        * np.std(batch_means, ddof=1)
        / np.sqrt(n_batches)
    )

    lower = option_price - 1.96 * standard_error
    upper = option_price + 1.96 * standard_error

    runtime = time.time() - start_time

    return (
        N,
        m,
        option_price,
        standard_error,
        lower,
        upper,
        runtime
    )


def main():
    np.random.seed(12345)  # reproducible output

    # Task 1: European put
    S0, K, T, r, q, sigma, N = 100, 100, 0.5, 0.04, 0.02, 0.2, 100000

    (
        sample_size,
        price,
        standard_error,
        lower,
        upper,
        exact_price,
        absolute_error,
        runtime
    ) = monte_carlo_put(S0, K, T, r, q, sigma, N)

    print("EUROPEAN PUT OPTION")
    print("Sample Size:", sample_size)
    print("Monte Carlo Put Price:", price)
    print("Estimated Standard Error:", standard_error)
    print("95% Confidence Interval:", (lower, upper))
    print("Exact Black-Scholes Put Price:", exact_price)
    print("Absolute Pricing Error:", absolute_error)
    print("Runtime:", runtime, "seconds")

    # Task 2: Asian call
    (
        asian_sample_size,
        asian_time_steps,
        asian_price,
        asian_standard_error,
        asian_lower,
        asian_upper,
        asian_runtime
    ) = monte_carlo_asian_call(100, 100, 1, 0.10, 0, 0.20, 100000, 50)

    print()
    print("ASIAN CALL OPTION")
    print("Sample Size:", asian_sample_size)
    print("Number of Time Steps:", asian_time_steps)
    print("Monte Carlo Asian Call Price:", asian_price)
    print("Estimated Standard Error:", asian_standard_error)
    print("95% Confidence Interval:", (asian_lower, asian_upper))
    print("Runtime:", asian_runtime, "seconds")


if __name__ == "__main__":
    main()
