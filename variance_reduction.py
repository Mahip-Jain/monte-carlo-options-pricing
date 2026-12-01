"""Variance reduction comparison (Tasks 1a and 2a).

Compares plain Monte Carlo with
  - antithetic variates for the European put,
  - the geometric-Asian control variate for the Asian call,
at equal sample sizes, and writes tables + plots to ./results/.

    python variance_reduction.py
"""
import csv
import math
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from main import (
    monte_carlo_put,
    monte_carlo_put_antithetic,
    monte_carlo_asian_call,
    monte_carlo_asian_call_control_variate,
    monte_carlo_asian_call_moment_matching,
    ASIAN_REFERENCE_PRICE,
)

OUT = "results"
SEED = 12345
TARGET = 0.005  # 95% CI half-width target: "accurate to the cent" (rounds to the right cent)

PUT = dict(S0=100, K=100, T=0.5, r=0.04, q=0.02, sigma=0.2)
PUT_NS = [10**4, 10**5, 10**6, 10**7]

ASIAN = dict(S0=100, K=100, T=1, r=0.10, q=0, sigma=0.2, m=50)
ASIAN_NS = [10**4, 10**5, 10**6]
ASIAN_REF = ASIAN_REFERENCE_PRICE  # control-variate reference, defined in main.py


def n_needed(se, n):
    """Paths needed so that 1.96*SE < TARGET, extrapolating SE ~ 1/sqrt(N)."""
    return math.ceil((1.96 * se * math.sqrt(n) / TARGET) ** 2)


def compare_put():
    rows = []
    for N in PUT_NS:
        np.random.seed(SEED)
        _, p0, se0, _, _, exact, err0, t0 = monte_carlo_put(N=N, **PUT)
        np.random.seed(SEED)
        _, p1, se1, _, _, _, err1, t1 = monte_carlo_put_antithetic(N=N, **PUT)
        rows.append(dict(
            N=N, plain_price=p0, plain_se=se0, plain_time=t0, plain_err=err0,
            vr_price=p1, vr_se=se1, vr_time=t1, vr_err=err1, exact=exact,
            se_ratio=se0 / se1,
            efficiency=(se0**2 * t0) / (se1**2 * t1),
            plain_N_needed=n_needed(se0, N), vr_N_needed=n_needed(se1, N),
            plain_time_needed=t0 / N * n_needed(se0, N),
            vr_time_needed=t1 / N * n_needed(se1, N),
        ))
    return rows


def compare_asian():
    rows = []
    for N in ASIAN_NS:
        np.random.seed(SEED)
        _, _, p0, se0, _, _, t0 = monte_carlo_asian_call(N=N, **ASIAN)
        np.random.seed(SEED)
        _, _, p1, se1, _, _, t1, beta, corr = monte_carlo_asian_call_control_variate(N=N, **ASIAN)
        rows.append(dict(
            N=N, plain_price=p0, plain_se=se0, plain_time=t0, plain_err=abs(p0 - ASIAN_REF),
            vr_price=p1, vr_se=se1, vr_time=t1, vr_err=abs(p1 - ASIAN_REF), exact=ASIAN_REF,
            se_ratio=se0 / se1,
            efficiency=(se0**2 * t0) / (se1**2 * t1),
            plain_N_needed=n_needed(se0, N), vr_N_needed=n_needed(se1, N),
            plain_time_needed=t0 / N * n_needed(se0, N),
            vr_time_needed=t1 / N * n_needed(se1, N),
            beta=beta, corr=corr,
        ))
    return rows


def compare_asian_moment_matching():
    rows = []
    for N in ASIAN_NS:
        np.random.seed(SEED)
        _, _, p0, se0, _, _, t0 = monte_carlo_asian_call(N=N, **ASIAN)
        np.random.seed(SEED)
        _, _, p1, se1, _, _, t1 = monte_carlo_asian_call_moment_matching(N=N, **ASIAN)
        rows.append(dict(
            N=N, plain_price=p0, plain_se=se0, plain_time=t0, plain_err=abs(p0 - ASIAN_REF),
            vr_price=p1, vr_se=se1, vr_time=t1, vr_err=abs(p1 - ASIAN_REF), exact=ASIAN_REF,
            se_ratio=se0 / se1,
            efficiency=(se0**2 * t0) / (se1**2 * t1),
            plain_N_needed=n_needed(se0, N), vr_N_needed=n_needed(se1, N),
            plain_time_needed=t0 / N * n_needed(se0, N),
            vr_time_needed=t1 / N * n_needed(se1, N),
        ))
    return rows


def replication_study(R=200, N=10_000):
    """Run each Asian estimator R times at the same N. The spread of the R prices is the
    TRUE standard error; compare it with the SE each run reports. Also shows any bias."""
    methods = [
        ("Plain", monte_carlo_asian_call),
        ("Moment matching", monte_carlo_asian_call_moment_matching),
        ("Control variate", monte_carlo_asian_call_control_variate),
    ]
    rows = []
    np.random.seed(SEED + 5)
    for name, f in methods:
        prices, ses = [], []
        for _ in range(R):
            out = f(N=N, **ASIAN)
            prices.append(out[2]); ses.append(out[3])
        prices = np.array(prices)
        rows.append(dict(method=name, N=N, R=R,
                         bias=prices.mean() - ASIAN_REF,
                         bias_se=prices.std(ddof=1) / math.sqrt(R),
                         true_se=prices.std(ddof=1), reported_se=float(np.mean(ses))))
    plain_var = rows[0]["true_se"] ** 2
    for r in rows:
        r["variance_ratio"] = plain_var / r["true_se"] ** 2
    return rows


def replication_table(rows):
    lines = ["| Method | True SE (spread of runs) | Reported SE (avg) | Variance reduction vs plain | Bias (± its error) |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['true_se']:.5f} | {r['reported_se']:.5f} | "
                     f"{r['variance_ratio']:.1f}x | {r['bias']:+.4f} ± {r['bias_se']:.4f} |")
    return "\n".join(lines)


def table(rows, vr_name):
    head = (f"| N | Plain SE | {vr_name} SE | SE ratio | Plain time (s) | {vr_name} time (s) "
            f"| Efficiency gain | Plain price | {vr_name} price |")
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r['N']:,} | {r['plain_se']:.5f} | {r['vr_se']:.5f} | {r['se_ratio']:.1f}x | "
            f"{r['plain_time']:.3f} | {r['vr_time']:.3f} | {r['efficiency']:.1f}x | "
            f"{r['plain_price']:.4f} | {r['vr_price']:.4f} |")
    return "\n".join(lines)


def need_table(rows, vr_name):
    r = rows[-1]  # extrapolate from the largest run (least noisy)
    return "\n".join([
        f"| Method | Paths for half-width < {TARGET} | Estimated time (s) |",
        "|---|---:|---:|",
        f"| Plain Monte Carlo | {r['plain_N_needed']:,} | {r['plain_time_needed']:.2f} |",
        f"| {vr_name} | {r['vr_N_needed']:,} | {r['vr_time_needed']:.2f} |",
    ])


def plot(rows, vr_name, title, tag):
    Ns = np.array([r["N"] for r in rows])
    s0 = np.array([r["plain_se"] for r in rows])
    s1 = np.array([r["vr_se"] for r in rows])
    t0 = np.array([r["plain_time"] for r in rows])
    t1 = np.array([r["vr_time"] for r in rows])

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    ax[0].loglog(Ns, s0, "o-", label="Plain")
    ax[0].loglog(Ns, s1, "s-", label=vr_name)
    ax[0].axhline(TARGET / 1.96, color="green", ls="-.", label="cent-accuracy target")
    ax[0].set_xlabel("Sample size N"); ax[0].set_ylabel("Standard error")
    ax[0].set_title("Standard error vs N"); ax[0].legend()

    ax[1].loglog(t0, s0, "o-", label="Plain")
    ax[1].loglog(t1, s1, "s-", label=vr_name)
    ax[1].axhline(TARGET / 1.96, color="green", ls="-.")
    ax[1].set_xlabel("Runtime (s)"); ax[1].set_ylabel("Standard error")
    ax[1].set_title("Accuracy for a given runtime (lower-left is better)"); ax[1].legend()

    ax[2].bar([str(f"{n:,}") for n in Ns], [r["efficiency"] for r in rows], color="tab:purple")
    ax[2].axhline(1, color="k", ls=":")
    ax[2].set_xlabel("Sample size N"); ax[2].set_ylabel("Efficiency gain (x)")
    ax[2].set_title("Variance x time gain (>1 = worth it)")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{tag}.png"), dpi=150)
    plt.close(fig)


def write_csv(rows, name):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)

    put = compare_put()
    write_csv(put, "put_antithetic.csv")
    plot(put, "Antithetic", "Task 1a: European put, plain vs antithetic variates", "put_antithetic")

    asian = compare_asian()
    write_csv(asian, "asian_control_variate.csv")
    plot(asian, "Control variate", "Task 2a: Asian call, plain vs geometric control variate",
         "asian_control_variate")

    mm = compare_asian_moment_matching()
    write_csv(mm, "asian_moment_matching.csv")
    plot(mm, "Moment matching", "Task 2b: Asian call, plain vs moment matching", "asian_moment_matching")

    rep = replication_study()
    write_csv(rep, "asian_replication_study.csv")

    report = [
        "# Variance reduction results", "",
        f"Seed {SEED}. Efficiency gain = (plain variance x plain time) / (technique variance x technique time); "
        "it accounts for the extra work per path.", "",
        "## Task 1a: antithetic variates, European put", "",
        table(put, "Antithetic"), "",
        need_table(put, "Antithetic"), "",
        "![put](put_antithetic.png)", "",
        "## Task 2a: geometric control variate, Asian call", "",
        f"Control coefficient beta ~ {asian[-1]['beta']:.3f}, "
        f"correlation(arithmetic, geometric payoff) ~ {asian[-1]['corr']:.5f}.", "",
        table(asian, "Control variate"), "",
        need_table(asian, "Control variate"), "",
        "![asian](asian_control_variate.png)", "",
        "## Task 2b: moment matching, Asian call", "",
        "For each time step the random draws are rescaled (per independent batch) to have sample mean 0 "
        "and standard deviation 1. Paths inside a batch are dependent, so the standard error is computed "
        "from the spread of the batch means.", "",
        table(mm, "Moment matching"), "",
        need_table(mm, "Moment matching"), "",
        "![asian mm](asian_moment_matching.png)", "",
        "## Comparing all three Asian estimators, checked by repetition", "",
        f"Each method is run {rep[0]['R']} times at N = {rep[0]['N']:,}. The spread of the {rep[0]['R']} prices "
        "is the true standard error; it should match the SE a single run reports.", "",
        replication_table(rep), "",
    ]
    with open(os.path.join(OUT, "variance_reduction.md"), "w") as f:
        f.write("\n".join(report))
    print("\n".join(l for l in report if not l.startswith("![")))


if __name__ == "__main__":
    main()
