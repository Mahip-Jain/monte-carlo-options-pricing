"""Convergence study for Task 1 (European put) and Task 2 (Asian call).

Runs the Monte Carlo pricers for increasing sample sizes N, writes tables
(CSV + Markdown) and plots to ./results/.

    python convergence.py
"""
import csv
import math
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")  # save to files, no window needed
import matplotlib.pyplot as plt

from main import (
    black_scholes_put,
    monte_carlo_put,
    monte_carlo_asian_call,
    ASIAN_REFERENCE_PRICE,
    ASIAN_REFERENCE_SE,
)

OUT = "results"
SEED = 12345

# Task 1 parameters
PUT = dict(S0=100, K=100, T=0.5, r=0.04, q=0.02, sigma=0.2)
PUT_NS = [10**k for k in range(2, 8)]            # 100 ... 10,000,000

# Task 2 parameters
ASIAN = dict(S0=100, K=100, T=1, r=0.10, q=0, sigma=0.2, m=50)
ASIAN_NS = [10**k for k in range(3, 8)]          # 1,000 ... 10,000,000
# Reference price: 10M-path control-variate run, defined in main.py


def run_put():
    rows = []
    for N in PUT_NS:
        np.random.seed(SEED)
        n, price, se, lo, hi, exact, err, rt = monte_carlo_put(N=N, **PUT)
        rows.append(dict(N=n, price=price, se=se, ci_low=lo, ci_high=hi,
                         exact=exact, abs_error=err,
                         covers_exact=lo <= exact <= hi, runtime=rt))
    return rows


def run_asian():
    ref, ref_se = ASIAN_REFERENCE_PRICE, ASIAN_REFERENCE_SE

    rows = []
    for N in ASIAN_NS:
        np.random.seed(SEED)
        n, m, price, se, lo, hi, rt = monte_carlo_asian_call(N=N, **ASIAN)
        rows.append(dict(N=n, price=price, se=se, ci_low=lo, ci_high=hi,
                         ref=ref, abs_error=abs(price - ref),
                         covers_ref=lo <= ref <= hi, runtime=rt))
    return rows, ref, ref_se


def n_for_cent(row):
    """N needed so the 95% CI half-width (1.96*SE) is under half a cent.
    SE scales as sigma_payoff / sqrt(N), so N = (1.96 * SE * sqrt(N0) / target)^2."""
    target = 0.005
    return math.ceil((1.96 * row["se"] * math.sqrt(row["N"]) / target) ** 2)


def write_csv(rows, name):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def markdown_table(rows, exact_label, exact_key, cover_key):
    lines = [f"| N | Price | Std Error | 95% CI | {exact_label} | Abs Error | CI covers? | Runtime (s) |",
             "|---:|---:|---:|:---:|---:|---:|:---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['N']:,} | {r['price']:.4f} | {r['se']:.5f} | "
            f"({r['ci_low']:.4f}, {r['ci_high']:.4f}) | {r[exact_key]:.4f} | "
            f"{r['abs_error']:.5f} | {'yes' if r[cover_key] else 'no'} | {r['runtime']:.3f} |")
    return "\n".join(lines)


def make_plots(rows, ref_value, ref_label, tag, title):
    Ns = np.array([r["N"] for r in rows])
    se = np.array([r["se"] for r in rows])
    err = np.array([r["abs_error"] for r in rows])
    rt = np.array([r["runtime"] for r in rows])
    price = np.array([r["price"] for r in rows])
    half = 1.96 * se

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

    # (1) price with CI converging to the reference
    ax[0].errorbar(Ns, price, yerr=half, fmt="o-", capsize=4, label="MC price ± 95% CI")
    ax[0].axhline(ref_value, color="red", ls="--", label=ref_label)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Sample size N"); ax[0].set_ylabel("Price")
    ax[0].set_title("Price estimate converges"); ax[0].legend()

    # (2) SE and error vs N, with the 1/sqrt(N) reference slope
    ax[1].loglog(Ns, se, "o-", label="Standard error")
    ax[1].loglog(Ns, err, "s--", label="Absolute error")
    ax[1].loglog(Ns, se[0] * np.sqrt(Ns[0] / Ns), "k:", label=r"$1/\sqrt{N}$ slope")
    ax[1].axhline(0.005, color="green", ls="-.", label="half a cent")
    ax[1].set_xlabel("Sample size N"); ax[1].set_ylabel("Error (log scale)")
    ax[1].set_title("Error shrinks like 1/√N"); ax[1].legend()

    # (3) runtime vs N
    ax[2].loglog(Ns, rt, "o-")
    ax[2].set_xlabel("Sample size N"); ax[2].set_ylabel("Runtime (s)")
    ax[2].set_title("Runtime grows ~linearly in N")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{tag}_convergence.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---- Task 1 ----
    put_rows = run_put()
    write_csv(put_rows, "put_convergence.csv")
    exact = put_rows[0]["exact"]
    make_plots(put_rows, exact, "Black-Scholes exact", "put",
               "Task 1: European put, Monte Carlo vs Black-Scholes")
    put_md = markdown_table(put_rows, "Exact (BS)", "exact", "covers_exact")
    put_need = n_for_cent(put_rows[-1])

    # ---- Task 2 ----
    asian_rows, ref, ref_se = run_asian()
    write_csv(asian_rows, "asian_convergence.csv")
    make_plots(asian_rows, ref, "Reference (control variate, 10M paths)", "asian",
               "Task 2: Asian call, Monte Carlo convergence")
    asian_md = markdown_table(asian_rows, "Reference", "ref", "covers_ref")
    asian_need = n_for_cent(asian_rows[-1])

    report = [
        "# Convergence results", "",
        f"Seed {SEED}. 'Accurate to the cent' is taken to mean the 95% CI half-width (1.96 x SE) is below 0.005.", "",
        "## Task 1: European put", "",
        f"Params: {PUT}", "",
        put_md, "",
        f"Estimated N for half-width < 0.005 with plain Monte Carlo: **{put_need:,}**", "",
        "![put](put_convergence.png)", "",
        "## Task 2: Asian call", "",
        f"Params: {ASIAN}", "",
        f"Reference price (no closed form): {ref:.5f} (SE {ref_se:.5f}). It comes from the geometric "
        "control-variate estimator with 10,000,000 paths and its own seed, so it is about 25x more "
        "precise than a plain run of the same size.", "",
        asian_md, "",
        f"Estimated N for half-width < 0.005 with plain Monte Carlo: **{asian_need:,}**", "",
        "![asian](asian_convergence.png)", "",
    ]
    with open(os.path.join(OUT, "convergence.md"), "w") as f:
        f.write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
