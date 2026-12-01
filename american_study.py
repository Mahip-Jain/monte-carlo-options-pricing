"""Task 3 study: how do N, M and the number of regressors K affect the LSM price?

Varies one parameter at a time around a base case, repeating every setting R times
(the American-vs-European difference is only ~0.01, smaller than the noise of a single
run, so averaging repeats is needed to see the trends). Writes tables and plots to ./results/.

    python american_study.py
"""
import csv
import math
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from american import lsm_american_put, bbsr_american_put
from main import black_scholes_put

OUT = "results"
SEED = 12345

PARAMS = dict(S0=100, K=100, T=1 / 12, r=0.04, q=0.02, sigma=0.2)
BASE = dict(N=100_000, M=50, num_regressors=3)

N_VALUES = [1_000, 5_000, 10_000, 50_000, 100_000, 250_000]
M_VALUES = [1, 2, 5, 10, 20, 50, 100, 200]
K_VALUES = [1, 2, 3, 4, 5, 6, 8]


def reps_for(N):
    return 10 if N >= 250_000 else 30 if N >= 100_000 else 40


def run_setting(label, value, benchmark, R, **setting):
    prices, ses, times = [], [], []
    for _ in range(R):
        _, _, _, price, se, _, _, rt = lsm_american_put(**PARAMS, **setting)
        prices.append(price); ses.append(se); times.append(rt)
    prices = np.array(prices)
    spread = prices.std(ddof=1)
    return {
        label: value, "repeats": R,
        "mean_price": prices.mean(),
        "bias_vs_bbsr": prices.mean() - benchmark,
        "bias_error": spread / math.sqrt(R),     # uncertainty of the mean over R repeats
        "single_run_sd": spread,                 # run-to-run spread = true SE of one run
        "reported_se": float(np.mean(ses)),
        "runtime": float(np.mean(times)),
    }


def sweep(label, values, key, benchmark, base=BASE):
    rows = []
    np.random.seed(SEED)
    for v in values:
        setting = dict(base)
        setting[key] = v
        R = reps_for(setting["N"])
        print(f"  {label} = {v:,} ({R} repeats)", flush=True)
        rows.append(run_setting(label, v, benchmark, R, **setting))
    return rows


def write_csv(rows, name):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def md_table(rows, label):
    lines = [f"| {label} | Repeats | Mean price | Bias vs BBSR (± err) | Single-run SD | Avg reported SE | Runtime (s) |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r[label]:,} | {r['repeats']} | {r['mean_price']:.4f} | "
            f"{r['bias_vs_bbsr']:+.4f} ± {r['bias_error']:.4f} | {r['single_run_sd']:.4f} | "
            f"{r['reported_se']:.4f} | {r['runtime']:.3f} |")
    return "\n".join(lines)


def make_plot(n_rows, m_rows, k_rows, bbsr, european, m5_rows):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))

    for col, (rows, label, xlog, title) in enumerate([
        (n_rows, "N", True, "Number of paths N  (M=50, K=3)"),
        (m_rows, "M", True, "Number of time steps M  (N=100k, K=3)"),
        (k_rows, "K", False, "Number of regressors K  (N=100k, M=50)"),
    ]):
        x = [r[label] for r in rows]
        y = [r["mean_price"] for r in rows]
        err = [1.96 * r["bias_error"] for r in rows]
        a = ax[0, col]
        a.errorbar(x, y, yerr=err, fmt="o-", capsize=4, label="LSM mean ± 95% (over repeats)")
        if label == "M":
            a.errorbar([r["M"] for r in m5_rows], [r["mean_price"] for r in m5_rows],
                       yerr=[1.96 * r["bias_error"] for r in m5_rows], fmt="s-", capsize=4,
                       color="tab:green", label="LSM with K=5")
        a.axhline(bbsr, color="red", ls="--", label=f"BBSR benchmark {bbsr:.4f}")
        a.axhline(european, color="gray", ls=":", label=f"European put {european:.4f}")
        if xlog:
            a.set_xscale("log")
        if label == "K":
            # K=1 (price ~1.96) is far off-scale; zoom in on K>=2 and say so
            a.set_ylim(european - 0.01, bbsr + 0.012)
            first = rows[0]
            a.annotate(f"K={first['K']}: {first['mean_price']:.3f}\n(off chart)", xy=(first["K"], european - 0.01),
                       xytext=(first["K"] + 0.1, european - 0.008), fontsize=8)
        a.set_xlabel(label); a.set_ylabel("Price"); a.set_title(title); a.legend(fontsize=8)

    # bottom row: run-to-run spread vs N, runtime vs M, runtime vs K
    Ns = np.array([r["N"] for r in n_rows]); sd = np.array([r["single_run_sd"] for r in n_rows])
    a = ax[1, 0]
    a.loglog(Ns, sd, "o-", label="Single-run SD")
    a.loglog(Ns, sd[0] * np.sqrt(Ns[0] / Ns), "k:", label=r"$1/\sqrt{N}$ slope")
    a.set_xlabel("N"); a.set_ylabel("Std dev of price across repeats"); a.set_title("Noise shrinks like 1/√N"); a.legend()

    a = ax[1, 1]
    a.loglog([r["M"] for r in m_rows], [r["runtime"] for r in m_rows], "o-")
    a.set_xlabel("M"); a.set_ylabel("Runtime (s)"); a.set_title("Runtime vs time steps M")

    a = ax[1, 2]
    a.plot([r["K"] for r in k_rows], [r["runtime"] for r in k_rows], "o-")
    a.set_xlabel("K"); a.set_ylabel("Runtime (s)"); a.set_title("Runtime vs regressors K")

    fig.suptitle("Task 3: Longstaff-Schwartz American put (S0=K=100, T=1/12, r=4%, q=2%, sigma=20%)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "american_study.png"), dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)

    bbsr = bbsr_american_put(**PARAMS, n=4000)
    european = black_scholes_put(**PARAMS)
    print(f"BBSR benchmark {bbsr:.5f}, European {european:.5f}")

    print("N sweep"); n_rows = sweep("N", N_VALUES, "N", bbsr)
    print("M sweep"); m_rows = sweep("M", M_VALUES, "M", bbsr)
    print("K sweep"); k_rows = sweep("K", K_VALUES, "num_regressors", bbsr)
    print("M sweep with K=5"); m5_rows = sweep("M", M_VALUES, "M", bbsr, base=dict(BASE, num_regressors=5))
    for r in k_rows:
        r["K"] = r.pop("K")

    write_csv(n_rows, "american_N.csv"); write_csv(m_rows, "american_M.csv"); write_csv(k_rows, "american_K.csv")
    write_csv(m5_rows, "american_M_K5.csv")
    make_plot(n_rows, m_rows, k_rows, bbsr, european, m5_rows)

    report = [
        "# Task 3: American put with Longstaff-Schwartz", "",
        f"Params: {PARAMS}. Base case: {BASE}, Laguerre basis. Seed {SEED}.", "",
        f"Benchmark (BBSR, n=4000): **{bbsr:.5f}**. European put (Black-Scholes): {european:.5f}. "
        f"Early-exercise premium: {bbsr - european:.5f}.", "",
        "Each row repeats the full LSM pricing several times. 'Mean price' is the average, "
        "'Single-run SD' is the spread between repeats (the true standard error of one run).", "",
        "## Effect of N (paths)", "", md_table(n_rows, "N"), "",
        "## Effect of M (exercise dates; M=1 is a European put)", "", md_table(m_rows, "M"), "",
        "## Effect of K (regressors)", "", md_table(k_rows, "K"), "",
        "## Effect of M again, with K = 5 regressors", "", md_table(m5_rows, "M"), "",
        "![study](american_study.png)", "",
    ]
    with open(os.path.join(OUT, "american.md"), "w") as f:
        f.write("\n".join(report))
    print("\n".join(l for l in report if not l.startswith("![")))


if __name__ == "__main__":
    main()
