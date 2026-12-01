"""Extra figures for the project poster, built from the CSVs in ./results/.

Styled to match the poster (navy / blue / rust / green palette) and sized in inches
to the poster's own scale (22 x 28 in page, chart slots about 10.7 in wide), so they
can be dropped in at 100% and the text matches the rest of the poster.

    python poster_figures.py        # writes PNG (300 dpi) and SVG to ./poster_assets/
"""
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

RESULTS = "results"
OUT = "poster_assets"

# poster palette
NAVY, TEXT, MUTED = "#192939", "#263543", "#465668"
BLUE, RUST, GREEN = "#23476b", "#a53d23", "#166656"
GRID, RULE = "#e5eaef", "#d6dde8"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Open Sans", "Arial", "Helvetica Neue", "DejaVu Sans"],
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "svg.fonttype": "none",          # keep text as text so it can be edited / re-fonted
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 17,
})


def load(name):
    def num(v):
        try:
            return float(v)
        except ValueError:
            return v
    with open(os.path.join(RESULTS, name)) as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def style_axes(ax, grid_axis="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def heading(fig, title, subtitle, y_title=0.975):
    fig.text(0.0, y_title, title, fontsize=21, fontweight="bold", color=NAVY, ha="left", va="top")
    fig.text(0.0, y_title - 0.085, subtitle, fontsize=17, color=MUTED, ha="left", va="top")


def fmt_n(n):
    n = int(round(n))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.3g}M".replace(".0M", "M")
    if n >= 1_000:
        return f"{n / 1_000:.3g}k"
    return str(n)


def fmt_time(s):
    return f"{s:.2g} s" if s < 1 else f"{s:.3g} s"


# ---------------------------------------------------------------------------
# 1. Asian price converges to the reference
# ---------------------------------------------------------------------------

def asian_price_convergence():
    plain = load("asian_convergence.csv")
    cv = load("asian_control_variate.csv")
    ref = plain[0]["ref"]

    fig, ax = plt.subplots(figsize=(10.7, 4.9))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.76, bottom=0.25)
    style_axes(ax)

    ax.axhline(ref, color=MUTED, linestyle="--", linewidth=2, zorder=1)
    ax.text(1.7e7, ref + 0.05, f"Reference ${ref:.4f}", color=MUTED, fontsize=15, ha="right", va="bottom")

    ax.errorbar([r["N"] for r in plain], [r["price"] for r in plain],
                yerr=[1.96 * r["se"] for r in plain], fmt="o-", color=BLUE, linewidth=2.2,
                markersize=8, capsize=6, capthick=2, elinewidth=2, label="Plain Monte Carlo", zorder=3)
    ax.errorbar([r["N"] * 1.18 for r in cv], [r["vr_price"] for r in cv],
                yerr=[1.96 * r["vr_se"] for r in cv], fmt="s", color=GREEN,
                markersize=9, capsize=6, capthick=2, elinewidth=2.5, label="Geometric control", zorder=4)

    last = plain[-1]
    ax.annotate(f"10M paths: ${last['price']:.4f} ± {1.96 * last['se']:.4f}",
                xy=(last["N"], last["price"]), xytext=(2.2e6, 6.78), color=BLUE, fontsize=15,
                ha="center", arrowprops=dict(arrowstyle="-", color=BLUE, linewidth=1.5))
    mid = next(r for r in cv if r["N"] == 100000)
    ax.annotate(f"Control at 100k paths:\n± {1.96 * mid['vr_se']:.4f}",
                xy=(mid["N"] * 1.18, mid["vr_price"]), xytext=(1.5e4, 7.62), color=GREEN, fontsize=15,
                ha="center", arrowprops=dict(arrowstyle="-", color=GREEN, linewidth=1.5))

    ax.set_xscale("log")
    ax.set_xlim(6e2, 1.8e7)
    ax.set_ylim(6.5, 7.9)
    ax.set_xticks([1e3, 1e4, 1e5, 1e6, 1e7])
    ax.set_xticklabels(["1k", "10k", "100k", "1M", "10M"])
    ax.set_xlabel("Simulated paths (log scale)", fontsize=17, labelpad=8)
    ax.set_ylabel("Asian call price ($)", fontsize=17)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, frameon=False, fontsize=16)

    heading(fig, "The Asian price settles on the reference",
            "Estimate with 95% confidence interval at each sample size")
    save(fig, "asian_price_convergence")


# ---------------------------------------------------------------------------
# 2. Time needed to reach a half-cent interval
# ---------------------------------------------------------------------------

def cost_to_target():
    put = load("put_antithetic.csv")[-1]
    cv = load("asian_control_variate.csv")[-1]
    mm = load("asian_moment_matching.csv")[-1]

    panels = [
        ("European put", [
            ("Plain Monte Carlo", put["plain_time_needed"], put["plain_N_needed"], BLUE),
            ("Antithetic pairing", put["vr_time_needed"], put["vr_N_needed"], RUST),
        ], (1e-2, 3.0)),
        ("Asian call", [
            ("Plain Monte Carlo", cv["plain_time_needed"], cv["plain_N_needed"], BLUE),
            ("Moment matching", mm["vr_time_needed"], mm["vr_N_needed"], RUST),
            ("Geometric control", cv["vr_time_needed"], cv["vr_N_needed"], GREEN),
        ], (5e-3, 6e2)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.9), gridspec_kw={"width_ratios": [2, 3]})
    fig.subplots_adjust(left=0.205, right=0.985, top=0.70, bottom=0.17, wspace=0.62)

    for ax, (name, bars, (lo, hi)) in zip(axes, panels):
        style_axes(ax, grid_axis="x")
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ys = list(range(len(bars)))[::-1]
        for y, (label, t, n, color) in zip(ys, bars):
            ax.barh(y, t - lo, left=lo, height=0.56, color=color, zorder=3)
            note = ""
            if label == "Geometric control":
                note = f"  ·  about {round(bars[0][1] / t, -2):,.0f}× faster"
            ax.text(t * 1.25, y, f"{fmt_time(t)}{note}", va="center", ha="left", fontsize=16,
                    fontweight="bold", color=color, zorder=4)
            ax.text(lo * 1.15, y - 0.43, f"{fmt_n(n)} paths", va="top", ha="left", fontsize=13, color=MUTED)
        ax.set_yticks(ys)
        ax.set_yticklabels([b[0] for b in bars], fontsize=16, color=TEXT)
        ax.set_ylim(-0.95, len(bars) - 0.45)
        ax.set_title(name, fontsize=17, fontweight="bold", color=NAVY, loc="left", pad=8)
        ax.set_xlabel("Time (log scale)", fontsize=15, labelpad=6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} s"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelsize=14)
        ax.tick_params(axis="y", pad=6)

    heading(fig, "Variance reduction cuts the time to a half-cent interval",
            "Estimated time for the 95% interval half-width to fall below $0.005")
    save(fig, "cost_to_target")


# ---------------------------------------------------------------------------
# 3. Results at a glance
# ---------------------------------------------------------------------------

def results_table():
    put = load("put_antithetic.csv")[-1]                       # antithetic, 10M paths
    cv100 = next(r for r in load("asian_control_variate.csv") if r["N"] == 100000)
    am = next(r for r in load("american_M_K5.csv") if r["M"] == 50)
    from american import bbsr_american_put
    from main import black_scholes_put
    bbsr = bbsr_american_put(100, 100, 1 / 12, 0.04, 0.02, 0.2, n=4000)
    european_am = black_scholes_put(100, 100, 1 / 12, 0.04, 0.02, 0.2)

    def row(option, method, price, se, bench_val, bench_name, runtime, runtime_note=""):
        half = 1.96 * se
        return dict(option=option, method=method, price=price, se=se,
                    ci=f"({price - half:.4f}, {price + half:.4f})", half=half,
                    bench=f"{bench_val:.4f}", bench_name=bench_name,
                    err=abs(price - bench_val), runtime=fmt_time(runtime) + runtime_note)

    rows = [
        row("European put", f"Antithetic pairing, {fmt_n(put['N'])} paths", put["vr_price"], put["vr_se"],
            put["exact"], "Black-Scholes exact", put["vr_time"]),
        row("Asian call", f"Geometric control, {fmt_n(cv100['N'])} paths", cv100["vr_price"], cv100["vr_se"],
            cv100["exact"], "10M-path control run", cv100["vr_time"]),
        row("American put", "Longstaff-Schwartz, 100k paths, 50 dates, 5 regressors, 30-run mean",
            am["mean_price"], am["bias_error"], bbsr, "BBSR binomial", am["runtime"], " per run"),
    ]

    cols = [("Option", 0.000, "left"), ("Method", 0.125, "left"), ("Price", 0.390, "right"),
            ("Std error", 0.470, "right"), ("95% interval", 0.615, "right"),
            ("Benchmark", 0.745, "right"), ("Abs. error", 0.855, "right"), ("Runtime", 0.985, "right")]

    fig = plt.figure(figsize=(20, 4.9))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.0, 0.965, "Results at a glance", fontsize=24, fontweight="bold", color=NAVY, va="top")
    ax.text(0.19, 0.955, "Prices are in dollars. Interval half-widths are below $0.005 (half a cent) for all three.",
            fontsize=17, color=MUTED, va="top")

    top = 0.82
    for name, x, ha in cols:
        ax.text(x, top, name.upper(), fontsize=14, fontweight="bold", color=RUST, ha=ha, va="center")
    ax.plot([0, 1], [top - 0.065, top - 0.065], color=NAVY, linewidth=2)

    row_h = 0.2
    for i, r in enumerate(rows):
        yc = top - 0.065 - row_h * (i + 0.5)
        vals = {
            "Option": (r["option"], dict(fontfamily="serif", fontsize=22, fontweight="bold", color=NAVY)),
            "Method": (r["method"], dict(fontsize=15, color=TEXT)),
            "Price": (f"{r['price']:.4f}", dict(fontsize=22, fontweight="bold", color=NAVY)),
            "Std error": (f"{r['se']:.5f}", dict(fontsize=17, color=TEXT)),
            "95% interval": (r["ci"], dict(fontsize=17, color=TEXT)),
            "Benchmark": (r["bench"], dict(fontsize=17, color=TEXT)),
            "Abs. error": (f"{r['err']:.4f}", dict(fontsize=17, color=TEXT)),
            "Runtime": (r["runtime"], dict(fontsize=17, color=TEXT)),
        }
        for name, x, ha in cols:
            text, kw = vals[name]
            if name == "Method" and len(text) > 36:        # wrap the long American description
                text = text.replace(", 100k paths", "\n100k paths", 1).replace(", 5 regressors", "\n5 regressors", 1)
            ax.text(x, yc + (0.012 if name in ("Benchmark",) else 0), text, ha=ha, va="center", **kw)
        ax.text(0.745, yc - 0.062, r["bench_name"], fontsize=12, color=MUTED, ha="right", va="center")
        ax.plot([0, 1], [top - 0.065 - row_h * (i + 1)] * 2, color=RULE, linewidth=1.4)

    ax.text(0.0, 0.02, "American put: price is the mean of 30 independent runs, so its standard error is that of the mean; "
            "a single run has a standard deviation of "
            f"{am['single_run_sd']:.4f}. Other rows are single runs. European and Asian errors are measured against "
            "the benchmark shown; the Asian benchmark is itself an estimate (standard error 0.00008).",
            fontsize=12.5, color=MUTED, va="bottom", wrap=True)
    save(fig, "results_at_a_glance")
    print(f"BBSR {bbsr:.5f}  European(am params) {european_am:.5f}")
    for r in rows:
        print(f"{r['option']:13s} price {r['price']:.4f} se {r['se']:.5f} {r['ci']} bench {r['bench']} "
              f"err {r['err']:.4f} half {r['half']:.4f} {r['runtime']}")


def main():
    asian_price_convergence()
    cost_to_target()
    results_table()
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
