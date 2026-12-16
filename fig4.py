"""Fig. 4: Spearman correlation between CPC and the SHAP shift of each feature (a), and CPC
against the shifts of the three destination features most correlated with it (b)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from scipy import stats

import common as C
from shap_shifts import FEATURES, correlations, load_shifts

SIGNIFICANT, NOT_SIGNIFICANT = "#5A78B5", "#c6d2e8"


def p_text(p):
    if p >= 0.001:
        return f"p = {p:.3f}"
    mantissa, exponent = f"{p:.1e}".split("e")
    return f"p = {mantissa}×10$^{{{int(exponent)}}}$"


def minus(x):
    return f"{x:.2f}".replace("-", "−")


def plot_bars(axes, rho):
    order = rho[rho["direction"] == "origin"].sort_values("rho")["feature"].tolist()
    y = np.arange(len(order))[::-1]
    for ax, direction in zip(axes, ("origin", "destination")):
        r = rho[rho["direction"] == direction].set_index("feature").loc[order]
        colors = np.where(r["p"] < 0.05, SIGNIFICANT, NOT_SIGNIFICANT)
        ax.barh(y, r["rho"], color=colors, height=0.7)
        ax.axvline(0, color="#555555", lw=0.8)
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "0.5", "1"])
        ax.set_title(direction.capitalize(), fontsize=12, fontweight="bold")
        ax.set_xlabel("Spearman correlation with CPC, ρ")
        ax.set_yticks(y, [FEATURES[f] for f in order] if direction == "origin" else [])
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)


def plot_scatter(ax, shifts, feature, rho, p):
    d = shifts[shifts["direction"] == "destination"]
    x, y = np.log10(d[feature]), d["cpc"]
    ax.scatter(d[feature], y, s=18, color=SIGNIFICANT, alpha=0.75, lw=0)

    fit = stats.linregress(x, y)
    n = len(x)
    xs = np.linspace(x.min(), x.max(), 100)
    resid = y - fit.intercept - fit.slope * x
    se = np.sqrt(np.sum(resid ** 2) / (n - 2) * (1 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
    ys = fit.intercept + fit.slope * xs
    t = stats.t.ppf(0.975, n - 2)
    ax.fill_between(10 ** xs, ys - t * se, ys + t * se, color=SIGNIFICANT, alpha=0.15, lw=0)
    ax.plot(10 ** xs, ys, color=SIGNIFICANT, lw=1.2)

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f"SHAP shift at destination: {FEATURES[feature]}")
    ax.text(0.97, 0.97, f"ρ = {minus(rho)}\n{p_text(p)}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def main():
    shifts = load_shifts()
    rho = correlations(shifts)
    print(rho.sort_values(["direction", "rho"]).round(3).to_string(index=False))

    fig = plt.figure(figsize=(12, 9))
    top = fig.add_gridspec(1, 2, left=0.17, right=0.97, top=0.95, bottom=0.47, wspace=0.08)
    bottom = fig.add_gridspec(1, 3, left=0.07, right=0.97, top=0.36, bottom=0.07, wspace=0.25)
    bar_axes = [fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])]
    plot_bars(bar_axes, rho)

    strongest = rho[rho["direction"] == "destination"].nsmallest(3, "rho")
    for i, row in enumerate(strongest.itertuples()):
        ax = fig.add_subplot(bottom[0, i])
        plot_scatter(ax, shifts, row.feature, row.rho, row.p)
        if i == 0:
            ax.set_ylabel("CPC")

    fig.text(0.01, 0.97, "a", fontsize=18, fontweight="bold")
    fig.text(0.01, 0.38, "b", fontsize=18, fontweight="bold")
    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"fig4.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
