"""Fig. 2: shared and non-shared trips by OD-pair asymmetry (a-c) and CPC against sigma (d)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import PercentFormatter
from scipy.stats import pearsonr, spearmanr

import common as C

N_BINS = 21
Y_MAX_SHARED = 80
Y_MAX_NOT_SHARED = 15     # expanded scale for the non-shared trips
FONT = 22

plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold", "mathtext.default": "bf"})


def histograms(f, edges):
    """Shares of all trips in each d_ij bin: common to both regimes, and not common.

    A pair with weight w = (f_HD + f_WD) / 2 contributes min(f_WD, f_HD) = w (1 - |d|) to the
    shared trips and w |d| to the others, so the two histograms sum to CPC and 1 - CPC.
    """
    d, w = C.pair_asymmetry(f)
    shared = np.histogram(d, bins=edges, weights=w * (1 - d.abs()))[0]
    other = np.histogram(d, bins=edges, weights=w * d.abs())[0]
    return shared, other


def plot_city(fig, top_spec, bottom_spec, city, letter, first):
    centres = np.linspace(-1, 1, N_BINS)
    width = centres[1] - centres[0]
    edges = np.append(centres - width / 2, centres[-1] + width / 2)
    _, f, _ = C.load_network(city)
    shared, other = histograms(f, edges)
    cpc = shared.sum()

    top = fig.add_subplot(top_spec)
    bottom = fig.add_subplot(bottom_spec, sharex=top)
    top.bar(centres, 100 * shared, width=0.9 * width, color=C.WD_COLOR)
    bottom.bar(centres, 100 * other, width=0.9 * width, color=C.HD_COLOR)
    top.set_ylim(0, Y_MAX_SHARED)
    bottom.set_ylim(Y_MAX_NOT_SHARED, 0)
    top.set_yticks(range(0, Y_MAX_SHARED + 1, 20))
    bottom.set_yticks([5, 10, 15])
    for ax in (top, bottom):
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.tick_params(labelsize=FONT - 3)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(-1.08, 1.08)
        if not first:
            ax.tick_params(labelleft=False)
    top.spines[["top", "bottom"]].set_visible(False)
    top.tick_params(bottom=False, labelbottom=False)
    bottom.spines["bottom"].set_visible(False)
    bottom.axhline(0, color="#333333", lw=0.8)

    top.text(-1.03, 3, "shared ↑", fontsize=FONT - 3, color=C.WD_COLOR)
    bottom.text(-0.88, 3.5, "non-shared ↓", fontsize=FONT - 3, va="top", color=C.HD_COLOR)
    top.text(0.02, 0.98, f"Shared (CPC): {100 * cpc:.1f}%", transform=top.transAxes,
             fontsize=FONT - 3, va="top", color=C.WD_COLOR)
    top.text(0.02, 0.85, f"Non-shared (1 − CPC): {100 * (1 - cpc):.1f}%",
             transform=top.transAxes, fontsize=FONT - 3, va="top", color=C.HD_COLOR)
    top.text(0.5, 1.12, city, transform=top.transAxes, fontsize=28, ha="center", va="center")
    top.text(-0.20 if first else -0.12, 1.12, letter, transform=top.transAxes, fontsize=30,
             va="center")

    bottom.set_xticks([-1, -0.5, 0, 0.5, 1], ["−1", "−0.5", "0", "0.5", "1"])
    for x, words in ((-1, "only\nWD"), (0, "same\nshare"), (1, "only\nHD")):
        bottom.annotate(words, (x, 0), xycoords=bottom.get_xaxis_transform(), xytext=(0, -32),
                        textcoords="offset points", ha="center", va="top", fontsize=FONT - 3)
    for tick in top.get_yticklabels() + bottom.get_yticklabels() + bottom.get_xticklabels():
        tick.set_fontweight("normal")
    if first:
        top.set_ylabel("% of all trips", fontsize=FONT, y=0)
    return bottom, cpc


def plot_sigma(ax, metrics):
    x, y = metrics["sigma"], metrics["cpc_1km"]
    others = ~metrics.index.isin(C.CASE_STUDIES)
    ax.scatter(x[others], y[others], s=48, color="#8a8a8a", alpha=0.8, lw=0)
    for city, color in C.CASE_COLORS.items():
        ax.scatter(x[city], y[city], s=100, color=color, edgecolor="white", lw=0.9, zorder=3)
        above = city == "St. Petersburg"
        ax.annotate(city, (x[city], y[city]), xytext=(0, 24) if above else (8, 8),
                    textcoords="offset points", ha="center" if above else "left",
                    fontsize=FONT, color=color)
    rho, p = spearmanr(x, y)
    r, _ = pearsonr(x, y)
    mantissa, exponent = f"{p:.0e}".split("e")
    ax.text(0.98, 0.96, f"Spearman ρ = {rho:.2f} (p = {mantissa}×10$^{{{int(exponent)}}}$)\n"
                        f"Pearson r = {r:.2f}".replace("= -", "= −"),
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT, fontweight="normal")
    ax.set_xlabel(r"Standard deviation of OD-pair asymmetry, $\sigma$", fontsize=FONT)
    ax.set_ylabel("CPC", fontsize=FONT)
    ax.tick_params(labelsize=FONT - 3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.12, y=0.20)
    ax.text(-0.065, 1.04, "d", transform=ax.transAxes, fontsize=30, va="bottom")


def main():
    metrics = pd.read_csv(C.TABLES / "city_metrics.csv", index_col="city")

    fig = plt.figure(figsize=(15.5, 12.5))
    outer = GridSpec(2, 1, figure=fig, left=0.08, right=0.98, bottom=0.08, top=0.92,
                     height_ratios=[1.6, 1], hspace=0.55)
    grid = outer[0].subgridspec(2, 3, hspace=0, wspace=0.22)
    for i, city in enumerate(C.CASE_STUDIES):
        bottom, cpc = plot_city(fig, grid[0, i], grid[1, i], city, "abc"[i], i == 0)
        assert np.isclose(cpc, metrics.loc[city, "cpc_1km"])
        if i == 1:
            bottom.set_xlabel(r"Asymmetry of the OD pair, $d_{ij}$", fontsize=FONT, labelpad=58)
    plot_sigma(fig.add_subplot(outer[1]), metrics)

    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"fig2.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
