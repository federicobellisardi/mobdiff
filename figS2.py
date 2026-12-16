"""Fig. S2: detected resident users against the WorldPop 2020 population of the FUA domain.

Input: data/tables/users_population.csv, one row per city with users_fua (residents with at least
one geolocated tweet in a 1 km FUA cell) and pop_domain (WorldPop 2020 summed over the same cells).
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from scipy import stats

import common as C

MARKERS = {"Asia": "o", "Europe": "s", "Northern America": "^",
           "Latin America and the Caribbean": "D", "Oceania": "v"}
INK, GREY = "#1a1a1a", "#555555"
N_OUTLIERS = 4
# label offsets in points and alignment; default (4, -2, "left")
OFFSETS = {"New York": (5, 1, "left"), "Istanbul": (-5, -1, "right"),
           "St. Petersburg": (0, -12, "center"), "Moscow": (0, -10, "center"),
           "Seoul": (4, 2, "left")}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "pdf.fonttype": 42,
})


def main():
    df = pd.read_csv(C.TABLES / "users_population.csv", index_col="city_name")
    df["region"] = df.index.map(C.REGION)
    df["penetration"] = 1e3 * df["users_fua"] / df["pop_domain"]
    x, y = np.log10(df["pop_domain"]), np.log10(df["users_fua"])
    n = len(df)

    fit = stats.linregress(x, y)
    t = stats.t.ppf(0.975, n - 2)
    resid = y - fit.intercept - fit.slope * x
    rho, p_rho = stats.spearmanr(df["pop_domain"], df["users_fua"])
    print(f"n = {n}, slope = {fit.slope:.2f} [{fit.slope - t * fit.stderr:.2f}, "
          f"{fit.slope + t * fit.stderr:.2f}], r = {fit.rvalue:.2f}, Spearman = {rho:.2f} "
          f"(p = {p_rho:.0e})")
    print(f"users: total {df['users_fua'].sum():,}, penetration per 1,000: median "
          f"{df['penetration'].median():.1f}, geometric mean "
          f"{10 ** np.log10(df['penetration']).mean():.1f}, range "
          f"{df['penetration'].min():.1f} ({df['penetration'].idxmin()}) to "
          f"{df['penetration'].max():.1f} ({df['penetration'].idxmax()})")
    outliers = resid.abs().sort_values(ascending=False).index[:N_OUTLIERS]
    print("users / fit of the outliers:", (10 ** resid[outliers]).round(2).to_dict())

    fig, ax = plt.subplots(figsize=(4.3, 3.4))
    for region, marker in MARKERS.items():
        d = df[df["region"] == region]
        ax.scatter(d["pop_domain"], d["users_fua"], s=16, marker=marker, label=region,
                   color=C.REGION_COLORS[region], edgecolor="white", lw=0.4, zorder=3)

    xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 100)
    se = np.sqrt(np.sum(resid ** 2) / (n - 2) * (1 / n + (xs - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
    ys = fit.intercept + fit.slope * xs
    ax.fill_between(10 ** xs, 10 ** (ys - t * se), 10 ** (ys + t * se), color="#bbbbbb",
                    alpha=0.35, lw=0, zorder=1)
    ax.plot(10 ** xs, 10 ** ys, color=GREY, lw=1, zorder=2)

    for city in C.CASE_STUDIES:
        ax.scatter(df.loc[city, "pop_domain"], df.loc[city, "users_fua"], s=70, facecolor="none",
                   edgecolor=INK, lw=0.9, zorder=4)
    for city in C.CASE_STUDIES + [c for c in outliers if c not in C.CASE_STUDIES]:
        dx, dy, ha = OFFSETS.get(city, (4, -2, "left"))
        ax.annotate(city, (df.loc[city, "pop_domain"], df.loc[city, "users_fua"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6, ha=ha)

    ax.text(0.97, 0.03, f"slope = {fit.slope:.2f} [{fit.slope - t * fit.stderr:.2f}, "
                        f"{fit.slope + t * fit.stderr:.2f}]\n"
                        f"$r$ (log–log) = {fit.rvalue:.2f}, $R^2$ = {fit.rvalue ** 2:.2f}\n"
                        f"Spearman $\\rho$ = {rho:.2f}, $n$ = {n}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    ax.set(xscale="log", yscale="log", xlabel="Population in the FUA domain (WorldPop 2020)",
           ylabel="Detected resident users")
    ax.xaxis.set_major_locator(FixedLocator([2e6, 5e6, 1e7, 2e7, 5e7]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
    ax.yaxis.set_major_locator(FixedLocator([2e4, 5e4, 1e5, 2e5, 5e5, 1e6]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.0,
              fontsize=6)

    fig.tight_layout()
    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"figS2.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
