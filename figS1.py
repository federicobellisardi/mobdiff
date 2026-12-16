"""Fig. S1: Spearman correlation between the city rankings by CPC at 1, 2 and 4 km (FUA domain).

Also prints the correlations with 95% bootstrap intervals (cities resampled) quoted in the text.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from scipy.stats import spearmanr

import common as C

WIDTHS = ["1km", "2km", "4km"]
N_BOOT = 10_000
# RdBu_r centred on 0.85 over [0.6, 1.1], shown up to 1
CMAP = ListedColormap(plt.get_cmap("RdBu_r")(np.linspace(0, 0.8, 256)))


def bootstrap(x, y, rng):
    values = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        values.append(spearmanr(x[i], y[i])[0])
    return np.percentile(values, [2.5, 97.5])


def main():
    metrics = pd.read_csv(C.TABLES / "city_metrics.csv", index_col="city")
    cpc = metrics[[f"cpc_{w}" for w in WIDTHS]].to_numpy()
    print(f"{len(cpc)} cities, mean CPC by width:", cpc.mean(axis=0).round(2))

    rng = np.random.default_rng(0)
    for a, b in ((0, 1), (1, 2), (0, 2)):
        rho, p = spearmanr(cpc[:, a], cpc[:, b])
        lo, hi = bootstrap(cpc[:, a], cpc[:, b], rng)
        print(f"{WIDTHS[a]} vs {WIDTHS[b]}: rho = {rho:.3f} [{lo:.2f}, {hi:.2f}], p = {p:.1e}")

    rho = spearmanr(cpc)[0]
    fig, ax = plt.subplots(figsize=(3.5, 3.15))
    image = ax.imshow(rho, cmap=CMAP, vmin=0.6, vmax=1.0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center", fontsize=12,
                    color="white" if rho[i, j] > 0.95 else "black")
    ax.set_xticks(range(3), [1, 2, 4], fontsize=12)
    ax.set_yticks(range(3), [1, 2, 4], fontsize=12)
    ax.set_xlabel("Cell width (km)", fontsize=14)
    ax.set_ylabel("Cell width (km)", fontsize=14)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.75, ticks=[0.6, 0.7, 0.8, 0.9, 1.0])
    bar.set_label("Spearman ρ", fontsize=12)
    bar.outline.set_linewidth(0.5)

    fig.tight_layout(pad=0.3)
    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"figS1.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
