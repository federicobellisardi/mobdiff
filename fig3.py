"""Fig. 3: working-day versus holiday CPC of the 56 cities at 1 km, coloured by region."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import common as C

N_EXTREMES = 10


def main():
    cpc = pd.read_csv(C.TABLES / "city_metrics.csv", index_col="city")["cpc_1km"]
    cpc = cpc.sort_values(ascending=False)
    top, bottom = cpc.head(N_EXTREMES).mean(), cpc.tail(N_EXTREMES).mean()
    print(f"median {cpc.median():.3f}, top {N_EXTREMES} {top:.3f}, bottom {N_EXTREMES} {bottom:.3f}")

    fig, ax = plt.subplots(figsize=(20, 7))
    x = np.arange(len(cpc))
    ax.bar(x, cpc - 0.5, bottom=0.5, width=0.76, zorder=3,
           color=[C.REGION_COLORS[C.REGION[city]] for city in cpc.index])
    ax.set_xticks(x, [C.label(city) for city in cpc.index], rotation=90, fontsize=18,
                  fontweight="bold")
    ax.set_xlim(-0.7, len(cpc) - 0.3)
    ax.set_ylim(0.5, 1)
    ax.set_ylabel("CPC", fontsize=22, fontweight="bold")
    ax.tick_params(axis="y", labelsize=22)
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.spines[["top", "right"]].set_visible(False)

    handles = [Patch(color=color, label=region) for region, color in C.REGION_COLORS.items()]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False, prop={"size": 22, "weight": "bold"})
    ax.text(0.88, 0.81, f"Top-Bottom {N_EXTREMES} CPC gap\n"
                        f"{top - bottom:.3f}  ({100 * (top - bottom) / bottom:+.1f}%)",
            transform=ax.transAxes, ha="center", va="top", fontsize=19, fontweight="bold",
            color="#344052", linespacing=1.5)

    fig.tight_layout()
    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"fig3.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
