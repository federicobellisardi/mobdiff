"""Fig. S5: mean absolute SHAP value of the feature groups in Istanbul and New York.

Input: data/tables/shap_groups.csv with columns city, regime (weekday, weekend), group and
mean_abs_shap, the mean |SHAP| of the group over the flows of the city. This file is not part of
the repository: it comes from the Deep Gravity models. The values are
normalized to sum to one within each city and regime, and the groups are ordered by their
working-day value. Also prints the NKTD between the working-day and holiday rankings.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from data_tables import CITY_METRICS

CITIES = ["Istanbul", "New York"]
COLORS = {"weekday": "#3a87c0", "weekend": "#e8873a"}
NAMES = {"weekday": "Working day", "weekend": "Holiday"}


def nktd(a, b):
    """Share of pairs of groups ranked in opposite order."""
    i, j = np.triu_indices(len(a), 1)
    return np.mean((a[i] - a[j]) * (b[i] - b[j]) < 0)


def main():
    groups = pd.read_csv(C.TABLES / "shap_groups.csv")
    groups["share"] = groups["mean_abs_shap"] / groups.groupby(["city", "regime"])["mean_abs_shap"].transform("sum")
    cpc = C.table(CITY_METRICS, index_col="city")["cpc_1km"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, letter, city in zip(axes, "ab", CITIES):
        d = groups[groups["city"] == city].pivot(index="group", columns="regime", values="share")
        d = d.sort_values("weekday")
        print(f"{city}: CPC = {cpc[city]:.3f}, {len(d)} groups, "
              f"NKTD = {nktd(d['weekday'].to_numpy(), d['weekend'].to_numpy()):.2f}")

        y = np.arange(len(d))
        for offset, regime in ((0.18, "weekday"), (-0.18, "weekend")):
            ax.barh(y + offset, d[regime], height=0.36, color=COLORS[regime], label=NAMES[regime])
            for yi, v in zip(y + offset, d[regime]):
                ax.text(v, yi, f" {v:.2f}", va="center", fontsize=7)
        ax.set_yticks(y, d.index, fontsize=9)
        ax.set_xlabel("Mean |SHAP| (normalized)", fontsize=8)
        ax.set_title(f"({letter}) {city}", fontsize=11, fontweight="bold")
        ax.grid(axis="x", color="#bbbbbb", ls=":", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=4)
    C.OUT.mkdir(exist_ok=True)
    fig.savefig(C.OUT / "figS5.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
