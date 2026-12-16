"""SI figures of the single cities: largest mean SHAP contributions on working days and holidays.

Input: data/tables/shap_values.csv (see shap_shifts.py), which also holds the expected value
E[f(x)] of the model of each city and regime. Writes output/shap/shap_<city>.pdf.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as C
from shap_shifts import FEATURES

N_FEATURES = 8
REGIMES = {"weekday": ("Working day", "#eef3fa"), "weekend": ("Holiday", "#fcf3ec")}
POSITIVE, NEGATIVE = "#d6404e", "#3a87c0"
SIDES = {"O": "Origin", "D": "Dest."}


def feature_label(column):
    if column == "distance_km":
        return "Distance"
    side, name = column.split("_", 1)
    return f"{SIDES[side]} {FEATURES[name][0].lower()}{FEATURES[name][1:]}"


def plot_regime(ax, row, title, background):
    base = row["expected_value"]
    values = row[[c for c in row.index if c == "distance_km" or c[:2] in ("O_", "D_")]]
    values = values.reindex(values.abs().sort_values(ascending=False).index[:N_FEATURES])
    y = np.arange(len(values))[::-1]

    ax.set_facecolor(background)
    ax.barh(y, values, left=base, height=0.4, color=np.where(values > 0, POSITIVE, NEGATIVE))
    ax.axvline(base, color="#333333", ls="--", lw=1)
    for yi, v in zip(y, values):
        ax.text(base + v, yi, f" {v:+.3f} ".replace("-", "−"), va="center", ha="left" if v > 0 else "right",
                fontsize=8)
    span = values.abs().max()
    ax.set_xlim(base - 1.35 * span, base + 1.35 * span)
    ax.set_yticks(y, [feature_label(c) for c in values.index], fontsize=9)
    ax.set_xlabel("Model output (log scale)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title(f"{title}    $E[f(x)] = {base:.3f}$", fontsize=10, fontweight="bold")
    ax.grid(axis="x", color="#bbbbbb", ls=":", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def main():
    shap = pd.read_csv(C.TABLES / "shap_values.csv").set_index(["city", "regime"])
    out = C.OUT / "shap"
    out.mkdir(parents=True, exist_ok=True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=POSITIVE), plt.Rectangle((0, 0), 1, 1, color=NEGATIVE),
               plt.Line2D([], [], color="#333333", ls="--")]

    for city in C.CITIES:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
        for ax, (regime, (title, background)) in zip(axes, REGIMES.items()):
            plot_regime(ax, shap.loc[(city, regime)], title, background)
        fig.suptitle(C.label(city), fontsize=14, fontweight="bold")
        fig.legend(handles, ["Positive contribution", "Negative contribution", "Expected value E[f(x)]"],
                   loc="lower center", ncol=3, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=4)
        name = city.lower().replace(".", "").replace(" ", "_").replace("-", "_")
        fig.savefig(out / f"shap_{name}.pdf", bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
