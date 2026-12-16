"""Fig. S3 and S4: region effects in the regression of CPC on the SHAP shifts.

S3: partial residuals of CPC by region, i.e. CPC minus the fitted effects of the shifts and of
the direction; the horizontal lines are the region intercepts. S4: CPC predicted by the
regression against the observed one, with the lines y = x + delta of each region.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import common as C
from shap_shifts import FEATURES, load_shifts, regression

ORDER = ["Asia", "Europe", "Northern America", "Latin America and the Caribbean"]


def region_effects(model):
    effects = {"Asia": 0.0}
    for name in ORDER[1:]:
        effects[name] = model.params[f'C(region, Treatment("Asia"))[T.{name}]']
    return effects


def partial_residuals(model, data):
    origin = model.params['C(direction, Treatment("destination"))[T.origin]']
    fitted = data[list(FEATURES)] @ model.params[list(FEATURES)]
    return data["cpc"] - fitted - origin * (data["direction"] == "origin")


def figure_s3(data, residuals, effects, intercept):
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, name in enumerate(ORDER):
        r = residuals[data["region"] == name]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(r)), r, s=40, alpha=0.75,
                   color=C.REGION_COLORS[name], edgecolor="#333333", lw=0.4)
        ax.hlines(intercept + effects[name], i - 0.3, i + 0.3, color=C.REGION_COLORS[name], lw=2.5)
    ax.set_xticks(range(len(ORDER)), ["Asia", "Europe", "Northern\nAmerica",
                                      "Latin America\nand the Caribbean"])
    ax.set_ylabel("Partial residual of CPC")
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def figure_s4(data, model, effects):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for name in ORDER:
        d = data["region"] == name
        ax.scatter(data.loc[d, "cpc"], model.fittedvalues[d], s=40, alpha=0.75,
                   color=C.REGION_COLORS[name], edgecolor="#333333", lw=0.4)
    low = min(data["cpc"].min(), model.fittedvalues.min()) - 0.03
    high = max(data["cpc"].max(), model.fittedvalues.max()) + 0.03
    line = np.array([low, high])
    for name in ORDER:
        text = "reference" if name == "Asia" else f"δ = {effects[name]:+.3f}".replace("-", "−")
        ax.plot(line, line + effects[name], color=C.REGION_COLORS[name], lw=2,
                label=f"{name} ({text})")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.set_aspect("equal")
    ax.set_xlabel("Observed CPC")
    ax.set_ylabel("Predicted CPC")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def main():
    model, data = regression(load_shifts())
    print(f"N = {int(model.nobs)}, R^2 = {model.rsquared:.3f}, adj. R^2 = {model.rsquared_adj:.3f}, "
          f"F({int(model.df_model)}, {int(model.df_resid)}) = {model.fvalue:.2f}")
    effects = region_effects(model)
    print("region effects:", {k: round(float(v), 4) for k, v in effects.items()})

    residuals = partial_residuals(model, data)
    figures = {"figS3": figure_s3(data, residuals, effects, model.params["Intercept"]),
               "figS4": figure_s4(data, model, effects)}
    C.OUT.mkdir(exist_ok=True)
    for name, fig in figures.items():
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(C.OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
