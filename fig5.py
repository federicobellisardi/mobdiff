"""Fig. 5: importance of the retail count feature in the centres of New York, Istanbul and
St. Petersburg, on working days (top) and holidays (bottom).

The cell values are in data_fig5.py. The CARTO Positron basemap needs an API key, read from the
environment variable CARTO_API_KEY.
"""

import os

import contextily as ctx
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from shapely.geometry import box

import common as C
from data_fig5 import DATA

CITIES = ["New York", "Istanbul", "St. Petersburg"]
REGIMES = {"WD": "Working days", "HD": "Holidays"}
SCALEBAR_KM = {"New York": 5, "Istanbul": 2, "St. Petersburg": 2}
CMAP = LinearSegmentedColormap.from_list("reds", plt.cm.Reds(np.linspace(0.12, 1.0, 256)))
TILES = "https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?key=" + os.environ.get("CARTO_API_KEY", "")


def load_cells(city):
    rows = [line.split(",") for line in DATA[city]["cells"].strip().splitlines()]
    value = lambda s: float(s) if s else np.nan
    x = [1000 * float(r[0]) for r in rows]
    y = [1000 * float(r[1]) for r in rows]
    cells = gpd.GeoDataFrame({"WD": [value(r[2]) for r in rows], "HD": [value(r[3]) for r in rows]},
                             geometry=[box(a, b, a + 1000, b + 1000) for a, b in zip(x, y)],
                             crs=DATA[city]["epsg"])
    return cells.to_crs(3857)


def window(lat, lon, side_km):
    """Square window of side_km on the ground, centred on (lat, lon), in EPSG:3857."""
    dlat = side_km / 2 / 110.57
    dlon = side_km / 2 / (111.32 * np.cos(np.radians(lat)))
    corners = gpd.GeoSeries.from_xy([lon - dlon, lon + dlon], [lat - dlat, lat + dlat], crs=4326)
    corners = corners.to_crs(3857)
    return corners.x.min(), corners.x.max(), corners.y.min(), corners.y.max()


def scalebar(ax, km, lat):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    length = 1000 * km / np.cos(np.radians(lat))     # Web Mercator stretches lengths
    x, y = x0 + 0.05 * (x1 - x0), y0 + 0.06 * (y1 - y0)
    ax.plot([x, x + length], [y, y], color="k", lw=2.5, solid_capstyle="butt", zorder=6)
    ax.text(x + length / 2, y, f"{km} km", ha="center", va="bottom", fontsize=9, zorder=6)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(16, 11), gridspec_kw=dict(hspace=0.06, wspace=0.06))
    for j, city in enumerate(CITIES):
        cells = load_cells(city)
        lat, lon, side = DATA[city]["zoom"]
        xmin, xmax, ymin, ymax = window(lat, lon, side)
        for i, (regime, name) in enumerate(REGIMES.items()):
            ax = axes[i, j]
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal")
            ctx.add_basemap(ax, source=TILES, crs=3857, attribution_size=5, zorder=0)
            observed = cells[cells[regime].notna()]
            observed.plot(ax=ax, color=CMAP(observed[regime].to_numpy()), lw=0, zorder=3)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            scalebar(ax, SCALEBAR_KM[city], lat)
            ax.text(0.02, 0.97, name, transform=ax.transAxes, fontsize=11, va="top", zorder=8,
                    bbox=dict(fc="white", ec="none", alpha=0.8))
            ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
            for spine in ax.spines.values():
                spine.set_edgecolor("#555555")
                spine.set_linewidth(0.8)
        axes[0, j].set_title(city, fontsize=15, fontweight="bold")

    bar = fig.colorbar(ScalarMappable(Normalize(0, 1), CMAP), cax=fig.add_axes([0.92, 0.3, 0.012, 0.4]))
    bar.set_label("Retail count importance (normalized)", fontsize=11)

    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"fig5.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
