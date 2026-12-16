"""Fig. 1: maps of the cell-level asymmetry d_i in Istanbul, New York and St. Petersburg.

d_i = 100 (O_i^HD - O_i^WD) / sum_k |O_k^HD - O_k^WD|, where O_i is the share of trips leaving
cell i. The values, the drawn area and the map windows are in data_fig1.py (see
make_figure_data.py). The CARTO Positron basemap needs an API key, read from the environment
variable CARTO_API_KEY.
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
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib_scalebar.scalebar import ScaleBar
from pyproj import Transformer
import shapely
from shapely.geometry import LineString

import common as C
from data_fig1 import MAPS

LIMIT = 0.1                                   # colour scale, in %
CMAP = LinearSegmentedColormap.from_list(
    "asymmetry", ["#264653", "#2a9d8f", "#F7F7F7", "#f4a261", "#e76f51"])
RED = "#D62828"
TILES = "https://a.basemaps.cartocdn.com/{style}/{{z}}/{{x}}/{{y}}.png?key=" + os.environ.get("CARTO_API_KEY", "")
FONT = 15


def prepare(city):
    m = MAPS[city]
    cells = C.table(m["cells"])
    x, y = m["x0"] + 1000 * cells["i"], m["y0"] + 1000 * cells["j"]
    grid = gpd.GeoDataFrame({"value": cells["d"]}, crs=3857,
                            geometry=shapely.box(x, y, x + 1000, y + 1000))
    area = shapely.from_wkt(m["area"])
    grid = gpd.clip(grid, area)
    polygons = getattr(area, "geoms", [area])
    outline = gpd.GeoSeries([LineString(p.exterior.coords) for p in polygons], crs=3857)
    return {"grid": grid, "outline": outline, "full": m["full"], "zoom": m["zoom"]}


def draw_map(ax, g, window, norm, labels=False):
    ax.set_xlim(window[0], window[2])
    ax.set_ylim(window[1], window[3])
    ax.set_aspect("equal")
    ctx.add_basemap(ax, crs=3857, source=TILES.format(style="light_all"), alpha=0.65,
                    attribution=False, zorder=1)
    g["grid"].cx[window[0]:window[2], window[1]:window[3]].plot(
        column="value", cmap=CMAP, norm=norm, ax=ax, lw=0, alpha=0.84, zorder=10)
    g["outline"].plot(ax=ax, lw=0.9, color="#303030", zorder=20)
    if labels:
        ctx.add_basemap(ax, crs=3857, source=TILES.format(style="light_only_labels"),
                        attribution=False, zorder=30)
    ax.set_xlim(window[0], window[2])
    ax.set_ylim(window[1], window[3])
    ax.axis("off")

    _, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(0, (window[1] + window[3]) / 2)
    bar = ScaleBar(np.cos(np.radians(lat)), units="m", length_fraction=0.2, location="lower left",
                   box_alpha=0.72, font_properties={"size": 11})
    bar.set_zorder(200)
    ax.add_artist(bar)


def draw_city(fig, ax_full, ax_zoom, city, letter, g, norm):
    zoom = g["zoom"]
    draw_map(ax_full, g, g["full"], norm)
    ax_full.add_patch(Rectangle(zoom[:2], zoom[2] - zoom[0], zoom[3] - zoom[1], fill=False,
                                edgecolor=RED, lw=1.6, zorder=40))
    ax_full.text(0.02, 0.985, letter, transform=ax_full.transAxes, fontsize=26, weight="bold",
                 va="top", zorder=120,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=2))
    ax_full.text(0.97, 0.985, city, transform=ax_full.transAxes, fontsize=30, weight="bold",
                 ha="right", va="top", zorder=120)

    draw_map(ax_zoom, g, zoom, norm, labels=True)
    ax_zoom.add_patch(Rectangle((0, 0), 1, 1, transform=ax_zoom.transAxes, fill=False,
                                edgecolor=RED, lw=1.8, clip_on=False, zorder=100))
    for x_data, x_axes in ((zoom[0], 0), (zoom[2], 1)):
        fig.add_artist(ConnectionPatch((x_data, zoom[1]), (x_axes, 1), ax_full.transData,
                                       ax_zoom.transAxes, color=RED, lw=1.6, ls=(0, (6, 4))))


def main():
    norm = Normalize(-LIMIT, LIMIT)
    fig = plt.figure(figsize=(17, 9.7))
    grid = fig.add_gridspec(2, 3, left=0.005, right=0.84, bottom=0.01, top=0.99,
                            wspace=0.04, hspace=0.07)
    for i, city in enumerate(C.CASE_STUDIES):
        g = prepare(city)
        share = (g["grid"]["value"].abs() > LIMIT).mean()
        print(f"{city}: {len(g['grid'])} cells drawn, {100 * share:.1f}% beyond the colour scale")
        draw_city(fig, fig.add_subplot(grid[0, i]), fig.add_subplot(grid[1, i]), city, "abc"[i],
                  g, norm)

    bar = fig.colorbar(ScalarMappable(norm, CMAP), cax=fig.add_axes([0.855, 0.05, 0.028, 0.9]),
                       extend="both")
    bar.set_label(r"$d_i$ (weighted asymmetry)", fontsize=FONT + 9)
    bar.ax.tick_params(labelsize=FONT + 7)

    C.OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.OUT / f"fig1.{ext}", dpi=300, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
