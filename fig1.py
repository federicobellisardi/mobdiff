"""Fig. 1: maps of the cell-level asymmetry d_i in Istanbul, New York and St. Petersburg.

d_i = 100 (O_i^HD - O_i^WD) / sum_k |O_k^HD - O_k^WD|, where O_i is the share of trips leaving
cell i: the percentage of the total change in outflows between the two regimes that occurs in i.

Istanbul and New York are mapped on their FUA. St. Petersburg is mapped on its administrative
boundary (OpenStreetMap), so its values are computed on a smaller domain than the other results.
The maps are clipped to the coastline (GSHHG, full resolution) and drawn over a CARTO Positron
basemap; cells without outgoing trips are not drawn. The CARTO tiles need an API key, read from
the environment variable CARTO_API_KEY.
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
from shapely.geometry import LineString, box

import common as C

COAST = C.DATA / "coast" / "GSHHS_h_L1.shp"
CENTRES = {"Istanbul": (28.97696, 41.00527), "New York": (-74.005973, 40.714353),
           "St. Petersburg": (30.335099, 59.93428)}     # lon, lat of the zoom centre
DOMAIN = {"St. Petersburg": C.DATA / "osm" / "boundary_saintpetersbourg.gpkg"}    # default: FUA
ZOOM_KM = {"Istanbul": 15, "New York": 30, "St. Petersburg": 20}    # side of the zoom, on the ground
LIMIT = 0.1                                   # colour scale, in %
CMAP = LinearSegmentedColormap.from_list(
    "asymmetry", ["#264653", "#2a9d8f", "#F7F7F7", "#f4a261", "#e76f51"])
RED = "#D62828"
TILES = "https://a.basemaps.cartocdn.com/{style}/{{z}}/{{x}}/{{y}}.png?key=" + os.environ.get("CARTO_API_KEY", "")
FONT = 15


def cell_values(f):
    out = f.groupby(level="cell_origin").sum()
    change = out["hd"] - out["wd"]
    return 100 * change / change.abs().sum()


def square(xmin, ymin, xmax, ymax, pad=0.05):
    """Square window around the bounds, with a margin."""
    side = (1 + 2 * pad) * max(xmax - xmin, ymax - ymin)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def prepare(city):
    domain = DOMAIN.get(city, C.fua_file(city))
    cells, f, _ = C.load_network(city, boundary=domain)
    values = cell_values(f)
    shown = gpd.read_file(domain).to_crs(3857).union_all().buffer(0)
    full = square(*shown.bounds)

    bounds_lonlat = gpd.GeoSeries([box(*full)], crs=3857).to_crs(4326).total_bounds
    land = gpd.read_file(COAST, bbox=tuple(bounds_lonlat)).to_crs(3857).union_all()
    area = shown.intersection(land).buffer(0)

    cells = cells[cells["cell_id"].isin(values.index)]
    grid = gpd.GeoDataFrame(
        {"value": values.loc[cells["cell_id"]].to_numpy()},
        geometry=[box(*b) for b in cells[["x_min", "y_min", "x_max", "y_max"]].to_numpy()],
        crs=3857)
    grid = gpd.clip(grid, area)
    polygons = getattr(area, "geoms", [area])
    outline = gpd.GeoSeries([LineString(p.exterior.coords) for p in polygons], crs=3857)

    # Web Mercator stretches lengths by 1 / cos(latitude)
    lon, lat = CENTRES[city]
    x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(lon, lat)
    half = 500 * ZOOM_KM[city] / np.cos(np.radians(lat))
    zoom = (x - half, y - half, x + half, y + half)
    return {"grid": grid, "outline": outline, "full": full, "zoom": zoom}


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
