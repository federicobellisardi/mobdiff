"""Compute the values drawn in the figures and write them to data_tables.py and data_fig1.py.

This is the only script that reads the OD networks, which cannot be distributed (see README).
The figure scripts read the values from the two modules it writes.

data_tables.py   CPC at 1, 2 and 4 km and sigma of every city, the d_ij histograms of Fig. 2,
                 users and population (Fig. S2) and the mean SHAP values (Fig. 4, S3, S4 and the
                 SHAP figures of the single cities)
data_fig1.py     d_i of every cell of the three maps of Fig. 1, with the drawn area and windows
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import box

import common as C

OD_DIR = C.DATA / "od"            # <key>/<key>_residents/<width>_cells/
FUA_DIR = C.DATA / "fua"          # boundary_<key>.gpkg
OSM_DIR = C.DATA / "osm"          # boundary_<key>.gpkg
COAST = C.DATA / "coast" / "GSHHS_h_L1.shp"
CELL_FILE = "cell_coordinates.csv"
OD_FILES = {"wd": "od_matrix_working_day_residents.csv", "hd": "od_matrix_holiday_residents.csv"}
HERE = Path(__file__).parent

# Fig. 1
MAP_DOMAIN = {"St. Petersburg": OSM_DIR}      # default: FUA
CENTRES = {"Istanbul": (28.97696, 41.00527), "New York": (-74.005973, 40.714353),
           "St. Petersburg": (30.335099, 59.93428)}     # lon, lat of the zoom centre
ZOOM_KM = {"Istanbul": 15, "New York": 30, "St. Petersburg": 20}    # side of the zoom, on the ground

# Fig. 2
N_BINS = 21


def network_dir(city, width=1000):
    key = C.CITIES[city]
    return OD_DIR / key / f"{key}_residents" / f"{width}_cells"


def boundary_file(city, folder=FUA_DIR):
    return folder / f"boundary_{C.CITIES[city]}.gpkg"


def load_cells(folder):
    """Grid cells (EPSG:3857 bounds) with the lon/lat of their centre."""
    cells = pd.read_csv(folder / CELL_FILE)
    to_lonlat = Transformer.from_crs(3857, 4326, always_xy=True)
    lon0, lat0 = to_lonlat.transform(cells["x_min"].to_numpy(), cells["y_min"].to_numpy())
    lon1, lat1 = to_lonlat.transform(cells["x_max"].to_numpy(), cells["y_max"].to_numpy())
    # centre of the cell in lon/lat, as in the analysis pipeline
    cells["lon"] = (lon0 + lon1) / 2
    cells["lat"] = (lat0 + lat1) / 2
    return cells


def load_network(city, width=1000, boundary=None):
    """Cells inside the boundary and the OD shares f_ij of the two regimes.

    A cell belongs to the domain if its centre lies in the boundary (default: the FUA). Only trips
    between two cells of the domain are kept. Each regime is normalized to one; the pairs are the
    union of those observed in either regime.
    """
    folder = network_dir(city, width)
    cells = load_cells(folder)
    polygon = gpd.read_file(boundary or boundary_file(city)).to_crs(4326).union_all()
    cells = cells[shapely.contains_xy(polygon, cells["lon"], cells["lat"])]
    inside = set(cells["cell_id"])

    flows = {}
    for regime, name in OD_FILES.items():
        od = pd.read_csv(folder / name)
        od = od[od["cell_origin"].isin(inside) & od["cell_destination"].isin(inside)]
        flows[regime] = od.groupby(["cell_origin", "cell_destination"])["count"].sum()
    pairs = pd.concat(flows, axis=1).fillna(0)
    return cells, pairs / pairs.sum()


def cpc(f):
    return np.minimum(f["wd"], f["hd"]).sum()


def pair_asymmetry(f):
    """d_ij = (f_HD - f_WD) / (f_HD + f_WD) and the trip weight of each pair, (f_HD + f_WD) / 2."""
    total = f["hd"] + f["wd"]
    return (f["hd"] - f["wd"]) / total, total / 2


def city_metrics():
    """CPC at 1, 2 and 4 km and sigma, the trip-weighted standard deviation of d_ij at 1 km.

    The 2 and 4 km networks are the 1 km networks aggregated into nested 2x2 and 4x4 blocks.
    """
    rows = []
    for city in C.CITIES:
        row = {"city": city}
        for width in (1000, 2000, 4000):
            _, f = load_network(city, width)
            row[f"cpc_{width // 1000}km"] = cpc(f)
            if width == 1000:
                d, w = pair_asymmetry(f)
                row["sigma"] = np.sqrt(np.sum(w * (d - np.sum(w * d)) ** 2))
        print(city, round(row["cpc_1km"], 4), flush=True)
        rows.append(row)
    return pd.DataFrame(rows)


def pair_histograms():
    """Shares of all trips in each d_ij bin, common to both regimes and not common (Fig. 2a-c).

    A pair with weight w = (f_HD + f_WD) / 2 contributes min(f_WD, f_HD) = w (1 - |d|) to the
    shared trips and w |d| to the others, so the two histograms sum to CPC and 1 - CPC.
    """
    centres = np.linspace(-1, 1, N_BINS)
    width = centres[1] - centres[0]
    edges = np.append(centres - width / 2, centres[-1] + width / 2)
    rows = []
    for city in C.CASE_STUDIES:
        _, f = load_network(city)
        d, w = pair_asymmetry(f)
        shared = np.histogram(d, bins=edges, weights=w * (1 - d.abs()))[0]
        other = np.histogram(d, bins=edges, weights=w * d.abs())[0]
        rows += [{"city": city, "bin": b, "shared": s, "non_shared": o}
                 for b, s, o in zip(centres.round(2), shared, other)]
    return pd.DataFrame(rows)


def square(xmin, ymin, xmax, ymax, pad=0.05):
    """Square window around the bounds, with a margin."""
    side = (1 + 2 * pad) * max(xmax - xmin, ymax - ymin)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    return cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2


def map_data(city):
    """Fig. 1: d_i = 100 (O_i^HD - O_i^WD) / sum_k |O_k^HD - O_k^WD|, O_i the outflow share of i.

    Istanbul and New York are mapped on their FUA, St. Petersburg on its administrative boundary.
    The drawn area is the domain clipped to the coastline (GSHHG, full resolution).
    """
    domain = boundary_file(city, MAP_DOMAIN.get(city, FUA_DIR))
    cells, f = load_network(city, boundary=domain)
    out = f.groupby(level="cell_origin").sum()
    change = out["hd"] - out["wd"]
    d = 100 * change / change.abs().sum()

    shape = gpd.read_file(domain).to_crs(3857).union_all().buffer(0)
    full = square(*shape.bounds)
    bounds_lonlat = gpd.GeoSeries([box(*full)], crs=3857).to_crs(4326).total_bounds
    land = gpd.read_file(COAST, bbox=tuple(bounds_lonlat)).to_crs(3857).union_all()
    area = shape.intersection(land).buffer(0)

    # Web Mercator stretches lengths by 1 / cos(latitude)
    lon, lat = CENTRES[city]
    x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(lon, lat)
    half = 500 * ZOOM_KM[city] / np.cos(np.radians(lat))

    # cell "i_j" has its lower-left corner at (x0 + 1000 i, y0 + 1000 j)
    cells = cells.set_index("cell_id").loc[d.index]
    ij = np.array([[int(k) for k in cell.split("_")] for cell in cells.index])
    x0 = float((cells["x_min"] - 1000 * ij[:, 0]).iloc[0])
    y0 = float((cells["y_min"] - 1000 * ij[:, 1]).iloc[0])
    table = pd.DataFrame({"i": ij[:, 0], "j": ij[:, 1], "d": d.to_numpy()})
    return {"x0": x0, "y0": y0, "full": full, "zoom": (x - half, y - half, x + half, y + half),
            "area": shapely.to_wkt(area, rounding_precision=1), "cells": table}


def csv_text(df, fmt=None):
    return df.to_csv(index=False, float_format=fmt, lineterminator="\n")


def write_tables():
    metrics = city_metrics()
    histograms = pair_histograms()
    users = pd.read_csv(C.TABLES / "users_population.csv")[["city_name", "users_fua", "pop_domain"]]
    users = users.rename(columns={"city_name": "city"})
    shap = pd.read_csv(C.TABLES / "shap_values.csv")
    shap = shap[shap["city"].isin(C.CITIES)].drop(columns=["rank", "emd_m"])

    blocks = {
        "CITY_METRICS": ("CPC at 1, 2 and 4 km and sigma (1 km)", csv_text(metrics)),
        "PAIR_HISTOGRAMS": ("shares of all trips by d_ij bin, Fig. 2a-c", csv_text(histograms)),
        "USERS_POPULATION": ("detected resident users and WorldPop 2020 population of the FUA cells",
                             csv_text(users)),
        "SHAP_VALUES": ("mean signed SHAP values of the Deep Gravity models and the CPC used in the "
                        "SHAP analysis", csv_text(shap)),
    }
    text = '"""Values drawn in the figures. Written by make_figure_data.py, do not edit."""\n'
    for name, (comment, body) in blocks.items():
        text += f'\n# {comment}\n{name} = """\\\n{body}"""\n'
    (HERE / "data_tables.py").write_text(text)


def write_maps():
    text = ('"""Values of the maps of Fig. 1 (d_i in %, cell i_j with lower-left corner at\n'
            '(x0 + 1000 i, y0 + 1000 j) in EPSG:3857). Written by make_figure_data.py, do not edit."""'
            '\n\nMAPS = {\n')
    for city in C.CASE_STUDIES:
        m = map_data(city)
        text += (f'    "{city}": dict(\n'
                 f'        x0={m["x0"]!r}, y0={m["y0"]!r},\n'
                 f'        full={tuple(round(float(v), 1) for v in m["full"])},\n'
                 f'        zoom={tuple(round(float(v), 1) for v in m["zoom"])},\n'
                 f'        area="{m["area"]}",\n'
                 f'        cells="""\\\n{csv_text(m["cells"], "%.6g")}"""),\n')
    text += "}\n"
    (HERE / "data_fig1.py").write_text(text)


if __name__ == "__main__":
    write_tables()
    write_maps()
