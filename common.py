"""Shared definitions: cities, regions, colours, data paths and the OD measures of the paper."""

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

DATA = Path(os.environ.get("MOBILITY_DATA", Path(__file__).parent / "data"))
OD_DIR = DATA / "od"            # <key>/<key>_residents/<width>_cells/
FUA_DIR = DATA / "fua"          # boundary_<key>.gpkg
TABLES = DATA / "tables"        # city-level tables
OUT = Path(__file__).parent / "output"

CELL_FILE = "cell_coordinates.csv"
OD_FILES = {"wd": "od_matrix_working_day_residents.csv", "hd": "od_matrix_holiday_residents.csv"}

# display name -> key used in the file names
CITIES = {
    "Amsterdam": "amsterdam", "Atlanta": "atlanta", "Bandung": "bandung", "Bangkok": "bangkok",
    "Barcelona": "barcelone", "Berlin": "berlin", "Bogota": "bogota", "Boston": "boston",
    "Brussels": "bruxelles", "Buenos Aires": "buenosaires", "Caracas": "caracas", "Chicago": "chicago",
    "Dallas": "dallas", "Detroit-Windsor": "detroitwindsor", "Dublin": "dublin",
    "Guadalajara": "guadalajara", "Hong Kong": "hongkong", "Houston": "houston", "Istanbul": "istanbul",
    "Jakarta": "djakarta", "Kuala Lumpur": "kualalumpur", "Lima": "lima", "Lisbon": "lisbon",
    "London": "londres", "Los Angeles": "losangeles", "Madrid": "madrid", "Manchester": "manchester",
    "Manila": "manille", "Mexico City": "mexico", "Miami": "miami", "Milan": "milan",
    "Montreal": "montreal", "Moscow": "moscou", "Nagoya": "nagoya", "New York": "newyork",
    "Osaka": "osaka", "Paris": "paris", "Philadelphia": "philadelphie", "Phoenix": "phoenix",
    "Rio de Janeiro": "riodejaneiro", "Rome": "rome", "San Diego": "sandiego",
    "San Francisco": "sanfrancisco", "Santiago": "santiago", "Santo Domingo": "santodomingo",
    "Sao Paulo": "saopaulo", "Seoul": "seoul", "Singapore": "singapour",
    "St. Petersburg": "saintpetersbourg", "Stockholm": "stockholm", "Sydney": "sydney",
    "Taipei": "taipei", "Tokyo": "tokyo", "Toronto": "toronto", "Vancouver": "vancouver",
    "Washington DC": "washington",
}

# UN M49 regions; the Americas are split into Northern America and Latin America and the Caribbean
REGIONS = {
    "Asia": ["Bandung", "Bangkok", "Hong Kong", "Istanbul", "Jakarta", "Kuala Lumpur", "Manila",
             "Nagoya", "Osaka", "Seoul", "Singapore", "Taipei", "Tokyo"],
    "Europe": ["Amsterdam", "Barcelona", "Berlin", "Brussels", "Dublin", "Lisbon", "London",
               "Madrid", "Manchester", "Milan", "Moscow", "Paris", "Rome", "St. Petersburg",
               "Stockholm"],
    "Northern America": ["Atlanta", "Boston", "Chicago", "Dallas", "Detroit-Windsor", "Houston",
                         "Los Angeles", "Miami", "Montreal", "New York", "Philadelphia", "Phoenix",
                         "San Diego", "San Francisco", "Toronto", "Vancouver", "Washington DC"],
    "Latin America and the Caribbean": ["Bogota", "Buenos Aires", "Caracas", "Guadalajara", "Lima",
                                        "Mexico City", "Rio de Janeiro", "Santiago", "Santo Domingo",
                                        "Sao Paulo"],
    "Oceania": ["Sydney"],
}
REGION = {city: region for region, cities in REGIONS.items() for city in cities}
REGION_COLORS = {
    "Asia": "#D18F32", "Europe": "#5A78B5", "Northern America": "#67A9A1",
    "Latin America and the Caribbean": "#B86A83", "Oceania": "#8D73AA",
}

CASE_STUDIES = ["Istanbul", "New York", "St. Petersburg"]
CASE_COLORS = {"Istanbul": "#264653", "New York": "#2a9d8f", "St. Petersburg": "#e76f51"}
WD_COLOR, HD_COLOR = "#264653", "#e76f51"    # shared / non-shared trips in Fig. 2

LABELS = {"Bogota": "Bogotá", "Sao Paulo": "São Paulo"}


def label(city):
    return LABELS.get(city, city)


def network_dir(city, width=1000):
    key = CITIES[city]
    return OD_DIR / key / f"{key}_residents" / f"{width}_cells"


def fua_file(city):
    return FUA_DIR / f"boundary_{CITIES[city]}.gpkg"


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
    polygon = gpd.read_file(boundary or fua_file(city)).to_crs(4326).union_all()
    cells = cells[shapely.contains_xy(polygon, cells["lon"], cells["lat"])]
    inside = set(cells["cell_id"])

    flows = {}
    for regime, name in OD_FILES.items():
        od = pd.read_csv(folder / name)
        od = od[od["cell_origin"].isin(inside) & od["cell_destination"].isin(inside)]
        flows[regime] = od.groupby(["cell_origin", "cell_destination"])["count"].sum()
    pairs = pd.concat(flows, axis=1).fillna(0)
    trips = pairs.sum()
    return cells, pairs / trips, trips


def cpc(f):
    return np.minimum(f["wd"], f["hd"]).sum()


def pair_asymmetry(f):
    """d_ij = (f_HD - f_WD) / (f_HD + f_WD) and the trip weight of each pair, (f_HD + f_WD) / 2."""
    total = f["hd"] + f["wd"]
    return (f["hd"] - f["wd"]) / total, total / 2
