"""Cities, regions, colours and paths shared by the figure scripts."""

import io
import os
from pathlib import Path

import pandas as pd

DATA = Path(os.environ.get("MOBILITY_DATA", Path(__file__).parent / "data"))
TABLES = DATA / "tables"
OUT = Path(__file__).parent / "output"

# display name -> key used in the file names of the data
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


def table(text, **kwargs):
    """DataFrame from a CSV block of data_tables.py or data_fig1.py."""
    return pd.read_csv(io.StringIO(text), **kwargs)
