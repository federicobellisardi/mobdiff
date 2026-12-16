"""SHAP shifts between working days and holidays, and their relation with CPC (Fig. 4, S3, S4).

SHAP_VALUES (data_tables.py) has one row per city and regime (weekday, weekend) with the mean
signed SHAP value of each feature of the Deep Gravity model, on the origin (O_) and destination
(D_) side, plus distance_km, and the CPC of the city used in the SHAP analysis (column cpc). The
shift of a feature is |SHAP_holiday - SHAP_working day|.
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

import common
from data_tables import SHAP_VALUES

FEATURES = {
    "population": "Population",
    "landuse_residential_km2": "Residential land use",
    "landuse_commercial_km2": "Commercial land use",
    "landuse_industrial_km2": "Industrial land use",
    "landuse_retail_km2": "Retail land use",
    "landuse_natural_km2": "Natural land use",
    "roads_residential_km": "Residential roads",
    "roads_main_km": "Main roads",
    "roads_other_km": "Other roads",
    "transport_count": "Transport POIs",
    "food_count": "Food & beverage POIs",
    "health_count": "Health POIs",
    "education_count": "Education POIs",
    "retail_count": "Retail POIs",
    "distance_km": "Distance",
}
SIDES = {"O": "origin", "D": "destination"}


def region(city):
    # the regression has no Oceania level: Sydney is grouped with Asia
    return "Asia" if common.REGION[city] == "Oceania" else common.REGION[city]


def load_shifts():
    """One row per city and side: CPC, region and the SHAP shift of each feature."""
    shap = common.table(SHAP_VALUES)
    wd = shap[shap["regime"] == "weekday"].set_index("city")
    hd = shap[shap["regime"] == "weekend"].set_index("city")
    cpc = wd["cpc"]

    rows = []
    for city in common.CITIES:
        for side, direction in SIDES.items():
            row = {"city": city, "direction": direction, "region": region(city), "cpc": cpc[city]}
            for feature in FEATURES:
                column = feature if feature == "distance_km" else f"{side}_{feature}"
                row[feature] = abs(hd.loc[city, column] - wd.loc[city, column])
            rows.append(row)
    return pd.DataFrame(rows)


def correlations(shifts):
    rows = []
    for direction, group in shifts.groupby("direction"):
        for feature in FEATURES:
            rho, p = spearmanr(group["cpc"], group[feature])
            rows.append({"direction": direction, "feature": feature, "rho": rho, "p": p})
    return pd.DataFrame(rows)


def regression(shifts):
    """OLS of CPC on the log SHAP shifts, with direction and region effects (HC3 errors)."""
    data = shifts.copy()
    data[list(FEATURES)] = np.log(data[list(FEATURES)])
    formula = ('cpc ~ C(direction, Treatment("destination")) + C(region, Treatment("Asia")) + '
               + " + ".join(FEATURES))
    return smf.ols(formula, data).fit(cov_type="HC3"), data
