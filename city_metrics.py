"""CPC at 1, 2 and 4 km and the spread of the pair asymmetry for every city.

The 2 and 4 km networks are the 1 km networks aggregated into nested 2x2 and 4x4 blocks of cells.
Writes data/tables/city_metrics.csv, read by fig2.py, fig3.py and figS1.py.
"""

import numpy as np
import pandas as pd

import common as C


def main():
    rows = []
    for city in C.CITIES:
        row = {"city": city}
        for width in (1000, 2000, 4000):
            _, f, trips = C.load_network(city, width)
            row[f"cpc_{width // 1000}km"] = C.cpc(f)
            if width == 1000:
                d, w = C.pair_asymmetry(f)
                row["sigma"] = np.sqrt(np.sum(w * (d - np.sum(w * d)) ** 2))
                row["pairs"] = len(f)
                row["trips_wd"], row["trips_hd"] = int(trips["wd"]), int(trips["hd"])
        print(city, round(row["cpc_1km"], 4), flush=True)
        rows.append(row)

    C.TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.TABLES / "city_metrics.csv", index=False)


if __name__ == "__main__":
    main()
