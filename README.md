# Figures of "Characterizing urban mobility pattern shifts during weekends"

Code that produces the figures of the paper and of its Supplementary Information from the
working-day (WD) and holiday (HD) origin-destination networks of 56 metropolitan areas.

The networks are built from geolocated Twitter data, which cannot be redistributed, so the data are
not included. This README describes the files the scripts expect.

## Figures

| Figure | Script | Input |
|---|---|---|
| Fig. 1 | `fig1.py` | OD networks (3 cities), boundaries, GSHHG coastline |
| Fig. 2 | `fig2.py` | OD networks (3 cities), `city_metrics.csv` |
| Fig. 3 | `fig3.py` | `city_metrics.csv` |
| Fig. 4 | `fig4.py` | `shap_values.csv` |
| Fig. S1 | `figS1.py` | `city_metrics.csv` |
| Fig. S2 | `figS2.py` | `users_population.csv` |
| Fig. S3, S4 | `figS3_S4.py` | `shap_values.csv` |
| Fig. S5 | `figS5.py` | `shap_groups.csv`, `city_metrics.csv` |
| SHAP figures of the single cities | `fig_shap_cities.py` | `shap_values.csv` |

`city_metrics.py` computes `city_metrics.csv` (CPC at 1, 2 and 4 km and the standard deviation of
the pair asymmetry) from the OD networks of all cities. The figures are written to `output/`.
The scripts also print the numbers quoted in the text.

The SHAP values come from the Deep Gravity models of each city and regime, which are not part of
this code.

## Data

The data folder is `data/` next to the scripts, or the folder given by the environment variable
`MOBILITY_DATA`:

```
data/
  od/<key>/<key>_residents/<width>_cells/     width = 1000, 2000, 4000
      cell_coordinates.csv                    cell_id, x_min, y_min, x_max, y_max (EPSG:3857)
      od_matrix_working_day_residents.csv     cell_origin, cell_destination, count
      od_matrix_holiday_residents.csv
  fua/boundary_<key>.gpkg                     GHS Functional Urban Area of the city
  osm/boundary_<key>.gpkg                     OpenStreetMap administrative boundary
  coast/GSHHS_h_L1.shp                        GSHHG coastline, full resolution
  tables/
      city_metrics.csv                        written by city_metrics.py
      users_population.csv                    city_name, users_fua, pop_domain
      shap_values.csv                         city, regime, cpc, expected_value, distance_km,
                                              O_<feature>, D_<feature> (mean signed SHAP values)
      shap_groups.csv                         city, regime, group, mean_abs_shap
```

`<key>` is the file name of each city, listed in `common.py`. The 2 and 4 km networks aggregate the
1 km cells into nested 2x2 and 4x4 blocks. A cell belongs to a city if its centre lies inside the
FUA, and only trips between two such cells are used.

## Running

```
pip install -r requirements.txt
python city_metrics.py
python fig1.py
python fig2.py
...
```

The basemap of Fig. 1 is downloaded from CARTO (OpenStreetMap contributors, CARTO).
