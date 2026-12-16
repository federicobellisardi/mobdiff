# Figures of "Characterizing urban mobility pattern shifts during weekends"

Code that produces the figures of the paper and of its Supplementary Information from the
working-day (WD) and holiday (HD) origin-destination networks of 56 metropolitan areas.

The networks are built from geolocated Twitter data, which cannot be redistributed. The values
drawn in the figures (city-level metrics, histograms, cell-level values of the maps, SHAP values)
are included in the code, so every figure script runs without the original data.

## Figures

| Figure | Script | Values |
|---|---|---|
| Fig. 1 | `fig1.py` | `data_fig1.py` |
| Fig. 2 | `fig2.py` | `data_tables.py` |
| Fig. 3 | `fig3.py` | `data_tables.py` |
| Fig. 4 | `fig4.py` | `data_tables.py` |
| Fig. 5 | `fig5.py` | `data_fig5.py` |
| Fig. S1 | `figS1.py` | `data_tables.py` |
| Fig. S2 | `figS2.py` | `data_tables.py` |
| Fig. S3, S4 | `figS3_S4.py` | `data_tables.py` |
| Fig. S5 | `figS5.py` | `data/tables/shap_groups.csv` (not included) |
| SHAP figures of the single cities | `fig_shap_cities.py` | `data_tables.py` |

The figures are written to `output/`. The scripts also print the numbers quoted in the text.

```
pip install -r requirements.txt
python fig1.py
python fig2.py
...
```

The basemaps of Fig. 1 and 5 are downloaded from CARTO (OpenStreetMap contributors, CARTO) and
need an API key in the environment variable `CARTO_API_KEY`.

## Where the values come from

`make_figure_data.py` computes `data_tables.py` and `data_fig1.py` from the OD networks. It is the
only script that needs the original data, which it reads from `data/` (or from the folder given by
the environment variable `MOBILITY_DATA`):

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
      users_population.csv                    city_name, users_fua, pop_domain
      shap_values.csv                         city, regime, cpc, expected_value, distance_km,
                                              O_<feature>, D_<feature> (mean signed SHAP values)
```

`<key>` is the file name of each city, listed in `common.py`. The 2 and 4 km networks aggregate the
1 km cells into nested 2x2 and 4x4 blocks. A cell belongs to a city if its centre lies inside the
FUA, and only trips between two such cells are used.

The SHAP values and the cell values of Fig. 5 come from the Deep Gravity models of each city and
regime, which are not part of this code.
