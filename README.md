# Figures of "Characterizing urban mobility pattern shifts during weekends"

Code that produces the figures of the paper and of its Supplementary Information. The figures
compare the working-day (WD) and holiday (HD) origin-destination (OD) networks of 56 metropolitan
areas, built from geolocated Twitter data on a 1 km grid.

## Data

The Twitter data and the OD networks cannot be redistributed. The values drawn in the figures are
included in the code instead, so every figure script runs on its own:

| Module | Values |
|---|---|
| `data_tables.py` | for each city: CPC at 1, 2 and 4 km, the spread σ of the OD-pair asymmetry, the number of detected resident users and the population of the Functional Urban Area (FUA); the histograms of Fig. 2a-c; the mean SHAP values of the Deep Gravity models |
| `data_fig1.py` | the cell-level asymmetry d_i of the three maps of Fig. 1 |
| `data_fig5.py` | the normalized importance of the retail count feature in the cells of Fig. 5 |

These are aggregates: they contain no trip counts, users or tweets.

`make_figure_data.py` computes `data_tables.py` and `data_fig1.py` from the OD networks. It is
included to document how the values are obtained, but it needs the original data. The SHAP values
and the values of Fig. 5 come from the Deep Gravity models of each city and regime, which are not
part of this code.

## Figures

| Figure | Script |
|---|---|
| Fig. 1 | `fig1.py` |
| Fig. 2 | `fig2.py` |
| Fig. 3 | `fig3.py` |
| Fig. 4 | `fig4.py` |
| Fig. 5 | `fig5.py` |
| Fig. S1 | `figS1.py` |
| Fig. S2 | `figS2.py` |
| Fig. S3, S4 | `figS3_S4.py` |
| Fig. S5 | `figS5.py` |
| SHAP figures of the single cities | `fig_shap_cities.py` |

`common.py` holds the list of cities, the regions and the colours; `shap_shifts.py` the SHAP shifts
and the regression of Fig. 4, S3 and S4. Fig. S5 needs the mean absolute SHAP value of each group of
features (`data/tables/shap_groups.csv`: city, regime, group, mean_abs_shap), which is not included.

## Running

```
pip install -r requirements.txt
export CARTO_API_KEY=...        # basemaps of Fig. 1 and 5
python fig1.py
python fig2.py
...
```

The figures are written to `output/`. The scripts also print the numbers quoted in the text.
Basemaps: OpenStreetMap contributors, CARTO.

## Recomputing the values

`make_figure_data.py` reads the original data from `data/`, or from the folder given by the
environment variable `MOBILITY_DATA`:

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
                                              O_<feature>, D_<feature>
```

`<key>` is the name of each city in the file names, listed in `common.py`. A cell belongs to a city
if its centre lies inside the domain, and only trips between two such cells are used. The 2 and
4 km networks aggregate the 1 km cells into nested 2x2 and 4x4 blocks.
