# Does the best forecast for tomorrow still win a week ahead? (WeatherBench 2, 2022)

Companion code for the Towards Data Science article of the same name by Marcello Pichini.
Repository: https://github.com/marcello-pichini/ai-weather-models-2022
Kaggle: [dataset](https://www.kaggle.com/datasets/marcellopichini/ai-weather-models-vs-ifs-hres-2022-scores) · [notebook](https://www.kaggle.com/code/marcellopichini/ifs-hres-vs-graphcast-vs-aurora-2022-reproduction) (reproduces the figures from the scores, no cloud access needed)

It scores three deterministic forecasts that all start from the ECMWF HRES analysis:

| Name in tables | Bucket path (gs://weatherbench2/datasets/…) | Notes |
|---|---|---|
| IFS HRES | `hres/2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr` | ECMWF physics model |
| GraphCast (oper.) | `graphcast_hres_init_v2/2022-240x121_equiangular_with_poles_conservative.zarr` | Google DeepMind, HRES-initialized |
| Aurora | `aurora/2022-240x121_equiangular_with_poles_conservative.zarr` | Microsoft Research, HRES-initialized |
| GraphCast (ERA5 start) | `graphcast_v2/2022-…` | supplementary only (training years for this file not documented) |

plus a climatology baseline (`era5-hourly-climatology/1990-2019_6h_…`), on 2 m temperature,
lead days 1–10, globally and in WeatherBench 2's Europe box (35–75°N, 12.5°W–42.5°E), for the
709 runs (00/12 UTC, 2022-01-01 12z to 2022-12-21 12z) that all models share.
Truth: the HRES analysis (`hres_t0`, main) and ERA5 (`era5/1959-2023_01_10-6h-…`, sensitivity).

Not included: FGN (`fgn/`): its `_mean` files are a 64-member ensemble mean, which RMSE favours
by construction, so it is not comparable with single deterministic runs.

## Run

```bash
pip install -r requirements.txt
./run_with_restart.sh          # or: python compute_scores.py  (resumable; I/O bound, time depends on the bucket)
python make_charts.py          # tables + figures
python crosscheck_numpy.py     # independent recomputation without the weatherbench2 package
python crosscheck_activity.py  # forecast activity (smoothness) recomputed
# official WeatherBench 2 results: download the .nc files listed in crosscheck_official.py, then
python crosscheck_official.py path/to/folder
```

Tested with Python 3.13, xarray 2026.9.0, zarr 3.4.2, gcsfs 2026.10.1, dask 2026.11.0,
numpy 2.5.5, pandas 3.1.1, matplotlib 3.11.2, weatherbench2 0.2.1 (GitHub).

## Files

- `compute_scores.py`: per-run area-weighted MSE for every model/truth/region/lead → `mse_per_init_2022.csv`
- `run_with_restart.sh`: restarts the scorer if a bucket read hangs
- `reproduce.ipynb`: the Kaggle notebook (figures and quoted numbers from the CSVs)
- `make_charts.py`: `rmse_2022.csv`, `share_lowest_error_2022.csv`, `pairwise_win_rate_2022.csv`, both figures
- `crosscheck_*.py` / `crosscheck_*_2022.csv`: independent and official cross-checks
- `crosscheck_2020/rmse_2020.csv`: earlier 2020 run (ERA5-initialized GraphCast vs HRES), kept as the leaderboard cross-check cited in the article
- `crosscheck_2020/day1_runs_2020.py` → `day1_mse_per_run_2020.csv`: the 2020 day-1 run-by-run figures quoted in the article (732 runs)
- `crosscheck_2020/official_2020.py` → `crosscheck_official_2020.csv`: `rmse_2020.csv` against the official 2020 results

RMSE = sqrt(mean over runs of the area-weighted MSE), as in WeatherBench 2. Win statistics compare
per-run MSE; 90% intervals come from a block bootstrap over blocks of 28–29 consecutive runs (about 14 days).

## Data and licences

Code: MIT licence (see `LICENSE`). Result tables and figures are derived from the data below.

WeatherBench 2 (Rasp et al., 2024, JAMES, doi:10.1029/2023MS004019). GraphCast forecasts © Google LLC,
CC BY 4.0. Aurora forecasts were provided by Microsoft Research to WeatherBench 2 as a benchmark baseline
(https://github.com/microsoft/aurora/issues/54); unlike the other datasets used here, the bucket
folder has no licence file, so this repository contains only scores computed from those
forecasts, not the forecasts themselves. IFS HRES and HRES analysis © ECMWF. ERA5 and climatology: contains modified
Copernicus Climate Change Service information (2026).
