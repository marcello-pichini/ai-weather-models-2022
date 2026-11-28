"""2020 day-1 checks cited in the article, recomputed run by run without the weatherbench2
package (same area weighting as crosscheck_numpy.py):
- GraphCast (ERA5-initialized) vs IFS HRES, both graded against ERA5;
- the same pair, each graded against its own starting analysis (ERA5 / HRES-t0);
- climatology vs ERA5: RMSE of the pooled MSE vs mean of per-run RMSEs.
Writes day1_mse_per_run_2020.csv and prints the summary."""
import numpy as np
import pandas as pd
import xarray as xr

B = "gs://weatherbench2/datasets/"
G = "240x121_equiangular_with_poles_conservative"
VAR = "2m_temperature"
opts = dict(storage_options={"token": "anon"}, decode_timedelta=True)
LEAD = pd.Timedelta(days=1)


def open_(path):
    return xr.open_zarr(B + path, **opts)[VAR]


gc = open_(f"graphcast/2020/date_range_2019-11-16_2021-02-01_12_hours-{G}.zarr")
hres = open_(f"hres/2016-2022-0012-{G}.zarr")
era5 = open_(f"era5/1959-2023_01_10-6h-{G}.zarr")
t0 = open_(f"hres_t0/2016-2022-6h-{G}.zarr")
clim = open_(f"era5-hourly-climatology/1990-2019_6h_{G}.zarr")

inits = pd.date_range("2020-01-01", "2020-12-31 12:00", freq="12h")      # 732 runs
valid = inits + LEAD
dims = ("time", "longitude", "latitude")


def fc(da):
    return da.sel(time=inits.values, prediction_timedelta=LEAD).transpose(*dims).values


def truth(da):
    return da.sel(time=valid.values).transpose(*dims).values


lat, lon = era5.latitude.values, era5.longitude.values
half, la = np.deg2rad(0.75), np.deg2rad(lat)
w_lat = np.sin(np.clip(la + half, -np.pi / 2, np.pi / 2)) - np.sin(np.clip(la - half, -np.pi / 2, np.pi / 2))
masks = {"Global": np.ones((lon.size, lat.size), bool),
         "Europe": ((lon >= 347.5) | (lon <= 42.5))[:, None] & ((lat >= 35) & (lat <= 75))[None, :]}

c = clim.sel(dayofyear=xr.DataArray(valid.day_of_year.to_numpy(), dims="time"),
             hour=xr.DataArray(valid.hour.to_numpy(), dims="time")).transpose(*dims).values
f_gc, f_hres, y_era5, y_t0 = fc(gc), fc(hres), truth(era5), truth(t0)
pairs = {("GraphCast", "ERA5"): (f_gc, y_era5), ("IFS HRES", "ERA5"): (f_hres, y_era5),
         ("IFS HRES", "HRES-t0"): (f_hres, y_t0), ("Climatology", "ERA5"): (c, y_era5)}

rows = []
for (model, truth_name), (f, y) in pairs.items():
    e2 = (f - y) ** 2
    for region, mask in masks.items():
        w = np.where(mask, w_lat[None, :], 0.0)
        mse = (e2 * w[None]).sum(axis=(1, 2)) / w.sum()
        rows.append(pd.DataFrame({"model": model, "truth": truth_name, "region": region,
                                  "init_time": inits, "mse": mse}))
df = pd.concat(rows)
df.to_csv("day1_mse_per_run_2020.csv", index=False)

m = df.pivot_table(index=["region", "init_time"], columns=["model", "truth"], values="mse")
for region in masks:
    r = m.loc[region]
    print(region, "runs:", len(r))
    print("  GraphCast beats HRES, both vs ERA5:",
          int((r[("GraphCast", "ERA5")] < r[("IFS HRES", "ERA5")]).sum()))
    print("  GraphCast vs ERA5 beats HRES vs HRES-t0: %.3f"
          % (r[("GraphCast", "ERA5")] < r[("IFS HRES", "HRES-t0")]).mean())
    cl = r[("Climatology", "ERA5")]
    print("  climatology RMSE: pooled %.3f K, mean of per-run RMSE %.3f K"
          % (np.sqrt(cl.mean()), np.sqrt(cl).mean()))
