"""Forecast activity (spatial std of the forecast anomaly vs climatology), recomputed
without the weatherbench2 package, to check the smoothing seen in the official files."""
import numpy as np
import pandas as pd
import xarray as xr

B = "gs://weatherbench2/datasets/"
G = "240x121_equiangular_with_poles_conservative"
opts = dict(storage_options={"token": "anon"}, decode_timedelta=True)
paths = {"IFS HRES": f"hres/2016-2022-0012-{G}.zarr",
         "GraphCast (oper.)": f"graphcast_hres_init_v2/2022-{G}.zarr",
         "Aurora": f"aurora/2022-{G}.zarr"}
clim = xr.open_zarr(B + f"era5-hourly-climatology/1990-2019_6h_{G}.zarr", **opts)["2m_temperature"]
inits = pd.DatetimeIndex(sorted(pd.read_csv("mse_per_init_2022.csv", usecols=["init_time"]).init_time.unique())).values
lat = np.deg2rad(clim.latitude.values); half = np.deg2rad(0.75)
w = np.sin(np.clip(lat + half, -np.pi/2, np.pi/2)) - np.sin(np.clip(lat - half, -np.pi/2, np.pi/2))
w = w / w.mean()
rows = []
for lead_days in [1, 7, 10]:
    vt = pd.DatetimeIndex(inits + np.timedelta64(lead_days, "D"))
    c = clim.sel(dayofyear=xr.DataArray(vt.day_of_year.to_numpy(), dims="time"),
                 hour=xr.DataArray(vt.hour.to_numpy(), dims="time")).values
    for m, p in paths.items():
        f = xr.open_zarr(B + p, **opts)["2m_temperature"].sel(
            time=inits, prediction_timedelta=pd.Timedelta(days=lead_days)).values
        act = np.sqrt((((f - c) ** 2) * w[None, None, :]).mean())
        rows.append(dict(model=m, lead_days=lead_days, global_activity_K=act))
out = pd.DataFrame(rows); out.to_csv("crosscheck_activity_2022.csv", index=False)
print(out.round(3).to_string())
