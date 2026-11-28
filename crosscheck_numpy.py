"""Independent recomputation (no weatherbench2 package): day-1 and day-7 RMSE and
lowest-error shares vs the HRES analysis, for the same 709 runs."""
import numpy as np
import pandas as pd
import xarray as xr

B = "gs://weatherbench2/datasets/"
G = "240x121_equiangular_with_poles_conservative"
opts = dict(storage_options={"token": "anon"}, decode_timedelta=True)
paths = {"IFS HRES": f"hres/2016-2022-0012-{G}.zarr",
         "GraphCast (oper.)": f"graphcast_hres_init_v2/2022-{G}.zarr",
         "Aurora": f"aurora/2022-{G}.zarr"}
truth = xr.open_zarr(B + f"hres_t0/2016-2022-6h-{G}.zarr", **opts)["2m_temperature"]
inits = pd.read_csv("mse_per_init_2022.csv", usecols=["init_time"]).init_time.unique()
inits = pd.DatetimeIndex(sorted(inits)).values

lat = truth.latitude.values; lon = truth.longitude.values
half = np.deg2rad(0.75); la = np.deg2rad(lat)
w_lat = np.sin(np.clip(la + half, -np.pi/2, np.pi/2)) - np.sin(np.clip(la - half, -np.pi/2, np.pi/2))
masks = {"Global": np.ones((lon.size, lat.size), bool),
         "Europe": ((lon >= 347.5) | (lon <= 42.5))[:, None] & ((lat >= 35) & (lat <= 75))[None, :]}

rows = []
for lead_days in [1, 7]:
    lead = np.timedelta64(lead_days, "D")
    t = truth.sel(time=inits + lead).values                     # (time, lon, lat)
    per_run = {}
    for m, p in paths.items():
        f = xr.open_zarr(B + p, **opts)["2m_temperature"].sel(
            time=inits, prediction_timedelta=pd.Timedelta(days=lead_days)).values
        e2 = (f - t) ** 2
        for r, mask in masks.items():
            w = np.where(mask, w_lat[None, :], 0.0)
            per_run[(m, r)] = (e2 * w[None]).sum(axis=(1, 2)) / w.sum()
    for r in masks:
        stack = np.stack([per_run[(m, r)] for m in paths])        # (model, time)
        best = stack.argmin(axis=0)
        for i, m in enumerate(paths):
            rows.append(dict(region=r, lead_days=lead_days, model=m,
                             rmse=np.sqrt(per_run[(m, r)].mean()), share_lowest=(best == i).mean()))
out = pd.DataFrame(rows)
out.to_csv("crosscheck_numpy_2022.csv", index=False)
print(out.round(3).to_string())
