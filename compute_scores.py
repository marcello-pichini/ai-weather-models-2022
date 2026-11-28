"""Score IFS HRES, GraphCast (operational) and Aurora on 2 m temperature for 2022,
using public WeatherBench 2 data. Writes one MSE value per forecast run to
mse_per_init_2022.csv and can resume after an interruption."""
import os
import numpy as np
import pandas as pd
import xarray as xr
from weatherbench2 import metrics
from weatherbench2.regions import SliceRegion

BUCKET = "gs://weatherbench2/datasets/"
GRID = "240x121_equiangular_with_poles_conservative"            # 1.5 degree grid
PATHS = {
    "IFS HRES": f"hres/2016-2022-0012-{GRID}.zarr",
    "GraphCast (oper.)": f"graphcast_hres_init_v2/2022-{GRID}.zarr",
    "Aurora": f"aurora/2022-{GRID}.zarr",
    "GraphCast (ERA5 start)": f"graphcast_v2/2022-{GRID}.zarr",
    "HRES-t0": f"hres_t0/2016-2022-6h-{GRID}.zarr",
    "ERA5": f"era5/1959-2023_01_10-6h-{GRID}.zarr",           # runs into Jan 2023
    "Climatology": f"era5-hourly-climatology/1990-2019_6h_{GRID}.zarr",
}
VAR = "2m_temperature"
LEADS = pd.to_timedelta(np.arange(1, 11), unit="D")              # day 1 ... day 10
REGIONS = {
    "Global": SliceRegion(),
    "Europe": SliceRegion(lat_slice=slice(35, 75),               # WB2's "europe" box
                          lon_slice=[slice(360 - 12.5, None), slice(0, 42.5)]),
}
# (forecast, truth). "HRES-t0" = the HRES analysis all three operational models start from.
PAIRS = [("IFS HRES", "HRES-t0"), ("GraphCast (oper.)", "HRES-t0"), ("Aurora", "HRES-t0"),
         ("Climatology", "HRES-t0"),
         ("IFS HRES", "ERA5"), ("GraphCast (oper.)", "ERA5"), ("Aurora", "ERA5"),
         ("Climatology", "ERA5"), ("GraphCast (ERA5 start)", "ERA5")]


def open_wb2(name):
    return xr.open_zarr(BUCKET + PATHS[name], storage_options={"token": "anon"},
                        decode_timedelta=True)[[VAR]]


def common_inits():
    """00/12 UTC runs that every model has, and whose day-10 truth exists in HRES-t0."""
    times = None
    for m in ["IFS HRES", "GraphCast (oper.)", "Aurora", "GraphCast (ERA5 start)"]:
        t = pd.DatetimeIndex(open_wb2(m).time.values)
        times = t if times is None else times.intersection(t)
    times = times[(times >= "2022-01-01") & (times.hour % 12 == 0)]
    last_truth = pd.Timestamp(open_wb2("HRES-t0").time.values[-1])
    return times[times + LEADS[-1] <= last_truth].values


def climatology_as_forecast(clim, valid_times):
    vt = pd.DatetimeIndex(valid_times)
    return clim.sel(dayofyear=xr.DataArray(vt.day_of_year.to_numpy(), dims="time"),
                    hour=xr.DataArray(vt.hour.to_numpy(), dims="time"))


def forecast_and_truth(model, truth, lead, inits):
    valid = inits + np.timedelta64(lead)
    t = truth.sel(time=valid).assign_coords(time=inits)
    if model == "Climatology":
        f = climatology_as_forecast(open_wb2("Climatology"), valid)
        f = f.drop_vars(["dayofyear", "hour"]).assign_coords(time=inits)
    else:
        f = open_wb2(model).sel(time=inits, prediction_timedelta=lead)
        f = f.drop_vars("prediction_timedelta")
    return f.load(), t.load()


if __name__ == "__main__":
    OUT = "mse_per_init_2022.csv"
    done = pd.read_csv(OUT) if os.path.exists(OUT) else None
    mse = metrics.MSE()
    inits = common_inits()
    print("runs:", len(inits), inits[0], inits[-1], flush=True)
    for model, truth_name in PAIRS:
        truth = open_wb2(truth_name)
        for lead in LEADS:
            if done is not None and ((done.model == model) & (done.truth == truth_name)
                                     & (done.lead_days == lead.days)).any():
                continue
            f, t = forecast_and_truth(model, truth, lead, inits)
            assert not np.isnan(f[VAR].values).any(), (model, lead)
            parts = []
            for region_name, region in REGIONS.items():
                per_init = mse.compute_chunk(f, t, region=region)[VAR]
                parts.append(pd.DataFrame({
                    "model": model, "truth": truth_name, "region": region_name,
                    "lead_days": lead.days, "init_time": per_init.time.values,
                    "mse": per_init.values}))
            new = pd.concat(parts)
            new.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(model, truth_name, lead.days,
                  new.groupby("region").mse.mean().pow(0.5).round(3).to_dict(), flush=True)
    print("ALL DONE", flush=True)
