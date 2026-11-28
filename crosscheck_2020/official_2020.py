"""Compare rmse_2020.csv with the official WeatherBench 2 results files for 2020.
Download first, e.g.:
  curl -O https://storage.googleapis.com/weatherbench2/benchmark_results/graphcast_vs_era5_240x121_2020.nc"""
import sys
import pandas as pd
import xarray as xr

folder = sys.argv[1] if len(sys.argv) > 1 else "."
FILES = {("GraphCast", "ERA5"): "graphcast_vs_era5",
         ("GraphCast (HRES init)", "HRES-t0"): "graphcast_hres_init_vs_hres_t0",
         ("IFS HRES", "ERA5"): "hres_vs_era5", ("IFS HRES", "HRES-t0"): "hres_vs_hres_t0",
         ("Climatology", "ERA5"): "climatology_vs_era5",
         ("Climatology", "HRES-t0"): "climatology_vs_hres_t0"}
ours = pd.read_csv("rmse_2020.csv")
rows = []
for (model, truth), stem in FILES.items():
    da = xr.open_dataset(f"{folder}/{stem}_240x121_2020.nc")["rmse.2m_temperature"]
    for _, r in ours.query("model == @model and truth == @truth").iterrows():
        s = da.sel(region=r.region.lower())
        off = float(s.sel(lead_time=pd.Timedelta(days=r.lead_days))) if "lead_time" in s.dims else float(s)
        rows.append(dict(model=model, truth=truth, region=r.region, lead_days=r.lead_days,
                         ours=r.rmse, official=off, rel_diff_pct=100 * (r.rmse - off) / off))
df = pd.DataFrame(rows)
df.to_csv("crosscheck_official_2020.csv", index=False)
print(len(df), "rows; max |difference| %.2f%%" % df.rel_diff_pct.abs().max())
