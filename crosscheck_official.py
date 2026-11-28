"""Compare our RMSEs with the official WeatherBench 2 results files for 2022.
Download first, e.g.:
  curl -O https://storage.googleapis.com/weatherbench2/benchmark_results/hres_vs_hres_t0_240x121_2022.nc
Note: the official files may use a slightly different set of runs than our 709."""
import sys
import pandas as pd
import xarray as xr

folder = sys.argv[1] if len(sys.argv) > 1 else "."
FILES = {("IFS HRES", "HRES-t0"): "hres_vs_hres_t0", ("IFS HRES", "ERA5"): "hres_vs_era5",
         ("GraphCast (oper.)", "HRES-t0"): "graphcast_hres_init_vs_hres_t0",
         ("GraphCast (oper.)", "ERA5"): "graphcast_hres_init_vs_era5",
         ("Aurora", "HRES-t0"): "aurora_vs_hres_t0", ("Aurora", "ERA5"): "aurora_vs_era5",
         ("Climatology", "HRES-t0"): "climatology_vs_hres_t0",
         ("Climatology", "ERA5"): "climatology_vs_era5"}
ours = pd.read_csv("rmse_2022.csv")
rows = []
for (model, truth), stem in FILES.items():
    da = xr.open_dataset(f"{folder}/{stem}_240x121_2022.nc")["rmse.2m_temperature"]
    for region in ["Global", "Europe"]:
        s = da.sel(region=region.lower())
        for d in range(1, 11):
            off = float(s.sel(lead_time=24 * d)) if "lead_time" in s.dims else float(s)
            mine = ours.query("model == @model and truth == @truth and region == @region "
                              "and lead_days == @d").rmse.item()
            rows.append(dict(model=model, truth=truth, region=region, lead_days=d,
                             ours=mine, official=off, rel_diff_pct=100 * (mine - off) / off))
df = pd.DataFrame(rows)
df.to_csv("crosscheck_official_2022.csv", index=False)
print(df.assign(abs_rel=df.rel_diff_pct.abs()).groupby(["model", "truth"]).abs_rel.max().round(2))
print("max |diff| %:", round(df.rel_diff_pct.abs().max(), 2))
