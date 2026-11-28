"""RMSE curves, run-by-run win rates and the two article figures for 2022."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

mse = pd.read_csv("mse_per_init_2022.csv", parse_dates=["init_time"])
N_RUNS = mse.init_time.nunique()
rmse = (mse.groupby(["model", "truth", "region", "lead_days"]).mse.mean() ** 0.5
        ).rename("rmse").reset_index()
rmse.to_csv("rmse_2022.csv", index=False)

MODELS = ["IFS HRES", "GraphCast (oper.)", "Aurora"]
COLORS = {"IFS HRES": "#d95f02", "GraphCast (oper.)": "#1b9e77", "Aurora": "#7570b3",
          "Climatology": "0.45"}
NOTE = (f"{N_RUNS} forecasts (00 and 12 UTC runs, 1 Jan to 21 Dec 2022), 1.5° grid; all three models start from "
        "the HRES analysis and are scored against it.\nData: WeatherBench 2 (GraphCast CC BY 4.0; "
        "IFS HRES © ECMWF; Aurora forecasts by Microsoft Research). Image by author.")
rng = np.random.default_rng(0)
BLOCK = 28                      # 28 consecutive runs = 14 days; neighbouring runs are correlated


def block_bootstrap(values, n_boot=2000):
    """90% interval of the mean of a time-ordered 0/1 array, resampling 14-day blocks."""
    blocks = np.array_split(values, len(values) // BLOCK)
    means = [np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))]).mean()
             for _ in range(n_boot)]
    return np.percentile(means, [5, 95])


def wide(truth, region, lead):
    """One row per run, one column per model, ordered by start time."""
    d = mse.query("truth == @truth and region == @region and lead_days == @lead and model in @MODELS")
    return d.pivot(index="init_time", columns="model", values="mse").sort_index()[MODELS]


def tidy(ax):
    ax.set_xticks(range(1, 11)); ax.set_xlabel("Lead time (days)"); ax.grid(alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---- win statistics -----------------------------------------------------------
best_rows, pair_rows = [], []
for truth in ["HRES-t0", "ERA5"]:
    for region in ["Global", "Europe"]:
        for lead in range(1, 11):
            w = wide(truth, region, lead)
            best = w.idxmin(axis=1)                              # model with the lowest error
            for m in MODELS:
                is_best = (best == m).to_numpy().astype(float)
                lo, hi = block_bootstrap(is_best)
                best_rows.append(dict(truth=truth, region=region, lead_days=lead, model=m,
                                      share_lowest_error=is_best.mean(), lo90=lo, hi90=hi))
            for a, b in [("GraphCast (oper.)", "IFS HRES"), ("Aurora", "IFS HRES"),
                         ("GraphCast (oper.)", "Aurora")]:
                win = (w[a] < w[b]).to_numpy().astype(float)
                lo, hi = block_bootstrap(win)
                pair_rows.append(dict(truth=truth, region=region, lead_days=lead, model=a,
                                      versus=b, win_rate=win.mean(), lo90=lo, hi90=hi))
best_df, pair_df = pd.DataFrame(best_rows), pd.DataFrame(pair_rows)
best_df.to_csv("share_lowest_error_2022.csv", index=False)
pair_df.to_csv("pairwise_win_rate_2022.csv", index=False)

# ---- Figure 1: which model had the lowest error, run by run --------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, region in zip(axes, ["Global", "Europe"]):
    for m in MODELS:
        d = best_df.query("truth == 'HRES-t0' and region == @region and model == @m")
        ax.plot(d.lead_days, d.share_lowest_error, marker="o", ms=4, lw=2.2, color=COLORS[m], label=m)
        ax.fill_between(d.lead_days, d.lo90, d.hi90, color=COLORS[m], alpha=0.15, lw=0)
    ax.axhline(1 / 3, color="0.4", ls=":", lw=1.4)
    ax.text(10, 1 / 3 + 0.012, "one in three", ha="right", fontsize=8.5, color="0.35")
    ax.set_title(region, loc="left", fontweight="bold"); tidy(ax)
axes[0].set_ylabel("Share of runs where the model had\nthe lowest 2 m temperature error")
axes[0].set_ylim(0, 1)
axes[1].legend(loc="upper right", fontsize=9, frameon=False)
fig.suptitle("Which of three forecasts was closest, run by run (2022)", x=0.01, ha="left", fontsize=12)
fig.text(0.01, -0.06, NOTE + " Bands: 90% block-bootstrap intervals (14-day blocks).",
         fontsize=8, color="0.35")
fig.tight_layout()
fig.savefig("fig1_lowest_error_share_2022.png", dpi=200, bbox_inches="tight")

# ---- Figure 2: average error by lead time --------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, region in zip(axes, ["Global", "Europe"]):
    for m in MODELS + ["Climatology"]:
        d = rmse.query("truth == 'HRES-t0' and region == @region and model == @m")
        ax.plot(d.lead_days, d.rmse, color=COLORS[m], lw=2.2 if m != "Climatology" else 1.8,
                ls="-" if m != "Climatology" else ":", marker="o" if m != "Climatology" else None,
                ms=4, label=m if m != "Climatology" else "Climatology (1990–2019 mean)")
    ax.set_title(region, loc="left", fontweight="bold"); tidy(ax)
axes[0].set_ylabel("RMSE of 2 m temperature (K)")
axes[0].set_ylim(0, 3.5)
axes[1].legend(loc="lower right", fontsize=9, frameon=False)
fig.suptitle("Average error by lead time (2022)", x=0.01, ha="left", fontsize=12)
fig.text(0.01, -0.06, NOTE, fontsize=8, color="0.35")
fig.tight_layout()
fig.savefig("fig2_rmse_by_lead_2022.png", dpi=200, bbox_inches="tight")

pd.set_option("display.width", 200)
print("runs:", N_RUNS)
print(rmse.pivot_table(index=["truth", "region", "lead_days"], columns="model", values="rmse").round(3).to_string())
print(best_df.round(3).to_string())
print(pair_df.round(3).to_string())
