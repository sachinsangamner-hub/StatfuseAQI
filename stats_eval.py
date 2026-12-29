"""
07 -- Evaluation: accuracy metrics, seasonal breakdown, category agreement
      and formal forecast-comparison tests.

Metrics      RMSE, MAE, MAPE, sMAPE, R2, Pearson r
Category     exact CPCB band hit-rate and within-one-band hit-rate
Tests        Diebold-Mariano (squared-error loss, HAC variance, HLN
             small-sample correction) and Wilcoxon signed-rank on absolute
             errors, with Holm-Bonferroni correction over the model family.

Inputs : results/forecasts_<city>.csv
Outputs: results/tables/*.csv
"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

from config import FIGURES, HORIZONS, RESULTS, TABLES

MODELS = ["Naive", "SeasonalNaive", "ARIMA", "ARIMAX", "RF", "XGB", "SVR",
          "ENS-RF", "ENS-XGB", "HYB-RF", "HYB-XGB"]
BENCHMARKS = ["ARIMA", "RF"]
DISPLAY = {"Naive": "Naive (persistence)", "SeasonalNaive": "Seasonal naive",
           "ARIMA": "ARIMA", "ARIMAX": "ARIMAX", "RF": "Random Forest",
           "XGB": "XGBoost", "SVR": "SVR", "ENS-RF": "Ensemble ARIMA+RF",
           "ENS-XGB": "Ensemble ARIMA+XGB", "HYB-RF": "STAT-FUSE (ARIMA+RF)",
           "HYB-XGB": "STAT-FUSE (ARIMA+XGB)"}
SEASON = {12: "Winter", 1: "Winter", 2: "Winter",
          3: "Summer", 4: "Summer", 5: "Summer",
          6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
          10: "Post-monsoon", 11: "Post-monsoon"}
BANDS = [(0, 50, "Good"), (50, 100, "Satisfactory"), (100, 200, "Moderate"),
         (200, 300, "Poor"), (300, 400, "Severe"), (400, 501, "Severe+")]


def band(v):
    for lo, hi, name in BANDS:
        if lo <= v < hi:
            return name
    return "Severe+"


def metrics(actual, pred) -> dict:
    a = np.asarray(actual, float)
    p = np.asarray(pred, float)
    if len(a) == 0:
        return {k: np.nan for k in ("RMSE", "MAE", "MAPE", "sMAPE", "R2", "r")}
    err = p - a
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    nz = np.abs(a) > 1e-9
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "MAPE": float(100 * np.mean(np.abs(err[nz] / a[nz]))) if nz.any() else np.nan,
        "sMAPE": float(100 * np.mean(2 * np.abs(err) / (np.abs(a) + np.abs(p) + 1e-9))),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "r": float(np.corrcoef(a, p)[0, 1]) if len(a) > 1 else np.nan,
    }


def load(city):
    fc = pd.read_csv(RESULTS / f"forecasts_{city}.csv", parse_dates=["origin", "target"])
    return fc


# ----------------------------------------------------------------------
# main accuracy tables
# ----------------------------------------------------------------------
def accuracy_table(fc: pd.DataFrame, city: str, h: int) -> pd.DataFrame:
    sub = fc[fc["horizon"] == h]
    rows = []
    for m in MODELS:
        s = sub[sub["model"] == m]
        if s.empty:
            continue
        r = metrics(s["actual"], s["pred"])
        r["model"] = m
        r["n"] = len(s)
        rows.append(r)
    df = pd.DataFrame(rows).set_index("model").loc[lambda d: d.index.isin(MODELS)]
    df = df.reindex([m for m in MODELS if m in df.index])
    df.to_csv(TABLES / f"accuracy_{city}_h{h}.csv")
    return df


def category_table(fc: pd.DataFrame, city: str, h: int) -> pd.DataFrame:
    sub = fc[fc["horizon"] == h]
    rows = []
    for m in MODELS:
        s = sub[sub["model"] == m]
        if s.empty:
            continue
        act_b = [band(v) for v in s["actual"]]
        prd_b = [band(v) for v in s["pred"]]
        exact = np.mean([a == b for a, b in zip(act_b, prd_b)])
        order = {name: i for i, (_, _, name) in enumerate(BANDS)}
        within1 = np.mean([abs(order[a] - order[b]) <= 1
                           for a, b in zip(act_b, prd_b)])
        # detection of "Poor or worse" (AQI >= 200) days
        hi_a = np.array([v >= 200 for v in s["actual"]])
        hi_p = np.array([v >= 200 for v in s["pred"]])
        tpr = float(hi_p[hi_a].mean()) if hi_a.any() else np.nan
        fpr = float(hi_p[~hi_a].mean()) if (~hi_a).any() else np.nan
        rows.append({"model": m, "n": len(s), "exact_band_acc": exact,
                     "within1_band_acc": within1,
                     "n_actual_ge200": int(hi_a.sum()),
                     "recall_ge200": tpr, "false_alarm_ge200": fpr})
    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(TABLES / f"category_{city}_h{h}.csv")
    return df


def seasonal_table(fc: pd.DataFrame, city: str, h: int) -> pd.DataFrame:
    sub = fc[fc["horizon"] == h].copy()
    sub["season"] = pd.to_datetime(sub["target"]).dt.month.map(SEASON)
    rows = []
    for m in MODELS:
        s = sub[sub["model"] == m]
        if s.empty:
            continue
        row = {"model": m}
        for season in ["Winter", "Summer", "Monsoon", "Post-monsoon"]:
            ss = s[s["season"] == season]
            if ss.empty:
                row[f"RMSE_{season}"] = np.nan
                row[f"MAE_{season}"] = np.nan
                continue
            row[f"RMSE_{season}"] = metrics(ss["actual"], ss["pred"])["RMSE"]
            row[f"MAE_{season}"] = metrics(ss["actual"], ss["pred"])["MAE"]
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")
    df.to_csv(TABLES / f"seasonal_{city}_h{h}.csv")
    return df


# ----------------------------------------------------------------------
# forecast comparison tests
# ----------------------------------------------------------------------
def hac_variance(d: np.ndarray, lags: int) -> float:
    """Bartlett-kernel HAC variance of the mean of d."""
    n = len(d)
    d = d - d.mean()
    v = float(d @ d) / n
    for k in range(1, min(lags, n - 1) + 1):
        w = 1.0 - k / (lags + 1.0)
        gamma = float(d[k:] @ d[:-k]) / n
        v += 2 * w * gamma
    return v


def diebold_mariano(e1, e2, h: int) -> dict:
    """DM test on squared-error loss, HAC variance + HLN correction."""
    a1, a2 = np.asarray(e1, float), np.asarray(e2, float)
    d = a1 ** 2 - a2 ** 2
    n = len(d)
    if n < 5 or np.allclose(d, d[0]):
        return {"dm_stat": np.nan, "pvalue": np.nan, "n": n}
    v = hac_variance(d, lags=max(h - 1, 1))
    if v <= 0:
        return {"dm_stat": np.nan, "pvalue": np.nan, "n": n}
    stat = d.mean() / np.sqrt(v / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)   # Harvey et al. 1997
    stat *= hln
    p = 2 * (1 - stats.norm.cdf(abs(stat)))
    return {"dm_stat": float(stat), "pvalue": float(p), "n": n}


def wilcoxon(e1, e2) -> dict:
    a1, a2 = np.abs(np.asarray(e1, float)), np.abs(np.asarray(e2, float))
    if np.allclose(a1, a2):
        return {"w_stat": np.nan, "pvalue": np.nan}
    try:
        res = stats.wilcoxon(a1, a2, zero_method="wilcox", alternative="two-sided")
        return {"w_stat": float(res.statistic), "pvalue": float(res.pvalue)}
    except ValueError:
        return {"w_stat": np.nan, "pvalue": np.nan}


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (dict in -> dict out)."""
    items = [(k, v) for k, v in pvals.items() if np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    for k, v in pvals.items():
        if k not in out:
            out[k] = np.nan
    return out


def comparison_tests(fc: pd.DataFrame, city: str, h: int) -> pd.DataFrame:
    sub = fc[fc["horizon"] == h]
    wide = sub.pivot_table(index=["origin", "target"], columns="model",
                           values="pred", aggfunc="first")
    actual = sub.groupby(["origin", "target"])["actual"].first()
    rows = []
    # each model against ARIMA / RF / best-model benchmarks
    errors = {m: (wide[m].to_numpy() - actual.to_numpy()) for m in wide.columns}
    for model in wide.columns:
        for bench in BENCHMARKS:
            if model == bench or bench not in errors:
                continue
            dm = diebold_mariano(errors[model], errors[bench], h)
            wc = wilcoxon(errors[model], errors[bench])
            rows.append({"city": city, "horizon": h, "model": model,
                         "benchmark": bench, "dm_stat": dm["dm_stat"],
                         "dm_p": dm["pvalue"], "wilcoxon_p": wc["pvalue"],
                         "n": dm["n"]})
    df = pd.DataFrame(rows)
    for bench in BENCHMARKS:
        mask = df["benchmark"] == bench
        sub = df.loc[mask]
        for col, src in (("dm_p_holm", "dm_p"),
                         ("wilcoxon_p_holm", "wilcoxon_p")):
            adj = holm(dict(zip(sub["model"], sub[src])))
            # assign positionally: dict keys (model names) do not align
            # with the DataFrame's integer index
            df.loc[mask, col] = [adj[m] for m in sub["model"]]
    df.to_csv(TABLES / f"tests_{city}_h{h}.csv", index=False)
    return df


def data_summary(cities) -> pd.DataFrame:
    rows = []
    for city in cities:
        d = pd.read_csv(RESULTS.parent / "data" / "processed" / f"daily_{city}.csv",
                        index_col=0, parse_dates=True)
        row = {"city": city, "n_days": len(d),
               "period": f"{d.index.min().date()} - {d.index.max().date()}",
               "AQI_mean": d["aqi"].mean(), "AQI_sd": d["aqi"].std(),
               "AQI_min": d["aqi"].min(), "AQI_max": d["aqi"].max(),
               "AQI_median": d["aqi"].median(),
               "pct_ge200": 100 * (d["aqi"] >= 200).mean(),
               "pm25_mean": d["pm2_5"].mean(), "pm10_mean": d["pm10"].mean(),
               "no2_mean": d["no2"].mean(), "so2_mean": d["so2"].mean(),
               "co_mean": d["co"].mean(), "o3_mean": d["o3"].mean(),
               "temp_mean": d["temp"].mean(), "rh_mean": d["rh"].mean(),
               "wind_mean": d["wind"].mean(), "precip_mean": d["precip"].mean()}
        for season in ["Winter", "Summer", "Monsoon", "Post-monsoon"]:
            months = [m for m, s in SEASON.items() if s == season]
            row[f"AQI_{season}"] = d[d.index.month.isin(months)]["aqi"].mean()
        row["driver_pm"] = 100 * d["aqi_driver"].isin(["pm2_5", "pm10"]).mean()
        row["driver_o3"] = 100 * (d["aqi_driver"] == "o3").mean()
        rows.append(row)
    df = pd.DataFrame(rows).set_index("city")
    df.to_csv(TABLES / "data_summary.csv")
    return df


def main(cities=("delhi", "pune")):
    summary = data_summary(cities)
    print("=== data summary ===")
    print(summary.round(1).to_string())

    for city in cities:
        fc = load(city)
        for h in HORIZONS:
            acc = accuracy_table(fc, city, h)
            cat = category_table(fc, city, h)
            sea = seasonal_table(fc, city, h)
            tests = comparison_tests(fc, city, h)
            print(f"\n=== {city}  h={h} ===")
            print(acc[["RMSE", "MAE", "MAPE", "R2"]].round(2).to_string())
            print("category (within-1-band %):",
                  (100 * cat["within1_band_acc"]).round(1).to_dict())
    print("\nall tables written to", TABLES)


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("delhi", "pune"))
