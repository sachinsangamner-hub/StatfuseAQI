"""
09 -- All manuscript figures.

Every figure is generated from the real experiment artefacts in results/ and
written to results/figures/ as 300 dpi PNG (Elsevier column widths:
single 90 mm = 3.54 in, double 190 mm = 7.48 in).

Run after: experiment.py -> stats_eval.py -> xai.py
"""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

from config import FIGURES, HORIZONS, RESULTS, TABLES

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 0.9,
    "figure.dpi": 300, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

CITY_LABEL = {"delhi": "Delhi", "pune": "Pune"}
MODELS = ["Naive", "SeasonalNaive", "ARIMA", "ARIMAX", "RF", "XGB", "SVR",
          "ENS-RF", "ENS-XGB", "HYB-RF", "HYB-XGB"]
COLORS = {"Naive": "#9e9e9e", "SeasonalNaive": "#bdbdbd", "ARIMA": "#1f77b4",
          "ARIMAX": "#17becf", "RF": "#ff7f0e", "XGB": "#2ca02c",
          "SVR": "#9467bd", "ENS-RF": "#d62728", "ENS-XGB": "#8c564b",
          "HYB-RF": "#d62728", "HYB-XGB": "#e377c2"}
BANDS = [(0, 50, "#d9f0d3"), (50, 100, "#ffffb2"), (100, 200, "#fed976"),
         (200, 300, "#fd8d3c"), (300, 400, "#e31a1c"), (400, 500, "#800026")]
BAND_NAMES = ["Good", "Satisfactory", "Moderate", "Poor", "Severe", "Severe+"]


def save(fig, name):
    path = FIGURES / name
    try:
        fig.tight_layout()
    except Exception:          # noqa: BLE001 -- colorbar/legend figures
        pass
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("  saved", path.name)


# ======================================================================
# Fig 1 -- study series
# ======================================================================
def fig_series(cities=("delhi", "pune")):
    fig, axes = plt.subplots(len(cities), 1, figsize=(7.48, 4.2))
    for ax, city in zip(np.atleast_1d(axes), cities):
        d = pd.read_csv(RESULTS.parent / "data" / "processed" /
                        f"daily_{city}.csv", index_col=0, parse_dates=True)
        for lo, hi, c in BANDS:
            ax.axhspan(lo, hi, color=c, alpha=0.55, lw=0)
        ax.plot(d.index, d["aqi"], color="black", lw=0.5)
        ax.axvline(pd.Timestamp("2025-07-01"), color="#333", ls="--", lw=0.7)
        ax.axvline(pd.Timestamp("2025-10-01"), color="#333", ls="--", lw=0.7)
        ymax = float(d["aqi"].max())
        ax.text(pd.Timestamp("2024-02-01"), 0.97 * ymax, "train",
                fontsize=7, va="top")
        ax.text(pd.Timestamp("2025-07-08"), 0.97 * ymax, "validation",
                fontsize=7, va="top")
        ax.text(pd.Timestamp("2025-10-08"), 0.86 * ymax, "test",
                fontsize=7, va="top")
        ax.set_ylabel("Daily AQI (CPCB)")
        ax.set_title(f"{CITY_LABEL[city]}  (mean AQI = {d['aqi'].mean():.0f}, "
                     f"max = {d['aqi'].max():.0f})")
        ax.set_ylim(0, 520)
    ax.set_xlabel("Year")
    save(fig, "fig1_series.png")


# ======================================================================
# Fig 2 -- ACF / PACF
# ======================================================================
def fig_acf_pacf(cities=("delhi", "pune")):
    from statsmodels.tsa.stattools import acf, pacf
    fig, axes = plt.subplots(2, 2, figsize=(7.48, 4.4))
    for r, city in enumerate(cities):
        d = pd.read_csv(RESULTS.parent / "data" / "processed" /
                        f"daily_{city}.csv", index_col=0, parse_dates=True)
        s = d["aqi"].to_numpy()
        nl = 60
        a = acf(s, nlags=nl, fft=True)
        p = pacf(s, nlags=nl, method="yw")
        for c, (vals, name) in enumerate([(a, "ACF"), (p, "PACF")]):
            ax = axes[r, c]
            ax.vlines(range(len(vals)), 0, vals, color="#1f77b4", lw=0.9)
            ax.axhline(0, color="black", lw=0.6)
            crit = 1.96 / np.sqrt(len(s))
            ax.axhline(crit, color="grey", ls="--", lw=0.6)
            ax.axhline(-crit, color="grey", ls="--", lw=0.6)
            ax.set_title(f"{CITY_LABEL[city]} -- {name}")
            ax.set_xlabel("Lag (days)")
            ax.set_ylabel("Correlation")
            ax.set_xlim(-1, nl + 1)
    save(fig, "fig2_acf_pacf.png")


# ======================================================================
# Fig 3/4 -- forecast trajectories on the test window
# ======================================================================
def fig_forecasts(city="delhi", h=1, models=("Naive", "ARIMA", "RF", "HYB-RF"),
                  window=None, name=None):
    fc = pd.read_csv(RESULTS / f"forecasts_{city}.csv",
                     parse_dates=["origin", "target"])
    sub = fc[fc["horizon"] == h]
    actual = sub.groupby("target")["actual"].first()
    fig, ax = plt.subplots(figsize=(7.48, 3.0))
    ax.plot(actual.index, actual.values, color="black", lw=1.0, label="Observed")
    for m in models:
        s = sub[sub["model"] == m].sort_values("target")
        ax.plot(s["target"], s["pred"], lw=0.8, color=COLORS[m], label=m)
    if window:
        ax.set_xlim(pd.Timestamp(window[0]), pd.Timestamp(window[1]))
    ax.set_ylabel("AQI")
    ax.set_xlabel("Date")
    ax.legend(ncol=5, frameon=False, loc="upper left")
    save(fig, name or f"fig_forecast_{city}_h{h}.png")


# ======================================================================
# Fig 5 -- predicted vs observed scatter
# ======================================================================
def fig_scatter(cities=("delhi", "pune"), model="HYB-RF"):
    fig, axes = plt.subplots(2, 2, figsize=(7.48, 6.0))
    for r, city in enumerate(cities):
        fc = pd.read_csv(RESULTS / f"forecasts_{city}.csv",
                         parse_dates=["origin", "target"])
        for c, h in enumerate(HORIZONS):
            ax = axes[r, c]
            sub = fc[(fc["horizon"] == h) & (fc["model"] == model)]
            a, p = sub["actual"].to_numpy(), sub["pred"].to_numpy()
            ax.scatter(a, p, s=7, alpha=0.55, color=COLORS[model],
                       edgecolors="none")
            lim = [0, max(a.max(), p.max()) * 1.05]
            ax.plot(lim, lim, color="black", lw=0.7, ls="--")
            mae = np.mean(np.abs(a - p))
            ax.text(0.05, 0.93, f"RMSE = {np.sqrt(np.mean((a - p) ** 2)):.1f}\n"
                                f"MAE = {mae:.1f}\nr = {np.corrcoef(a, p)[0, 1]:.2f}",
                    transform=ax.transAxes, va="top", fontsize=7)
            ax.set_xlabel("Observed AQI")
            ax.set_ylabel("Forecast AQI")
            ax.set_title(f"{CITY_LABEL[city]}, h = {h} day(s)")
    save(fig, "fig5_scatter.png")


# ======================================================================
# Fig 6 -- Taylor diagram
# ======================================================================
def taylor_axes(ax, refs=(0.5, 0.75, 1.0, 1.25)):
    for rr in refs:
        t = np.linspace(0, np.pi / 2, 200)
        ax.plot(t, np.full_like(t, rr), color="grey", lw=0.5)
        ax.text(np.pi / 2 * 0.995, rr, f"{rr:g}", ha="right", va="bottom",
                fontsize=6, color="grey")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    ax.set_theta_zero_location("E")
    ax.set_rlabel_position(180)


def fig_taylor(cities=("delhi", "pune")):
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.6),
                             subplot_kw=dict(projection="polar"))
    for ax, h in zip(axes, HORIZONS):
        taylor_axes(ax)
        for city in cities:
            fc = pd.read_csv(RESULTS / f"forecasts_{city}.csv",
                             parse_dates=["origin", "target"])
            sub = fc[fc["horizon"] == h]
            # std of the OBSERVED series over test origins (reference point
            # at ratio = 1 on a Taylor diagram). Taking .first() per model
            # would give identical values -> std ~ 0 -> radius explodes.
            ref_sd = sub.drop_duplicates(["origin", "target"])["actual"].std()
            marker = "o" if city == "delhi" else "s"
            for m in MODELS:
                s = sub[sub["model"] == m]
                if s.empty:
                    continue
                sd = s["pred"].std()
                r = np.corrcoef(s["actual"], s["pred"])[0, 1]
                theta = np.arccos(np.clip(r, -1, 1))
                ax.plot(theta, sd / ref_sd, marker=marker, ms=4,
                        color=COLORS[m], mec="white", mew=0.4, lw=0)
                if m in ("ARIMA", "RF", "HYB-RF", "Naive"):
                    ax.text(theta, sd / ref_sd + 0.06, m, fontsize=5.5,
                            ha="center", color=COLORS[m])
        ax.set_title(f"h = {h} day(s)", pad=12)
        ax.set_ylim(0, 1.35)
    # shared legend
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS[m], ms=4,
                          label=m) for m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    save(fig, "fig6_taylor.png")


# ======================================================================
# Fig 7 -- RMSE skill bars
# ======================================================================
def fig_skill_bars(cities=("delhi", "pune")):
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.0), sharey=False)
    for ax, h in zip(axes, HORIZONS):
        x = np.arange(len(MODELS))
        w = 0.38
        for i, city in enumerate(cities):
            acc = pd.read_csv(TABLES / f"accuracy_{city}_h{h}.csv",
                              index_col=0)
            vals = acc.reindex(MODELS)["RMSE"]
            ax.bar(x + (i - 0.5) * w, vals, w * 0.92,
                   color=("#4c72b0" if city == "delhi" else "#dd8452"),
                   label=CITY_LABEL[city], edgecolor="white", lw=0.4)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, rotation=45, ha="right", fontsize=6)
        ax.set_title(f"h = {h} day(s)")
        ax.set_ylabel("RMSE (AQI points)")
        ax.legend(frameon=False, fontsize=6.5)
    save(fig, "fig7_skill.png")


# ======================================================================
# Fig 8 -- seasonal RMSE
# ======================================================================
def fig_seasonal(city="delhi", h=1, models=("ARIMA", "RF", "HYB-RF", "Naive")):
    sea = pd.read_csv(TABLES / f"seasonal_{city}_h{h}.csv", index_col=0)
    seasons = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
    x = np.arange(len(seasons))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.48, 2.8))
    for i, m in enumerate(models):
        vals = [sea.loc[m, f"RMSE_{s}"] for s in seasons]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, label=m, color=COLORS[m],
               edgecolor="white", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(seasons)
    ax.set_ylabel("RMSE (AQI points)")
    ax.legend(frameon=False, ncol=4, fontsize=6.5)
    ax.set_title(f"Seasonal skill -- {CITY_LABEL[city]}, h = {h}")
    save(fig, f"fig8_seasonal_{city}_h{h}.png")


# ======================================================================
# Fig 9 -- SHAP global importance
# ======================================================================
def fig_shap_importance(city="delhi", topn=10):
    imp = pd.read_csv(RESULTS / f"shap_global_{city}.csv")
    imp = imp.sort_values("mean_abs_shap_corrector", ascending=False).head(topn)
    y = np.arange(len(imp))[::-1]
    fig, ax = plt.subplots(figsize=(3.54, 3.0))
    h = 0.38
    ax.barh(y + h / 2, imp["mean_abs_shap_corrector"], height=h,
            color="#d62728", label="STAT-FUSE corrector")
    ax.barh(y - h / 2, imp["mean_abs_shap_rf"], height=h,
            color="#1f77b4", label="Standalone RF")
    ax.set_yticks(y)
    ax.set_yticklabels(imp["feature"], fontsize=6.5)
    ax.set_xlabel("Mean |SHAP| (AQI points)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    ax.set_title(f"Global feature importance -- {CITY_LABEL[city]}")
    save(fig, f"fig9_shap_importance_{city}.png")


# ======================================================================
# Fig 10 -- SHAP beeswarm of the corrector
# ======================================================================
def fig_shap_beeswarm(city="delhi", topn=10):
    z = np.load(RESULTS / f"shap_values_{city}.npz", allow_pickle=True)
    sv, feats, X = z["shap_corrector"], list(z["features"]), z["X_test"]
    imp = pd.read_csv(RESULTS / f"shap_global_{city}.csv")
    order = (imp.sort_values("mean_abs_shap_corrector", ascending=False)
             ["feature"].head(topn).tolist())
    idx = [feats.index(f) for f in order]
    fig, ax = plt.subplots(figsize=(3.54, 3.2))
    for row, f in enumerate(order):
        j = feats.index(f)
        xs = sv[:, j]
        vals = X[:, j]
        order_sort = np.argsort(np.abs(xs))
        ax.scatter(xs[order_sort], np.full(len(xs), row) +
                   (vals[order_sort] - vals.min()) /
                   (vals.max() - vals.min() + 1e-12) * 0.6 - 0.3,
                   c=vals[order_sort], cmap="coolwarm", s=5, vmin=vals.min(),
                   vmax=vals.max(), linewidths=0)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=6.5)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("SHAP value (contribution to corrector output, AQI points)")
    ax.set_title(f"STAT-FUSE corrector -- {CITY_LABEL[city]}")
    sm = plt.cm.ScalarMappable(cmap="coolwarm")
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("feature value", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    save(fig, f"fig10_shap_beeswarm_{city}.png")


# ======================================================================
# Fig 11 -- SHAP dependence (physical consistency)
# ======================================================================
def fig_shap_dependence(city="delhi", features=("wind_mean7", "aqi_mean7")):
    z = np.load(RESULTS / f"shap_values_{city}.npz", allow_pickle=True)
    sv, feats, X = z["shap_corrector"], list(z["features"]), z["X_test"]
    fig, axes = plt.subplots(1, len(features), figsize=(7.48, 2.7))
    for ax, f in zip(np.atleast_1d(axes), features):
        j = feats.index(f)
        sc = ax.scatter(X[:, j], sv[:, j], c=X[:, feats.index("rh_l1")],
                        cmap="viridis", s=9, alpha=0.75, linewidths=0)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xlabel(f)
        ax.set_ylabel("SHAP value")
        # non-parametric trend: binned medians
        qs = pd.qcut(X[:, j], 8, duplicates="drop")
        med = pd.DataFrame({"x": X[:, j], "y": sv[:, j], "q": qs}).groupby(
            "q", observed=True).agg(x=("x", "mean"), y=("y", "median"))
        ax.plot(med["x"], med["y"], color="#d62728", lw=1.4, marker="o", ms=2.5)
    cb = fig.colorbar(sc, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("relative humidity", fontsize=6)
    cb.ax.tick_params(labelsize=5)
    save(fig, f"fig11_shap_dependence_{city}.png")


# ======================================================================
# Fig 12 -- seasonal drift of SHAP contributions
# ======================================================================
def fig_shap_season(city="delhi", feats=None):
    df = pd.read_csv(RESULTS / f"shap_season_{city}.csv")
    if feats is None:
        feats = df["feature"].drop_duplicates().head(4).tolist()
    seasons = ["Winter", "Summer", "Monsoon", "Post-monsoon"]
    fig, ax = plt.subplots(figsize=(7.48, 2.6))
    x = np.arange(len(seasons))
    w = 0.2
    palette = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    for i, f in enumerate(feats):
        s = df[df["feature"] == f].set_index("season").reindex(seasons)
        ax.bar(x + (i - 1.5) * w, s["mean_abs_shap"], w * 0.9, label=f,
               color=palette[i % len(palette)], edgecolor="white", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(seasons)
    ax.set_ylabel("Mean |SHAP| (AQI points)")
    ax.legend(frameon=False, ncol=4, fontsize=6.5)
    ax.set_title(f"Seasonal drift of feature contributions -- "
                 f"{CITY_LABEL[city]}")
    save(fig, f"fig12_shap_season_{city}.png")


# ======================================================================
# Fig 13 -- instance-level explanation of an extreme episode
# ======================================================================
def fig_instance(city="delhi"):
    with open(RESULTS / f"xai_{city}.json") as f:
        xai = json.load(f)
    inst = sorted(xai["extreme_instances"], key=lambda d: -d["aqi"])[0]
    contribs = dict(sorted(inst["contributions"].items(),
                           key=lambda kv: abs(kv[1]))[-8:])
    labels = list(contribs.keys())[::-1]
    vals = [contribs[k] for k in labels]
    fig, ax = plt.subplots(figsize=(3.54, 2.8))
    ax.barh(range(len(vals)), vals,
            color=["#d62728" if v > 0 else "#1f77b4" for v in vals])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.5)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("SHAP contribution (AQI points)")
    ax.set_title(f"{CITY_LABEL[city]} {inst['date']} "
                 f"(observed AQI = {inst['aqi']:.0f})")
    save(fig, f"fig13_instance_{city}.png")


# ======================================================================
# Fig 14 -- error autocorrelation & distribution
# ======================================================================
def fig_errors(city="delhi", h=1, models=("ARIMA", "RF", "HYB-RF")):
    from statsmodels.tsa.stattools import acf as acf_fun
    fc = pd.read_csv(RESULTS / f"forecasts_{city}.csv",
                     parse_dates=["origin", "target"])
    sub = fc[fc["horizon"] == h]
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.7))
    ax = axes[0]
    for m in models:
        s = sub[sub["model"] == m].sort_values("target")
        e = (s["pred"] - s["actual"]).to_numpy()
        a = acf_fun(e, nlags=20, fft=True)
        ax.vlines(range(len(a)), 0, a, color=COLORS[m], lw=1.0, label=m)
    crit = 1.96 / np.sqrt(len(sub["actual"].unique()))
    ax.axhline(crit, color="grey", ls="--", lw=0.6)
    ax.axhline(-crit, color="grey", ls="--", lw=0.6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Error autocorrelation")
    ax.set_title("Forecast-error ACF")
    ax.legend(frameon=False, fontsize=6.5)

    ax = axes[1]
    for m in models:
        s = sub[sub["model"] == m]
        e = (s["pred"] - s["actual"]).to_numpy()
        kde = sps.gaussian_kde(e)
        xs = np.linspace(e.min(), e.max(), 200)
        ax.plot(xs, kde(xs), color=COLORS[m], label=m)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("Forecast error (AQI points)")
    ax.set_ylabel("Density")
    ax.set_title("Error distribution")
    ax.legend(frameon=False, fontsize=6.5)
    save(fig, f"fig14_errors_{city}_h{h}.png")


if __name__ == "__main__":
    import sys
    cities = ("delhi", "pune")
    print("fig1"); fig_series(cities)
    print("fig2"); fig_acf_pacf(cities)
    print("fig3"); fig_forecasts("delhi", 1, name="fig3_forecast_delhi_h1.png")
    print("fig4"); fig_forecasts("delhi", 7, name="fig4_forecast_delhi_h7.png")
    print("fig5"); fig_scatter(cities)
    print("fig6"); fig_taylor(cities)
    print("fig7"); fig_skill_bars(cities)
    print("fig8"); fig_seasonal("delhi", 1)
    for c in cities:
        print("fig9-13", c)
        fig_shap_importance(c)
        fig_shap_beeswarm(c)
        fig_shap_dependence(c)
        fig_shap_season(c)
        fig_instance(c)
    print("fig14"); fig_errors("delhi", 1)
    print("figures done ->", FIGURES)
