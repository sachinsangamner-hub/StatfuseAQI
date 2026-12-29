"""
05 -- Rolling-origin experiment engine (the heart of STAT-FUSE AQI).

Protocol (identical for every city and horizon)
  1. ARIMA order (p,d,q)  : AIC grid search on the training window.
  2. ML hyper-parameters  : grid search on the validation window, rolling
                            origins, mean MSE over h = 1 and h = 7.
  3. Ensemble weights     : grid search on the same validation forecasts.
  4. Final evaluation     : daily rolling origins over the untouched test
                            window, expanding history, every model refitted
                            at every origin (no stale/test-fitted parameters).

Direct multi-horizon strategy: a separate model is fitted for each horizon h
from training pairs (features(s), target(s+h)) with s <= origin - h, so no
information dated after the forecast origin ever enters training.

Hybrid architectures
  ENS-xx : y_hat = w * ARIMA + (1-w) * ML                 (weighted ensemble)
  HYB-xx : y_hat = ARIMA + ML(residual)                  (residual learning,
           where the ML component learns the direct h-step ARIMA error)

Outputs
  results/forecasts_<city>.csv    origin, target, horizon, model, actual, pred
  results/tuning_<city>.json      selected orders / hyper-parameters / weights
  results/diagnostics_<city>.json stationarity, residual, AIC diagnostics
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from config import CITIES, DATA_PROCESSED, HORIZONS, RESULTS, SEED, TRAIN_END, VAL_END
from arima_utils import (adf_test, fit_arima, fit_arimax, forecast_arima,
                         forecast_arimax, kpss_test, ljung_box, make_exog,
                         select_arima_order)
from features import build_feature_frame

warnings.filterwarnings("ignore")
np.random.seed(SEED)

# ----------------------------------------------------------------------
# model factories and search grids
# ----------------------------------------------------------------------
def _rf(cfg):
    return RandomForestRegressor(n_estimators=400, random_state=SEED,
                                 n_jobs=-1, **cfg)


def _xgb(cfg):
    return XGBRegressor(n_estimators=300, random_state=SEED, n_jobs=-1,
                        tree_method="hist", **cfg)


def _svr(cfg):
    return make_pipeline(StandardScaler(), SVR(**cfg))


RF_GRID = [{"max_depth": d, "min_samples_leaf": m}
           for d in (None, 10) for m in (1, 3)]
XGB_GRID = [{"max_depth": d, "learning_rate": lr}
            for d in (3, 6) for lr in (0.05, 0.1)]
SVR_GRID = [{"C": c, "epsilon": 0.1, "gamma": g}
            for c in (1.0, 10.0, 100.0) for g in ("scale",)]

ML_FAMILIES = {"RF": (_rf, RF_GRID), "XGB": (_xgb, XGB_GRID), "SVR": (_svr, SVR_GRID)}
HYBRID_FAMILIES = ("RF", "XGB")


def rmse(a, p):
    return float(np.sqrt(np.mean((np.asarray(a, dtype=float)
                                  - np.asarray(p, dtype=float)) ** 2)))


def training_pairs(X: pd.DataFrame, y: pd.Series, origin, h: int):
    """Features(s) -> target(s+h) for all s <= origin - h."""
    cutoff = pd.Timestamp(origin) - pd.Timedelta(days=h)
    tr = X.loc[:cutoff].dropna()
    tgt = tr.index + pd.Timedelta(days=h)
    y_tr = y.reindex(tgt)
    ok = y_tr.notna().to_numpy()
    return tr[ok], y_tr[ok]


def build_models(chosen: dict) -> dict:
    """Fresh model objects (refitted at every origin): {name: {h: model}}."""
    models = {}
    for fam, (factory, _grid) in ML_FAMILIES.items():
        cfg = chosen[fam]["config"]
        models[fam] = {h: factory(cfg) for h in HORIZONS}
        if fam in HYBRID_FAMILIES:
            models[f"RES-{fam}"] = {h: factory(cfg) for h in HORIZONS}
    return models


# ----------------------------------------------------------------------
# one rolling origin
# ----------------------------------------------------------------------
def run_origin(daily, X, exog, order, origin, models, weights):
    y = daily["aqi"]
    origin = pd.Timestamp(origin)
    recs = []

    # ---------- statistical sub-models --------------------------------
    t0 = time.time()
    arima_res, resid = fit_arima(y.loc[:origin], order)
    arima_f = {h: float(forecast_arima(arima_res, h)[0]) for h in HORIZONS}

    ex_hist = exog.reindex(y.loc[:origin].index).dropna()
    ax_f = {}
    try:
        ax_res = fit_arimax(y.loc[ex_hist.index], ex_hist, order)[0]
        # exog(d) = weather(d-1); forecasting y(origin+k) therefore needs
        # weather(origin+k-1): exact for k = 1 (observed at the origin),
        # held at the last observed value for k >= 2 (exogenous persistence).
        key = origin + pd.Timedelta(days=1)
        ex_next = (exog.loc[key] if key in exog.index
                   else exog.loc[:origin].iloc[-1]).to_numpy(dtype=float)
        ex_future = np.tile(ex_next, (max(HORIZONS), 1))
        for h in HORIZONS:
            ax_f[h] = float(forecast_arimax(ax_res, ex_future[:h], h)[0])
    except Exception:                       # singular / non-convergent fit
        ax_f = dict(arima_f)
    t_stat = time.time() - t0

    # ---------- ML sub-models (direct, per horizon) --------------------
    t0 = time.time()
    for h in HORIZONS:
        tr, y_tr = training_pairs(X, y, origin, h)
        pred = {}
        for fam in ML_FAMILIES:
            m = models[fam][h]
            m.fit(tr, y_tr)
            pred[fam] = float(m.predict(X.loc[[origin]])[0])

        # residual learners: features(s) -> ARIMA h-step error at s+h
        tgt = tr.index + pd.Timedelta(days=h)
        y_res = resid.reindex(tgt)
        ok = y_res.notna().to_numpy()
        if ok.sum() > 50:
            Xr, yr = tr[ok], y_res[ok]
            for fam in HYBRID_FAMILIES:
                m = models[f"RES-{fam}"][h]
                m.fit(Xr, yr)
                pred[f"RES-{fam}"] = float(m.predict(X.loc[[origin]])[0])

        actual = float(y.loc[origin + pd.Timedelta(days=h)])
        rows = [
            ("Naive", float(y.loc[origin])),
            ("SeasonalNaive", float(y.loc[origin - pd.Timedelta(days=7 - h)])),
            ("ARIMA", arima_f[h]),
            ("ARIMAX", ax_f[h]),
            ("RF", pred["RF"]),
            ("XGB", pred["XGB"]),
            ("SVR", pred["SVR"]),
        ]
        # weighted-ensemble hybrids
        for tag, fam in (("ENS-RF", "RF"), ("ENS-XGB", "XGB")):
            w = weights[fam]
            rows.append((tag, w * arima_f[h] + (1.0 - w) * pred[fam]))
        # residual-fusion hybrids (STAT-FUSE core)
        for tag, fam in (("HYB-RF", "RF"), ("HYB-XGB", "XGB")):
            if f"RES-{fam}" in pred:
                rows.append((tag, arima_f[h] + pred[f"RES-{fam}"]))

        for model, p in rows:
            recs.append({"origin": origin.strftime("%Y-%m-%d"),
                         "target": (origin + pd.Timedelta(days=h)).strftime("%Y-%m-%d"),
                         "horizon": h, "model": model,
                         "actual": actual, "pred": p})
    return recs, t_stat, time.time() - t0 - t_stat


# ----------------------------------------------------------------------
# validation stage
# ----------------------------------------------------------------------
def validation_origins(train_end, val_end, X):
    start = pd.Timestamp(train_end) + pd.Timedelta(days=8)
    origins = [o for o in pd.date_range(start, val_end, freq="7D")
               if o + pd.Timedelta(days=7) <= pd.Timestamp(val_end)]
    first_valid = X.dropna().index.min()
    return [o for o in origins if o >= first_valid + pd.Timedelta(days=8)]


def tune_hyperparams(y, X, val_origins):
    chosen = {}
    for fam, (factory, grid) in ML_FAMILIES.items():
        best_cfg, best_err = grid[0], np.inf
        for cfg in grid:
            errs = []
            for origin in val_origins:
                for h in HORIZONS:
                    tr, y_tr = training_pairs(X, y, origin, h)
                    m = factory(cfg)
                    m.fit(tr, y_tr)
                    p = float(m.predict(X.loc[[origin]])[0])
                    a = float(y.loc[pd.Timestamp(origin) + pd.Timedelta(days=h)])
                    errs.append((p - a) ** 2)
            e = float(np.mean(errs))
            if e < best_err:
                best_err, best_cfg = e, cfg
        chosen[fam] = {"config": best_cfg, "val_rmse": float(np.sqrt(best_err))}
        print(f"    {fam}: best {best_cfg}  val_RMSE={np.sqrt(best_err):.2f}")
    return chosen


def tune_weights(y, X, order, val_origins):
    """y_hat = w*ARIMA + (1-w)*ML, w grid-searched on validation."""
    arima_p, ml_p, actual = [], {f: [] for f in HYBRID_FAMILIES}, []
    for origin in val_origins:
        a_res = fit_arima(y.loc[:origin], order)[0]
        for h in HORIZONS:
            arima_p.append(float(forecast_arima(a_res, h)[0]))
            actual.append(float(y.loc[pd.Timestamp(origin) + pd.Timedelta(days=h)]))
            tr, y_tr = training_pairs(X, y, origin, h)
            for fam in HYBRID_FAMILIES:
                factory, _grid = ML_FAMILIES[fam]
                m = factory(chosen_cache[fam])
                m.fit(tr, y_tr)
                ml_p[fam].append(float(m.predict(X.loc[[origin]])[0]))
    weights = {}
    a_arr = np.array(arima_p)
    y_arr = np.array(actual)
    for fam in HYBRID_FAMILIES:
        m_arr = np.array(ml_p[fam])
        best_w, best_e = 0.5, np.inf
        for w in np.arange(0.0, 1.001, 0.01):
            e = rmse(y_arr, w * a_arr + (1.0 - w) * m_arr)
            if e < best_e:
                best_e, best_w = e, float(w)
        weights[fam] = best_w
        print(f"    ensemble {fam}: w_ARIMA={best_w:.2f} "
              f"w_ML={1 - best_w:.2f}  val_RMSE={best_e:.2f}")
    return weights


chosen_cache = {}   # set by run_city before tune_weights


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def run_city(city_key: str) -> pd.DataFrame:
    daily = pd.read_csv(DATA_PROCESSED / f"daily_{city_key}.csv",
                        index_col=0, parse_dates=True)
    X = build_feature_frame(daily)
    exog = make_exog(daily)
    y = daily["aqi"]

    train_end, val_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
    test_start = val_end + pd.Timedelta(days=1)

    # ---- diagnostics on the training window ---------------------------
    y_train = y.loc[:train_end]
    diag = {"n_days": int(len(y)),
            "adf": adf_test(y_train),
            "kpss": kpss_test(y_train)}

    # ---- stage 1: ARIMA order (AIC, training window) ------------------
    order = select_arima_order(y_train)
    print(f"[{city_key}] ARIMA order by AIC: {order}")
    a_res = fit_arima(y_train, order)[0]
    resid_train = pd.Series(a_res.resid, index=y_train.index)
    diag["arima_order"] = list(order)
    diag["arima_aic"] = float(a_res.aic)
    diag["ljung_box_l7"] = ljung_box(resid_train, lags=7)
    diag["ljung_box_l14"] = ljung_box(resid_train, lags=14)

    # ---- stage 2: validation ------------------------------------------
    val_origins = validation_origins(TRAIN_END, VAL_END, X)
    _cap = int(os.environ.get("STAT_FUSE_MAX_ORIGINS", "0"))
    if _cap:
        val_origins = val_origins[:min(3, _cap)]
    print(f"[{city_key}] validation origins: {len(val_origins)}")
    chosen = tune_hyperparams(y, X, val_origins)
    chosen_cache.clear()
    chosen_cache.update({f: chosen[f]["config"] for f in HYBRID_FAMILIES})
    weights = tune_weights(y, X, order, val_origins)

    # ---- stage 3: test evaluation -------------------------------------
    last_origin = y.index.max() - pd.Timedelta(days=max(HORIZONS))
    test_origins = pd.date_range(test_start, last_origin, freq="D")
    if _cap:
        test_origins = test_origins[:_cap]
    print(f"[{city_key}] test origins: {len(test_origins)} "
          f"({test_origins.min().date()} .. {test_origins.max().date()})")

    models = build_models(chosen)
    records, t_stat, t_ml, failures = [], 0.0, 0.0, 0
    for i, origin in enumerate(test_origins):
        try:
            recs, dt_s, dt_m = run_origin(daily, X, exog, order, origin,
                                          models, weights)
            records.extend(recs)
            t_stat += dt_s
            t_ml += dt_m
        except Exception as exc:               # keep going on isolated failures
            failures += 1
            print(f"    origin {origin.date()} failed: {type(exc).__name__}: {exc}")
        if (i + 1) % 50 == 0:
            print(f"  origin {i + 1}/{len(test_origins)} ({origin.date()})")

    fc = pd.DataFrame(records)
    fc["city"] = city_key
    fc.to_csv(RESULTS / f"forecasts_{city_key}.csv", index=False)

    with open(RESULTS / f"tuning_{city_key}.json", "w") as f:
        json.dump({"arima_order": list(order),
                   "chosen": chosen,
                   "ensemble_weights": weights,
                   "n_val_origins": len(val_origins),
                   "n_test_origins": len(test_origins),
                   "fit_time_statistical_s": round(t_stat, 1),
                   "fit_time_ml_s": round(t_ml, 1),
                   "failures": failures}, f, indent=2)
    with open(RESULTS / f"diagnostics_{city_key}.json", "w") as f:
        json.dump(diag, f, indent=2, default=str)

    print(f"[{city_key}] {len(fc)} forecasts, {fc['model'].nunique()} models, "
          f"{failures} failures | stat fit {t_stat:.0f}s, ml fit {t_ml:.0f}s")
    return fc


if __name__ == "__main__":
    import sys
    for key in (sys.argv[1:] or list(CITIES)):
        print(f"================ {key} ================")
        run_city(key)
    print("ALL DONE")
