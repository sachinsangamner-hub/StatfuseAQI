"""
04 -- Statistical models: ARIMA / ARIMAX (linear sub-model of STAT-FUSE).

  * order (p,d,q) chosen once per city by an AIC grid search on the training window
  * ARIMAX uses *lagged* meteorology as exogenous regressors, so a 1-day-ahead
    forecast uses only weather already observed at the forecast origin; for longer
    horizons the exogenous input is held at its last observed value
    ("exogenous persistence") -- no future meteorology is assumed.
  * diagnostics: ADF / KPSS stationarity tests, Ljung-Box on residuals.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")

# exogenous regressors entering the ARIMAX equation with a one-day lag
EXOG_COLS = ["temp", "rh", "wind", "precip"]


def adf_test(series: pd.Series) -> dict:
    s = series.dropna()
    stat, p, lags, n, crit, _ = adfuller(s, autolag="AIC")
    return {"stat": stat, "pvalue": p, "lags": lags, "n": n,
            "crit_1pct": crit["1%"], "crit_5pct": crit["5%"]}


def kpss_test(series: pd.Series) -> dict:
    s = series.dropna()
    stat, p, lags, crit = kpss(s, regression="ct", nlags="auto")
    return {"stat": stat, "pvalue": p, "lags": lags,
            "crit_5pct": crit["5%"]}


def select_arima_order(y: pd.Series, max_p: int = 3, max_d: int = 2,
                       max_q: int = 3) -> tuple:
    """AIC grid search over (p, d, q) on the training window."""
    best, best_aic = None, np.inf
    for d in range(max_d + 1):
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                if p == 0 and q == 0:
                    continue  # no AR and no MA -> not a useful dynamic model
                try:
                    res = ARIMA(y, order=(p, d, q)).fit()
                except Exception:  # noqa: BLE001
                    continue
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best_aic, best = res.aic, (p, d, q)
    return best


def fit_arima(y: pd.Series, order: tuple):
    """Fit ARIMA on the history y (index = dates) and return (result, resid)."""
    res = ARIMA(y, order=order).fit()
    resid = pd.Series(res.resid, index=y.index).replace([np.inf, -np.inf], np.nan)
    return res, resid.dropna()


def forecast_arima(res, h: int) -> np.ndarray:
    return np.asarray(res.forecast(steps=h), dtype=float)


def fit_arimax(y: pd.Series, exog: pd.DataFrame, order: tuple):
    """ARIMAX with one-day-lagged meteorological regressors."""
    res = ARIMA(y, order=order, exog=exog).fit()
    resid = pd.Series(res.resid, index=y.index).replace([np.inf, -np.inf], np.nan)
    return res, resid.dropna()


def forecast_arimax(res, exog_future: np.ndarray, h: int) -> np.ndarray:
    """Multi-step forecast; exog_future has shape (h, n_reg)."""
    return np.asarray(res.forecast(steps=h, exog=exog_future), dtype=float)


def ljung_box(resid: pd.Series, lags: int = 14) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    s = resid.dropna().to_numpy()
    out = acorr_ljungbox(s, lags=[lags], return_df=True)
    return {"stat": float(out["lb_stat"].iloc[0]),
            "pvalue": float(out["lb_pvalue"].iloc[0]), "lags": lags}


def make_exog(daily: pd.DataFrame) -> pd.DataFrame:
    """Exogenous regressors dated s-1 for each date s (available at origin)."""
    return daily[EXOG_COLS].shift(1).dropna()
