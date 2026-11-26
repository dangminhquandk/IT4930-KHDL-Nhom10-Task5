"""Task 5b: Short-series 1-week demand forecasting, Rolling-Origin CV, and Wave 2 November OOT Backtest."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing

from .config import ROLE_VN, SEED


def _smape(y_true: float, y_pred: float) -> float:
    denom = abs(y_true) + abs(y_pred)
    return 0.0 if denom < 1e-9 else float(200.0 * abs(y_true - y_pred) / denom)


def _interval_from_scale(
    mu: float,
    sigma: float,
) -> tuple[float, float, float, float, float]:
    mu_c = max(0.0, float(mu))
    sig_c = max(1.0, float(sigma))
    z80 = stats.norm.ppf(0.90)
    z95 = stats.norm.ppf(0.975)
    return (
        mu_c,
        max(0.0, mu_c - z80 * sig_c),
        mu_c + z80 * sig_c,
        max(0.0, mu_c - z95 * sig_c),
        mu_c + z95 * sig_c,
    )


def _fit_predict_one_step(y_hist: np.ndarray, model_name: str) -> tuple[float, float, float, float, float]:
    """Fit short-horizon weekly forecaster on y_hist and return (point, lo80, hi80, lo95, hi95)."""
    y = np.asarray(y_hist, dtype=float)
    n = len(y)
    base_sd = float(np.std(y, ddof=1)) if n >= 3 else max(1.0, float(np.sqrt(max(1.0, np.mean(y)))))
    # Ensure predictive uncertainty accounts for Poisson count noise + empirical scatter
    min_sig = float(np.sqrt(max(1.0, float(np.mean(y)))))

    if model_name == "Naive_Persistence":
        mu = float(y[-1])
        diffs = np.diff(y) if n >= 2 else np.array([min_sig])
        sig = max(min_sig, float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else float(np.sqrt(max(1.0, mu))))
        return _interval_from_scale(mu, sig)

    if model_name == "MA3":
        k = min(3, n)
        mu = float(np.mean(y[-k:]))
        res = [y[i] - np.mean(y[max(0, i - k):i]) for i in range(1, n)]
        sig = max(min_sig, float(np.std(res, ddof=1)) if len(res) >= 2 else base_sd)
        return _interval_from_scale(mu, sig)

    if model_name == "SES":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = SimpleExpSmoothing(y, initialization_method="heuristic").fit(optimized=True)
                mu = float(fit.forecast(1)[0])
                res = y - fit.fittedvalues
                sig = max(min_sig, float(np.std(res, ddof=1)) if n >= 3 else base_sd)
        except Exception:
            mu = float(np.mean(y))
            sig = max(min_sig, base_sd)
        return _interval_from_scale(mu, sig)

    if model_name == "Damped_Holt":
        try:
            if n < 5:
                raise ValueError("Too short for Holt")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = Holt(y, damped_trend=True, initialization_method="heuristic").fit(optimized=True)
                mu = float(fit.forecast(1)[0])
                res = y - fit.fittedvalues
                sig = max(min_sig, float(np.std(res, ddof=1)))
        except Exception:
            mu = float(0.6 * y[-1] + 0.4 * np.mean(y))
            sig = max(min_sig, base_sd)
        return _interval_from_scale(mu, sig)

    if model_name == "Poisson_Trend_GLM":
        try:
            t = np.arange(n, dtype=float)
            X = sm.add_constant(t)
            fit = sm.GLM(y, X, family=sm.families.Poisson()).fit()
            raw_mu = float(fit.predict([1.0, float(n)])[0])
            # Conservative dampening for ultra-short series so extrapolation never explodes
            mean_y = max(1.0, float(np.mean(y)))
            mu = float(np.clip(raw_mu, 0.5 * mean_y, 1.8 * mean_y))
            phi = max(1.0, float(fit.pearson_chi2 / max(1, int(fit.df_resid))))
            sig = max(min_sig, float(np.sqrt(phi * max(1.0, mu))))
        except Exception:
            mu = float(np.mean(y))
            sig = max(min_sig, base_sd)
        return _interval_from_scale(mu, sig)

    if model_name == "Ridge_AR":
        try:
            if n < 4:
                return _interval_from_scale(float(np.mean(y)), max(min_sig, base_sd))
            X_ar = np.column_stack([y[1:-1], y[:-2], np.arange(2, n, dtype=float) / max(1.0, float(n))])
            y_ar = y[2:]
            reg = Ridge(alpha=25.0, random_state=SEED).fit(X_ar, y_ar)
            x_next = np.array([[y[-1], y[-2], float(n) / max(1.0, float(n))]])
            mu = float(np.clip(reg.predict(x_next)[0], 0.4 * np.min(y), 1.6 * np.max(y)))
            res = y_ar - reg.predict(X_ar)
            sig = max(min_sig, float(np.std(res, ddof=1)) if len(res) >= 2 else base_sd)
        except Exception:
            mu = float(np.mean(y))
            sig = max(min_sig, base_sd)
        return _interval_from_scale(mu, sig)

    raise ValueError(f"Unknown forecast model: {model_name}")


FORECAST_MODELS = [
    "Naive_Persistence",
    "MA3",
    "SES",
    "Damped_Holt",
    "Poisson_Trend_GLM",
    "Ridge_AR",
]


def run_demand_forecasting(
    demand_res: dict[str, Any],
    top_roles: list[str] | None = None,
) -> dict[str, Any]:
    """Run Rolling-Origin CV (Wave 1) & True Out-of-Time Backtest (Wave 2 Nov) + 1-week ahead forecast."""
    w1_7w_df = demand_res["wave1_7w_df"].copy()
    p12_10w_df = demand_res["wave12_10w_df"].copy()
    sig_df = demand_res["df_signals_7w"]

    if top_roles is None:
        top_roles = (
            sig_df.loc[(sig_df["in_fdr_family"]) & (sig_df["n_7w"] >= 60)]
            .sort_values("n_7w", ascending=False)
            .head(8)["role_group"]
            .tolist()
        )

    weeks_7 = pd.date_range("2026-09-07", "2026-10-19", freq="W-MON")
    weeks_10 = pd.date_range("2026-09-07", "2026-11-09", freq="W-MON")

    # Helper to extract count series per series key
    def _build_series_dict(df_sub: pd.DataFrame, weeks_idx: pd.DatetimeIndex) -> dict[str, np.ndarray]:
        out = {
            "TOTAL_MARKET": df_sub.groupby("week_start").size().reindex(weeks_idx, fill_value=0).to_numpy(dtype=float)
        }
        for rg in top_roles:
            out[rg] = (
                df_sub[df_sub["role_group"] == rg]
                .groupby("week_start")
                .size()
                .reindex(weeks_idx, fill_value=0)
                .to_numpy(dtype=float)
            )
        return out

    w1_series = _build_series_dict(w1_7w_df, weeks_7)
    w12_series = _build_series_dict(p12_10w_df, weeks_10)

    step_rows: list[dict[str, Any]] = []

    # Layer A: Wave 1 Rolling-Origin CV predicting W5 (idx=4), W6 (idx=5), W7 (idx=6)
    for target_name, arr in w1_series.items():
        scope = "Total_Market" if target_name == "TOTAL_MARKET" else "Major_Roles"
        for t_idx in (4, 5, 6):
            hist = arr[:t_idx]
            actual = float(arr[t_idx])
            wk_lbl = str(weeks_7[t_idx].date())
            for mname in FORECAST_MODELS:
                pt, lo80, hi80, lo95, hi95 = _fit_predict_one_step(hist, mname)
                step_rows.append({
                    "backtest_regime": "Wave1_Rolling_CV",
                    "target_scope": scope,
                    "series": target_name,
                    "series_vn": "Toàn thị trường (4 sàn)" if target_name == "TOTAL_MARKET" else ROLE_VN.get(target_name, target_name),
                    "target_week": wk_lbl,
                    "model": mname,
                    "actual": actual,
                    "pred_point": round(pt, 2),
                    "lo80": round(lo80, 2),
                    "hi80": round(hi80, 2),
                    "lo95": round(lo95, 2),
                    "hi95": round(hi95, 2),
                    "abs_err": abs(actual - pt),
                    "sq_err": (actual - pt) ** 2,
                    "smape_pct": _smape(actual, pt),
                    "covered_80": int((actual >= lo80) and (actual <= hi80)),
                    "covered_95": int((actual >= lo95) and (actual <= hi95)),
                    "width_80": hi80 - lo80,
                })

    # Layer B: True Out-of-Time November Wave 2 Backtest (ITviec + VNW: predicting W8=10-26, W9=11-02, W10=11-09)
    for target_name, arr in w12_series.items():
        scope = "Total_Market" if target_name == "TOTAL_MARKET" else "Major_Roles"
        for t_idx in (7, 8, 9):
            hist = arr[:t_idx]
            actual = float(arr[t_idx])
            wk_lbl = str(weeks_10[t_idx].date())
            for mname in FORECAST_MODELS:
                pt, lo80, hi80, lo95, hi95 = _fit_predict_one_step(hist, mname)
                step_rows.append({
                    "backtest_regime": "Wave2_Nov_OOT_Backtest",
                    "target_scope": scope,
                    "series": target_name,
                    "series_vn": "Toàn thị trường (ITviec+VNW)" if target_name == "TOTAL_MARKET" else ROLE_VN.get(target_name, target_name),
                    "target_week": wk_lbl,
                    "model": mname,
                    "actual": actual,
                    "pred_point": round(pt, 2),
                    "lo80": round(lo80, 2),
                    "hi80": round(hi80, 2),
                    "lo95": round(lo95, 2),
                    "hi95": round(hi95, 2),
                    "abs_err": abs(actual - pt),
                    "sq_err": (actual - pt) ** 2,
                    "smape_pct": _smape(actual, pt),
                    "covered_80": int((actual >= lo80) and (actual <= hi80)),
                    "covered_95": int((actual >= lo95) and (actual <= hi95)),
                    "width_80": hi80 - lo80,
                })

    df_steps = pd.DataFrame(step_rows)
    df_backtest_agg = (
        df_steps.groupby(["backtest_regime", "target_scope", "model"], as_index=False)
        .agg(
            n_forecasts=("actual", "size"),
            mae=("abs_err", "mean"),
            rmse=("sq_err", lambda x: float(np.sqrt(np.mean(x)))),
            smape_pct=("smape_pct", "mean"),
            coverage_80_pct=("covered_80", lambda x: float(np.mean(x) * 100.0)),
            coverage_95_pct=("covered_95", lambda x: float(np.mean(x) * 100.0)),
            mean_width_80=("width_80", "mean"),
        )
        .sort_values(["backtest_regime", "target_scope", "smape_pct"])
        .reset_index(drop=True)
    )

    # Pick winning model on Wave 2 OOT Total Market & Major Roles
    oot_tot = df_backtest_agg[
        (df_backtest_agg["backtest_regime"] == "Wave2_Nov_OOT_Backtest")
        & (df_backtest_agg["target_scope"] == "Total_Market")
    ].sort_values(["smape_pct", "mae"])
    best_model_total = str(oot_tot.iloc[0]["model"])

    oot_roles = df_backtest_agg[
        (df_backtest_agg["backtest_regime"] == "Wave2_Nov_OOT_Backtest")
        & (df_backtest_agg["target_scope"] == "Major_Roles")
    ].sort_values(["smape_pct", "mae"])
    best_model_roles = str(oot_roles.iloc[0]["model"])

    # Generate 1-Week Ahead Illustrative Forecasts (Wave 1 Post-W7 4-portal & Wave 1+2 Post-W10 2-portal)
    next_rows: list[dict[str, Any]] = []
    for horizon_lbl, series_dict, forecast_week in (
        ("Post_Wave1_4Portals", w1_series, "2026-10-26..2026-11-01"),
        ("Post_Wave12_ITviec_VNW", w12_series, "2026-11-16..2026-11-22"),
    ):
        for target_name, arr in series_dict.items():
            chosen_m = best_model_total if target_name == "TOTAL_MARKET" else best_model_roles
            pt, lo80, hi80, lo95, hi95 = _fit_predict_one_step(arr, chosen_m)
            # Also store runner-up SES / Ridge comparison cleanly
            pt_ses, _, _, _, _ = _fit_predict_one_step(arr, "SES")
            next_rows.append({
                "panel_scope": horizon_lbl,
                "forecast_week": forecast_week,
                "series": target_name,
                "series_vn": "Toàn thị trường" if target_name == "TOTAL_MARKET" else ROLE_VN.get(target_name, target_name),
                "last_observed_week_jobs": int(arr[-1]),
                "mean_history_jobs": round(float(np.mean(arr)), 1),
                "selected_model": chosen_m,
                "forecast_point_jobs": round(pt, 1),
                "pi80_low": round(lo80, 1),
                "pi80_high": round(hi80, 1),
                "pi95_low": round(lo95, 1),
                "pi95_high": round(hi95, 1),
                "ses_benchmark_point": round(pt_ses, 1),
            })
    df_next = pd.DataFrame(next_rows)

    return {
        "df_backtest_agg": df_backtest_agg,
        "df_backtest_steps": df_steps,
        "df_next_week": df_next,
        "best_model_total_oot": best_model_total,
        "best_model_roles_oot": best_model_roles,
        "w1_series": w1_series,
        "w12_series": w12_series,
        "weeks_7": weeks_7,
        "weeks_10": weeks_10,
    }
