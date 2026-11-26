"""Task 5b: 3D Demand Cube (<5 masked), L4 time-series diagnostics, and Hot/Cold statistical testing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .config import (
    CITY3_ORDER,
    LEVEL_ORDER,
    ROLE_VN,
    WAVE12_PANEL_END,
    WAVE12_PANEL_START,
    WAVE1_CORE6_START,
    WAVE1_CORE_END,
    WAVE1_CORE_START,
)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked_p = p[order]
    q_sorted = np.minimum.accumulate((ranked_p * m / (np.arange(m) + 1.0))[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    out = np.empty_like(q_sorted)
    out[order] = q_sorted
    return out


def _runs_test_median(series: np.ndarray) -> dict[str, float]:
    """Wald-Wolfowitz runs test around sample median (L4 Slide 23)."""
    x = np.asarray(series, dtype=float)
    med = float(np.median(x))
    signs = x[x != med] > med
    n = len(signs)
    if n < 6:
        return {"n_non_median": int(n), "runs": np.nan, "z_stat": np.nan, "p_value": np.nan}
    n1 = int(np.sum(signs))
    n0 = n - n1
    if n0 == 0 or n1 == 0:
        return {"n_non_median": int(n), "runs": 1, "z_stat": np.nan, "p_value": np.nan}
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    exp_r = 1.0 + (2.0 * n1 * n0) / n
    var_r = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n)) / (n * n * max(1, n - 1))
    z = (runs - exp_r) / np.sqrt(max(var_r, 1e-12))
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return {"n_non_median": int(n), "runs": int(runs), "expected_runs": float(exp_r), "z_stat": float(z), "p_value": pval}


def _mann_kendall_sen(y: np.ndarray) -> tuple[float, float, float]:
    """Return (Kendall tau, exact/normal two-sided p-value, Theil-Sen slope per step)."""
    arr = np.asarray(y, dtype=float)
    t = np.arange(len(arr), dtype=float)
    if len(arr) < 4 or np.std(arr) < 1e-12:
        return 0.0, 1.0, 0.0
    kt = stats.kendalltau(t, arr, method="auto")
    ts = stats.theilslopes(arr, t)
    return float(kt.statistic), float(kt.pvalue), float(ts.slope)


def _fit_offset_glm(y_counts: np.ndarray, total_counts: np.ndarray) -> dict[str, float]:
    """Fit Poisson Offset GLM; apply Quasi-Poisson & Negative Binomial adjustment if Pearson phi > 1.5."""
    y = np.asarray(y_counts, dtype=float)
    n_tot = np.maximum(np.asarray(total_counts, dtype=float), 1.0)
    t = np.arange(len(y), dtype=float)
    X = sm.add_constant(t)
    offset = np.log(n_tot)

    try:
        pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
        beta1 = float(pois.params[1])
        se_raw = float(pois.bse[1])
        p_raw = float(pois.pvalues[1])
        df_res = max(1, int(pois.df_resid))
        phi = float(pois.pearson_chi2 / df_res)

        se_eff, p_eff = se_raw, p_raw
        model_used = "Poisson_Offset"
        if phi > 1.5:
            qpois = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit(scale="X2")
            se_eff = float(qpois.bse[1])
            p_eff = float(qpois.pvalues[1])
            model_used = "QuasiPoisson_Offset"
            try:
                nb = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=max(0.05, (phi - 1.0) / max(1.0, float(np.mean(y))))), offset=offset).fit()
                if np.isfinite(nb.pvalues[1]):
                    p_eff = float(max(p_eff, float(nb.pvalues[1])))
            except Exception:
                pass

        irr = float(np.exp(beta1))
        ci_lo = float(np.exp(beta1 - 1.96 * se_eff))
        ci_hi = float(np.exp(beta1 + 1.96 * se_eff))
        return {
            "beta1": beta1,
            "irr_per_week": irr,
            "pct_change_per_week": float((irr - 1.0) * 100.0),
            "irr_ci_low": ci_lo,
            "irr_ci_high": ci_hi,
            "pearson_phi": phi,
            "p_glm_raw": p_raw,
            "p_glm_effective": p_eff,
            "glm_variant": model_used,
        }
    except Exception:
        return {
            "beta1": 0.0,
            "irr_per_week": 1.0,
            "pct_change_per_week": 0.0,
            "irr_ci_low": 1.0,
            "irr_ci_high": 1.0,
            "pearson_phi": np.nan,
            "p_glm_raw": 1.0,
            "p_glm_effective": 1.0,
            "glm_variant": "Fallback",
        }


def build_demand_cube(df_demand: pd.DataFrame) -> dict[str, Any]:
    """Build 3D demand cube (role_group x level_norm x city3) with strict <5 suppression, HHI & LQ."""
    total_n = len(df_demand)
    assert total_n == 2686, f"Expected 2686 valid demand jobs, got {total_n}"

    g3 = (
        df_demand.groupby(["role_group", "level_norm", "city3"], observed=False)
        .size()
        .reset_index(name="_n_raw")
    )
    g3["suppress_lt5"] = g3["_n_raw"] < 5
    g3["n_jobs_public"] = np.where(g3["suppress_lt5"], np.nan, g3["_n_raw"]).astype(float)
    g3["n_jobs_display"] = np.where(g3["suppress_lt5"], "<5", g3["_n_raw"].astype(int).astype(str))
    g3["share_total_pct_display"] = np.where(
        g3["suppress_lt5"],
        "<0.2%",
        (g3["_n_raw"] / total_n * 100.0).round(2).astype(str) + "%",
    )

    # Role-level HHI & Location Quotient (LQ)
    city_totals = df_demand["city3"].value_counts().to_dict()
    role_rows = []
    for rg, grp in df_demand.groupby("role_group"):
        n_r = len(grp)
        c_shares = grp["city3"].value_counts(normalize=True)
        l_shares = grp["level_norm"].value_counts(normalize=True)
        hhi_c = float(np.sum(c_shares.to_numpy() ** 2))
        hhi_l = float(np.sum(l_shares.to_numpy() ** 2))

        c_cnts = grp["city3"].value_counts().to_dict()
        lq_hn = ((c_cnts.get("Hà Nội", 0) / n_r) / (city_totals.get("Hà Nội", 1) / total_n)) if c_cnts.get("Hà Nội", 0) >= 5 else np.nan
        lq_hcm = ((c_cnts.get("Hồ Chí Minh", 0) / n_r) / (city_totals.get("Hồ Chí Minh", 1) / total_n)) if c_cnts.get("Hồ Chí Minh", 0) >= 5 else np.nan
        lq_dn = ((c_cnts.get("Đà Nẵng", 0) / n_r) / (city_totals.get("Đà Nẵng", 1) / total_n)) if c_cnts.get("Đà Nẵng", 0) >= 5 else np.nan

        role_rows.append({
            "role_group": rg,
            "role_vn": ROLE_VN.get(rg, rg),
            "n_role_total": int(n_r),
            "share_market_pct": round(float(n_r / total_n * 100.0), 2),
            "hhi_city": round(hhi_c, 3),
            "hhi_level": round(hhi_l, 3),
            "lq_hanoi": round(float(lq_hn), 2) if pd.notna(lq_hn) else np.nan,
            "lq_hcm": round(float(lq_hcm), 2) if pd.notna(lq_hcm) else np.nan,
            "lq_danang": round(float(lq_dn), 2) if pd.notna(lq_dn) else np.nan,
        })
    df_role_metrics = pd.DataFrame(role_rows).sort_values("n_role_total", ascending=False).reset_index(drop=True)

    # Merge role-level HHI & LQ into cube and DROP unmasked raw counts before exporting
    cube_public = g3.merge(
        df_role_metrics[["role_group", "hhi_city", "hhi_level", "lq_hanoi", "lq_hcm", "lq_danang"]],
        on="role_group",
        how="left",
    ).drop(columns=["_n_raw"])
    cube_public["role_vn"] = cube_public["role_group"].map(ROLE_VN).fillna(cube_public["role_group"])
    cube_public = cube_public.sort_values(["role_group", "n_jobs_public"], ascending=[True, False], na_position="last").reset_index(drop=True)

    # Internal masked pivot for heatmap plotting
    pv_rl_raw = (
        df_demand.pivot_table(index="role_group", columns="level_norm", values="job_uid", aggfunc="count", fill_value=0)
        .reindex(columns=[c for c in LEVEL_ORDER if c in df_demand["level_norm"].unique()], fill_value=0)
    )
    pv_rl_raw = pv_rl_raw.loc[pv_rl_raw.sum(axis=1).sort_values(ascending=False).index]

    return {
        "cube_public": cube_public,
        "role_metrics": df_role_metrics,
        "pivot_role_level": pv_rl_raw,
        "total_n": int(total_n),
        "n_suppressed_cells": int(cube_public["suppress_lt5"].sum()),
    }


def analyze_time_series_and_signals(
    df_demand: pd.DataFrame,
    df_wave12_panel: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze Wave 1 daily/weekly series, L4 diagnostics, 7w Hot/Cold tests, and 10w Wave 1+2 sensitivity."""
    d = df_demand.copy()
    d["post_day"] = pd.to_datetime(d["effective_posted_date"]).dt.normalize()
    d["week_start"] = d["post_day"].dt.to_period("W-SUN").apply(lambda p: p.start_time)

    # Daily series across full observed range
    all_days = pd.date_range(d["post_day"].min(), d["post_day"].max(), freq="D")
    daily_tot = d.groupby("post_day").size().reindex(all_days, fill_value=0)
    daily_sites = (
        d.pivot_table(index="post_day", columns="site", values="job_uid", aggfunc="count", fill_value=0)
        .reindex(all_days, fill_value=0)
    )
    daily_df = pd.DataFrame({"granularity": "daily", "period_start": all_days, "total_jobs": daily_tot.to_numpy()})
    for s in ("itviec", "vietnamworks", "careerviet", "topdev"):
        daily_df[s] = daily_sites[s].to_numpy() if s in daily_sites.columns else 0
    daily_df["day_of_week"] = daily_df["period_start"].dt.day_name()
    daily_df["regime"] = np.where(
        daily_df["period_start"] < pd.Timestamp(WAVE1_CORE_START),
        "left_censored_survivor",
        np.where(
            daily_df["period_start"] <= pd.Timestamp(WAVE1_CORE_END),
            "core_7w_sync",
            "right_censored_partial",
        ),
    )

    # Weekly series (ISO W-SUN)
    weekly_tot = d.groupby("week_start").size().sort_index()
    weekly_sites = (
        d.pivot_table(index="week_start", columns="site", values="job_uid", aggfunc="count", fill_value=0)
        .reindex(weekly_tot.index, fill_value=0)
    )
    weekly_df = pd.DataFrame({"granularity": "weekly", "period_start": weekly_tot.index, "total_jobs": weekly_tot.to_numpy()})
    for s in ("itviec", "vietnamworks", "careerviet", "topdev"):
        weekly_df[s] = weekly_sites[s].to_numpy() if s in weekly_sites.columns else 0
    weekly_df["day_of_week"] = "Monday_WeekStart"
    weekly_df["regime"] = np.where(
        weekly_df["period_start"] < pd.Timestamp(WAVE1_CORE_START),
        "left_censored_survivor",
        np.where(
            weekly_df["period_start"] <= pd.Timestamp("2026-10-19"),
            "core_7w_sync",
            "right_censored_partial",
        ),
    )
    df_series = pd.concat([daily_df, weekly_df], ignore_index=True)

    # Core 7-week window (2026-09-07 .. 2026-10-25)
    core_daily = daily_df[daily_df["regime"] == "core_7w_sync"].copy()
    core_weekly = weekly_df[weekly_df["regime"] == "core_7w_sync"].copy()

    # L4 Slides 23 & 73 Diagnostics on core daily series (n=49)
    y_cd = core_daily["total_jobs"].to_numpy(dtype=float)
    runs_res = _runs_test_median(y_cd)
    lag1_r, lag1_p = stats.pearsonr(y_cd[:-1], y_cd[1:])
    lag7_r, lag7_p = stats.pearsonr(y_cd[:-7], y_cd[7:])
    daily_acf = [1.0] + [float(stats.pearsonr(y_cd[:-k], y_cd[k:])[0]) for k in range(1, 15)]
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_profile = (
        core_daily.groupby("day_of_week")["total_jobs"]
        .agg(["mean", "median", "sum"])
        .reindex(dow_order)
        .reset_index()
    )
    wkday_mean = float(core_daily[~core_daily["day_of_week"].isin(["Saturday", "Sunday"])]["total_jobs"].mean())
    wkend_mean = float(core_daily[core_daily["day_of_week"].isin(["Saturday", "Sunday"])]["total_jobs"].mean())

    ts_diagnostics = {
        "n_left_censored_pre_0907": int(d[d["post_day"] < pd.Timestamp(WAVE1_CORE_START)].shape[0]),
        "n_core_7w": int(d[(d["post_day"] >= pd.Timestamp(WAVE1_CORE_START)) & (d["post_day"] <= pd.Timestamp(WAVE1_CORE_END))].shape[0]),
        "n_right_censored_post_1025": int(d[d["post_day"] > pd.Timestamp(WAVE1_CORE_END)].shape[0]),
        "core_weekly_totals": [int(x) for x in core_weekly["total_jobs"].tolist()],
        "runs_test": runs_res,
        "daily_lag1_r": float(lag1_r),
        "daily_lag1_p": float(lag1_p),
        "daily_lag7_r": float(lag7_r),
        "daily_lag7_p": float(lag7_p),
        "daily_acf_1_14": daily_acf,
        "weekday_mean_jobs": wkday_mean,
        "weekend_mean_jobs": wkend_mean,
        "weekday_to_weekend_ratio": float(wkday_mean / max(wkend_mean, 1e-6)),
        "dow_profile": dow_profile.to_dict(orient="records"),
    }

    # Prepare 10-week Wave 1+2 ITviec+VietnamWorks panel (2026-09-07 .. 2026-11-15)
    p12 = df_wave12_panel.copy()
    p12["post_day"] = pd.to_datetime(p12["effective_posted_date"]).dt.normalize()
    p12 = p12[(p12["post_day"] >= pd.Timestamp(WAVE12_PANEL_START)) & (p12["post_day"] <= pd.Timestamp(WAVE12_PANEL_END))].copy()
    p12["week_start"] = p12["post_day"].dt.to_period("W-SUN").apply(lambda p: p.start_time)
    weeks_10 = pd.date_range("2026-09-07", "2026-11-09", freq="W-MON")
    tot_10 = p12.groupby("week_start").size().reindex(weeks_10, fill_value=0).to_numpy(dtype=float)

    # Core 7-week and 6-week Wave 1 role counts
    w1_7w = d[(d["post_day"] >= pd.Timestamp(WAVE1_CORE_START)) & (d["post_day"] <= pd.Timestamp(WAVE1_CORE_END))].copy()
    w1_6w = d[(d["post_day"] >= pd.Timestamp(WAVE1_CORE6_START)) & (d["post_day"] <= pd.Timestamp(WAVE1_CORE_END))].copy()
    weeks_7 = pd.date_range("2026-09-07", "2026-10-19", freq="W-MON")
    weeks_6 = pd.date_range("2026-09-14", "2026-10-19", freq="W-MON")
    tot_7 = w1_7w.groupby("week_start").size().reindex(weeks_7, fill_value=0).to_numpy(dtype=float)
    tot_6 = w1_6w.groupby("week_start").size().reindex(weeks_6, fill_value=0).to_numpy(dtype=float)

    roles_all = sorted(w1_7w["role_group"].unique(), key=lambda r: -int((w1_7w["role_group"] == r).sum()))
    sig_rows: list[dict[str, Any]] = []
    sens10_rows: list[dict[str, Any]] = []

    for rg in roles_all:
        y7 = w1_7w[w1_7w["role_group"] == rg].groupby("week_start").size().reindex(weeks_7, fill_value=0).to_numpy(dtype=float)
        n7 = int(np.sum(y7))
        if n7 < 10:
            continue
        share7 = (y7 / np.maximum(tot_7, 1.0)) * 100.0
        in_family = (rg != "other") and (n7 >= 25)

        glm7 = _fit_offset_glm(y7, tot_7)
        mk_tau_s, mk_p_s, sen_s = _mann_kendall_sen(share7)
        mk_tau_c, mk_p_c, sen_c = _mann_kendall_sen(y7)

        # 6-week sensitivity
        y6 = w1_6w[w1_6w["role_group"] == rg].groupby("week_start").size().reindex(weeks_6, fill_value=0).to_numpy(dtype=float)
        glm6 = _fit_offset_glm(y6, tot_6)
        mk6_tau, _, _ = _mann_kendall_sen((y6 / np.maximum(tot_6, 1.0)) * 100.0)

        # Cross-portal sign agreement (itviec, vietnamworks, careerviet)
        portal_signs = []
        for sname in ("itviec", "vietnamworks", "careerviet"):
            sub_s = w1_7w[w1_7w["site"] == sname]
            t_s = sub_s.groupby("week_start").size().reindex(weeks_7, fill_value=0).to_numpy(dtype=float)
            y_s = sub_s[sub_s["role_group"] == rg].groupby("week_start").size().reindex(weeks_7, fill_value=0).to_numpy(dtype=float)
            tau_p, _, _ = _mann_kendall_sen((y_s / np.maximum(t_s, 1.0)) * 100.0)
            portal_signs.append(int(np.sign(tau_p)))
        main_sign = int(np.sign(glm7["beta1"])) if abs(glm7["beta1"]) > 1e-6 else int(np.sign(mk_tau_s))
        agree_cnt = sum(1 for ps in portal_signs if ps == main_sign and main_sign != 0)

        # 10-week Wave 1+2 panel (ITviec + VietnamWorks)
        y10 = p12[p12["role_group"] == rg].groupby("week_start").size().reindex(weeks_10, fill_value=0).to_numpy(dtype=float)
        share10 = (y10 / np.maximum(tot_10, 1.0)) * 100.0
        glm10 = _fit_offset_glm(y10, tot_10)
        mk10_tau, mk10_p, sen10_s = _mann_kendall_sen(share10)

        sig_rows.append({
            "role_group": rg,
            "role_vn": ROLE_VN.get(rg, rg),
            "in_fdr_family": bool(in_family),
            "n_7w": n7,
            "share_7w_pct": round(float(n7 / np.sum(tot_7) * 100.0), 2),
            "irr_per_week": round(glm7["irr_per_week"], 3),
            "pct_change_per_week": round(glm7["pct_change_per_week"], 2),
            "irr_ci_low": round(glm7["irr_ci_low"], 3),
            "irr_ci_high": round(glm7["irr_ci_high"], 3),
            "pearson_phi": round(glm7["pearson_phi"], 2) if pd.notna(glm7["pearson_phi"]) else np.nan,
            "glm_variant": glm7["glm_variant"],
            "p_glm_raw": round(glm7["p_glm_raw"], 4),
            "p_glm_effective": round(glm7["p_glm_effective"], 4),
            "mk_tau_share": round(mk_tau_s, 3),
            "sen_slope_share_pct_wk": round(sen_s, 3),
            "sen_slope_count_wk": round(sen_c, 2),
            "p_mk_share": round(mk_p_s, 4),
            "irr_6w": round(glm6["irr_per_week"], 3),
            "mk_tau_6w": round(mk6_tau, 3),
            "portal_sign_agreement": f"{agree_cnt}/3",
            "sign_consistent_10w": bool(
                np.sign(glm7["beta1"]) == np.sign(glm10["beta1"]) and np.sign(glm10["beta1"]) == np.sign(mk10_tau)
            ),
            "beta1_7w": glm7["beta1"],
            "beta1_10w": glm10["beta1"],
        })

        sens10_rows.append({
            "role_group": rg,
            "role_vn": ROLE_VN.get(rg, rg),
            "in_fdr_family": bool(in_family),
            "n_10w_2site": int(np.sum(y10)),
            "share_10w_pct": round(float(np.sum(y10) / np.sum(tot_10) * 100.0), 2),
            "w1_7w_irr": round(glm7["irr_per_week"], 3),
            "w12_10w_irr": round(glm10["irr_per_week"], 3),
            "w12_10w_pct_change_wk": round(glm10["pct_change_per_week"], 2),
            "w12_10w_phi": round(glm10["pearson_phi"], 2) if pd.notna(glm10["pearson_phi"]) else np.nan,
            "w12_10w_p_glm": round(glm10["p_glm_effective"], 4),
            "w12_10w_mk_tau": round(mk10_tau, 3),
            "w12_10w_sen_share_wk": round(sen10_s, 3),
            "w12_10w_p_mk": round(mk10_p, 4),
            "weekly_counts_w1_to_w10": "|".join(str(int(v)) for v in y10),
        })

    df_sig = pd.DataFrame(sig_rows)
    df_sens10 = pd.DataFrame(sens10_rows)

    # Apply Benjamini-Hochberg FDR across primary family (in_fdr_family == True)
    fam_mask = df_sig["in_fdr_family"].to_numpy(dtype=bool)
    df_sig["q_bh_glm"] = np.nan
    df_sig["q_bh_mk"] = np.nan
    if int(fam_mask.sum()) > 0:
        df_sig.loc[fam_mask, "q_bh_glm"] = np.round(benjamini_hochberg(df_sig.loc[fam_mask, "p_glm_effective"].to_numpy()), 4)
        df_sig.loc[fam_mask, "q_bh_mk"] = np.round(benjamini_hochberg(df_sig.loc[fam_mask, "p_mk_share"].to_numpy()), 4)

    fam10_mask = df_sens10["in_fdr_family"].to_numpy(dtype=bool)
    df_sens10["w12_10w_q_bh_glm"] = np.nan
    df_sens10["w12_10w_q_bh_mk"] = np.nan
    if int(fam10_mask.sum()) > 0:
        df_sens10.loc[fam10_mask, "w12_10w_q_bh_glm"] = np.round(benjamini_hochberg(df_sens10.loc[fam10_mask, "w12_10w_p_glm"].to_numpy()), 4)
        df_sens10.loc[fam10_mask, "w12_10w_q_bh_mk"] = np.round(benjamini_hochberg(df_sens10.loc[fam10_mask, "w12_10w_p_mk"].to_numpy()), 4)

    # Merge 10w q-values & assign exact 3-tier scientific verdict
    verdicts = []
    for r in df_sig.itertuples(index=False):
        q_g = r.q_bh_glm if pd.notna(r.q_bh_glm) else 1.0
        q_m = r.q_bh_mk if pd.notna(r.q_bh_mk) else 1.0
        same_sign = np.sign(r.beta1_7w) == np.sign(r.mk_tau_share)
        hot_dir = r.beta1_7w > 0
        if r.in_fdr_family and (q_g < 0.05 or q_m < 0.05) and same_sign and r.sign_consistent_10w:
            verdicts.append("Tín hiệu nóng vững" if hot_dir else "Tín hiệu nguội vững")
        elif r.in_fdr_family and (r.p_glm_effective < 0.05 or r.p_mk_share < 0.05):
            verdicts.append("Tín hiệu thăm dò (yếu)")
        else:
            verdicts.append("Ổn định / Chưa đủ bằng chứng")

    df_sig["verdict"] = verdicts
    df_sig = df_sig.drop(columns=["beta1_7w", "beta1_10w"]).sort_values(["in_fdr_family", "p_glm_effective", "n_7w"], ascending=[False, True, False]).reset_index(drop=True)
    df_sens10 = df_sens10.sort_values(["in_fdr_family", "w12_10w_p_glm", "n_10w_2site"], ascending=[False, True, False]).reset_index(drop=True)

    return {
        "df_series": df_series,
        "df_signals_7w": df_sig,
        "df_sensitivity_10w": df_sens10,
        "ts_diagnostics": ts_diagnostics,
        "core_weekly_7w": core_weekly,
        "panel_10w_totals": tot_10,
        "weeks_10": weeks_10,
        "wave1_7w_df": w1_7w,
        "wave12_10w_df": p12,
    }
