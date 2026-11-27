"""End-to-end deterministic runner for Task 5 (5a Salary Interval Modeling & 5b Demand Forecasting)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from scipy import stats

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.task5.config import PATHS, SEED
from src.task5.data_loader import (
    load_itviec_pdf_benchmarks,
    load_wave1_datasets,
    load_wave2_and_panel,
)
from src.task5.demand_analysis import analyze_time_series_and_signals, build_demand_cube
from src.task5.demand_forecast import run_demand_forecasting
from src.task5.plotting import generate_all_figures
from src.task5.predictor_api import SalaryIntervalPredictor
from src.task5.salary_eval import run_task5a_evaluation


def _write_excel_workbook(tables: dict[str, pd.DataFrame], summary_flat: list[dict[str, Any]], out_xlsx: Path) -> None:
    """Export all Task 5 tables + 00_tong_quan sheet to a formatted Excel workbook."""
    sheet_map = [
        ("5a_1_model_comparison_cv", "01_5a_model_cv", "So sánh 5 tầng mô hình 5a + CQR & 6 trục L12"),
        ("5a_2_ablation_feature_blocks", "02_5a_ablation", "Nghiên cứu cắt bỏ 4 khối đặc trưng A→D"),
        ("5a_3_subgroup_error_audit", "03_5a_subgroup_audit", "Kiểm toán sai số & độ phủ theo phân nhóm"),
        ("5a_4_robustness_and_oot_wave2", "04_5a_robustness_oot", "5 bài Robustness, biên censored & Wave 2 OOT"),
        ("5a_5_learning_curve", "05_5a_learning_curve", "Learning Curve theo cỡ mẫu công ty (L12 Slide 27)"),
        ("5a_6_feature_importance_and_linear_coefs", "06_5a_importance", "TreeSHAP, QRF, Ridge và LASSO feature importance"),
        ("5a_7_oof_predictions_public", "07_5a_oof_public", "Dự đoán OOF [P10, P50, P90] công khai (không PII)"),
        ("5a_8_case_studies_explainability", "08_5a_case_studies", "5 hồ sơ JD đại diện & giải trình SHAP"),
        ("5b_1_demand_cube_role_level_city", "09_5b_demand_cube", "Phân bố nhu cầu 3D (ẩn ô <5 bảo mật), HHI & LQ"),
        ("5b_2_daily_and_weekly_series", "10_5b_daily_weekly", "Chuỗi số tin theo ngày & tuần W-SUN kèm biên"),
        ("5b_3_hot_cold_signals_weekly", "11_5b_hot_cold_7w", "Kiểm định vị trí nóng/nguội 7 tuần (GLM + MK + BH FDR)"),
        ("5b_4_wave12_10week_sensitivity", "12_5b_panel_10w", "Kiểm chứng độ bền 10 tuần Wave 1+2 (ITviec+VNW)"),
        ("5b_5_forecast_1week_backtest", "13_5b_backtest", "Backtest dự báo 1 tuần: Rolling CV & Wave 2 Tháng 11"),
        ("5b_6_forecast_next_week", "14_5b_forecast_next", "Dự báo minh họa 1 tuần tới kèm KTC 80%/95%"),
    ]
    toc_rows = [
        {"sheet": sh, "csv_file": f"{csv_k}.csv", "n_rows": len(tables[csv_k]), "description": desc}
        for csv_k, sh, desc in sheet_map
    ]

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as xw:
        df_toc = pd.DataFrame(toc_rows)
        df_sum = pd.DataFrame(summary_flat)
        df_toc.to_excel(xw, sheet_name="00_tong_quan", index=False, startrow=0)
        df_sum.to_excel(xw, sheet_name="00_tong_quan", index=False, startrow=len(df_toc) + 3)

        for csv_k, sh, _ in sheet_map:
            tables[csv_k].to_excel(xw, sheet_name=sh, index=False)

        header_fill = PatternFill(start_color="2A78D6", end_color="2A78D6", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF")
        for ws in xw.book.worksheets:
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")
            for col in ws.columns:
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(48, max(12, max_len + 3))


def _benchmark_predictor_api(predictor: SalaryIntervalPredictor, df_sample: pd.DataFrame) -> dict[str, Any]:
    """Measure stateless single-request latency across structured & raw JD inputs."""
    latencies: list[float] = []
    crossings = 0

    for row in df_sample.head(15).itertuples(index=False):
        out_s = predictor.predict_from_structured(
            role_group=str(row.role_group),
            level_norm=str(row.level_norm),
            exp_min_years=float(row.exp_min_years) if pd.notna(row.exp_min_years) else None,
            city=str(row.city3),
            skills=list(row.skills_all) if isinstance(row.skills_all, list) else [],
            company_type=str(row.company_type),
            title=str(row.title),
            site="market_blend",
        )
        latencies.append(out_s["latency_ms"])
        if not (out_s["p10_m"] <= out_s["p50_m"] <= out_s["p90_m"]):
            crossings += 1

    sample_jd = (
        "Senior Backend Java Developer (Spring Boot, Microservices, AWS, Kubernetes, Docker, PostgreSQL). "
        "At least 4+ years of experience building scalable REST APIs in fintech or product teams in Ho Chi Minh City."
    )
    for _ in range(10):
        out_r = predictor.predict_from_raw_jd(jd_text=sample_jd, title="Senior Java Backend Engineer")
        latencies.append(out_r["latency_ms"])
        if not (out_r["p10_m"] <= out_r["p50_m"] <= out_r["p90_m"]):
            crossings += 1

    return {
        "n_benchmarked_calls": len(latencies),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
        "max_latency_ms": round(float(np.max(latencies)), 2),
        "crossing_count": crossings,
        "sample_raw_jd_output": out_r,
    }


def main() -> dict[str, Any]:
    t_start = time.perf_counter()
    PATHS.tables_dir.mkdir(parents=True, exist_ok=True)
    PATHS.figures_dir.mkdir(parents=True, exist_ok=True)
    PATHS.models_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading Wave 1, applying patches & standardizing Wave 2 OOT + ITviec PDFs...", flush=True)
    w1 = load_wave1_datasets()
    w2 = load_wave2_and_panel(w1)
    pdf = load_itviec_pdf_benchmarks()

    df_demand = w1["df_demand"]
    df_salary = w1["df_salary"]
    df_censored = w1["df_censored"]
    df_w2_oot = w2["df_wave2_oot_salary"]

    print("[2/6] Running Task 5a Nested GroupKFold evaluation & model training...", flush=True)
    res_5a = run_task5a_evaluation(df_salary, w1["df_salary_no_intern"], df_censored, df_w2_oot, pdf)

    print("[3/6] Running Task 5b Demand Cube, Time-Series Diagnostics & Hot/Cold Tests...", flush=True)
    cube_res = build_demand_cube(df_demand)
    demand_res = analyze_time_series_and_signals(df_demand, w2["df_wave12_panel"])
    forecast_res = run_demand_forecasting(demand_res)

    all_tables: dict[str, pd.DataFrame] = {}
    all_tables.update(res_5a["tables"])
    all_tables["5b_1_demand_cube_role_level_city"] = cube_res["cube_public"]
    all_tables["5b_2_daily_and_weekly_series"] = demand_res["df_series"]
    all_tables["5b_3_hot_cold_signals_weekly"] = demand_res["df_signals_7w"]
    all_tables["5b_4_wave12_10week_sensitivity"] = demand_res["df_sensitivity_10w"]
    all_tables["5b_5_forecast_1week_backtest"] = forecast_res["df_backtest_agg"]
    all_tables["5b_6_forecast_next_week"] = forecast_res["df_next_week"]

    print("[4/6] Exporting 14 CSV tables, salary_model_bundle.joblib & testing Predictor API...", flush=True)
    for tname, df_tbl in all_tables.items():
        df_tbl.to_csv(PATHS.tables_dir / f"{tname}.csv", index=False, encoding="utf-8-sig")

    bundle_path = PATHS.models_dir / "salary_model_bundle.joblib"
    joblib.dump(res_5a["model_bundle"], bundle_path, compress=3)
    bundle_size_mb = round(float(bundle_path.stat().st_size / (1024 * 1024)), 2)

    predictor = SalaryIntervalPredictor(bundle_path=bundle_path)
    api_bench = _benchmark_predictor_api(predictor, df_salary)

    print("[5/6] Generating 12 publication-grade PNG figures...", flush=True)
    fig_paths = generate_all_figures(df_salary, res_5a, cube_res, demand_res, forecast_res, PATHS.figures_dir)

    # Assemble single source-of-truth summary_task5.json
    y_sal = df_salary["salary_mid_m"].to_numpy(dtype=float)
    z_sal = np.log(y_sal)
    comp_df = res_5a["tables"]["5a_1_model_comparison_cv"]
    p_name = res_5a["primary_model_name"]
    b_name = res_5a["baseline_model_name"]
    p_row = comp_df[comp_df["model"] == p_name].iloc[0].to_dict()
    b_row = comp_df[comp_df["model"] == b_name].iloc[0].to_dict()

    rob_df = res_5a["tables"]["5a_4_robustness_and_oot_wave2"].set_index("test_suite")
    w2_row = rob_df.loc["5a_Wave2_OOT_All_New_Jobs"].to_dict()
    w2_un_row = rob_df.loc["5b_Wave2_OOT_Unseen_Companies"].to_dict()
    no_int_row = rob_df.loc["2_No_Intern_vs_Task4b_Controls_R2_0.363"].to_dict()
    pdf_row = rob_df.loc["5d_ITviec_PDF_Benchmark_Alignment"].to_dict()

    fc_w2_best = forecast_res["df_backtest_agg"][
        (forecast_res["df_backtest_agg"]["backtest_regime"] == "Wave2_Nov_OOT_Backtest")
        & (forecast_res["df_backtest_agg"]["target_scope"] == "Total_Market")
        & (forecast_res["df_backtest_agg"]["model"] == forecast_res["best_model_total_oot"])
    ].iloc[0].to_dict()

    sig_df = demand_res["df_signals_7w"]
    summary_payload = {
        "seed": SEED,
        "data_integrity": {
            "n_demand_valid_it": int(len(df_demand)),
            "n_missing_effective_posted_date": int(df_demand["effective_posted_date"].isna().sum()),
            "demand_by_site": {str(k): int(v) for k, v in df_demand["site"].value_counts().items()},
            "coalesced_from_supp_counts": w1["coalesced_counts"].to_dict(orient="records")[0],
            "n_company_groups_demand": int(df_demand["company_group_key"].nunique()),
            "n_salary_main": int(len(df_salary)),
            "salary_by_site": {str(k): int(v) for k, v in df_salary["site"].value_counts().items()},
            "n_company_groups_salary": int(df_salary["company_group_key"].nunique()),
            "n_salary_no_intern": int(len(w1["df_salary_no_intern"])),
            "n_censored_boundary": int(len(df_censored)),
            "n_wave2_oot_salary": int(len(df_w2_oot)),
            "n_wave2_unseen_companies": int(df_w2_oot["unseen_company"].sum()),
            "n_wave12_panel": int(len(w2["df_wave12_panel"])),
        },
        "task5a_target_stats": {
            "raw_median_m": round(float(np.median(y_sal)), 2),
            "raw_q25_m": round(float(np.percentile(y_sal, 25)), 2),
            "raw_q75_m": round(float(np.percentile(y_sal, 75)), 2),
            "raw_iqr_m": round(float(np.percentile(y_sal, 75) - np.percentile(y_sal, 25)), 2),
            "raw_skewness": round(float(stats.skew(y_sal)), 3),
            "raw_kurtosis": round(float(stats.kurtosis(y_sal)), 3),
            "log_skewness": round(float(stats.skew(z_sal)), 3),
            "log_kurtosis": round(float(stats.kurtosis(z_sal)), 3),
            "ols_diagnostics_mean_cond_ATA": round(float(np.mean([d["cond_ATA"] for d in res_5a["diagnostics"]["ols_cond_ATA"]])), 1),
            "lasso_mean_nonzero_features": round(float(np.mean(res_5a["diagnostics"]["lasso_nonzero_counts"])), 1),
            "n_features_full_wave1": int(len(res_5a["diagnostics"]["feature_names"])),
            "svd_explained_variance_sum": round(float(res_5a["model_bundle"]["feature_pipeline"].svd_explained_variance_sum_), 4),
        },
        "task5a_benchmark": {
            "primary_model": p_name,
            "baseline_model": b_name,
            "primary_metrics": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in p_row.items()},
            "baseline_metrics": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in b_row.items()},
            "no_intern_r2_log_vs_task4b_0363": round(float(no_int_row["r2_log"]), 4),
            "wave2_oot_all_metrics": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in w2_row.items() if pd.notna(v)},
            "wave2_oot_unseen_metrics": {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in w2_un_row.items() if pd.notna(v)},
            "itviec_pdf_spearman_r": round(float(pdf_row["r2_log"]), 4),
            "itviec_pdf_role_mae_m": round(float(pdf_row["mae_m"]), 2),
        },
        "task6b_api": {
            "bundle_path": str(bundle_path.relative_to(PATHS.root)),
            "bundle_size_mb": bundle_size_mb,
            **{k: v for k, v in api_bench.items() if k != "sample_raw_jd_output"},
        },
        "task5b_demand": {
            "cube_rows": int(len(cube_res["cube_public"])),
            "cube_suppressed_lt5_cells": int(cube_res["n_suppressed_cells"]),
            "ts_diagnostics": {
                k: v for k, v in demand_res["ts_diagnostics"].items() if k not in ("dow_profile",)
            },
            "fdr_family_size": int(sig_df["in_fdr_family"].sum()),
            "n_firm_signals_bh_005": int(sig_df["verdict"].str.contains("vững").sum()),
            "n_exploratory_signals": int(sig_df["verdict"].str.contains("thăm dò").sum()),
            "exploratory_roles": sig_df.loc[sig_df["verdict"].str.contains("thăm dò"), "role_group"].tolist(),
            "best_forecast_model_total_oot": forecast_res["best_model_total_oot"],
            "best_forecast_model_roles_oot": forecast_res["best_model_roles_oot"],
            "wave2_oot_total_backtest": {k: (round(float(v), 2) if isinstance(v, (int, float, np.floating)) else v) for k, v in fc_w2_best.items()},
        },
        "artifacts": {
            "tables_csv": sorted([p.name for p in PATHS.tables_dir.glob("*.csv")]),
            "figures_png": [p.name for p in fig_paths],
        },
        "runtime_seconds": round(float(time.perf_counter() - t_start), 2),
    }

    (PATHS.out_dir / "summary_task5.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    model_card = {
        "model_name": p_name,
        "version": "task5_v1.0",
        "course": "IT4930 — Nhóm 10 (GV: Nguyễn Văn Sơn)",
        "target": "Monthly IT salary [P10, P50, P90] in million VND (log-transformed training target)",
        "intended_use": "Task 6b Streamlit interactive estimator (structured inputs + raw Vietnamese/English JD text)",
        "feature_blocks": ["A_metadata", "B_company_language_OOF_TE", "C_multilayer_skills_SVD12", "D_safe_title_seniority"],
        "n_features_final": int(len(res_5a["diagnostics"]["feature_names"])),
        "oof_metrics_5fold_groupkfold": {
            "mae_m": summary_payload["task5a_benchmark"]["primary_metrics"]["mae_m"],
            "mdae_m": summary_payload["task5a_benchmark"]["primary_metrics"]["mdae_m"],
            "r2_log": summary_payload["task5a_benchmark"]["primary_metrics"]["r2_log"],
            "mean_pinball_m": summary_payload["task5a_benchmark"]["primary_metrics"]["mean_pinball_m"],
            "coverage_80_pct": summary_payload["task5a_benchmark"]["primary_metrics"]["coverage_80_pct"],
            "mean_width_m": summary_payload["task5a_benchmark"]["primary_metrics"]["mean_width_m"],
            "winkler_80_m": summary_payload["task5a_benchmark"]["primary_metrics"]["winkler_80_m"],
            "crossing_rate_pct": summary_payload["task5a_benchmark"]["primary_metrics"]["crossing_rate_pct"],
        },
        "wave2_oot_metrics": summary_payload["task5a_benchmark"]["wave2_oot_all_metrics"],
        "api_usage": {
            "class": "src.task5.predictor_api.SalaryIntervalPredictor",
            "methods": ["predict_from_structured", "predict_from_raw_jd"],
            "mean_latency_ms": api_bench["mean_latency_ms"],
            "stateless": True,
        },
        "limitations": [
            "Salary listings over-represent ITviec (64.6%) and disclosed ranges vs negotiable postings.",
            "Errors widen above 70-80M VND/month where equity/bonus/foreign currency variance increases.",
            "Skill importance reflects controlled associations in disclosed JDs, not causal wage effects.",
        ],
    }
    (PATHS.models_dir / "model_card.json").write_text(
        json.dumps(model_card, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("[6/6] Exporting consolidated bang_task5.xlsx...", flush=True)
    summary_flat = [
        {"metric": "df_demand_valid_it", "value": len(df_demand)},
        {"metric": "df_salary_main", "value": len(df_salary)},
        {"metric": "primary_5a_model", "value": p_name},
        {"metric": "primary_5a_mae_m", "value": summary_payload["task5a_benchmark"]["primary_metrics"]["mae_m"]},
        {"metric": "baseline_5a_mae_m", "value": summary_payload["task5a_benchmark"]["baseline_metrics"]["mae_m"]},
        {"metric": "primary_5a_r2_log", "value": summary_payload["task5a_benchmark"]["primary_metrics"]["r2_log"]},
        {"metric": "primary_5a_coverage_80_pct", "value": summary_payload["task5a_benchmark"]["primary_metrics"]["coverage_80_pct"]},
        {"metric": "wave2_oot_mae_m", "value": summary_payload["task5a_benchmark"]["wave2_oot_all_metrics"]["mae_m"]},
        {"metric": "api_mean_latency_ms", "value": api_bench["mean_latency_ms"]},
        {"metric": "demand_5b_firm_signals_fdr05", "value": summary_payload["task5b_demand"]["n_firm_signals_bh_005"]},
        {"metric": "demand_5b_oot_best_model", "value": forecast_res["best_model_total_oot"]},
        {"metric": "demand_5b_oot_smape_pct", "value": round(float(fc_w2_best["smape_pct"]), 2)},
    ]
    _write_excel_workbook(all_tables, summary_flat, PATHS.out_dir / "bang_task5.xlsx")

    print(f"DONE in {summary_payload['runtime_seconds']:.1f}s -> {PATHS.out_dir}", flush=True)
    return summary_payload


if __name__ == "__main__":
    main()
