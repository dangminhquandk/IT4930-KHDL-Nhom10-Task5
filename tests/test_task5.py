"""Automated unit & integration test suite for Task 5 (5a Salary Modeling, Task 6b API, 5b Demand)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import nbformat
import numpy as np
import openpyxl
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.task5.config import FORBIDDEN_LEAKAGE_COLS, PATHS, SEED
from src.task5.data_loader import (
    canonical_company_key,
    load_itviec_pdf_benchmarks,
    load_wave1_datasets,
    load_wave2_and_panel,
    parse_itviec_wave2_salary,
)
from src.task5.features import SalaryFeaturePipeline, TITLE_SAFE_PATTERNS
from src.task5.predictor_api import SalaryIntervalPredictor
from src.task5.salary_models import enforce_monotonic_quantiles


@pytest.fixture(scope="module")
def wave1_data():
    return load_wave1_datasets()


@pytest.fixture(scope="module")
def wave2_data(wave1_data):
    return load_wave2_and_panel(wave1_data)


@pytest.fixture(scope="module")
def summary_json():
    return json.loads((PATHS.out_dir / "summary_task5.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictor():
    return SalaryIntervalPredictor(bundle_path=PATHS.models_dir / "salary_model_bundle.joblib")


def test_01_wave1_demand_exact_counts(wave1_data):
    d = wave1_data["df_demand"]
    assert len(d) == 2686
    assert int(d["effective_posted_date"].isna().sum()) == 0
    assert d["site"].value_counts().to_dict() == {
        "vietnamworks": 949,
        "itviec": 897,
        "careerviet": 703,
        "topdev": 137,
    }


def test_02_patch1_du_lieu_bo_sung_coalesce(wave1_data):
    c = wave1_data["coalesced_counts"].iloc[0].to_dict()
    for col in ("posted_date", "posted_first", "first_seen", "last_seen", "city_group", "work_mode_clean"):
        assert c[col] == 236


def test_03_wave1_salary_matches_task4a(wave1_data):
    s = wave1_data["df_salary"]
    assert len(s) == 1198
    assert abs(float(s["salary_mid_m"].median()) - 35.0) < 1e-6
    assert abs(float(s["salary_mid_m"].quantile(0.25)) - 25.0) < 1e-6
    assert s["site"].value_counts().to_dict() == {
        "itviec": 774,
        "careerviet": 225,
        "vietnamworks": 180,
        "topdev": 19,
    }


def test_04_patch2_mbbank_entity_resolution(wave1_data):
    d = wave1_data["df_demand"]
    mb = d[d["company_id"].isin([247, 628, 675, 854])]["company_group_key"].unique().tolist()
    assert mb == ["mbbank"]
    assert canonical_company_key("Công ty ẩn danh", site="careerviet", company_id=99) == "anon_careerviet_99"
    assert canonical_company_key("Công ty TNHH FPT Software", site="itviec") == "fpt"


def test_05_wave2_itviec_currency_bugfix():
    # Buggy CSV rows labeled currency='USD' even though salary_text is VND millions
    assert parse_itviec_wave2_salary(30, 45, "USD", "30 - 45m", "True") == ("range", 30.0, 45.0)
    assert parse_itviec_wave2_salary(18, 20, "USD", "18-20 tr vnđ/tháng", "True") == ("range", 18.0, 20.0)
    # True USD rows
    assert parse_itviec_wave2_salary(100, 110, "USD", "100 - 110 USD", "True") == ("range", 2.5, 2.75)
    # Hidden/non-salary text must be dropped (Schema Error #4)
    assert parse_itviec_wave2_salary(100, 200, "USD", "Wedding allowance: $100", "False")[0] == "missing"


def test_06_wave2_oot_and_panel_loaded(wave2_data):
    assert len(wave2_data["df_wave2_oot_salary"]) >= 120
    assert int(wave2_data["df_wave2_oot_salary"]["unseen_company"].sum()) >= 50
    assert len(wave2_data["df_wave12_panel"]) >= 2600


def test_07_itviec_pdf_benchmarks():
    pdf = load_itviec_pdf_benchmarks()
    assert pdf["summary"]["pdf_2024_2025_pages"] == 168
    assert pdf["summary"]["pdf_2025_2026_pages"] == 107
    assert len(pdf["role_benchmarks"]) >= 18


def test_08_zero_company_leakage_across_5_outer_folds(wave1_data):
    from sklearn.model_selection import GroupKFold

    s = wave1_data["df_salary"]
    groups = s["company_group_key"].to_numpy()
    y = np.log(s["salary_mid_m"].to_numpy())
    for tr, va in GroupKFold(n_splits=5).split(s, y, groups=groups):
        assert len(set(groups[tr]) & set(groups[va])) == 0


def test_09_feature_pipeline_no_forbidden_or_numeric_leaks(wave1_data):
    s = wave1_data["df_salary"]
    y = np.log(s["salary_mid_m"].to_numpy())
    g = s["company_group_key"].to_numpy()
    pipe = SalaryFeaturePipeline(random_state=SEED)
    X = pipe.fit_transform(s, y, g)
    assert X.shape[0] == len(s)
    assert not np.isnan(X).any()
    assert set(pipe.feature_names_).isdisjoint(FORBIDDEN_LEAKAGE_COLS)
    # Block D title patterns must never contain numeric digits
    for nm, rx in TITLE_SAFE_PATTERNS:
        assert not rx.search("20 triệu 3000 usd")


def test_10_feature_pipeline_svd_and_unseen_handling(wave1_data, wave2_data):
    s = wave1_data["df_salary"]
    pipe = SalaryFeaturePipeline(svd_components=12, random_state=SEED)
    pipe.fit(s, np.log(s["salary_mid_m"].to_numpy()), s["company_group_key"].to_numpy())
    assert sum(1 for f in pipe.feature_names_ if f.startswith("skill_svd_")) == 12
    Xw2 = pipe.transform(wave2_data["df_wave2_oot_salary"])
    assert not np.isnan(Xw2).any()


def test_11_monotonic_quantiles_invariant():
    raw = np.array([[50.0, 20.0, 30.0], [1.0, 5.0, 500.0], [35.0, 35.0, 34.9]])
    fixed = enforce_monotonic_quantiles(raw)
    assert np.all(fixed[:, 0] <= fixed[:, 1])
    assert np.all(fixed[:, 1] <= fixed[:, 2])
    assert np.all((fixed >= 3.0) & (fixed <= 300.0))


def test_12_primary_beats_baseline_stat_significantly(summary_json):
    bm = summary_json["task5a_benchmark"]
    p = bm["primary_metrics"]
    b = bm["baseline_metrics"]
    assert p["mae_m"] < b["mae_m"]
    assert p["mean_pinball_m"] < b["mean_pinball_m"]
    assert p["winkler_80_m"] < b["winkler_80_m"]
    assert p["delta_mae_m_ci_high"] < 0.0
    assert p["delta_winkler_m_ci_high"] < 0.0
    assert p["delta_mae_m_p_value"] < 0.05
    assert p["delta_winkler_m_p_value"] < 0.05


def test_13_primary_r2_log_exceeds_042(summary_json):
    bm = summary_json["task5a_benchmark"]
    assert bm["primary_metrics"]["r2_log"] > 0.42
    assert bm["no_intern_r2_log_vs_task4b_0363"] > 0.40


def test_14_cqr_coverage_width_and_zero_crossing(summary_json):
    bm = summary_json["task5a_benchmark"]
    p = bm["primary_metrics"]
    b = bm["baseline_metrics"]
    assert 76.0 <= p["coverage_80_pct"] <= 84.0
    assert p["mean_width_m"] <= b["mean_width_m"]
    assert p["crossing_rate_pct"] == 0.0


def test_15_censored_boundary_consistency():
    rob = pd.read_csv(PATHS.tables_dir / "5a_4_robustness_and_oot_wave2.csv").set_index("test_suite")
    up = rob.loc["4a_Censored_UpTo_Consistency"]
    fr = rob.loc["4b_Censored_From_Consistency"]
    assert up["crossing_rate_pct"] == 0.0
    assert up["coverage_80_pct"] >= 80.0
    assert fr["coverage_80_pct"] >= 80.0


def test_16_wave2_oot_generalization(summary_json):
    w2 = summary_json["task5a_benchmark"]["wave2_oot_all_metrics"]
    assert w2["mae_m"] < w2["baseline_mae_m"]
    assert w2["crossing_rate_pct"] == 0.0
    assert 72.0 <= w2["coverage_80_pct"] <= 88.0


def test_17_oof_public_csv_no_pii_or_raw_jd():
    oof = pd.read_csv(PATHS.tables_dir / "5a_7_oof_predictions_public.csv")
    assert len(oof) == 1198
    forbidden_pub = {"description", "requirement", "title", "company", "url", "benefits"}
    assert set(oof.columns).isdisjoint(forbidden_pub)
    assert np.all(oof["pred_p10_m"] <= oof["pred_p50_m"])
    assert np.all(oof["pred_p50_m"] <= oof["pred_p90_m"])


def test_18_predictor_structured_mode(predictor):
    res = predictor.predict_from_structured(
        role_group="backend",
        level_norm="senior",
        exp_min_years=5,
        city="Hồ Chí Minh",
        skills=["Java", "Spring Boot", "AWS", "Docker"],
        company_type="product",
    )
    assert 3.0 <= res["p10_m"] <= res["p50_m"] <= res["p90_m"] <= 300.0
    assert res["currency"] == "triệu VND/tháng"
    assert len(res["extracted_skills"]) >= 3


def test_19_predictor_raw_jd_mode(predictor):
    jd = "Tuyển Senior Data Engineer (Python, Spark, Airflow, AWS). Yêu cầu tối thiểu 4 năm kinh nghiệm tại Hà Nội."
    res = predictor.predict_from_raw_jd(jd_text=jd, title="Senior Data Engineer")
    assert res["inferred_inputs"]["role_group"] == "data_engineer"
    assert res["inferred_inputs"]["level_norm"] == "senior"
    assert res["inferred_inputs"]["city3"] == "Hà Nội"
    assert "python" in res["extracted_skills"]
    assert 3.0 <= res["p10_m"] <= res["p50_m"] <= res["p90_m"] <= 300.0


def test_20_predictor_market_blend_vs_site(predictor):
    r_blend = predictor.predict_from_structured("backend", "middle", 3, "Hà Nội", ["Java", "SQL"], site="market_blend")
    r_itv = predictor.predict_from_structured("backend", "middle", 3, "Hà Nội", ["Java", "SQL"], site="itviec")
    r_cv = predictor.predict_from_structured("backend", "middle", 3, "Hà Nội", ["Java", "SQL"], site="careerviet")
    assert r_itv["p50_m"] >= r_cv["p50_m"]
    assert r_cv["p50_m"] <= r_blend["p50_m"] <= r_itv["p50_m"]


def test_21_predictor_stateless_no_disk_writes(predictor):
    before = {p: p.stat().st_mtime for p in PATHS.out_dir.rglob("*")}
    _ = predictor.predict_from_raw_jd("Senior AI Engineer PyTorch LLM remote secret token 12345")
    after = {p: p.stat().st_mtime for p in PATHS.out_dir.rglob("*")}
    assert before == after


def test_22_predictor_latency_sla_under_50ms(predictor):
    lats = []
    for _ in range(20):
        out = predictor.predict_from_raw_jd(
            "Middle DevOps Engineer Kubernetes Docker Terraform AWS 3+ years experience in Ho Chi Minh City",
            title="Middle DevOps Engineer",
        )
        lats.append(out["latency_ms"])
    assert float(np.mean(lats)) < 50.0


def test_23_demand_cube_privacy_masking_lt5():
    cube = pd.read_csv(PATHS.tables_dir / "5b_1_demand_cube_role_level_city.csv")
    assert "n_jobs" not in cube.columns and "_n_raw" not in cube.columns
    sup = cube[cube["suppress_lt5"] == True]  # noqa: E712
    assert len(sup) > 0
    assert (sup["n_jobs_display"] == "<5").all()
    assert sup["n_jobs_public"].isna().all()


def test_24_demand_ts_diagnostics_and_censoring(summary_json):
    tsd = summary_json["task5b_demand"]["ts_diagnostics"]
    assert tsd["n_left_censored_pre_0907"] == 165
    assert tsd["n_core_7w"] == 2467
    assert tsd["n_right_censored_post_1025"] == 54
    assert tsd["daily_lag7_r"] > 0.6


def test_25_hot_cold_fdr_and_overdispersion():
    sig = pd.read_csv(PATHS.tables_dir / "5b_3_hot_cold_signals_weekly.csv")
    fam = sig[sig["in_fdr_family"] == True]  # noqa: E712
    assert len(fam) >= 10
    assert (fam["q_bh_glm"] >= fam["p_glm_effective"] - 1e-4).all()
    assert (fam["glm_variant"].isin(["Poisson_Offset", "QuasiPoisson_Offset"])).all()
    assert set(sig["verdict"]).issubset({
        "Tín hiệu nóng vững",
        "Tín hiệu nguội vững",
        "Tín hiệu thăm dò (yếu)",
        "Ổn định / Chưa đủ bằng chứng",
    })


def test_26_wave12_10w_panel_and_backtest():
    s10 = pd.read_csv(PATHS.tables_dir / "5b_4_wave12_10week_sensitivity.csv")
    bt = pd.read_csv(PATHS.tables_dir / "5b_5_forecast_1week_backtest.csv")
    nxt = pd.read_csv(PATHS.tables_dir / "5b_6_forecast_next_week.csv")
    assert len(s10) >= 10
    assert set(bt["backtest_regime"]) == {"Wave1_Rolling_CV", "Wave2_Nov_OOT_Backtest"}
    assert len(bt[bt["model"] == "SES"]) >= 4
    assert np.all(nxt["pi95_low"] <= nxt["pi80_low"])
    assert np.all(nxt["pi80_low"] <= nxt["forecast_point_jobs"])
    assert np.all(nxt["forecast_point_jobs"] <= nxt["pi80_high"])
    assert np.all(nxt["pi80_high"] <= nxt["pi95_high"])


def test_27_all_14_csv_tables_present_and_nonempty():
    expected = [
        "5a_1_model_comparison_cv.csv",
        "5a_2_ablation_feature_blocks.csv",
        "5a_3_subgroup_error_audit.csv",
        "5a_4_robustness_and_oot_wave2.csv",
        "5a_5_learning_curve.csv",
        "5a_6_feature_importance_and_linear_coefs.csv",
        "5a_7_oof_predictions_public.csv",
        "5a_8_case_studies_explainability.csv",
        "5b_1_demand_cube_role_level_city.csv",
        "5b_2_daily_and_weekly_series.csv",
        "5b_3_hot_cold_signals_weekly.csv",
        "5b_4_wave12_10week_sensitivity.csv",
        "5b_5_forecast_1week_backtest.csv",
        "5b_6_forecast_next_week.csv",
    ]
    for fn in expected:
        p = PATHS.tables_dir / fn
        assert p.exists(), f"Missing table {fn}"
        assert len(pd.read_csv(p)) > 0


def test_28_excel_workbook_and_summary_json(summary_json):
    wb_path = PATHS.out_dir / "bang_task5.xlsx"
    assert wb_path.exists()
    wb = openpyxl.load_workbook(wb_path, read_only=True)
    assert "00_tong_quan" in wb.sheetnames
    assert len(wb.sheetnames) == 15
    assert summary_json["data_integrity"]["n_salary_main"] == 1198


def test_29_all_12_figures_exist_and_nonempty():
    pngs = list(PATHS.figures_dir.glob("*.png"))
    assert len(pngs) == 12
    for p in pngs:
        assert p.stat().st_size > 20_000


def test_30_notebooks_executed_and_readme_present():
    assert (PATHS.out_dir / "README_task5.md").exists()
    for nb_name in ("task5a_salary_modeling.ipynb", "task5b_demand_forecasting.ipynb"):
        nb_path = PATHS.notebooks_dir / nb_name
        assert nb_path.exists()
        nb = nbformat.read(nb_path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 4
        for cell in code_cells:
            assert cell.execution_count is not None
            for out in cell.outputs:
                assert out.output_type != "error"


def test_31_parse_exp_years_from_text_vietnamese_and_edge_cases():
    from src.task5.data_loader import parse_exp_years_from_text

    assert parse_exp_years_from_text("yêu cầu 3 đến 5 năm kinh nghiệm") == (3.0, 5.0)
    assert parse_exp_years_from_text("từ 3 đến 5 năm kinh nghiệm") == (3.0, 5.0)
    assert parse_exp_years_from_text("03 đến 05 năm kinh nghiệm") == (3.0, 5.0)
    assert parse_exp_years_from_text("3 tới 5 năm kinh nghiệm") == (3.0, 5.0)
    for sample in ("3 - 5 năm", "3-5 years", "3–5 yrs", "3~5 năm", "3 to 5 years"):
        assert parse_exp_years_from_text(sample) == (3.0, 5.0)
    assert parse_exp_years_from_text("kinh nghiệm 2.5 - 4 năm") == (2.5, 4.0)
    assert parse_exp_years_from_text("2,5 đến 4 năm kinh nghiệm") == (2.5, 4.0)

    e_min2, e_max2 = parse_exp_years_from_text("tối thiểu 2 năm")
    assert e_min2 == 2.0 and np.isnan(e_max2)
    for txt in ("ít nhất 3 năm kinh nghiệm", "trên 3 năm kinh nghiệm", "3+ năm kinh nghiệm"):
        lo, hi = parse_exp_years_from_text(txt)
        assert lo == 3.0 and np.isnan(hi)

    assert parse_exp_years_from_text("dưới 2 năm kinh nghiệm") == (0.0, 2.0)
    assert parse_exp_years_from_text("tối đa 3 năm kinh nghiệm") == (0.0, 3.0)

    lo0, hi0 = parse_exp_years_from_text("không yêu cầu kinh nghiệm")
    assert lo0 == 0.0 and np.isnan(hi0)

    # Ensure single character from old character class no longer matches as range connector
    assert parse_exp_years_from_text("3 t 5 năm kinh nghiệm") != (3.0, 5.0)

    for empty in ("", None, np.nan):
        lo_n, hi_n = parse_exp_years_from_text(empty)
        assert np.isnan(lo_n) and np.isnan(hi_n)


def test_32_predictor_raw_jd_vietnamese_exp_range():
    from src.task5.predictor_api import SalaryIntervalPredictor

    predictor = SalaryIntervalPredictor()
    res = predictor.predict_from_raw_jd(
        "Yêu cầu 3 đến 5 năm kinh nghiệm Python, PostgreSQL, Docker tại Hà Nội",
        title="Backend Developer",
    )
    assert res["inferred_inputs"]["exp_min_years"] == 3.0
    assert res["inferred_inputs"]["level_norm"] == "middle"
    assert res["p10_m"] <= res["p50_m"] <= res["p90_m"]


def test_33_pure_203_skill_dictionary_no_233_features(wave1_data):
    from src.task5.predictor_api import SalaryIntervalPredictor

    forbidden_cols = {"n_skills_advanced", "total_match_weight"}
    assert forbidden_cols.isdisjoint(set(wave1_data["df_demand"].columns))
    assert forbidden_cols.isdisjoint(set(wave1_data["df_salary"].columns))

    forbidden_feats = {"n_skills_advanced", "total_match_weight", "skills_advanced"}
    imp = pd.read_csv(PATHS.tables_dir / "5a_6_feature_importance_and_linear_coefs.csv")
    assert forbidden_feats.isdisjoint(set(imp["feature"].astype(str)))

    valid_203 = set(pd.read_csv(PATHS.skill_dict_csv)["skill_id"].astype(str))
    assert len(valid_203) == 203
    binary_skill_feats = [
        f[len("skill_"):]
        for f in imp["feature"].astype(str)
        if f.startswith("skill_") and not f.startswith("skill_svd_")
    ]
    assert len(binary_skill_feats) > 0
    assert set(binary_skill_feats).issubset(valid_203)

    predictor = SalaryIntervalPredictor()
    assert forbidden_feats.isdisjoint(set(predictor.pipeline.feature_names_))
    assert len(predictor.pipeline.feature_names_) == len(imp)
