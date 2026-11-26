"""Configuration constants, paths, schemas, and visual theme for Task 5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Task5Paths:
    root: Path = ROOT
    raw_group: Path = ROOT / "data" / "raw_group"
    wave1_xlsx: Path = ROOT / "data" / "raw_group" / "task2_cleaned" / "combine_clean_skill_level_chot.xlsx"
    wave1_supp_csv: Path = ROOT / "data" / "raw_group" / "task2_cleaned" / "du_lieu_bo_sung.csv"
    skills_csv: Path = ROOT / "data" / "raw_group" / "task4b_cross_analysis" / "skills_rerun_job_skills.csv"
    skill_dict_csv: Path = ROOT / "data" / "raw_group" / "task4b_cross_analysis" / "skills_rerun_skill_dict.csv"
    skill_json: Path = ROOT / "data" / "raw_group" / "task3_skills" / "skills_dict.json"
    extract_skills_py: Path = ROOT / "data" / "raw_group" / "task3_skills" / "extract_skills.py"
    company_type_rules_py: Path = ROOT / "data" / "raw_group" / "task4a_eda_company" / "company_type_rules.py"
    company_type_final: Path = ROOT / "data" / "raw_group" / "task4a_eda_company" / "4_company_type_chot.csv"
    company_type_suggest: Path = ROOT / "data" / "raw_group" / "task4a_eda_company" / "3_nhan_goi_y_cong_ty.csv"
    task4a_summary: Path = ROOT / "data" / "raw_group" / "task4a_eda_company" / "summary.json"
    task4b_summary: Path = ROOT / "data" / "raw_group" / "task4b_cross_analysis" / "summary.json"
    wave2_itviec: Path = ROOT / "data" / "raw_group" / "wave2_raw_masters" / "itviec_master_dot2.csv"
    wave2_vnw: Path = ROOT / "data" / "raw_group" / "wave2_raw_masters" / "vietnamworks_jobsmaster_dot2.csv"
    itviec_pdf_1: Path = ROOT / "data" / "raw_group" / "external_benchmarks" / "itviec_salary_report_1.pdf"
    itviec_pdf_2: Path = ROOT / "data" / "raw_group" / "external_benchmarks" / "itviec_salary_report_2.pdf"

    out_dir: Path = ROOT / "outputs" / "task5"
    tables_dir: Path = ROOT / "outputs" / "task5" / "tables"
    figures_dir: Path = ROOT / "outputs" / "task5" / "figures"
    models_dir: Path = ROOT / "outputs" / "task5" / "models"
    notebooks_dir: Path = ROOT / "notebooks"
    tests_dir: Path = ROOT / "tests"


PATHS = Task5Paths()

SEED = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
N_BOOTSTRAP = 1000
QUANTILES = (0.10, 0.50, 0.90)
ALPHA_INTERVAL = 0.20  # 80% nominal prediction interval [P10, P90]
USD_TO_MVND = 0.025  # 1 USD = 25,000 VND = 0.025 million VND

# Salary filtering thresholds synchronized with Task 4a
SAL_MIN_M = 3.0
SAL_MAX_M = 300.0
INTERN_MAX_M = 15.0
FRESHER_MAX_M = 30.0
SENIOR_MIN_M = 10.0

# Time-window boundaries for Task 5b
WAVE1_CORE_START = "2026-09-07"
WAVE1_CORE_END = "2026-10-25"
WAVE1_CORE6_START = "2026-09-14"
WAVE12_PANEL_START = "2026-09-07"
WAVE12_PANEL_END = "2026-11-15"

# Columns that MUST NEVER enter feature matrix X (target leakage or post-posting future info)
FORBIDDEN_LEAKAGE_COLS = frozenset({
    "salary_min_m",
    "salary_max_m",
    "salary_mid_m",
    "salary_mid_raw_m",
    "salary_min",
    "salary_max",
    "salary_min_mvnd_month",
    "salary_max_mvnd_month",
    "salary_text",
    "salary_type",
    "salary_can_xem",
    "salary_from_text",
    "salary_period_goc",
    "has_salary_info",
    "luong_bat_thuong",
    "ly_do_luong_bat_thuong",
    "is_change_salary",
    "views",
    "views_per_day",
    "days_seen",
    "gone_on",
    "status",
    "end_reason",
    "expired_date",
    "last_seen",
    "first_seen",
})

# Visual theme synchronized with Task 4a
PALETTE = {
    "BLUE": "#2a78d6",
    "ORANGE": "#eb6834",
    "INK": "#0b0b0b",
    "INK2": "#52514e",
    "GRID": "#e6e5e1",
    "GREEN": "#1f8f5f",
    "MUTED": "#9a9893",
    "BG_LIGHT": "#f7f6f2",
}
SEQ_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

LEVEL_ORDER = ["intern", "fresher", "junior", "middle", "senior", "lead", "manager", "director", "unknown"]
LEVEL_RANK = {
    "intern": 0,
    "fresher": 1,
    "junior": 2,
    "middle": 3,
    "senior": 4,
    "lead": 5,
    "manager": 6,
    "director": 7,
    "unknown": -1,
}
CITY_MAIN = ["Hà Nội", "Hồ Chí Minh", "Đà Nẵng"]
CITY3_ORDER = ["Hồ Chí Minh", "Hà Nội", "Đà Nẵng", "Tỉnh khác / nhiều tỉnh"]

ROLE_VN = {
    "backend": "Backend",
    "frontend": "Frontend",
    "fullstack": "Fullstack",
    "mobile": "Mobile",
    "embedded": "Embedded",
    "devops_cloud": "DevOps/Cloud",
    "data_engineer": "Data Engineer",
    "data_analyst_bi": "Data Analyst/BI",
    "data_scientist_ai": "Data Scientist/AI",
    "qa_tester": "QA/Tester",
    "business_analyst": "Business Analyst",
    "pm_po": "PM/PO",
    "security": "Security",
    "system_network": "System/Network",
    "erp": "ERP",
    "game": "Game",
    "other": "Khác (other)",
}

LEVEL_VN = {
    "intern": "Intern",
    "fresher": "Fresher",
    "junior": "Junior",
    "middle": "Middle",
    "senior": "Senior",
    "lead": "Lead",
    "manager": "Manager",
    "director": "Director",
    "unknown": "Chưa rõ",
}

SITE_VN = {
    "itviec": "ITviec",
    "vietnamworks": "VietnamWorks",
    "careerviet": "CareerViet",
    "topdev": "TopDev",
    "market_blend": "Thị trường chung",
}

COMPANY_TYPE_VN = {
    "outsourcing": "Outsourcing",
    "product": "Product",
    "startup": "Startup",
    "bank_fintech": "Ngân hàng/Tài chính",
    "non_it": "Ngoài IT",
    "headhunt": "Headhunt",
    "unknown": "Chưa xác định",
}

COALESCE_COLS_SUPP = [
    "posted_date",
    "posted_first",
    "first_seen",
    "last_seen",
    "city_group",
    "work_mode_clean",
]
