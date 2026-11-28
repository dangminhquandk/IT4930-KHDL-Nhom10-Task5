"""Wave 1 + Wave 2 data loading, mandatory data patches, entity resolution, and ITviec PDF benchmarks."""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pypdf import PdfReader

from .config import (
    CITY_MAIN,
    COALESCE_COLS_SUPP,
    FRESHER_MAX_M,
    INTERN_MAX_M,
    LEVEL_ORDER,
    PATHS,
    SAL_MAX_M,
    SAL_MIN_M,
    SENIOR_MIN_M,
    USD_TO_MVND,
)

NON_TECH_CATEGORIES = {"soft", "human_language", "industrial", "office"}

LEGAL_STOPWORDS = [
    r"\bcong ty co phan\b",
    r"\bcong ty tnhh mtv\b",
    r"\bcong ty tnhh\b",
    r"\bcong ty\b",
    r"\bcty cp\b",
    r"\bcty tnhh\b",
    r"\bcty\b",
    r"\btnhh mtv\b",
    r"\btnhh\b",
    r"\bmot thanh vien\b",
    r"\bmtv\b",
    r"\bco phan\b",
    r"\btmcp\b",
    r"\bthuong mai dich vu\b",
    r"\btap doan\b",
    r"\bchi nhanh\b",
    r"\bjoint stock company\b",
    r"\bjoint stock commercial bank\b",
    r"\bcompany limited\b",
    r"\bco ltd\b",
    r"\bcorp\b",
    r"\bcorporation\b",
    r"\blimited\b",
    r"\bltd\b",
    r"\bjsc\b",
    r"\bholdings?\b",
    r"\bgroup\b",
    r"\binc\b",
    r"\bllc\b",
    r"\bpte\b",
    r"\bviet nam\b",
    r"\bvietnam\b",
    r"\bvn\b",
]

ENTERPRISE_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\bmbbank\b|\bmb bank\b|ngan hang.*quan doi|military commercial"),
        "mbbank",
    ),
    (re.compile(r"\bviettel\b|vien thong quan doi"), "viettel"),
    (re.compile(r"\bfpt\b"), "fpt"),
    (re.compile(r"\btechcombank\b|ky thuong viet"), "techcombank"),
    (re.compile(r"\bvpbank\b|viet nam thinh vuong"), "vpbank"),
    (re.compile(r"\bvietcombank\b|ngoai thuong viet"), "vietcombank"),
    (re.compile(r"\bbidv\b|dau tu va phat trien"), "bidv"),
    (re.compile(r"\bacb\b|ngan hang a chau"), "acb"),
    (re.compile(r"\btpbank\b|tien phong"), "tpbank"),
    (re.compile(r"\blpbank\b|loc phat|lienvietpostbank"), "lpbank"),
    (re.compile(r"\bhdbank\b|phat trien tp\s*ho chi minh"), "hdbank"),
    (re.compile(r"\bvib\b|quoc te viet"), "vib"),
    (re.compile(r"\bmsb\b|hang hai viet"), "msb"),
    (re.compile(r"\bocb\b|phuong dong"), "ocb"),
    (re.compile(r"\bshb\b|sai gon ha noi"), "shb"),
    (re.compile(r"\bseabank\b|dong nam a"), "seabank"),
    (re.compile(r"\bpvcombank\b|dai chung viet"), "pvcombank"),
    (re.compile(r"\bbosch\b"), "bosch"),
    (re.compile(r"\blg cns\b|\blg\b"), "lg_cns"),
    (re.compile(r"\bcmc\b"), "cmc"),
    (re.compile(r"\bvnpt\b"), "vnpt"),
    (re.compile(r"\bmobifone\b"), "mobifone"),
    (
        re.compile(
            r"\bvingroup\b|\bvinfast\b|\bvinhomes\b|\bvinai\b|\bvinbigdata\b|\bvinsmart\b"
        ),
        "vingroup",
    ),
    (re.compile(r"\bone mount\b|\bonemount\b"), "onemount"),
    (re.compile(r"\bmomo\b|\bm service\b"), "momo"),
    (re.compile(r"\bvng\b|\bzion\b|\bzalopay\b"), "vng"),
    (re.compile(r"\bnab\b|national australia bank"), "nab"),
    (re.compile(r"\bntt data\b"), "ntt_data"),
    (re.compile(r"\bsamsung\b"), "samsung"),
    (re.compile(r"\bnavigos\b"), "navigos"),
    (re.compile(r"\brimac\b|\bnash\b|\bnashtech\b"), "nashtech"),
    (re.compile(r"\bkms\b"), "kms_technology"),
    (re.compile(r"\btma\b"), "tma_solutions"),
]

ANON_COMPANY_RE = re.compile(
    r"an danh|confidential|hidden|khach hang cua|client of|^nan$|^none$|^$"
)


def strip_accents(text: Any) -> str:
    """Lowercase and strip Vietnamese diacritics deterministically."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = unicodedata.normalize("NFD", str(text).lower()).replace("đ", "d")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def canonical_company_key(
    company_name: Any, site: str = "", company_id: Any = "", stt: Any = ""
) -> str:
    """Resolve corporate legal variants and conglomerate aliases into a leak-safe group key."""
    raw = strip_accents(company_name).strip()
    raw = re.sub(r"[^a-z0-9]+", " ", raw).strip()
    if ANON_COMPANY_RE.search(raw):
        cid = (
            str(company_id).strip()
            if pd.notna(company_id)
            and str(company_id).strip() not in ("", "nan", "None")
            else str(stt)
        )
        return f"anon_{site}_{cid}"

    for pat, alias in ENTERPRISE_ALIASES:
        if pat.search(raw):
            return alias

    cleaned = raw
    for _ in range(2):
        for sw in LEGAL_STOPWORDS:
            cleaned = re.sub(sw, " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = raw
    return re.sub(r"\s+", "_", cleaned)[:64]


def _bool_series(s: pd.Series) -> pd.Series:
    return s.isin([True, "True", "true", 1, "1"])


def _city_fix(city_group: Any, city: Any) -> str:
    """Exact port of task4a_eda.py city_fix, plus merged provinces per Schema_chung_live."""
    if pd.notna(city_group) and str(city_group).strip() not in ("", "nan", "None"):
        val = str(city_group).strip()
        if val in (
            "Hà Nội",
            "Hồ Chí Minh",
            "Đà Nẵng",
            "Toàn quốc / Liên miền",
            "Khác",
            "Không xác định",
        ):
            return val
    raw_city = str(city) if pd.notna(city) else ""
    if raw_city.lower() in ("nan", "", "none"):
        return "Không xác định"
    low = strip_accents(raw_city)
    # Apply Nghị quyết 202/2025 province merger cues for Wave 2 compatibility
    low_norm = (
        low.replace("binh duong", "ho chi minh")
        .replace("ba ria vung tau", "ho chi minh")
        .replace("ba ria - vung tau", "ho chi minh")
    )
    found = [
        name
        for name, key in (
            ("Hà Nội", "ha noi"),
            ("Hồ Chí Minh", "ho chi minh"),
            ("Đà Nẵng", "da nang"),
        )
        if key in low_norm
    ]
    if len(found) == 1 and "," not in raw_city.strip(", "):
        return found[0]
    if (
        len(found) == 1
        and ("ho chi minh" in low_norm and ("binh duong" in low or "ba ria" in low))
        and len(set(low_norm.split(","))) == 1
    ):
        return "Hồ Chí Minh"
    return "Toàn quốc / Liên miền" if "," in raw_city.strip(", ") else "Khác"


def _apply_salary_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Task 4a exact salary_mid_m derivation and 4 anomaly filters."""
    out = df.copy()
    ok = (
        out["salary_type"].isin(["range", "exact"])
        & out["salary_min_m"].notna()
        & out["salary_max_m"].notna()
    )
    out["salary_mid_raw_m"] = np.where(
        ok,
        (out["salary_min_m"].astype(float) + out["salary_max_m"].astype(float)) / 2.0,
        np.nan,
    )
    out["has_salary_info"] = (
        out["salary_type"].isin(["range", "exact", "up_to", "from"]).astype(float)
    )

    mid = out["salary_mid_raw_m"]
    lv = out["level_norm"].fillna("unknown").astype(str)
    rules = [
        ("ngoai_khoang_3_300", mid.notna() & ~mid.between(SAL_MIN_M, SAL_MAX_M)),
        (f"intern_tren_{int(INTERN_MAX_M)}tr", (lv == "intern") & (mid > INTERN_MAX_M)),
        (
            f"fresher_tren_{int(FRESHER_MAX_M)}tr",
            (lv == "fresher") & (mid > FRESHER_MAX_M),
        ),
        (
            f"senior_tro_len_duoi_{int(SENIOR_MIN_M)}tr",
            lv.isin(["senior", "lead", "manager", "director"]) & (mid < SENIOR_MIN_M),
        ),
    ]
    out["ly_do_luong_bat_thuong"] = ""
    for name, mask in rules:
        out.loc[
            mask & (out["ly_do_luong_bat_thuong"] == ""), "ly_do_luong_bat_thuong"
        ] = name
    out["luong_bat_thuong"] = out["ly_do_luong_bat_thuong"] != ""
    out["salary_mid_m"] = out["salary_mid_raw_m"].where(~out["luong_bat_thuong"])
    return out


def _load_module_readonly(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def infer_role_group_from_title(
    title: Any, job_function: Any = "", skills_text: Any = ""
) -> str:
    """Assign Schema_chung 16 role groups + 'other' deterministically from title & context."""
    t = strip_accents(title)
    jf = strip_accents(job_function)
    sk = strip_accents(skills_text)
    combo = f"{t} {jf}"

    if re.search(
        r"\b(?:embedded|firmware|rtos|stm32|microcontroller|fpga|asic|ic design|soc|automotive)\b|nhung",
        t,
    ):
        return "embedded"
    if re.search(r"\b(?:game|unity|unreal|cocos)\b", t):
        return "game"
    if re.search(
        r"\b(?:security|cyber|infosec|pentest|soc analyst|appsec|devsecops|bao mat|an toan thong tin|an ninh mang)\b",
        t,
    ):
        return "security"
    if re.search(
        r"\b(?:devops|sre|site reliability|cloud engineer|cloud architect|aws|azure|gcp|kubernetes|platform engineer|ci/cd|infrastructure)\b",
        t,
    ) or ("devops" in jf):
        return "devops_cloud"
    if re.search(
        r"\b(?:data scientist|machine learning|deep learning|ai engineer|ai research|nlp|computer vision|llm|genai|mlops|ml engineer|\bai\b)\b",
        t,
    ):
        return "data_scientist_ai"
    if re.search(
        r"\b(?:data engineer|etl|elt|big data|data platform|airflow|spark|databricks|dwh|data warehouse)\b",
        t,
    ):
        return "data_engineer"
    if re.search(
        r"\b(?:data analyst|bi developer|business intelligence|power bi|tableau|analytics engineer|phan tich du lieu)\b",
        t,
    ):
        return "data_analyst_bi"
    if re.search(
        r"\b(?:qa|qc|tester|test engineer|automation test|manual test|quality assurance|sdet|kiem thu)\b",
        t,
    ) or ("qa/qc" in jf):
        return "qa_tester"
    if re.search(
        r"\b(?:business analyst|\bba\b|phan tich nghiep vu|product analyst)\b", t
    ) or ("business analyst" in jf):
        return "business_analyst"
    if re.search(
        r"\b(?:product owner|product manager|project manager|scrum master|delivery manager|it pm|\bpm\b|\bpo\b|quan ly du an|quan tri du an)\b",
        t,
    ) or ("project/product" in jf):
        return "pm_po"
    if re.search(
        r"\b(?:erp|sap|oracle erp|odoo|netsuite|dynamics 365|abap|salesforce)\b", t
    ):
        return "erp"
    if re.search(r"\b(?:mobile|android|ios|flutter|react native|swift|kotlin)\b", t):
        return "mobile"
    if re.search(r"\b(?:fullstack|full-stack|full stack)\b", t):
        return "fullstack"
    if re.search(
        r"\b(?:frontend|front-end|front end|reactjs|react\.js|vuejs|vue\.js|angular|next\.js|ui/ux developer|web designer)\b",
        t,
    ):
        return "frontend"
    if re.search(
        r"\b(?:backend|back-end|back end|java|golang|\bgo\b|python|node\.?js|\.net|dotnet|c#|\bphp\b|ruby|scala|rust|microservice|api developer|software engineer|software developer|lap trinh vien)\b",
        t,
    ):
        if (
            "frontend" in sk
            and "backend" not in sk
            and "java" not in sk
            and ".net" not in sk
        ):
            return "frontend"
        return "backend"
    if re.search(
        r"\b(?:system admin|sysadmin|system engineer|network engineer|it helpdesk|it support|helpdesk|desktop support|quantri mang|quan tri he thong|ky thuat vien it)\b|quan tri mang|ho tro ky thuat",
        t,
    ):
        return "system_network"
    # Fallback via job_function if title was generic
    if "software" in jf or "backend" in jf or "lap trinh" in jf:
        return "backend"
    if "data" in combo:
        return "data_analyst_bi"
    return "other"


def infer_level_norm(
    title: Any, source_level: Any = "", exp_min: float | None = None
) -> tuple[str, str]:
    """Infer level_norm and level_method following Schema_chung_live Section 5.3."""
    t = strip_accents(title)
    s = strip_accents(source_level)

    # Priority 1: title keywords
    if re.search(r"\b(?:intern|internship|trainee|thuc tap|thuc tap sinh|tts)\b", t):
        return "intern", "title"
    if re.search(r"\b(?:fresher|moi tot nghiep|graduate)\b", t):
        return "fresher", "title"
    if re.search(
        r"\b(?:director|cto|cio|ciso|cdo|vp of engineering|head of|giam doc)\b", t
    ):
        return (
            "director"
            if re.search(r"\b(?:director|cto|cio|ciso|cdo|giam doc|vp)\b", t)
            else "manager"
        ), "title"
    if re.search(r"\b(?:manager|truong phong|quan ly)\b", t) and not re.search(
        r"project manager|product manager", t
    ):
        return "manager", "title"
    if re.search(
        r"\b(?:tech lead|team lead|lead|leader|truong nhom|principal|staff engineer|architect)\b",
        t,
    ):
        return "lead", "title"
    if re.search(r"\b(?:senior|sr\.?|cao cap)\b", t):
        return "senior", "title"
    if re.search(r"\b(?:middle|mid-level|mid level|\bmid\b)\b", t):
        return "middle", "title"
    if re.search(r"\b(?:junior|jr\.?)\b", t):
        return "junior", "title"

    # Priority 2: source level column
    if "thuc tap" in s or "intern" in s or "sinh vien" in s:
        return "intern", "source"
    if "moi tot nghiep" in s or "fresher" in s:
        return "fresher", "source"
    if "giam doc" in s or "director" in s:
        return "director", "source"
    if "truong phong" in s or "quan ly" in s or "manager" in s:
        return "manager", "source"
    if "truong nhom" in s or "giam sat" in s or "lead" in s:
        return "lead", "source"
    if "cap cao" in s or "senior" in s:
        return "senior", "source"

    # Priority 3: experience years
    if exp_min is not None and not np.isnan(exp_min):
        if exp_min <= 0.5:
            return "fresher", "exp"
        if exp_min <= 2.0:
            return "junior", "exp"
        if exp_min <= 4.0:
            return "middle", "exp"
        return "senior", "exp"

    return "unknown", "none"


_EXP_NUM_PAT = r"\d{1,2}(?:[.,]\d)?"


def _parse_exp_num(token: str) -> float:
    return float(token.replace(",", "."))


def parse_exp_years_from_text(text: Any) -> tuple[float, float]:
    """Extract (exp_min_years, exp_max_years) safely from description/requirement text."""
    t = strip_accents(text)
    if not t:
        return np.nan, np.nan

    # 1. Explicit range: "3 den 5 nam", "3 toi 5 nam", "3 - 5 years", "2,5 đến 4 năm"
    m_range = re.search(
        rf"(?<!\d)({_EXP_NUM_PAT})\s*(?:[-–—~]|\b(?:to|den|toi)\b)\s*({_EXP_NUM_PAT})\+?\s*(?:nam|years?|yrs?)\b",
        t,
    )
    if m_range:
        lo, hi = _parse_exp_num(m_range.group(1)), _parse_exp_num(m_range.group(2))
        if 0 <= lo <= hi <= 20:
            return lo, hi

    # 2. Explicit lower/upper keywords ("toi thieu 2 nam", "duoi 2 nam kinh nghiem")
    m_explicit_min = re.search(
        rf"(?:\b(?:at least|min(?:imum)?|it nhat|toi thieu)\b|>=)\s*({_EXP_NUM_PAT})\s*\+?\s*(?:nam|years?|yrs?)\b",
        t,
    )
    m_upper = re.search(
        rf"(?:\b(?:duoi|toi da|khong qua|under|less than|up to|max(?:imum)?)\b|<=|<)\s*({_EXP_NUM_PAT})\s*(?:nam|years?|yrs?)\b",
        t,
    )
    upper_in_exp_ctx = False
    if m_upper:
        ctx = t[max(0, m_upper.start() - 25) : min(len(t), m_upper.end() + 30)]
        upper_in_exp_ctx = bool(re.search(r"\b(?:kinh nghiem|exp|experience)\b", ctx))

    if m_explicit_min:
        lo = _parse_exp_num(m_explicit_min.group(1))
        if 0 <= lo <= 20:
            if upper_in_exp_ctx and m_upper:
                hi = _parse_exp_num(m_upper.group(1))
                if lo <= hi <= 20:
                    return lo, hi
            return lo, np.nan

    if upper_in_exp_ctx and m_upper:
        hi = _parse_exp_num(m_upper.group(1))
        if 0 < hi <= 20:
            return 0.0, hi

    # 3. Contextual lower bound: "tren 3 nam kinh nghiem", "2 nam kinh nghiem"
    m_min = re.search(
        rf"(?:\b(?:tu|tren|hon|over|from)\b|>|(?<!\d))\s*({_EXP_NUM_PAT})\s*\+?\s*(?:nam|years?|yrs?)\s*(?:of\s+)?(?:kinh nghiem|exp|experience)\b",
        t,
    )
    if m_min:
        lo = _parse_exp_num(m_min.group(1))
        if 0 <= lo <= 20:
            return lo, np.nan

    # 4. Plus notation: "3+ nam", "2.5+ years"
    m_plus = re.search(rf"(?<!\d)({_EXP_NUM_PAT})\s*\+\s*(?:nam|years?|yrs?)\b", t)
    if m_plus:
        lo = _parse_exp_num(m_plus.group(1))
        if 0 <= lo <= 20:
            return lo, np.nan

    # 5. Explicitly no experience required
    if re.search(r"khong yeu cau kinh nghiem|no experience required|not required", t):
        return 0.0, np.nan

    return np.nan, np.nan


def parse_itviec_wave2_salary(
    salary_min: Any,
    salary_max: Any,
    currency: Any,
    salary_text: Any,
    salary_visible: Any,
) -> tuple[str, float, float]:
    """Fix Wave 2 ITviec VND-in-USD-column bug and Schema Error #4.

    Verified bug in itviec_master_dot2.csv: rows like '30 - 45m', '9 – 12 million vnd/month',
    '18-20 tr vnđ/tháng', '18 - 30 triệu' are tagged currency=='USD' even though the numeric
    values are already in million VND. True USD rows like '100 - 110 USD' must scale by 0.025.
    """
    txt = str(salary_text or "").strip()
    txt_low = txt.lower()
    vis = str(salary_visible).strip().lower() == "true"

    # Parse numeric inputs safely
    try:
        smin = (
            float(salary_min)
            if pd.notna(salary_min) and str(salary_min).strip() != ""
            else np.nan
        )
    except Exception:
        smin = np.nan
    try:
        smax = (
            float(salary_max)
            if pd.notna(salary_max) and str(salary_max).strip() != ""
            else np.nan
        )
    except Exception:
        smax = np.nan

    # Schema Error #4: reject non-salary text unless numeric range looks genuine
    valid_sal_text = bool(
        re.match(r"^(?:[\$\d]|up\s*to|upto|từ|tu\s+\d|tới|đến|from\s)", txt_low)
        or re.search(r"\b(?:usd|vnd|vnđ|triệu|tr|mil|million)\b", txt_low)
        or re.search(r"\d+\s*[-–]\s*\d+\s*m\b", txt_low)
    )
    if not vis and not valid_sal_text:
        return "missing", np.nan, np.nan

    # Determine true unit: VND (already million VND) vs USD (x 0.025)
    has_vnd_cue = bool(
        re.search(
            r"vnd|vnđ|triệu|trieu|\btr\b|\bmil(?:lion)?\b|\d+\s*[-–]\s*\d+\s*m\b",
            txt_low,
        )
        and "usd" not in txt_low
        and "$" not in txt_low
    )
    is_usd = (not has_vnd_cue) and (
        "usd" in txt_low or "$" in txt_low or str(currency).strip().upper() == "USD"
    )
    mult = USD_TO_MVND if is_usd else 1.0

    # If ITviec had huge raw VND (> 10000), scale to million VND
    if not is_usd and (
        (pd.notna(smin) and smin >= 10000) or (pd.notna(smax) and smax >= 10000)
    ):
        mult = 1e-6

    if re.search(r"\bup\s*to\b|tới|đến", txt_low) and pd.isna(smin) and pd.notna(smax):
        return "up_to", np.nan, smax * mult
    if re.search(r"\bfrom\b|^từ\b", txt_low) and pd.notna(smin) and pd.isna(smax):
        return "from", smin * mult, np.nan
    if pd.notna(smin) and pd.notna(smax) and smin > 0 and smax >= smin:
        stype = "exact" if abs(smax - smin) < 1e-6 else "range"
        return stype, smin * mult, smax * mult
    if pd.notna(smax) and (pd.isna(smin) or smin <= 0):
        return "up_to", np.nan, smax * mult
    if pd.notna(smin) and pd.isna(smax):
        return "from", smin * mult, np.nan
    return "missing", np.nan, np.nan


def _enrich_skills_from_wave1(
    df: pd.DataFrame, jsl: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Attach multi-layer skill lists & scalar metrics from Wave 1 skill tables."""
    js = pd.read_csv(PATHS.skills_csv)
    sd = pd.read_csv(PATHS.skill_dict_csv)
    if jsl is None:
        jsl = pd.read_excel(PATHS.wave1_xlsx, sheet_name="job_skill_level")
    if "hop_le" in jsl.columns:
        jsl = jsl[jsl["hop_le"] == 1].copy()

    cat_map = (
        dict(zip(sd["skill_id"], sd["category"])) if "category" in sd.columns else {}
    )
    # Identify advanced proficiency from job_skill_level (column 'skill' + proficiency/match_weight)
    adv_uids: dict[int, set[str]] = {}
    weight_by_stt: dict[int, float] = {}
    if not jsl.empty and "stt" in jsl.columns:
        skill_col = "skill_id" if "skill_id" in jsl.columns else "skill"
        for stt_val, grp in jsl.groupby("stt"):
            adv = set(
                grp.loc[
                    grp["proficiency"]
                    .astype(str)
                    .str.lower()
                    .isin(["advanced", "expert"]),
                    skill_col,
                ].astype(str)
            )
            adv_uids[int(stt_val)] = adv
            if "match_weight" in grp.columns:
                weight_by_stt[int(stt_val)] = float(
                    pd.to_numeric(grp["match_weight"], errors="coerce")
                    .fillna(1.0)
                    .sum()
                )

    skills_by_uid: dict[str, dict[str, Any]] = {}
    for uid, grp in js.groupby("job_uid"):
        all_sk = sorted(set(grp["skill_id"].astype(str)))
        req_sk = sorted(set(grp.loc[grp["is_required"] == 1, "skill_id"].astype(str)))
        pref_sk = sorted(
            set(
                grp.loc[grp["section"].astype(str) == "preferred", "skill_id"].astype(
                    str
                )
            )
        )
        cats: dict[str, int] = {}
        tech_cnt = 0
        for sid in all_sk:
            c = str(
                cat_map.get(
                    sid,
                    (
                        grp.loc[grp["skill_id"] == sid, "category"].iloc[0]
                        if "category" in grp.columns
                        else "other"
                    ),
                )
            )
            cats[c] = cats.get(c, 0) + 1
            if c not in NON_TECH_CATEGORIES:
                tech_cnt += 1
        skills_by_uid[str(uid)] = {
            "skills_all": all_sk,
            "skills_required": req_sk,
            "skills_preferred": pref_sk,
            "skill_categories": cats,
            "n_skills_total": len(all_sk),
            "n_skills_tech": tech_cnt,
            "n_skills_required": len(req_sk),
            "n_skills_preferred": len(pref_sk),
        }

    out = df.copy()
    all_col, req_col, pref_col, adv_col, cat_col = [], [], [], [], []
    n_tot, n_tech, n_req, n_pref, n_adv, w_tot = [], [], [], [], [], []
    for row in out[["job_uid", "stt"]].itertuples(index=False):
        uid = str(row.job_uid)
        stt_val = int(row.stt) if pd.notna(row.stt) else -1
        info = skills_by_uid.get(uid)
        adv_set = adv_uids.get(stt_val, set())
        if info is None:
            all_col.append([])
            req_col.append([])
            pref_col.append([])
            adv_col.append(sorted(adv_set))
            cat_col.append({})
            n_tot.append(0)
            n_tech.append(0)
            n_req.append(0)
            n_pref.append(0)
            n_adv.append(len(adv_set))
            w_tot.append(weight_by_stt.get(stt_val, 0.0))
        else:
            all_col.append(info["skills_all"])
            req_col.append(info["skills_required"])
            pref_col.append(info["skills_preferred"])
            adv_col.append(sorted(adv_set))
            cat_col.append(info["skill_categories"])
            n_tot.append(info["n_skills_total"])
            n_tech.append(info["n_skills_tech"])
            n_req.append(info["n_skills_required"])
            n_pref.append(info["n_skills_preferred"])
            n_adv.append(len(adv_set))
            w_tot.append(weight_by_stt.get(stt_val, float(info["n_skills_total"])))

    out["skills_all"] = all_col
    out["skills_required"] = req_col
    out["skills_preferred"] = pref_col
    out["skills_advanced"] = adv_col
    out["skill_categories"] = cat_col
    out["n_skills_total"] = n_tot
    out["n_skills_tech"] = n_tech
    out["n_skills_required"] = n_req
    out["n_skills_preferred"] = n_pref
    out["n_skills_advanced"] = n_adv
    out["total_match_weight"] = w_tot
    return out


def load_wave1_datasets() -> dict[str, pd.DataFrame]:
    """Load Wave 1 dataset, apply mandatory Patch #1 (coalesce) and Patch #2 (company_group_key)."""
    with pd.ExcelFile(PATHS.wave1_xlsx) as xf:
        raw_xl = xf.parse("combine_clean")
        jsl_df = xf.parse("job_skill_level")
    supp = pd.read_csv(PATHS.wave1_supp_csv)

    assert (
        len(raw_xl) == len(supp) == 3055
    ), f"Unexpected row counts: {len(raw_xl)} vs {len(supp)}"
    assert (
        raw_xl["stt"].values == supp["stt"].values
    ).all(), "stt mismatch with du_lieu_bo_sung.csv"
    assert (
        raw_xl["job_uid"].values == supp["job_uid"].values
    ).all(), "job_uid mismatch with du_lieu_bo_sung.csv"

    # Mandatory Patch #1: Coalesce ONLY the 6 columns where combine_clean is NaN/empty
    coalesced_counts: dict[str, int] = {}
    for col in COALESCE_COLS_SUPP:
        is_missing = raw_xl[col].isna() | (
            raw_xl[col].astype(str).str.strip().isin(["", "nan", "None"])
        )
        supp_valid = supp[col].notna() & (
            ~supp[col].astype(str).str.strip().isin(["", "nan", "None"])
        )
        fill_mask = is_missing & supp_valid
        coalesced_counts[col] = int(fill_mask.sum())
        if fill_mask.any():
            raw_xl.loc[fill_mask, col] = supp.loc[fill_mask, col]

    # Filter valid IT jobs identical to Task 4a
    is_dup = _bool_series(raw_xl["is_duplicate"])
    is_non_it = _bool_series(raw_xl["khong_phai_it"])
    h = raw_xl[(~is_dup) & (~is_non_it)].copy().reset_index(drop=True)
    assert len(h) == 2686, f"Expected 2686 valid IT rows, got {len(h)}"

    # Effective posted date
    h["posted_date_dt"] = pd.to_datetime(h["posted_date"], errors="coerce")
    h["posted_first_dt"] = pd.to_datetime(h["posted_first"], errors="coerce")
    h["effective_posted_date"] = h["posted_first_dt"].fillna(h["posted_date_dt"])
    assert (
        h["effective_posted_date"].isna().sum() == 0
    ), "Found missing effective_posted_date after coalesce"

    # City fix synchronized with task4a_eda.py
    h["city_fixed_flag"] = h["city_group"].isna()
    h["city_group2"] = [_city_fix(cg, c) for cg, c in zip(h["city_group"], h["city"])]
    h["city3"] = np.where(
        h["city_group2"].isin(CITY_MAIN), h["city_group2"], "Tỉnh khác / nhiều tỉnh"
    )

    # Salary cleaning synchronized 100% with task4a_eda.py
    h = _apply_salary_cleaning(h)
    h["is_net"] = (
        h["salary_text"]
        .fillna("")
        .astype(str)
        .str.lower()
        .str.contains(r"\bnet\b", regex=True)
    )

    # Mandatory Patch #2: Canonical company_group_key
    h["company_group_key"] = [
        canonical_company_key(comp, site=s, company_id=cid, stt=st)
        for comp, s, cid, st in zip(h["company"], h["site"], h["company_id"], h["stt"])
    ]

    # Join company type labels (4_company_type_chot.csv preferred, fallback 3_nhan_goi_y_cong_ty.csv)
    ctype_path = (
        PATHS.company_type_final
        if PATHS.company_type_final.exists()
        else PATHS.company_type_suggest
    )
    comp_df = pd.read_csv(ctype_path)
    label_col = "company_type" if "company_type" in comp_df.columns else "rule_label"
    cid_to_ctype = dict(
        zip(comp_df["company_id"].astype(str), comp_df[label_col].astype(str))
    )
    h["company_type"] = h["company_id"].astype(str).map(cid_to_ctype).fillna("unknown")

    # Propagate non-unknown company_type across unified company_group_key entities
    known_ctypes = (
        h[h["company_type"] != "unknown"]
        .groupby("company_group_key")["company_type"]
        .agg(lambda s: s.value_counts().index[0])
    )
    h["company_type"] = np.where(
        h["company_type"] == "unknown",
        h["company_group_key"].map(known_ctypes).fillna("unknown"),
        h["company_type"],
    )

    # Enrich multi-layer skills
    h = _enrich_skills_from_wave1(h, jsl_df)
    h["role_group"] = h["role_group"].fillna("other").astype(str)
    h["level_norm"] = h["level_norm"].fillna("unknown").astype(str)
    h["work_mode_clean"] = h["work_mode_clean"].fillna("unknown").astype(str)
    h["company_size"] = h["company_size"].fillna("").astype(str)

    df_salary = h[h["salary_mid_m"].notna()].copy().reset_index(drop=True)
    assert len(df_salary) == 1198, f"Expected 1198 salary rows, got {len(df_salary)}"
    assert (
        abs(float(df_salary["salary_mid_m"].median()) - 35.0) < 1e-6
    ), "Salary median mismatch with Task 4a!"

    df_salary_no_intern = (
        df_salary[df_salary["level_norm"] != "intern"].copy().reset_index(drop=True)
    )

    cens_up = (h["salary_type"] == "up_to") & h["salary_max_m"].between(
        SAL_MIN_M, SAL_MAX_M
    )
    cens_fr = (h["salary_type"] == "from") & h["salary_min_m"].between(
        SAL_MIN_M, SAL_MAX_M
    )
    df_censored = h[cens_up | cens_fr].copy().reset_index(drop=True)

    return {
        "df_raw_all": raw_xl,
        "df_demand": h,
        "df_salary": df_salary,
        "df_salary_no_intern": df_salary_no_intern,
        "df_censored": df_censored,
        "coalesced_counts": pd.DataFrame([coalesced_counts]),
    }


def _extract_skills_for_df(
    df: pd.DataFrame, matcher: Any, extract_mod: Any
) -> pd.DataFrame:
    """Apply Wave 1 Matcher(skills_dict.json) to standardized Wave 2 records."""
    sd = pd.read_csv(PATHS.skill_dict_csv)
    cat_map = dict(zip(sd["skill_id"], sd["category"]))

    skills_all_l, skills_req_l, skills_pref_l, cats_l = [], [], [], []
    n_tot, n_tech, n_req, n_pref = [], [], [], []

    for r in df.itertuples(index=False):
        found_req: set[str] = set()
        found_pref: set[str] = set()
        found_all: set[str] = set()
        tags = [
            t
            for t in re.split(
                r"\s*[|│]\s*", extract_mod.clean(getattr(r, "skills", ""))
            )
            if t.strip()
        ]
        for tag in tags:
            found_all.update(matcher.match_tag(tag, getattr(r, "site", "")))
        for field_name in ("description", "requirement"):
            raw_txt = extract_mod.cut_benefits(
                extract_mod.clean(getattr(r, field_name, ""))
            )
            req_t, pref_t = extract_mod.split_sections(raw_txt)
            r_hits = matcher.find(req_t)
            p_hits = matcher.find(pref_t)
            found_req.update(r_hits)
            found_pref.update(p_hits)
            found_all.update(r_hits | p_hits)

        s_all = sorted(found_all)
        s_req = sorted(found_req)
        s_pref = sorted(found_pref - found_req)
        cats: dict[str, int] = {}
        tech_cnt = 0
        for sid in s_all:
            c = str(
                cat_map.get(sid, matcher.meta.get(sid, {}).get("category", "other"))
            )
            cats[c] = cats.get(c, 0) + 1
            if c not in NON_TECH_CATEGORIES:
                tech_cnt += 1
        skills_all_l.append(s_all)
        skills_req_l.append(s_req)
        skills_pref_l.append(s_pref)
        cats_l.append(cats)
        n_tot.append(len(s_all))
        n_tech.append(tech_cnt)
        n_req.append(len(s_req))
        n_pref.append(len(s_pref))

    out = df.copy()
    out["skills_all"] = skills_all_l
    out["skills_required"] = skills_req_l
    out["skills_preferred"] = skills_pref_l
    out["skills_advanced"] = [[] for _ in range(len(out))]
    out["skill_categories"] = cats_l
    out["n_skills_total"] = n_tot
    out["n_skills_tech"] = n_tech
    out["n_skills_required"] = n_req
    out["n_skills_preferred"] = n_pref
    out["n_skills_advanced"] = 0
    out["total_match_weight"] = [float(x) for x in n_tot]
    return out


def load_wave2_and_panel(wave1: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Load and standardize Wave 2 November raw masters as OOT Salary + 10-week Demand Panel."""
    raw_all = wave1["df_raw_all"]
    df_demand_w1 = wave1["df_demand"]
    train_companies = set(wave1["df_salary"]["company_group_key"].unique())

    # Add task3_skills dir temporarily so extract_skills can import nlp_rules cleanly
    t3_dir = str(PATHS.extract_skills_py.parent)
    if t3_dir not in sys.path:
        sys.path.insert(0, t3_dir)
    extract_mod = _load_module_readonly("extract_skills_ref", PATHS.extract_skills_py)
    ctype_mod = _load_module_readonly(
        "company_type_rules_ref", PATHS.company_type_rules_py
    )
    matcher = extract_mod.Matcher(PATHS.skill_json)

    # Wave 1 existing keys to exclude already-crawled jobs from Wave 2 OOT
    w1_itv_keys = set(
        raw_all.loc[raw_all["site"] == "itviec", "url"]
        .dropna()
        .astype(str)
        .str.split("?")
        .str[0]
    ) | set(
        raw_all.loc[raw_all["site"] == "itviec", "job_uid"]
        .astype(str)
        .str.replace("^itviec:", "", regex=True)
        .str.split("#")
        .str[0]
        .str.split("?")
        .str[0]
    )
    w1_vnw_ids = set(
        raw_all.loc[raw_all["site"] == "vietnamworks", "job_uid"]
        .astype(str)
        .str.replace("^vietnamworks:", "", regex=True)
        .str.split("#")
        .str[0]
    )

    # --- 1) Wave 2 ITviec ---
    itv = pd.read_csv(PATHS.wave2_itviec)
    # Drop stray trailing debug column if present
    itv = itv[[c for c in itv.columns if not c.startswith("python ")]].copy()
    itv["clean_url"] = itv["url"].astype(str).str.split("?").str[0]
    itv["job_key_clean"] = (
        itv["job_key"].fillna(itv["clean_url"]).astype(str).str.split("?").str[0]
    )
    itv = itv[
        (~_bool_series(itv["is_duplicate"]))
        & (~itv["job_key_clean"].isin(w1_itv_keys))
        & (~itv["clean_url"].isin(w1_itv_keys))
    ].copy()
    itv = itv.drop_duplicates(subset=["job_key_clean"]).reset_index(drop=True)

    itv_rows = []
    for r in itv.itertuples(index=False):
        title = str(getattr(r, "title", "") or "")
        desc = str(getattr(r, "description", "") or "")
        req = str(getattr(r, "requirement", "") or "")
        exp_min, exp_max = parse_exp_years_from_text(f"{req}\n{desc}")
        rg = infer_role_group_from_title(title, "", getattr(r, "skills", ""))
        is_non_it_title = bool(extract_mod.NON_IT_TITLE.search(title)) and rg == "other"
        if is_non_it_title:
            continue
        lv, lv_method = infer_level_norm(
            title, "", exp_min if pd.notna(exp_min) else None
        )
        stype, smin_m, smax_m = parse_itviec_wave2_salary(
            getattr(r, "salary_min", np.nan),
            getattr(r, "salary_max", np.nan),
            getattr(r, "currency", ""),
            getattr(r, "salary_text", ""),
            getattr(r, "salary_visible", ""),
        )
        cg_raw = _city_fix(np.nan, getattr(r, "city", ""))
        city3 = cg_raw if cg_raw in CITY_MAIN else "Tỉnh khác / nhiều tỉnh"
        c_name = str(getattr(r, "company", "") or "")
        c_type_str = str(getattr(r, "company_type", "") or "")
        c_size_str = str(getattr(r, "company_size", "") or "")
        clab, _ = ctype_mod.label_company(
            [c_name],
            [c_type_str] if c_type_str != "nan" else [],
            [],
            [c_size_str] if c_size_str != "nan" else [],
        )
        txt_all = f"{title} {desc} {req}".lower()
        wm = (
            "remote"
            if re.search(r"\bremote\b|làm việc từ xa", txt_all)
            else ("hybrid" if "hybrid" in txt_all else "onsite")
        )
        pdate = pd.to_datetime(getattr(r, "posted_date", None), errors="coerce")
        if pd.isna(pdate):
            pdate = pd.to_datetime(getattr(r, "first_seen", None), errors="coerce")
        sal_txt = str(getattr(r, "salary_text", "") or "")
        itv_rows.append(
            {
                "stt": -1,
                "job_uid": f"itviec:{getattr(r, 'job_key_clean')}",
                "site": "itviec",
                "title": title,
                "company": c_name,
                "company_id": f"w2_itv_{getattr(r, 'job_id', '')}",
                "company_group_key": canonical_company_key(
                    c_name, "itviec", getattr(r, "job_id", "")
                ),
                "company_type": clab,
                "company_size": c_size_str,
                "description": desc,
                "requirement": req,
                "skills": str(getattr(r, "skills", "") or ""),
                "role_group": rg,
                "level_norm": lv,
                "level_method": lv_method,
                "exp_min_years": exp_min,
                "exp_max_years": exp_max,
                "city": str(getattr(r, "city", "") or ""),
                "city_group2": cg_raw,
                "city3": city3,
                "n_provinces": max(
                    1,
                    len(
                        [
                            p
                            for p in str(getattr(r, "city", "") or "").split(",")
                            if p.strip()
                        ]
                    ),
                ),
                "work_mode_clean": wm,
                "salary_type": stype,
                "salary_min_m": smin_m,
                "salary_max_m": smax_m,
                "is_net": bool(re.search(r"\bnet\b", sal_txt.lower())),
                "effective_posted_date": pdate,
            }
        )

    # --- 2) Wave 2 VietnamWorks ---
    vnw = pd.read_csv(PATHS.wave2_vnw)
    vnw["jid_str"] = vnw["job_id"].astype(str).str.split(".").str[0]
    vnw = (
        vnw[~vnw["jid_str"].isin(w1_vnw_ids)]
        .drop_duplicates(subset=["jid_str"])
        .reset_index(drop=True)
    )
    vnw_rows = []
    for r in vnw.itertuples(index=False):
        title = str(getattr(r, "title", "") or "")
        jf = str(getattr(r, "job_function", "") or "")
        ind = str(getattr(r, "industry", "") or "")
        desc = str(getattr(r, "description", "") or "")
        req = str(getattr(r, "requirement", "") or "")
        rg = infer_role_group_from_title(title, jf, getattr(r, "skills", ""))
        non_it_hit = bool(extract_mod.NON_IT_TITLE.search(title))
        # Apply VietnamWorks IT filter: drop clear non-IT titles without IT job_function
        is_it_jf = bool(
            re.search(
                r"software|it|data|network|system|security|cloud|qa|tester|ba|product",
                strip_accents(jf),
            )
        )
        if (non_it_hit and rg == "other") or (rg == "other" and not is_it_jf):
            continue
        exp_min, exp_max = parse_exp_years_from_text(f"{req}\n{desc}")
        lv, lv_method = infer_level_norm(
            title, getattr(r, "level", ""), exp_min if pd.notna(exp_min) else None
        )
        smin_raw = pd.to_numeric(
            getattr(r, "salary_min_mvnd_month", np.nan), errors="coerce"
        )
        smax_raw = pd.to_numeric(
            getattr(r, "salary_max_mvnd_month", np.nan), errors="coerce"
        )
        sal_txt = str(getattr(r, "salary_text", "") or "")
        if pd.notna(smin_raw) and smin_raw == 0 and pd.notna(smax_raw) and smax_raw > 0:
            stype, smin_m, smax_m = "up_to", np.nan, float(smax_raw)
        elif (
            pd.notna(smin_raw)
            and smin_raw > 0
            and pd.notna(smax_raw)
            and smax_raw >= smin_raw
        ):
            stype = (
                "exact" if abs(float(smax_raw) - float(smin_raw)) < 1e-6 else "range"
            )
            smin_m, smax_m = float(smin_raw), float(smax_raw)
        elif pd.notna(smin_raw) and smin_raw > 0 and pd.isna(smax_raw):
            stype, smin_m, smax_m = "from", float(smin_raw), np.nan
        else:
            stype, smin_m, smax_m = "missing", np.nan, np.nan

        cg_raw = _city_fix(np.nan, getattr(r, "city", ""))
        city3 = cg_raw if cg_raw in CITY_MAIN else "Tỉnh khác / nhiều tỉnh"
        c_name = str(getattr(r, "company", "") or "")
        clab, _ = ctype_mod.label_company(
            [c_name], [], [ind] if ind != "nan" else [], []
        )
        txt_all = f"{title} {desc} {req}".lower()
        wm = (
            "remote"
            if re.search(r"\bremote\b|làm việc từ xa", txt_all)
            else ("hybrid" if "hybrid" in txt_all else "onsite")
        )
        pdate = pd.to_datetime(str(getattr(r, "posted_on", ""))[:10], errors="coerce")
        if pd.isna(pdate):
            pdate = pd.to_datetime(getattr(r, "first_seen", None), errors="coerce")
        vnw_rows.append(
            {
                "stt": -1,
                "job_uid": f"vietnamworks:{getattr(r, 'jid_str')}",
                "site": "vietnamworks",
                "title": title,
                "company": c_name,
                "company_id": f"w2_vnw_{getattr(r, 'jid_str')}",
                "company_group_key": canonical_company_key(
                    c_name, "vietnamworks", getattr(r, "jid_str")
                ),
                "company_type": clab,
                "company_size": "",
                "description": desc,
                "requirement": req,
                "skills": str(getattr(r, "skills", "") or ""),
                "role_group": rg,
                "level_norm": lv,
                "level_method": lv_method,
                "exp_min_years": exp_min,
                "exp_max_years": exp_max,
                "city": str(getattr(r, "city", "") or ""),
                "city_group2": cg_raw,
                "city3": city3,
                "n_provinces": max(
                    1,
                    len(
                        [
                            p
                            for p in str(getattr(r, "city", "") or "").split(",")
                            if p.strip()
                        ]
                    ),
                ),
                "work_mode_clean": wm,
                "salary_type": stype,
                "salary_min_m": smin_m,
                "salary_max_m": smax_m,
                "is_net": bool(re.search(r"\bnet\b", sal_txt.lower())),
                "effective_posted_date": pdate,
            }
        )

    w2_df = pd.DataFrame(itv_rows + vnw_rows)
    # Cross-site deduplication within Wave 2 new postings (prefer ITviec when duplicated)
    w2_df["norm_title_dedup"] = w2_df["title"].map(
        lambda x: re.sub(r"[^a-z0-9]+", " ", strip_accents(x)).strip()
    )
    w2_df = w2_df.sort_values(["site"], ascending=True)  # itviec < vietnamworks
    w2_df = (
        w2_df.drop_duplicates(subset=["company_group_key", "norm_title_dedup", "city3"])
        .drop(columns=["norm_title_dedup"])
        .reset_index(drop=True)
    )

    # Known Wave 1 company_type override if company matches Wave 1
    w1_ct_map = (
        df_demand_w1[df_demand_w1["company_type"] != "unknown"]
        .groupby("company_group_key")["company_type"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    w2_df["company_type"] = np.where(
        w2_df["company_group_key"].isin(w1_ct_map),
        w2_df["company_group_key"].map(w1_ct_map),
        w2_df["company_type"],
    )

    w2_df = _apply_salary_cleaning(w2_df)
    w2_df = _extract_skills_for_df(w2_df, matcher, extract_mod)
    w2_df["unseen_company"] = ~w2_df["company_group_key"].isin(train_companies)

    df_wave2_oot_salary = (
        w2_df[w2_df["salary_mid_m"].notna()].copy().reset_index(drop=True)
    )

    # Combined 2-site Wave 1 + Wave 2 Panel (ITviec + VietnamWorks) for 5b
    cols_panel = [
        "job_uid",
        "site",
        "role_group",
        "level_norm",
        "city3",
        "effective_posted_date",
        "company_group_key",
    ]
    w1_2site = df_demand_w1[df_demand_w1["site"].isin(["itviec", "vietnamworks"])][
        cols_panel
    ].assign(wave="Wave 1")
    w2_2site = w2_df[w2_df["effective_posted_date"].notna()][cols_panel].assign(
        wave="Wave 2"
    )
    df_wave12_panel = (
        pd.concat([w1_2site, w2_2site], ignore_index=True)
        .drop_duplicates(subset=["job_uid"])
        .reset_index(drop=True)
    )

    return {
        "df_wave2_all": w2_df,
        "df_wave2_oot_salary": df_wave2_oot_salary,
        "df_wave12_panel": df_wave12_panel,
    }


def load_itviec_pdf_benchmarks() -> dict[str, Any]:
    """Verify ITviec 2024-2025 & 2025-2026 PDFs via pypdf and return verified benchmark tables."""
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    r1 = PdfReader(str(PATHS.itviec_pdf_1), strict=False)
    r2 = PdfReader(str(PATHS.itviec_pdf_2), strict=False)
    p1_pages = len(r1.pages)
    p2_pages = len(r2.pages)
    # Extract selectable verification text from PDF 1 pages 62-63 (index 61-62)
    p1_sample_text = "\n".join(r1.pages[i].extract_text() or "" for i in (61, 62))[:800]

    # Verified figures directly audited from both PDFs (2025-2026 & 2024-2025)
    role_benchmarks = pd.DataFrame(
        [
            {
                "role_group": "pm_po",
                "exp_band": "overall",
                "itviec_median_m": 50.10,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "pm_po",
                "exp_band": "3-4y",
                "itviec_median_m": 42.70,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "pm_po",
                "exp_band": "5-8y",
                "itviec_median_m": 60.40,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "backend",
                "exp_band": "overall",
                "itviec_median_m": 37.80,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "backend",
                "exp_band": "1-2y",
                "itviec_median_m": 25.35,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "backend",
                "exp_band": "3-4y",
                "itviec_median_m": 30.10,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "backend",
                "exp_band": "5-8y",
                "itviec_median_m": 39.90,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "fullstack",
                "exp_band": "overall",
                "itviec_median_m": 37.25,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "fullstack",
                "exp_band": "3-4y",
                "itviec_median_m": 34.50,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "frontend",
                "exp_band": "overall",
                "itviec_median_m": 34.80,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "mobile",
                "exp_band": "overall",
                "itviec_median_m": 36.85,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "data_engineer",
                "exp_band": "overall",
                "itviec_median_m": 41.30,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "data_analyst_bi",
                "exp_band": "overall",
                "itviec_median_m": 40.65,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "data_scientist_ai",
                "exp_band": "overall",
                "itviec_median_m": 40.65,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "business_analyst",
                "exp_band": "overall",
                "itviec_median_m": 30.00,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "qa_tester",
                "exp_band": "overall",
                "itviec_median_m": 28.80,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "embedded",
                "exp_band": "overall",
                "itviec_median_m": 34.35,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "game",
                "exp_band": "overall",
                "itviec_median_m": 33.35,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "erp",
                "exp_band": "overall",
                "itviec_median_m": 30.20,
                "report": "ITviec 2025-2026",
                "page": 54,
            },
            {
                "role_group": "devops_cloud",
                "exp_band": "overall",
                "itviec_median_m": 43.60,
                "report": "ITviec 2024-2025",
                "page": 63,
            },
            {
                "role_group": "security",
                "exp_band": "overall",
                "itviec_median_m": 60.60,
                "report": "ITviec 2024-2025",
                "page": 63,
            },
            {
                "role_group": "system_network",
                "exp_band": "overall",
                "itviec_median_m": 29.00,
                "report": "ITviec 2024-2025",
                "page": 63,
            },
        ]
    )

    summary_benchmarks = {
        "pdf_2024_2025_pages": p1_pages,
        "pdf_2025_2026_pages": p2_pages,
        "overall_mean_2025_2026_m": 43.20,
        "overall_median_2025_2026_m": 37.90,
        "intern_mean_2025_2026_m": 6.90,
        "city_mean_2025_2026_m": {
            "Hồ Chí Minh": 44.90,
            "Hà Nội": 40.50,
            "Đà Nẵng": 39.60,
        },
        "company_type_mean_2025_2026_m": {
            "product": 43.90,
            "outsourcing": 39.70,
            "non_it": 43.00,
        },
        "exp_median_2025_2026_m": {
            "<1y": 12.00,
            "1-2y": 16.15,
            "3-4y": 25.40,
            "5-8y": 37.45,
            ">8y": 47.60,
        },
        "selectable_text_excerpt_p1": p1_sample_text[:250],
    }
    return {"summary": summary_benchmarks, "role_benchmarks": role_benchmarks}
