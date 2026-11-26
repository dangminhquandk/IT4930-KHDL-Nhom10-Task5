"""Production inference API for Task 6b Streamlit app (stateless, <50 ms/JD)."""

from __future__ import annotations

import re
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import CITY_MAIN, PATHS, ROLE_VN, SAL_MAX_M, SAL_MIN_M
from .data_loader import (
    NON_TECH_CATEGORIES,
    _city_fix,
    infer_level_norm,
    infer_role_group_from_title,
    parse_exp_years_from_text,
    strip_accents,
)
from .salary_models import BlendedQuantileEnsemble, enforce_monotonic_quantiles

DRIVER_LABELS = {
    "level_rank": "Thâm niên cấp bậc (level_rank)",
    "level_is_unknown": "Thiếu nhãn cấp bậc rõ ràng",
    "exp_min_imputed": "Số năm kinh nghiệm yêu cầu",
    "exp_missing": "Không ghi số năm kinh nghiệm",
    "is_english_jd": "JD viết hoàn toàn bằng tiếng Anh",
    "english_stopword_ratio": "Mật độ từ vựng tiếng Anh trong JD",
    "te_role_level": "Mức lương tham chiếu (Vị trí × Cấp bậc)",
    "te_role_city": "Mức lương tham chiếu (Vị trí × Khu vực)",
    "te_role_company_type": "Mức lương tham chiếu (Vị trí × Loại công ty)",
    "n_skills_total": "Tổng số kỹ năng yêu cầu",
    "n_skills_tech": "Số kỹ năng chuyên môn IT",
    "n_skills_required": "Số kỹ năng bắt buộc",
    "total_match_weight": "Trọng số độ sâu kỹ năng",
    "jd_log_len": "Độ chi tiết của bản mô tả công việc",
    "is_net": "Hình thức lương Net",
    "kw_senior": "Từ khóa Senior trong tiêu đề",
    "kw_lead_principal_staff": "Từ khóa Lead/Principal/Staff trong tiêu đề",
    "kw_architect": "Từ khóa Architect trong tiêu đề",
    "kw_manager_head": "Từ khóa Manager/Head trong tiêu đề",
    "kw_intern_trainee": "Từ khóa Intern/Thực tập sinh",
    "kw_fresher_junior": "Từ khóa Fresher/Junior",
}


class _EmbeddedSkillMatcher:
    """Self-contained skill dictionary matcher initialized directly from saved bundle dict."""

    def __init__(self, skills_dict: dict[str, Any]) -> None:
        self.skills = skills_dict.get("skills", [])
        self.ci: dict[str, re.Pattern[str]] = {}
        self.ci_un: dict[str, re.Pattern[str]] = {}
        self.cs: dict[str, re.Pattern[str]] = {}
        self.alias_to_id: dict[str, str] = {}

        b_pre = r"(?<![\w+#])"
        e_suf = r"(?![\w+#])"

        def plain_rx(a: str) -> str:
            body = r"\s+".join(re.escape(x) for x in a.split())
            if a.isascii() and a and a[-1].isalpha() and len(a) > 3:
                body += r"(?:s|es)?"
            return b_pre + body + e_suf

        for s in self.skills:
            sid = str(s["id"])
            self.alias_to_id[sid.lower()] = sid
            ci_pats = [plain_rx(a) for a in s.get("aliases", [])] + list(s.get("rx", []))
            if ci_pats:
                self.ci[sid] = re.compile("|".join(ci_pats), re.I)
            un_pats = [
                plain_rx(strip_accents(a))
                for a in s.get("aliases", [])
                if strip_accents(a) != a
            ]
            if un_pats:
                self.ci_un[sid] = re.compile("|".join(un_pats), re.I)
            cs_pats = [plain_rx(a) for a in s.get("cs", [])] + list(s.get("rxcs", []))
            if cs_pats:
                self.cs[sid] = re.compile("|".join(cs_pats))
            for a in s.get("aliases", []) + s.get("tag", []):
                self.alias_to_id[re.sub(r"\s+", " ", a.lower()).strip()] = sid
                self.alias_to_id[strip_accents(a).strip()] = sid

    def extract_from_text(self, text: str) -> list[str]:
        if not text:
            return []
        un = strip_accents(text)
        out: set[str] = set()
        for sid, rx in self.ci.items():
            if rx.search(text):
                out.add(sid)
        for sid, rx in self.ci_un.items():
            if sid not in out and rx.search(un):
                out.add(sid)
        for sid, rx in self.cs.items():
            if sid not in out and rx.search(text):
                out.add(sid)
        return sorted(out)

    def normalize_list(self, raw_skills: list[str] | None) -> list[str]:
        if not raw_skills:
            return []
        out: set[str] = set()
        for item in raw_skills:
            k = re.sub(r"\s+", " ", str(item).lower()).strip()
            if not k:
                continue
            if k in self.alias_to_id:
                out.add(self.alias_to_id[k])
            elif strip_accents(k) in self.alias_to_id:
                out.add(self.alias_to_id[strip_accents(k)])
            else:
                out.update(self.extract_from_text(str(item)))
        return sorted(out)


def _human_driver_name(fname: str) -> str:
    if fname in DRIVER_LABELS:
        return DRIVER_LABELS[fname]
    if fname.startswith("skill_"):
        return f"Kỹ năng: {fname.replace('skill_', '').upper()}"
    if fname.startswith("role_group_"):
        rg = fname.replace("role_group_", "")
        return f"Nhóm vị trí: {ROLE_VN.get(rg, rg)}"
    if fname.startswith("level_norm_"):
        return f"Cấp bậc: {fname.replace('level_norm_', '')}"
    if fname.startswith("site_"):
        return f"Nguồn đăng: {fname.replace('site_', '')}"
    if fname.startswith("city3_"):
        return f"Khu vực: {fname.replace('city3_', '')}"
    if fname.startswith("company_type_"):
        return f"Loại công ty: {fname.replace('company_type_', '')}"
    if fname.startswith("cat_"):
        return f"Số kỹ năng nhóm {fname.replace('cat_', '')}"
    return fname


class SalaryIntervalPredictor:
    """Stateless salary interval predictor [P10, P50, P90] for Task 6b Streamlit integration."""

    def __init__(self, bundle_path: str | Path | None = None, bundle: dict[str, Any] | None = None) -> None:
        if bundle is not None:
            self.bundle = bundle
        else:
            bpath = Path(bundle_path) if bundle_path is not None else (PATHS.models_dir / "salary_model_bundle.joblib")
            self.bundle = joblib.load(bpath)

        self.pipeline = self.bundle["feature_pipeline"]
        self.model = self.bundle["primary_model"]
        self.site_weights = self.bundle.get("site_weights", {"itviec": 0.646, "careerviet": 0.188, "vietnamworks": 0.150, "topdev": 0.016})
        self.skill_cat_map = self.bundle.get("skill_cat_map", {})
        self.itviec_role_benchmarks = self.bundle.get("itviec_role_benchmarks", {})
        self.matcher = _EmbeddedSkillMatcher(self.bundle.get("skills_dict", {}))

        # Locate LightGBM P50 estimator for ultra-fast native C++ TreeSHAP pred_contrib
        base_m = self.model.model_ if hasattr(self.model, "model_") else self.model
        if isinstance(base_m, BlendedQuantileEnsemble):
            self._lgbm_p50 = base_m.lgb_.models_[0.50]
        elif hasattr(base_m, "models_"):
            self._lgbm_p50 = base_m.models_[0.50]
        else:
            self._lgbm_p50 = None

    def _build_feature_row(
        self,
        role_group: str,
        level_norm: str,
        exp_min_years: float | None,
        exp_max_years: float | None,
        city: str,
        skills: list[str],
        work_mode: str,
        company_type: str,
        title: str,
        site: str,
        is_net: bool,
        jd_text: str,
        is_english_jd: bool | None,
    ) -> pd.DataFrame:
        cg = _city_fix(np.nan, city)
        city3 = cg if cg in CITY_MAIN else "Tỉnh khác / nhiều tỉnh"

        cats: dict[str, int] = {}
        tech_cnt = 0
        for sid in skills:
            c = str(self.skill_cat_map.get(sid, "other"))
            cats[c] = cats.get(c, 0) + 1
            if c not in NON_TECH_CATEGORIES:
                tech_cnt += 1

        desc_txt = jd_text if jd_text else title
        if is_english_jd is True and len(desc_txt) < 40:
            desc_txt = (
                f"{title} We are looking for an experienced engineer with strong skills in "
                + ", ".join(skills)
                + ". You will work with the team to design, build and maintain scalable systems."
            )

        return pd.DataFrame([{
            "role_group": role_group or "other",
            "level_norm": level_norm or "unknown",
            "exp_min_years": np.nan if exp_min_years is None else float(exp_min_years),
            "exp_max_years": np.nan if exp_max_years is None else float(exp_max_years),
            "city3": city3,
            "site": site,
            "company_type": company_type or "unknown",
            "work_mode_clean": work_mode or "unknown",
            "company_size": "",
            "n_provinces": 1,
            "title": title or f"{level_norm} {role_group}",
            "description": desc_txt,
            "requirement": "",
            "is_net": bool(is_net),
            "skills_all": skills,
            "skill_categories": cats,
            "n_skills_total": len(skills),
            "n_skills_tech": tech_cnt,
            "n_skills_required": len(skills),
            "n_skills_preferred": 0,
            "n_skills_advanced": 0,
            "total_match_weight": float(len(skills)),
        }])

    def _predict_single_df(
        self,
        row_df: pd.DataFrame,
        site: str,
        skills: list[str],
        warnings_list: list[str],
        inferred_inputs: dict[str, Any],
        t0: float,
    ) -> dict[str, Any]:
        # Support market_blend weighted marginalization across job portals cleanly
        if site == "market_blend":
            sites = list(self.site_weights.keys())
            weights = np.array([self.site_weights[s] for s in sites], dtype=float)
            weights /= np.sum(weights)
            batch_df = pd.concat([row_df.assign(site=s) for s in sites], ignore_index=True)
            X_batch = self.pipeline.transform(batch_df)
            preds_batch = self.model.predict_quantiles(X_batch)
            preds_m = enforce_monotonic_quantiles((weights @ preds_batch).reshape(1, 3))[0]
            X_explain = (weights @ X_batch).reshape(1, -1)
        else:
            X_single = self.pipeline.transform(row_df)
            preds_m = self.model.predict_quantiles(X_single)[0]
            X_explain = X_single

        p10_m, p50_m, p90_m = float(preds_m[0]), float(preds_m[1]), float(preds_m[2])
        width_m = float(max(0.0, p90_m - p10_m))

        # Ultra-fast native LightGBM TreeSHAP contributions (< 1 ms)
        top_pos: list[dict[str, Any]] = []
        top_neg: list[dict[str, Any]] = []
        if self._lgbm_p50 is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                contribs = self._lgbm_p50.predict(X_explain, pred_contrib=True)[0][:-1]
            fnames = self.pipeline.feature_names_
            order_pos = np.argsort(-contribs)
            order_neg = np.argsort(contribs)
            for idx in order_pos[:4]:
                if contribs[idx] > 0.005:
                    top_pos.append({
                        "feature": fnames[idx],
                        "label": _human_driver_name(fnames[idx]),
                        "log_impact": round(float(contribs[idx]), 4),
                        "approx_pct": round(float((np.exp(contribs[idx]) - 1.0) * 100.0), 1),
                    })
            for idx in order_neg[:4]:
                if contribs[idx] < -0.005:
                    top_neg.append({
                        "feature": fnames[idx],
                        "label": _human_driver_name(fnames[idx]),
                        "log_impact": round(float(contribs[idx]), 4),
                        "approx_pct": round(float((np.exp(contribs[idx]) - 1.0) * 100.0), 1),
                    })

        # Confidence tier heuristic from input completeness & relative interval ratio
        rel_width = width_m / max(p50_m, 1.0)
        if inferred_inputs["level_norm"] != "unknown" and len(skills) >= 3 and rel_width <= 0.85:
            conf = "Cao"
        elif inferred_inputs["level_norm"] != "unknown" or len(skills) >= 2:
            conf = "Trung bình"
        else:
            conf = "Thấp (nên bổ sung cấp bậc & kỹ năng)"

        rg = inferred_inputs["role_group"]
        latency_ms = float((time.perf_counter() - t0) * 1000.0)
        return {
            "p10_m": round(p10_m, 2),
            "p50_m": round(p50_m, 2),
            "p90_m": round(p90_m, 2),
            "interval_width_m": round(width_m, 2),
            "currency": "triệu VND/tháng",
            "confidence_tier": conf,
            "inferred_inputs": inferred_inputs,
            "extracted_skills": skills,
            "top_positive_drivers": top_pos[:3],
            "top_negative_drivers": top_neg[:3],
            "itviec_benchmark_m": self.itviec_role_benchmarks.get(rg),
            "warnings": warnings_list,
            "latency_ms": round(latency_ms, 2),
        }

    def predict_from_structured(
        self,
        role_group: str,
        level_norm: str = "unknown",
        exp_min_years: float | None = None,
        city: str = "Hồ Chí Minh",
        skills: list[str] | None = None,
        work_mode: str = "unknown",
        company_type: str = "unknown",
        title: str = "",
        site: str = "market_blend",
        is_net: bool = False,
        is_english_jd: bool | None = None,
    ) -> dict[str, Any]:
        """Predict salary [P10, P50, P90] from structured form fields."""
        t0 = time.perf_counter()
        warnings_list: list[str] = []
        norm_skills = self.matcher.normalize_list(skills)
        if not norm_skills:
            warnings_list.append("Chưa có kỹ năng chuẩn hóa — khoảng dự đoán rộng hơn.")
        if level_norm == "unknown":
            warnings_list.append("Chưa chọn cấp bậc — mô hình suy diễn từ kinh nghiệm và tiêu đề.")

        cg = _city_fix(np.nan, city)
        city3 = cg if cg in CITY_MAIN else "Tỉnh khác / nhiều tỉnh"
        row_df = self._build_feature_row(
            role_group=role_group,
            level_norm=level_norm,
            exp_min_years=exp_min_years,
            exp_max_years=None,
            city=city,
            skills=norm_skills,
            work_mode=work_mode,
            company_type=company_type,
            title=title,
            site=site,
            is_net=is_net,
            jd_text="",
            is_english_jd=is_english_jd,
        )
        inferred = {
            "role_group": role_group,
            "level_norm": level_norm,
            "exp_min_years": exp_min_years,
            "city3": city3,
            "site": site,
            "company_type": company_type,
            "work_mode_clean": work_mode,
            "is_net": is_net,
        }
        return self._predict_single_df(row_df, site, norm_skills, warnings_list, inferred, t0)

    def predict_from_raw_jd(
        self,
        jd_text: str,
        title: str = "",
        city: str = "",
        exp_min_years: float | None = None,
        level_norm: str = "unknown",
        work_mode: str = "unknown",
        company_type: str = "unknown",
        site: str = "market_blend",
        is_net: bool = False,
    ) -> dict[str, Any]:
        """Predict salary [P10, P50, P90] directly from raw JD text (stateless, zero disk writes)."""
        t0 = time.perf_counter()
        warnings_list: list[str] = []
        full_text = f"{title}\n{jd_text}".strip()
        skills = self.matcher.extract_from_text(full_text)

        exp_parsed, exp_max_parsed = parse_exp_years_from_text(full_text)
        eff_exp = float(exp_min_years) if exp_min_years is not None else (float(exp_parsed) if pd.notna(exp_parsed) else None)
        eff_exp_max = float(exp_max_parsed) if pd.notna(exp_max_parsed) else None

        eff_role = infer_role_group_from_title(title or full_text[:180], "", "|".join(skills))
        if level_norm == "unknown":
            eff_level, _ = infer_level_norm(title, "", eff_exp)
        else:
            eff_level = level_norm

        eff_city = city
        if not eff_city:
            low = strip_accents(full_text)
            if "ho chi minh" in low or "hcm" in low or "saigon" in low:
                eff_city = "Hồ Chí Minh"
            elif "ha noi" in low or "hanoi" in low:
                eff_city = "Hà Nội"
            elif "da nang" in low:
                eff_city = "Đà Nẵng"
            else:
                eff_city = "Hồ Chí Minh"
                warnings_list.append("Không tìm thấy địa điểm trong JD — tạm dùng mặt bằng TP.HCM.")

        eff_wm = work_mode
        if eff_wm == "unknown":
            low = full_text.lower()
            if re.search(r"\bremote\b|làm việc từ xa", low):
                eff_wm = "remote"
            elif "hybrid" in low:
                eff_wm = "hybrid"
            else:
                eff_wm = "onsite"

        eff_net = bool(is_net or re.search(r"\bnet\b", full_text.lower()))
        if not skills:
            warnings_list.append("Không trích xuất được từ khóa kỹ năng khớp từ điển 203 kỹ năng.")
        if eff_level == "unknown":
            warnings_list.append("Không xác định được cấp bậc từ tiêu đề/kinh nghiệm — khoảng dự đoán mở rộng.")

        cg = _city_fix(np.nan, eff_city)
        city3 = cg if cg in CITY_MAIN else "Tỉnh khác / nhiều tỉnh"

        row_df = self._build_feature_row(
            role_group=eff_role,
            level_norm=eff_level,
            exp_min_years=eff_exp,
            exp_max_years=eff_exp_max,
            city=eff_city,
            skills=skills,
            work_mode=eff_wm,
            company_type=company_type,
            title=title or full_text[:120],
            site=site,
            is_net=eff_net,
            jd_text=jd_text,
            is_english_jd=None,
        )
        inferred = {
            "role_group": eff_role,
            "level_norm": eff_level,
            "exp_min_years": eff_exp,
            "city3": city3,
            "site": site,
            "company_type": company_type,
            "work_mode_clean": eff_wm,
            "is_net": eff_net,
        }
        return self._predict_single_df(row_df, site, skills, warnings_list, inferred, t0)
