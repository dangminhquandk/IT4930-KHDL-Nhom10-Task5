"""Zero-leakage 4-block feature engineering pipeline for Task 5a salary prediction."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import OneHotEncoder

from .config import FORBIDDEN_LEAKAGE_COLS, LEVEL_RANK, SEED
from .data_loader import strip_accents

EN_STOPWORDS_RE = re.compile(
    r"\b(?:and|the|with|for|of|in|to|experience|skills|work|team|you|we|will|our|years|requirements?|responsibilities)\b",
    re.I,
)
VI_STOPWORDS_RE = re.compile(
    r"\b(?:va|cac|cua|cho|voi|trong|kinh nghiem|yeu cau|cong viec|ung vien|mo ta|quyen loi|thang|luong)\b",
    re.I,
)

TITLE_SAFE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("kw_intern_trainee", re.compile(r"\b(?:intern|internship|trainee|thuc tap|tts)\b", re.I)),
    ("kw_fresher_junior", re.compile(r"\b(?:fresher|junior|jr|moi tot nghiep|graduate)\b", re.I)),
    ("kw_middle", re.compile(r"\b(?:middle|mid-level|mid level|\bmid\b)\b", re.I)),
    ("kw_senior", re.compile(r"\b(?:senior|sr\.?|cao cap)\b", re.I)),
    ("kw_lead_principal_staff", re.compile(r"\b(?:lead|leader|tech lead|team lead|truong nhom|principal|staff)\b", re.I)),
    ("kw_architect", re.compile(r"\b(?:architect|kien truc su|solution architect)\b", re.I)),
    ("kw_manager_head", re.compile(r"\b(?:manager|head of|truong phong|quan ly)\b", re.I)),
    ("kw_director_chief", re.compile(r"\b(?:director|cto|cio|ciso|cdo|chief|\bvp\b|giam doc)\b", re.I)),
    ("kw_brse_japanese", re.compile(r"\b(?:brse|bridge|tieng nhat|japanese|n1|n2|comtor)\b", re.I)),
    ("kw_ai_ml_data", re.compile(r"\b(?:ai|ml|machine learning|deep learning|llm|genai|data|nlp|cv)\b", re.I)),
    ("kw_devops_cloud_sec", re.compile(r"\b(?:devops|sre|cloud|aws|azure|gcp|kubernetes|security|devsecops)\b", re.I)),
    ("kw_fullstack", re.compile(r"\b(?:fullstack|full-stack|full stack)\b", re.I)),
]


def _identity_tokenizer(tokens: list[str]) -> list[str]:
    return tokens


def _parse_company_size_band(val: object) -> str:
    s = strip_accents(val)
    if not s or s in ("nan", "none"):
        return "unknown"
    nums = [int(x) for x in re.findall(r"\d+", s) if 1 <= int(x) <= 500000]
    if not nums:
        return "unknown"
    # Avoid years like 2022 if followed by 'nhan vien' when a clean range exists; filter 1950-2030 if single
    if len(nums) == 1 and 1980 <= nums[0] <= 2030 and "nhan vien" in s:
        return "unknown"
    hi = max(nums) if len(nums) > 1 else nums[0]
    if hi < 25:
        return "<25"
    if hi < 100:
        return "25-99"
    if hi < 500:
        return "100-499"
    if hi < 1000:
        return "500-999"
    return "1000+"


def _exp_bin_label(exp_val: float, is_missing: bool) -> str:
    if is_missing or np.isnan(exp_val):
        return "missing"
    if exp_val == 0:
        return "0y"
    if exp_val <= 1.0:
        return "0_1y"
    if exp_val <= 2.0:
        return "1_2y"
    if exp_val <= 3.0:
        return "2_3y"
    if exp_val <= 5.0:
        return "3_5y"
    return "5plus_y"


def _compute_english_signals(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    titles = df["title"].fillna("").astype(str) if "title" in df.columns else pd.Series([""] * len(df))
    descs = df["description"].fillna("").astype(str) if "description" in df.columns else pd.Series([""] * len(df))
    reqs = df["requirement"].fillna("").astype(str) if "requirement" in df.columns else pd.Series([""] * len(df))
    ratios = np.zeros(len(df), dtype=float)
    flags = np.zeros(len(df), dtype=float)
    for i, (t, d, r) in enumerate(zip(titles, descs, reqs)):
        txt = f"{t} {d} {r}"
        en_cnt = len(EN_STOPWORDS_RE.findall(txt))
        vi_cnt = len(VI_STOPWORDS_RE.findall(strip_accents(txt)))
        # Non-ASCII Vietnamese character density heuristic
        n_vi_chars = sum(1 for ch in txt if ord(ch) > 127)
        tot_alpha = max(1, sum(1 for ch in txt if ch.isalpha()))
        vi_char_ratio = n_vi_chars / tot_alpha
        ratio = en_cnt / max(1.0, float(en_cnt + vi_cnt))
        if vi_char_ratio > 0.05:
            ratio *= 0.25
        ratios[i] = float(ratio)
        flags[i] = float(1.0 if (ratio >= 0.65 and en_cnt >= 4 and vi_char_ratio < 0.03) else 0.0)
    return ratios, flags


class SalaryFeaturePipeline(BaseEstimator, TransformerMixin):
    """Leakage-free scikit-learn transformer for 4-block salary feature construction.

    Blocks:
      A: Core job metadata (role_group, level_norm, city3, site, experience, is_net)
      B: Company & JD context (company_type, work_mode, company_size_band, n_provinces,
         JD length, English JD detector, inner-OOF smoothed target encodings)
      C: Multi-layer skills (counts, category sums, frequent binary skills >= min_freq,
         TruncatedSVD on TF-IDF skill matrix per L4 Slides 60-68)
      D: Safe seniority & specialty title signals (strictly non-numeric keywords)
    """

    def __init__(
        self,
        blocks: Iterable[str] = ("A", "B", "C", "D"),
        svd_components: int = 12,
        min_skill_freq: int = 15,
        te_smoothing: float = 10.0,
        include_site: bool = True,
        random_state: int = SEED,
    ) -> None:
        self.blocks = tuple(blocks)
        self.svd_components = int(svd_components)
        self.min_skill_freq = int(min_skill_freq)
        self.te_smoothing = float(te_smoothing)
        self.include_site = bool(include_site)
        self.random_state = int(random_state)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray | None = None, groups: np.ndarray | None = None) -> "SalaryFeaturePipeline":
        df = X_df.reset_index(drop=True)
        n = len(df)
        self.feature_names_: list[str] = []

        # --- Block A statistics (in-fold median imputation for experience) ---
        exp_min = pd.to_numeric(df["exp_min_years"], errors="coerce") if "exp_min_years" in df.columns else pd.Series(np.nan, index=df.index)
        exp_max = pd.to_numeric(df["exp_max_years"], errors="coerce") if "exp_max_years" in df.columns else pd.Series(np.nan, index=df.index)
        self.global_exp_min_med_ = float(exp_min.median()) if exp_min.notna().any() else 2.0
        self.global_exp_max_med_ = float(exp_max.median()) if exp_max.notna().any() else 3.0
        self.level_exp_med_ = (
            exp_min.groupby(df["level_norm"].fillna("unknown").astype(str)).median().dropna().to_dict()
        )

        # Categorical encoder for Block A
        block_a_cat_cols = ["role_group", "level_norm", "city3", "exp_bin"]
        if self.include_site:
            block_a_cat_cols.append("site")
        df_a_cat = self._prep_block_a_cats(df)
        self.ohe_a_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.ohe_a_.fit(df_a_cat[block_a_cat_cols])
        self.block_a_cat_cols_ = block_a_cat_cols

        # --- Block B statistics ---
        if "B" in self.blocks:
            df_b_cat = self._prep_block_b_cats(df)
            self.block_b_cat_cols_ = ["company_type", "work_mode_clean", "company_size_band"]
            self.ohe_b_ = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            self.ohe_b_.fit(df_b_cat[self.block_b_cat_cols_])

            # Fit smoothed Empirical Bayes target encodings using inner CV on train fold only
            self.te_pairs_ = [
                ("role_group", "level_norm"),
                ("role_group", "city3"),
                ("role_group", "company_type"),
            ]
            y_arr = np.asarray(y, dtype=float) if y is not None else np.zeros(n, dtype=float)
            self.global_y_mean_ = float(np.mean(y_arr))
            self.te_maps_: dict[tuple[str, str], dict[tuple[str, str], float]] = {}
            for c1, c2 in self.te_pairs_:
                self.te_maps_[(c1, c2)] = self._fit_te_map(df, y_arr, c1, c2)
            # Precompute strict inner-OOF target encodings for training rows
            self._train_oof_te_ = self._compute_inner_oof_te(df, y_arr, groups)
            self._train_index_len_ = n

        # --- Block C statistics (Skills + SVD) ---
        if "C" in self.blocks:
            skills_lists = [list(x) if isinstance(x, (list, tuple, set)) else [] for x in df["skills_all"]]
            # Frequent binary skills
            counts: dict[str, int] = {}
            cats_seen: set[str] = set()
            for sl in skills_lists:
                for sk in set(sl):
                    counts[sk] = counts.get(sk, 0) + 1
            for cd in df["skill_categories"]:
                if isinstance(cd, dict):
                    cats_seen.update(cd.keys())

            self.freq_skills_ = sorted([k for k, v in counts.items() if v >= self.min_skill_freq])
            self.skill_categories_ = sorted(cats_seen)

            self.tfidf_ = TfidfVectorizer(
                lowercase=False,
                tokenizer=_identity_tokenizer,
                token_pattern=None,
                sublinear_tf=True,
                min_df=2,
            )
            non_empty = [sl if sl else ["__NO_SKILL__"] for sl in skills_lists]
            X_tf = self.tfidf_.fit_transform(non_empty)
            n_comp = max(1, min(self.svd_components, X_tf.shape[1] - 1, X_tf.shape[0] - 1))
            self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
            self.svd_.fit(X_tf)
            self.svd_explained_variance_sum_ = float(np.sum(self.svd_.explained_variance_ratio_))
        else:
            self.freq_skills_ = []
            self.skill_categories_ = []
            self.svd_explained_variance_sum_ = 0.0

        # Build feature names once using transform logic on 1st row (with training OOF flag off)
        self._fitting_train_ = False
        X_sample, names = self._transform_with_names(df.iloc[:1], use_train_oof=False)
        self.feature_names_ = names
        leak_hit = set(self.feature_names_) & FORBIDDEN_LEAKAGE_COLS
        assert not leak_hit, f"Leakage columns detected in features: {leak_hit}"
        return self

    def fit_transform(self, X_df: pd.DataFrame, y: np.ndarray | None = None, groups: np.ndarray | None = None) -> np.ndarray:
        self.fit(X_df, y=y, groups=groups)
        df = X_df.reset_index(drop=True)
        X_mat, _ = self._transform_with_names(df, use_train_oof=True)
        return X_mat

    def transform(self, X_df: pd.DataFrame) -> np.ndarray:
        df = X_df.reset_index(drop=True)
        X_mat, _ = self._transform_with_names(df, use_train_oof=False)
        return X_mat

    def transform_df(self, X_df: pd.DataFrame, use_train_oof: bool = False) -> pd.DataFrame:
        df = X_df.reset_index(drop=True)
        X_mat, names = self._transform_with_names(df, use_train_oof=use_train_oof)
        return pd.DataFrame(X_mat, columns=names)

    def _fit_te_map(self, df: pd.DataFrame, y_arr: np.ndarray, c1: str, c2: str) -> dict[tuple[str, str], float]:
        s1 = df[c1].fillna("unknown").astype(str)
        s2 = df[c2].fillna("unknown").astype(str)
        tmp = pd.DataFrame({"k1": s1, "k2": s2, "y": y_arr})
        stats = tmp.groupby(["k1", "k2"])["y"].agg(["count", "mean"])
        m = self.te_smoothing
        gmean = self.global_y_mean_
        out: dict[tuple[str, str], float] = {}
        for idx, row in stats.iterrows():
            cnt, mn = float(row["count"]), float(row["mean"])
            out[(str(idx[0]), str(idx[1]))] = (cnt * mn + m * gmean) / (cnt + m)
        return out

    def _apply_te_map(self, df: pd.DataFrame, c1: str, c2: str, tmap: dict[tuple[str, str], float]) -> np.ndarray:
        s1 = df[c1].fillna("unknown").astype(str)
        s2 = df[c2].fillna("unknown").astype(str)
        gmean = self.global_y_mean_
        return np.array([tmap.get((a, b), gmean) for a, b in zip(s1, s2)], dtype=float)

    def _compute_inner_oof_te(self, df: pd.DataFrame, y_arr: np.ndarray, groups: np.ndarray | None) -> np.ndarray:
        n = len(df)
        out = np.full((n, len(self.te_pairs_)), self.global_y_mean_, dtype=float)
        if n < 10:
            return out
        if groups is not None and len(np.unique(groups)) >= 5:
            splitter = GroupKFold(n_splits=5).split(df, y_arr, groups=groups)
        else:
            splitter = KFold(n_splits=5, shuffle=True, random_state=self.random_state).split(df, y_arr)

        for tr_idx, va_idx in splitter:
            tr_df = df.iloc[tr_idx]
            va_df = df.iloc[va_idx]
            y_tr = y_arr[tr_idx]
            g_tr_mean = float(np.mean(y_tr))
            for j, (c1, c2) in enumerate(self.te_pairs_):
                s1_tr = tr_df[c1].fillna("unknown").astype(str)
                s2_tr = tr_df[c2].fillna("unknown").astype(str)
                tmp = pd.DataFrame({"k1": s1_tr, "k2": s2_tr, "y": y_tr})
                stats = tmp.groupby(["k1", "k2"])["y"].agg(["count", "mean"])
                fmap = {
                    (str(k[0]), str(k[1])): (float(r["count"]) * float(r["mean"]) + self.te_smoothing * g_tr_mean)
                    / (float(r["count"]) + self.te_smoothing)
                    for k, r in stats.iterrows()
                }
                s1_va = va_df[c1].fillna("unknown").astype(str)
                s2_va = va_df[c2].fillna("unknown").astype(str)
                out[va_idx, j] = [fmap.get((a, b), g_tr_mean) for a, b in zip(s1_va, s2_va)]
        return out

    def _prep_block_a_cats(self, df: pd.DataFrame) -> pd.DataFrame:
        exp_raw = pd.to_numeric(df["exp_min_years"], errors="coerce") if "exp_min_years" in df.columns else pd.Series(np.nan, index=df.index)
        exp_bins = [_exp_bin_label(float(v) if pd.notna(v) else np.nan, pd.isna(v)) for v in exp_raw]
        out = pd.DataFrame({
            "role_group": df["role_group"].fillna("other").astype(str),
            "level_norm": df["level_norm"].fillna("unknown").astype(str),
            "city3": df["city3"].fillna("Tỉnh khác / nhiều tỉnh").astype(str),
            "exp_bin": exp_bins,
        })
        if self.include_site:
            out["site"] = df["site"].fillna("unknown").astype(str) if "site" in df.columns else "unknown"
        return out

    def _prep_block_b_cats(self, df: pd.DataFrame) -> pd.DataFrame:
        csize = df["company_size"] if "company_size" in df.columns else pd.Series("", index=df.index)
        return pd.DataFrame({
            "company_type": df["company_type"].fillna("unknown").astype(str) if "company_type" in df.columns else "unknown",
            "work_mode_clean": df["work_mode_clean"].fillna("unknown").astype(str) if "work_mode_clean" in df.columns else "unknown",
            "company_size_band": [_parse_company_size_band(v) for v in csize],
        })

    def _transform_with_names(self, df: pd.DataFrame, use_train_oof: bool) -> tuple[np.ndarray, list[str]]:
        n = len(df)
        parts: list[np.ndarray] = []
        names: list[str] = []

        # === BLOCK A ===
        df_a_cat = self._prep_block_a_cats(df)
        ohe_a_mat = self.ohe_a_.transform(df_a_cat[self.block_a_cat_cols_])
        parts.append(ohe_a_mat)
        names.extend(list(self.ohe_a_.get_feature_names_out(self.block_a_cat_cols_)))

        lv_s = df["level_norm"].fillna("unknown").astype(str)
        lv_rank = np.array([float(LEVEL_RANK.get(lv, -1)) for lv in lv_s], dtype=float)
        lv_unk = (lv_s == "unknown").astype(float).to_numpy()
        exp_min_raw = pd.to_numeric(df["exp_min_years"], errors="coerce") if "exp_min_years" in df.columns else pd.Series(np.nan, index=df.index)
        exp_max_raw = pd.to_numeric(df["exp_max_years"], errors="coerce") if "exp_max_years" in df.columns else pd.Series(np.nan, index=df.index)
        exp_missing = exp_min_raw.isna().astype(float).to_numpy()
        has_exp_range = (exp_min_raw.notna() & exp_max_raw.notna()).astype(float).to_numpy()
        exp_min_imp = np.array([
            float(v) if pd.notna(v) else float(self.level_exp_med_.get(lv, self.global_exp_min_med_))
            for v, lv in zip(exp_min_raw, lv_s)
        ], dtype=float)
        exp_max_imp = np.where(exp_max_raw.notna(), exp_max_raw.astype(float), np.maximum(exp_min_imp, self.global_exp_max_med_))
        is_net = df["is_net"].fillna(False).astype(float).to_numpy() if "is_net" in df.columns else np.zeros(n, dtype=float)

        num_a = np.column_stack([lv_rank, lv_unk, exp_min_imp, exp_missing, exp_max_imp, has_exp_range, is_net])
        parts.append(num_a)
        names.extend(["level_rank", "level_is_unknown", "exp_min_imputed", "exp_missing", "exp_max_imputed", "has_exp_range", "is_net"])

        # === BLOCK B ===
        if "B" in self.blocks:
            df_b_cat = self._prep_block_b_cats(df)
            ohe_b_mat = self.ohe_b_.transform(df_b_cat[self.block_b_cat_cols_])
            parts.append(ohe_b_mat)
            names.extend(list(self.ohe_b_.get_feature_names_out(self.block_b_cat_cols_)))

            n_prov = pd.to_numeric(df["n_provinces"], errors="coerce").fillna(1.0).to_numpy() if "n_provinces" in df.columns else np.ones(n, dtype=float)
            desc_len = df["description"].fillna("").astype(str).str.len() if "description" in df.columns else pd.Series(0, index=df.index)
            req_len = df["requirement"].fillna("").astype(str).str.len() if "requirement" in df.columns else pd.Series(0, index=df.index)
            jd_log_len = np.log1p((desc_len + req_len).to_numpy(dtype=float))
            en_ratio, is_en_jd = _compute_english_signals(df)

            if use_train_oof and hasattr(self, "_train_oof_te_") and n == self._train_index_len_:
                te_mat = self._train_oof_te_
            else:
                te_cols = [self._apply_te_map(df, c1, c2, self.te_maps_[(c1, c2)]) for c1, c2 in self.te_pairs_]
                te_mat = np.column_stack(te_cols)

            num_b = np.column_stack([n_prov, jd_log_len, en_ratio, is_en_jd, te_mat])
            parts.append(num_b)
            names.extend([
                "n_provinces",
                "jd_log_len",
                "english_stopword_ratio",
                "is_english_jd",
                "te_role_level",
                "te_role_city",
                "te_role_company_type",
            ])

        # === BLOCK C ===
        if "C" in self.blocks:
            n_tot = pd.to_numeric(df["n_skills_total"], errors="coerce").fillna(0.0).to_numpy()
            n_tech = pd.to_numeric(df["n_skills_tech"], errors="coerce").fillna(0.0).to_numpy()
            n_req = pd.to_numeric(df["n_skills_required"], errors="coerce").fillna(0.0).to_numpy()
            n_pref = pd.to_numeric(df["n_skills_preferred"], errors="coerce").fillna(0.0).to_numpy()
            n_adv = pd.to_numeric(df["n_skills_advanced"], errors="coerce").fillna(0.0).to_numpy() if "n_skills_advanced" in df.columns else np.zeros(n)
            w_raw = pd.to_numeric(df["total_match_weight"], errors="coerce").to_numpy(dtype=float) if "total_match_weight" in df.columns else n_tot
            w_tot = np.where(np.isnan(w_raw), n_tot, w_raw)
            req_ratio = n_req / np.maximum(1.0, n_tot)
            parts.append(np.column_stack([n_tot, n_tech, n_req, n_pref, n_adv, w_tot, req_ratio]))
            names.extend([
                "n_skills_total",
                "n_skills_tech",
                "n_skills_required",
                "n_skills_preferred",
                "n_skills_advanced",
                "total_match_weight",
                "required_skill_ratio",
            ])

            # Skill categories
            if self.skill_categories_:
                cat_mat = np.zeros((n, len(self.skill_categories_)), dtype=float)
                cat_idx = {c: j for j, c in enumerate(self.skill_categories_)}
                for i, cd in enumerate(df["skill_categories"]):
                    if isinstance(cd, dict):
                        for k, v in cd.items():
                            j = cat_idx.get(str(k))
                            if j is not None:
                                cat_mat[i, j] = float(v)
                parts.append(cat_mat)
                names.extend([f"cat_{c}" for c in self.skill_categories_])

            # Frequent binary skills
            skills_lists = [set(x) if isinstance(x, (list, tuple, set)) else set() for x in df["skills_all"]]
            if self.freq_skills_:
                sk_mat = np.zeros((n, len(self.freq_skills_)), dtype=float)
                sk_idx = {s: j for j, s in enumerate(self.freq_skills_)}
                for i, sset in enumerate(skills_lists):
                    for s in sset:
                        j = sk_idx.get(s)
                        if j is not None:
                            sk_mat[i, j] = 1.0
                parts.append(sk_mat)
                names.extend([f"skill_{s}" for s in self.freq_skills_])

            # SVD on TF-IDF skill matrix
            non_empty = [sorted(sl) if sl else ["__NO_SKILL__"] for sl in skills_lists]
            X_tf = self.tfidf_.transform(non_empty)
            svd_mat = self.svd_.transform(X_tf)
            parts.append(svd_mat)
            names.extend([f"skill_svd_{k}" for k in range(svd_mat.shape[1])])

        # === BLOCK D ===
        if "D" in self.blocks:
            titles_clean = [strip_accents(t) for t in df["title"].fillna("").astype(str)]
            kw_mat = np.zeros((n, len(TITLE_SAFE_PATTERNS)), dtype=float)
            for j, (_, rx) in enumerate(TITLE_SAFE_PATTERNS):
                kw_mat[:, j] = [1.0 if rx.search(t) else 0.0 for t in titles_clean]
            parts.append(kw_mat)
            names.extend([nm for nm, _ in TITLE_SAFE_PATTERNS])

        X_out = np.hstack(parts).astype(float)
        return X_out, names
