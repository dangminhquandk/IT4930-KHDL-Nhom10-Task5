"""5-tier salary quantile prediction models, Blended Ensemble, CQR calibration, and L7 diagnostic curves."""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import sparse
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, QuantileRegressor, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .config import ALPHA_INTERVAL, N_INNER_FOLDS, QUANTILES, SAL_MAX_M, SAL_MIN_M, SEED


def enforce_monotonic_quantiles(preds_m: np.ndarray) -> np.ndarray:
    """Clip predictions to [SAL_MIN_M, SAL_MAX_M] and guarantee p10 <= p50 <= p90."""
    arr = np.asarray(preds_m, dtype=float)
    clipped = np.clip(arr, SAL_MIN_M, SAL_MAX_M)
    return np.maximum.accumulate(clipped, axis=1)


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def winkler_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float = ALPHA_INTERVAL) -> float:
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = np.maximum(0.0, hi - lo)
    below = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    above = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return float(np.mean(width + below + above))


def _make_splitter(n: int, n_splits: int, groups: np.ndarray | None, seed: int = SEED):
    if groups is not None and len(np.unique(groups)) >= n_splits:
        return list(GroupKFold(n_splits=n_splits).split(np.zeros(n), groups=groups))
    k = min(n_splits, max(2, n))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n)))


def _oof_residual_quantiles(
    fit_predict_fn,
    X: np.ndarray,
    y_log: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int = N_INNER_FOLDS,
) -> tuple[np.ndarray, float]:
    n = len(y_log)
    oof_pred = np.zeros(n, dtype=float)
    for tr, va in _make_splitter(n, n_splits, groups):
        oof_pred[va] = fit_predict_fn(X[tr], y_log[tr], X[va])
    res = y_log - oof_pred
    res_q = np.quantile(res, QUANTILES)
    smearing = float(np.mean(np.exp(np.clip(res, -2.5, 2.5))))
    return res_q, smearing


class HierarchicalCellMedianModel(BaseEstimator):
    """Tier 0 Baseline: Hierarchical empirical log-quantiles (P10/P50/P90) with backoff cascade."""

    def __init__(self, min_samples: int = 8) -> None:
        self.min_samples = int(min_samples)

    def fit(self, X_df: pd.DataFrame, y_log: np.ndarray, groups: np.ndarray | None = None) -> "HierarchicalCellMedianModel":
        y = np.asarray(y_log, dtype=float)
        df = pd.DataFrame({
            "role_group": X_df["role_group"].fillna("other").astype(str).to_numpy(),
            "level_norm": X_df["level_norm"].fillna("unknown").astype(str).to_numpy(),
            "site": X_df["site"].fillna("unknown").astype(str).to_numpy() if "site" in X_df.columns else "unknown",
            "y": y,
        })
        self.global_q_ = np.quantile(y, QUANTILES)
        self.levels_cols_ = [
            ("role_group", "level_norm", "site"),
            ("role_group", "level_norm"),
            ("level_norm", "site"),
            ("role_group", "site"),
            ("role_group",),
            ("level_norm",),
        ]
        self.tables_: list[dict[tuple[str, ...], np.ndarray]] = []
        for cols in self.levels_cols_:
            tbl: dict[tuple[str, ...], np.ndarray] = {}
            for key, grp in df.groupby(list(cols)):
                if len(grp) >= self.min_samples:
                    k_tup = key if isinstance(key, tuple) else (str(key),)
                    tbl[tuple(str(x) for x in k_tup)] = np.quantile(grp["y"].to_numpy(), QUANTILES)
            self.tables_.append(tbl)
        return self

    def predict_log_quantiles(self, X_df: pd.DataFrame) -> np.ndarray:
        n = len(X_df)
        out = np.tile(self.global_q_, (n, 1))
        roles = X_df["role_group"].fillna("other").astype(str).to_numpy()
        levels = X_df["level_norm"].fillna("unknown").astype(str).to_numpy()
        sites = X_df["site"].fillna("unknown").astype(str).to_numpy() if "site" in X_df.columns else np.array(["unknown"] * n)

        for i in range(n):
            row_map = {"role_group": roles[i], "level_norm": levels[i], "site": sites[i]}
            for cols, tbl in zip(self.levels_cols_, self.tables_):
                key = tuple(row_map[c] for c in cols)
                if key in tbl:
                    out[i] = tbl[key]
                    break
        return out

    def predict_quantiles(self, X_df: pd.DataFrame) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X_df)))


class LinearResidualQuantileModel(BaseEstimator):
    """Tier 1 Linear regression family (OLS / Ridge / LASSO) on log-salary + OOF residual quantiles."""

    def __init__(self, kind: str = "ridge", random_state: int = SEED) -> None:
        self.kind = kind
        self.random_state = int(random_state)

    def _fit_single(self, X_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[StandardScaler, Any]:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_tr)
        if self.kind == "ols":
            # Solve regularized tiny ridge-0 / lstsq and store coefficients
            X_aug = np.column_stack([np.ones(len(Xs)), Xs])
            coef_all, _, rank, sv = np.linalg.lstsq(X_aug, y_tr, rcond=None)
            return scaler, ("ols", float(coef_all[0]), coef_all[1:], int(rank), sv)
        if self.kind == "ridge":
            m = Ridge(alpha=float(alpha), random_state=self.random_state)
            m.fit(Xs, y_tr)
            return scaler, m
        if self.kind == "lasso":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = Lasso(alpha=float(alpha), max_iter=6000, tol=1e-4, random_state=self.random_state)
                m.fit(Xs, y_tr)
            return scaler, m
        raise ValueError(f"Unknown linear kind: {self.kind}")

    @staticmethod
    def _predict_single(scaler: StandardScaler, model_obj: Any, X_te: np.ndarray) -> np.ndarray:
        Xs = scaler.transform(X_te)
        if isinstance(model_obj, tuple) and model_obj[0] == "ols":
            _, intercept, coef, _, _ = model_obj
            return intercept + Xs @ coef
        return model_obj.predict(Xs)

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "LinearResidualQuantileModel":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)
        n = len(y)

        if self.kind == "ols":
            self.best_alpha_ = 0.0
        elif self.kind == "ridge":
            grid = np.logspace(-0.5, 3.8, 18)
            splits = _make_splitter(n, N_INNER_FOLDS, groups, self.random_state)
            best_loss, best_a = np.inf, float(grid[0])
            for a in grid:
                losses = []
                for tr, va in splits:
                    sc, m = self._fit_single(X_arr[tr], y[tr], float(a))
                    pred = self._predict_single(sc, m, X_arr[va])
                    losses.append(np.mean(np.abs(np.exp(y[va]) - np.exp(np.clip(pred, -2, 6.5)))))
                score = float(np.mean(losses))
                if score < best_loss:
                    best_loss, best_a = score, float(a)
            self.best_alpha_ = best_a
        elif self.kind == "lasso":
            grid = np.logspace(-3.3, -0.5, 16)
            splits = _make_splitter(n, N_INNER_FOLDS, groups, self.random_state)
            best_loss, best_a = np.inf, float(grid[0])
            for a in grid:
                losses = []
                for tr, va in splits:
                    sc, m = self._fit_single(X_arr[tr], y[tr], float(a))
                    pred = self._predict_single(sc, m, X_arr[va])
                    losses.append(np.mean(np.abs(np.exp(y[va]) - np.exp(np.clip(pred, -2, 6.5)))))
                score = float(np.mean(losses))
                if score < best_loss:
                    best_loss, best_a = score, float(a)
            self.best_alpha_ = best_a
        else:
            raise ValueError(self.kind)

        def _fp(xtr, ytr, xva):
            sc, m = self._fit_single(xtr, ytr, self.best_alpha_)
            return self._predict_single(sc, m, xva)

        splits_oof = _make_splitter(n, N_INNER_FOLDS, groups, self.random_state)
        oof_center = np.zeros(n, dtype=float)
        for tr, va in splits_oof:
            oof_center[va] = _fp(X_arr[tr], y[tr], X_arr[va])
        res = y - oof_center
        self.res_q_ = np.quantile(res, QUANTILES)
        self.smearing_ = float(np.mean(np.exp(np.clip(res, -2.5, 2.5))))
        self.inner_oof_preds_ = oof_center[:, None] + self.res_q_[None, :]
        self.scaler_, self.model_ = self._fit_single(X_arr, y, self.best_alpha_)

        if self.kind == "ols":
            _, _, coef, rank, sv = self.model_
            sv_pos = sv[sv > 1e-12]
            cond_num = float((sv[0] / sv_pos[-1]) ** 2) if len(sv_pos) > 0 else float("inf")
            self.diagnostics_ = {
                "rank": rank,
                "n_features": int(X_arr.shape[1]),
                "cond_ATA": cond_num,
                "max_abs_coef": float(np.max(np.abs(coef))),
                "smearing_factor": self.smearing_,
            }
            self.coefs_ = coef
        else:
            self.coefs_ = np.asarray(self.model_.coef_, dtype=float)
            self.diagnostics_ = {
                "best_alpha": self.best_alpha_,
                "n_nonzero_coefs": int(np.sum(np.abs(self.coefs_) > 1e-6)),
                "n_features": int(X_arr.shape[1]),
                "smearing_factor": self.smearing_,
            }
        return self

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        center = self._predict_single(self.scaler_, self.model_, np.asarray(X, dtype=float))
        return center[:, None] + self.res_q_[None, :]

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


class LinearQuantileRegressorModel(BaseEstimator):
    """Tier 1 Direct L1 QuantileRegressor (tau in {0.10, 0.50, 0.90}) optimizing Pinball Loss."""

    def __init__(self, random_state: int = SEED, tune: bool = True, fixed_alphas: dict[float, float] | None = None) -> None:
        self.random_state = int(random_state)
        self.tune = bool(tune)
        self.fixed_alphas = fixed_alphas

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "LinearQuantileRegressorModel":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)
        n = len(y)
        splits = _make_splitter(n, N_INNER_FOLDS, groups, self.random_state)

        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X_arr)
        self.best_alphas_: dict[float, float] = {}
        self.models_: dict[float, QuantileRegressor] = {}
        self.inner_oof_preds_ = np.zeros((n, len(QUANTILES)), dtype=float)
        alpha_grid = [0.008, 0.03]

        for j, q in enumerate(QUANTILES):
            if not self.tune and self.fixed_alphas is not None and q in self.fixed_alphas:
                best_a = float(self.fixed_alphas[q])
                best_oof = np.zeros(n, dtype=float)
                for tr, va in splits:
                    sc_i = StandardScaler()
                    m = QuantileRegressor(quantile=q, alpha=best_a, solver="highs").fit(sc_i.fit_transform(X_arr[tr]), y[tr])
                    best_oof[va] = m.predict(sc_i.transform(X_arr[va]))
            elif not self.tune:
                best_a = 0.015
                best_oof = np.zeros(n, dtype=float)
                for tr, va in splits:
                    sc_i = StandardScaler()
                    m = QuantileRegressor(quantile=q, alpha=best_a, solver="highs").fit(sc_i.fit_transform(X_arr[tr]), y[tr])
                    best_oof[va] = m.predict(sc_i.transform(X_arr[va]))
            else:
                best_loss, best_a, best_oof = np.inf, alpha_grid[0], np.zeros(n, dtype=float)
                for a in alpha_grid:
                    cand_oof = np.zeros(n, dtype=float)
                    for tr, va in splits:
                        sc_i = StandardScaler()
                        X_tr_s = sc_i.fit_transform(X_arr[tr])
                        X_va_s = sc_i.transform(X_arr[va])
                        m = QuantileRegressor(quantile=q, alpha=a, solver="highs")
                        m.fit(X_tr_s, y[tr])
                        cand_oof[va] = m.predict(X_va_s)
                    score = pinball_loss(y, cand_oof, q)
                    if score < best_loss:
                        best_loss, best_a, best_oof = score, a, cand_oof
            self.best_alphas_[q] = best_a
            self.inner_oof_preds_[:, j] = best_oof
            m_full = QuantileRegressor(quantile=q, alpha=best_a, solver="highs")
            m_full.fit(Xs, y)
            self.models_[q] = m_full
        return self

    def clone_fixed(self) -> "LinearQuantileRegressorModel":
        return LinearQuantileRegressorModel(self.random_state, tune=False, fixed_alphas=dict(self.best_alphas_))

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler_.transform(np.asarray(X, dtype=float))
        cols = [self.models_[q].predict(Xs) for q in QUANTILES]
        return np.column_stack(cols)

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


class DecisionTreeQuantileModel(BaseEstimator):
    """Tier 2 DecisionTreeRegressor with inner CV depth selection & smoothed empirical leaf quantiles."""

    def __init__(self, random_state: int = SEED) -> None:
        self.random_state = int(random_state)

    def _fit_leaf_quantiles(self, tree: DecisionTreeRegressor, X_tr: np.ndarray, y_tr: np.ndarray) -> dict[int, np.ndarray]:
        g_q = np.quantile(y_tr, QUANTILES)
        leaf_ids = tree.apply(X_tr)
        leaf_q: dict[int, np.ndarray] = {}
        for lid in np.unique(leaf_ids):
            vals = y_tr[leaf_ids == lid]
            emp = np.quantile(vals, QUANTILES)
            w = len(vals) / (len(vals) + 4.0)
            leaf_q[int(lid)] = w * emp + (1.0 - w) * g_q
        return leaf_q

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "DecisionTreeQuantileModel":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)
        splits = _make_splitter(len(y), N_INNER_FOLDS, groups, self.random_state)

        best_score = np.inf
        self.best_params_ = {"max_depth": 5, "min_samples_leaf": 15}
        for depth in (3, 5, 7, 9):
            for min_leaf in (12, 20, 32):
                fold_losses = []
                for tr, va in splits:
                    dt = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=min_leaf, random_state=self.random_state)
                    dt.fit(X_arr[tr], y[tr])
                    lq = self._fit_leaf_quantiles(dt, X_arr[tr], y[tr])
                    gq = np.quantile(y[tr], QUANTILES)
                    va_lids = dt.apply(X_arr[va])
                    preds = np.array([lq.get(int(lid), gq) for lid in va_lids])
                    fold_losses.append(np.mean([pinball_loss(y[va], preds[:, j], q) for j, q in enumerate(QUANTILES)]))
                sc = float(np.mean(fold_losses))
                if sc < best_score:
                    best_score = sc
                    self.best_params_ = {"max_depth": depth, "min_samples_leaf": min_leaf}

        self.tree_ = DecisionTreeRegressor(**self.best_params_, random_state=self.random_state)
        self.tree_.fit(X_arr, y)
        self.global_q_ = np.quantile(y, QUANTILES)
        self.leaf_q_ = self._fit_leaf_quantiles(self.tree_, X_arr, y)
        return self

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        lids = self.tree_.apply(np.asarray(X, dtype=float))
        return np.array([self.leaf_q_.get(int(lid), self.global_q_) for lid in lids], dtype=float)

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


class QuantileRandomForestModel(BaseEstimator):
    """Tier 2 Meinshausen Quantile Random Forest with fast sparse weighted-CDF evaluation."""

    def __init__(self, n_estimators: int = 250, random_state: int = SEED, tune: bool = True, fixed_params: dict[str, Any] | None = None) -> None:
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.tune = bool(tune)
        self.fixed_params = fixed_params

    def _fit_rf_weights(self, rf: RandomForestRegressor, X_tr: np.ndarray, y_tr: np.ndarray):
        order = np.argsort(y_tr)
        y_sorted = y_tr[order]
        leaves = rf.apply(X_tr)[order]  # shape (n_tr, n_trees)
        n_tr, n_trees = leaves.shape

        # Build sparse matrix mapping (tree, leaf_id) -> normalized weight vector over sorted train rows
        rows_list, cols_list, data_list = [], [], []
        self_tree_maps = []
        col_offset = 0
        for t in range(n_trees):
            t_leaves = leaves[:, t]
            uniq_lids, inv = np.unique(t_leaves, return_inverse=True)
            counts = np.bincount(inv).astype(float)
            weights = 1.0 / (n_trees * counts[inv])
            rows_list.append(np.arange(n_tr))
            cols_list.append(col_offset + inv)
            data_list.append(weights)
            self_tree_maps.append({int(lid): col_offset + idx for idx, lid in enumerate(uniq_lids)})
            col_offset += len(uniq_lids)

        W_leaf_to_sample = sparse.csc_matrix(
            (np.concatenate(data_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
            shape=(n_tr, col_offset),
        ).T.tocsr()  # shape (n_total_leaves, n_tr)
        return y_sorted, W_leaf_to_sample, self_tree_maps

    def _predict_with_cache(
        self,
        rf: RandomForestRegressor,
        y_sorted: np.ndarray,
        W_leaf_to_sample: sparse.csr_matrix,
        tree_maps: list[dict[int, int]],
        X_te: np.ndarray,
    ) -> np.ndarray:
        leaves_te = rf.apply(X_te)
        n_te, n_trees = leaves_te.shape
        r_idx, c_idx, vals = [], [], []
        for t in range(n_trees):
            tmap = tree_maps[t]
            t_col = [tmap.get(int(lid), -1) for lid in leaves_te[:, t]]
            for i, col_id in enumerate(t_col):
                if col_id >= 0:
                    r_idx.append(i)
                    c_idx.append(col_id)
                    vals.append(1.0)
        Q_sel = sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(n_te, W_leaf_to_sample.shape[0]))
        sample_w = (Q_sel @ W_leaf_to_sample).toarray()  # (n_te, n_tr)
        row_sums = sample_w.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        cdf = np.cumsum(sample_w / row_sums, axis=1)
        out = np.zeros((n_te, len(QUANTILES)), dtype=float)
        for j, q in enumerate(QUANTILES):
            idx = np.argmax(cdf >= q, axis=1)
            out[:, j] = y_sorted[idx]
        return out

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "QuantileRandomForestModel":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)
        n = len(y)
        splits = _make_splitter(n, N_INNER_FOLDS, groups, self.random_state)
        self.inner_oof_preds_ = np.zeros((n, len(QUANTILES)), dtype=float)

        if not self.tune:
            self.best_params_ = dict(self.fixed_params) if self.fixed_params is not None else {"min_samples_leaf": 4, "max_features": 0.45}
            for tr, va in splits:
                rf = RandomForestRegressor(
                    n_estimators=100,
                    min_samples_leaf=self.best_params_["min_samples_leaf"],
                    max_features=self.best_params_["max_features"],
                    random_state=self.random_state,
                    n_jobs=-1,
                )
                rf.fit(X_arr[tr], y[tr])
                ys, W, tmaps = self._fit_rf_weights(rf, X_arr[tr], y[tr])
                self.inner_oof_preds_[va] = self._predict_with_cache(rf, ys, W, tmaps, X_arr[va])
        else:
            best_score = np.inf
            self.best_params_ = {"min_samples_leaf": 6, "max_features": 0.50}
            cands = [
                {"min_samples_leaf": 3, "max_features": 0.40},
                {"min_samples_leaf": 6, "max_features": 0.50},
                {"min_samples_leaf": 10, "max_features": 0.40},
            ]
            for cand in cands:
                cand_oof = np.zeros((n, len(QUANTILES)), dtype=float)
                for tr, va in splits:
                    rf = RandomForestRegressor(
                        n_estimators=100,
                        min_samples_leaf=cand["min_samples_leaf"],
                        max_features=cand["max_features"],
                        random_state=self.random_state,
                        n_jobs=-1,
                    )
                    rf.fit(X_arr[tr], y[tr])
                    ys, W, tmaps = self._fit_rf_weights(rf, X_arr[tr], y[tr])
                    cand_oof[va] = self._predict_with_cache(rf, ys, W, tmaps, X_arr[va])
                sc = float(np.mean([pinball_loss(y, cand_oof[:, j], q) for j, q in enumerate(QUANTILES)]))
                if sc < best_score:
                    best_score = sc
                    self.best_params_ = cand
                    self.inner_oof_preds_ = cand_oof

        self.rf_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.best_params_["min_samples_leaf"],
            max_features=self.best_params_["max_features"],
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.rf_.fit(X_arr, y)
        self.y_sorted_, self.W_leaf_to_sample_, self.tree_maps_ = self._fit_rf_weights(self.rf_, X_arr, y)
        return self

    def clone_fixed(self) -> "QuantileRandomForestModel":
        return QuantileRandomForestModel(self.n_estimators, self.random_state, tune=False, fixed_params=dict(self.best_params_))

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        return self._predict_with_cache(
            self.rf_, self.y_sorted_, self.W_leaf_to_sample_, self.tree_maps_, np.asarray(X, dtype=float)
        )

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


class LightGBMQuantileModel(BaseEstimator):
    """Tier 3 LightGBM Quantile Regression for tau in {0.10, 0.50, 0.90} with inner GroupKFold tuning."""

    def __init__(self, random_state: int = SEED, tune: bool = True, fixed_params: dict[float, dict[str, Any]] | None = None) -> None:
        self.random_state = int(random_state)
        self.tune = bool(tune)
        self.fixed_params = fixed_params

    def _fit_one(self, X_tr: np.ndarray, y_tr: np.ndarray, q: float, params: dict[str, Any]) -> LGBMRegressor:
        m = LGBMRegressor(
            objective="quantile",
            alpha=float(q),
            n_estimators=int(params["n_estimators"]),
            learning_rate=float(params["learning_rate"]),
            num_leaves=int(params["num_leaves"]),
            min_child_samples=int(params["min_child_samples"]),
            max_bin=63,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=float(params["reg_alpha"]),
            reg_lambda=float(params["reg_lambda"]),
            random_state=self.random_state,
            n_jobs=4,
            verbosity=-1,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X_tr, y_tr)
        return m

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "LightGBMQuantileModel":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)
        n = len(y)
        splits = _make_splitter(n, N_INNER_FOLDS, groups, self.random_state)

        self.best_params_: dict[float, dict[str, Any]] = {}
        self.models_: dict[float, LGBMRegressor] = {}
        self.inner_oof_preds_ = np.zeros((n, len(QUANTILES)), dtype=float)

        grids = {
            0.50: [
                {"num_leaves": 11, "min_child_samples": 18, "learning_rate": 0.04, "n_estimators": 160, "reg_alpha": 0.4, "reg_lambda": 2.5},
                {"num_leaves": 17, "min_child_samples": 15, "learning_rate": 0.04, "n_estimators": 210, "reg_alpha": 0.4, "reg_lambda": 2.5},
                {"num_leaves": 11, "min_child_samples": 28, "learning_rate": 0.04, "n_estimators": 180, "reg_alpha": 0.5, "reg_lambda": 3.0},
            ],
            0.10: [
                {"num_leaves": 11, "min_child_samples": 20, "learning_rate": 0.035, "n_estimators": 160, "reg_alpha": 0.7, "reg_lambda": 4.0},
                {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.035, "n_estimators": 210, "reg_alpha": 0.7, "reg_lambda": 4.0},
                {"num_leaves": 9, "min_child_samples": 30, "learning_rate": 0.035, "n_estimators": 180, "reg_alpha": 0.8, "reg_lambda": 4.5},
            ],
            0.90: [
                {"num_leaves": 11, "min_child_samples": 20, "learning_rate": 0.035, "n_estimators": 160, "reg_alpha": 0.7, "reg_lambda": 4.0},
                {"num_leaves": 15, "min_child_samples": 20, "learning_rate": 0.035, "n_estimators": 210, "reg_alpha": 0.7, "reg_lambda": 4.0},
                {"num_leaves": 9, "min_child_samples": 30, "learning_rate": 0.035, "n_estimators": 180, "reg_alpha": 0.8, "reg_lambda": 4.5},
            ],
        }

        for j, q in enumerate(QUANTILES):
            if not self.tune:
                best_p = dict(self.fixed_params[q]) if (self.fixed_params is not None and q in self.fixed_params) else grids[q][0]
                best_oof = np.zeros(n, dtype=float)
                for tr, va in splits:
                    m = self._fit_one(X_arr[tr], y[tr], q, best_p)
                    best_oof[va] = m.predict(X_arr[va])
            else:
                best_sc, best_p, best_oof = np.inf, grids[q][0], np.zeros(n, dtype=float)
                for cand in grids[q]:
                    cand_oof = np.zeros(n, dtype=float)
                    for tr, va in splits:
                        m = self._fit_one(X_arr[tr], y[tr], q, cand)
                        cand_oof[va] = m.predict(X_arr[va])
                    sc = pinball_loss(y, cand_oof, q)
                    if sc < best_sc:
                        best_sc, best_p, best_oof = sc, cand, cand_oof
            self.best_params_[q] = best_p
            self.inner_oof_preds_[:, j] = best_oof
            self.models_[q] = self._fit_one(X_arr, y, q, best_p)
        return self

    def clone_fixed(self) -> "LightGBMQuantileModel":
        return LightGBMQuantileModel(self.random_state, tune=False, fixed_params={k: dict(v) for k, v in self.best_params_.items()})

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cols = [self.models_[q].predict(X_arr) for q in QUANTILES]
        return np.column_stack(cols)

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


class BlendedQuantileEnsemble(BaseEstimator):
    """Tier 4 Convex blend of LightGBM Quantile + QRF + Linear Quantile optimized via inner OOF."""

    def __init__(
        self,
        random_state: int = SEED,
        tune: bool = True,
        fixed_cfg: dict[str, Any] | None = None,
        prefitted_components: tuple[Any, Any, Any] | None = None,
    ) -> None:
        self.random_state = int(random_state)
        self.tune = bool(tune)
        self.fixed_cfg = fixed_cfg
        self.prefitted_components = prefitted_components

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "BlendedQuantileEnsemble":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)

        if not self.tune and self.fixed_cfg is not None:
            self.weights_ = np.array(self.fixed_cfg["weights"], dtype=float)
            self.lgb_ = LightGBMQuantileModel(self.random_state, tune=False, fixed_params=self.fixed_cfg["lgb"]).fit(X_arr, y, groups)
            self.qrf_ = QuantileRandomForestModel(220, self.random_state, tune=False, fixed_params=self.fixed_cfg["qrf"]).fit(X_arr, y, groups)
            self.lin_ = LinearResidualQuantileModel("ridge", self.random_state).fit(X_arr, y, groups)
            self.inner_oof_preds_ = np.column_stack([
                self.weights_[j, 0] * self.lgb_.inner_oof_preds_[:, j]
                + self.weights_[j, 1] * self.qrf_.inner_oof_preds_[:, j]
                + self.weights_[j, 2] * self.lin_.inner_oof_preds_[:, j]
                for j in range(3)
            ])
            return self

        if self.prefitted_components is not None:
            self.lgb_, self.qrf_, self.lin_ = self.prefitted_components
        else:
            self.lgb_ = LightGBMQuantileModel(self.random_state, tune=True).fit(X_arr, y, groups)
            self.qrf_ = QuantileRandomForestModel(220, self.random_state, tune=True).fit(X_arr, y, groups)
            self.lin_ = LinearResidualQuantileModel("ridge", self.random_state).fit(X_arr, y, groups)

        oof_lgb = self.lgb_.inner_oof_preds_
        oof_qrf = self.qrf_.inner_oof_preds_
        oof_lin = self.lin_.inner_oof_preds_

        self.weights_ = np.zeros((3, 3), dtype=float)
        self.inner_oof_preds_ = np.zeros((len(y), 3), dtype=float)
        y_mvnd = np.exp(y)
        for j, q in enumerate(QUANTILES):
            preds_j = np.column_stack([oof_lgb[:, j], oof_qrf[:, j], oof_lin[:, j]])
            prior_w = np.array([0.40, 0.35, 0.25])

            def obj(w):
                blend = preds_j @ w
                blend_m = np.exp(np.clip(blend, -2, 6.5))
                if q == 0.50:
                    mae_term = float(np.mean(np.abs(y_mvnd - blend_m))) / 20.0
                    mse_log = float(np.mean((y - blend) ** 2))
                    return 0.40 * pinball_loss(y, blend, 0.50) + 0.35 * mae_term + 0.25 * mse_log + 0.01 * float(np.sum((w - prior_w) ** 2))
                # For P10/P90, balance log Pinball, mVND Pinball sharpness, and component diversity
                return 0.55 * pinball_loss(y, blend, q) + 0.45 * (pinball_loss(y_mvnd, blend_m, q) / 10.0) + 0.015 * float(np.sum((w - prior_w) ** 2))

            res = minimize(
                obj,
                x0=prior_w,
                bounds=[(0.10, 0.80)] * 3,
                constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            )
            self.weights_[j] = res.x if res.success else prior_w
            self.inner_oof_preds_[:, j] = preds_j @ self.weights_[j]
        return self

    def clone_fixed(self) -> "BlendedQuantileEnsemble":
        cfg = {
            "weights": self.weights_.tolist(),
            "lgb": dict(self.lgb_.best_params_),
            "qrf": dict(self.qrf_.best_params_),
            "ridge_alpha": float(self.lin_.best_alpha_),
        }
        return BlendedQuantileEnsemble(self.random_state, tune=False, fixed_cfg=cfg)

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        p1 = self.lgb_.predict_log_quantiles(X_arr)
        p2 = self.qrf_.predict_log_quantiles(X_arr)
        p3 = self.lin_.predict_log_quantiles(X_arr)
        out = np.zeros_like(p1)
        for j in range(3):
            out[:, j] = (
                self.weights_[j, 0] * p1[:, j]
                + self.weights_[j, 1] * p2[:, j]
                + self.weights_[j, 2] * p3[:, j]
            )
        return out

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


class ConformalQuantileWrapper(BaseEstimator):
    """Out-of-Fold Cross-Conformalized Quantile Regression (CQR) or Split-CQR calibration.

    Default mode='oof' reuses cached inner GroupKFold OOF residuals across 100% of outer training rows
    when available (zero redundant base refits!), falling back to 3-fold OOF calibration otherwise.
    """

    def __init__(
        self,
        base_estimator: Any,
        alpha: float = ALPHA_INTERVAL,
        mode: str = "oof",
        n_cal_folds: int = 3,
        random_state: int = SEED,
        prefitted_base: Any | None = None,
    ) -> None:
        self.base_estimator = base_estimator
        self.alpha = float(alpha)
        self.mode = mode
        self.n_cal_folds = int(n_cal_folds)
        self.random_state = int(random_state)
        self.prefitted_base = prefitted_base

    def fit(self, X: np.ndarray, y_log: np.ndarray, groups: np.ndarray | None = None) -> "ConformalQuantileWrapper":
        X_arr = np.asarray(X, dtype=float)
        y = np.asarray(y_log, dtype=float)
        n = len(y)

        if self.mode == "split":
            splits = _make_splitter(n, 4, groups, self.random_state)
            tr_idx, cal_idx = splits[0]
            self.model_ = clone(self.base_estimator)
            self.model_.fit(X_arr[tr_idx], y[tr_idx], groups[tr_idx] if groups is not None else None)
            cal_pred = self.model_.predict_log_quantiles(X_arr[cal_idx])
            y_cal = y[cal_idx]
        else:
            if self.prefitted_base is not None:
                self.model_ = self.prefitted_base
            else:
                self.model_ = clone(self.base_estimator)
                self.model_.fit(X_arr, y, groups)

            if hasattr(self.model_, "inner_oof_preds_"):
                cal_pred = self.model_.inner_oof_preds_
            else:
                splits = _make_splitter(n, self.n_cal_folds, groups, self.random_state)
                cal_pred = np.zeros((n, 3), dtype=float)
                for tr_idx, va_idx in splits:
                    m_fold = self.model_.clone_fixed() if hasattr(self.model_, "clone_fixed") else clone(self.base_estimator)
                    m_fold.fit(X_arr[tr_idx], y[tr_idx], groups[tr_idx] if groups is not None else None)
                    cal_pred[va_idx] = m_fold.predict_log_quantiles(X_arr[va_idx])
            y_cal = y

        lo_cal = np.minimum(cal_pred[:, 0], cal_pred[:, 1])
        hi_cal = np.maximum(cal_pred[:, 2], cal_pred[:, 1])
        scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        n_c = len(scores)
        q_level = min(0.99, max(0.01, (1.0 - self.alpha) * (1.0 + 1.0 / n_c)))
        self.q_margin_ = float(np.quantile(scores, q_level))

        widths_cal = np.maximum(0.08, hi_cal - lo_cal)
        scores_scaled = scores / widths_cal
        q_scaled = float(np.quantile(scores_scaled, q_level))

        w_add = winkler_score(
            np.exp(y_cal),
            np.clip(np.exp(lo_cal - self.q_margin_), SAL_MIN_M, SAL_MAX_M),
            np.clip(np.exp(hi_cal + self.q_margin_), SAL_MIN_M, SAL_MAX_M),
            self.alpha,
        )
        w_scl = winkler_score(
            np.exp(y_cal),
            np.clip(np.exp(lo_cal - q_scaled * widths_cal), SAL_MIN_M, SAL_MAX_M),
            np.clip(np.exp(hi_cal + q_scaled * widths_cal), SAL_MIN_M, SAL_MAX_M),
            self.alpha,
        )
        if w_scl < w_add:
            self.scaling_mode_ = "width_scaled"
            self.q_factor_ = q_scaled
        else:
            self.scaling_mode_ = "additive"
            self.q_factor_ = self.q_margin_
        return self

    def predict_log_quantiles(self, X: np.ndarray) -> np.ndarray:
        raw = self.model_.predict_log_quantiles(X)
        lo = np.minimum(raw[:, 0], raw[:, 1])
        hi = np.maximum(raw[:, 2], raw[:, 1])
        mid = raw[:, 1]
        if self.scaling_mode_ == "width_scaled":
            w = np.maximum(0.08, hi - lo)
            adj = self.q_factor_ * w
        else:
            adj = self.q_factor_
        lo_c = np.minimum(lo - adj, mid)
        hi_c = np.maximum(hi + adj, mid)
        return np.column_stack([lo_c, mid, hi_c])

    def predict_quantiles(self, X: np.ndarray) -> np.ndarray:
        return enforce_monotonic_quantiles(np.exp(self.predict_log_quantiles(X)))


def compute_regularization_paths(
    X: np.ndarray,
    y_log: np.ndarray,
    feature_names: list[str],
    top_k: int = 8,
) -> dict[str, pd.DataFrame]:
    """Compute Ridge & LASSO coefficient trajectories vs lambda for L7 Slide 21-24 plots."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Top variance/correlation features to highlight clearly
    corrs = np.array([abs(np.corrcoef(Xs[:, j], y_log)[0, 1]) if np.std(Xs[:, j]) > 1e-8 else 0.0 for j in range(Xs.shape[1])])
    top_idx = np.argsort(-corrs)[:top_k]

    ridge_alphas = np.logspace(-1, 4.5, 30)
    ridge_rows = []
    for a in ridge_alphas:
        m = Ridge(alpha=float(a), random_state=SEED).fit(Xs, y_log)
        row = {"alpha": float(a), "l2_norm": float(np.linalg.norm(m.coef_))}
        for j in top_idx:
            row[feature_names[j]] = float(m.coef_[j])
        ridge_rows.append(row)

    lasso_alphas = np.logspace(-4.0, -0.3, 30)
    lasso_rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a in lasso_alphas:
            m = Lasso(alpha=float(a), max_iter=5000, tol=1e-4, random_state=SEED).fit(Xs, y_log)
            row = {"alpha": float(a), "n_nonzero": int(np.sum(np.abs(m.coef_) > 1e-6))}
            for j in top_idx:
                row[feature_names[j]] = float(m.coef_[j])
            lasso_rows.append(row)

    return {
        "ridge_path": pd.DataFrame(ridge_rows),
        "lasso_path": pd.DataFrame(lasso_rows),
        "tracked_features": [feature_names[j] for j in top_idx],
    }


def compute_overfitting_curves(
    X: np.ndarray,
    y_log: np.ndarray,
    groups: np.ndarray,
) -> dict[str, pd.DataFrame]:
    """Compute L7 Train vs Val error curves for DecisionTree max_depth and LightGBM n_estimators."""
    splits = _make_splitter(len(y_log), 5, groups, SEED)

    dt_rows = []
    for d in range(1, 16):
        tr_maes, va_maes = [], []
        for tr, va in splits:
            dt = DecisionTreeRegressor(max_depth=d, min_samples_leaf=5, random_state=SEED).fit(X[tr], y_log[tr])
            tr_maes.append(float(np.mean(np.abs(np.exp(y_log[tr]) - np.exp(dt.predict(X[tr]))))))
            va_maes.append(float(np.mean(np.abs(np.exp(y_log[va]) - np.exp(dt.predict(X[va]))))))
        dt_rows.append({"max_depth": d, "train_mae_m": float(np.mean(tr_maes)), "val_mae_m": float(np.mean(va_maes))})

    lgb_rows = []
    n_grid = [20, 40, 80, 120, 180, 260, 360, 500]
    for ne in n_grid:
        tr_maes, va_maes = [], []
        for tr, va in splits:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = LGBMRegressor(
                    objective="quantile",
                    alpha=0.5,
                    n_estimators=ne,
                    learning_rate=0.04,
                    num_leaves=15,
                    min_child_samples=18,
                    max_bin=63,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.7,
                    reg_alpha=0.4,
                    reg_lambda=2.5,
                    random_state=SEED,
                    n_jobs=4,
                    verbosity=-1,
                ).fit(X[tr], y_log[tr])
                tr_p = m.predict(X[tr])
                va_p = m.predict(X[va])
            tr_maes.append(float(np.mean(np.abs(np.exp(y_log[tr]) - np.exp(tr_p)))))
            va_maes.append(float(np.mean(np.abs(np.exp(y_log[va]) - np.exp(va_p)))))
        lgb_rows.append({"n_estimators": ne, "train_mae_m": float(np.mean(tr_maes)), "val_mae_m": float(np.mean(va_maes))})

    return {"decision_tree_depth": pd.DataFrame(dt_rows), "lgbm_iterations": pd.DataFrame(lgb_rows)}
