"""Publication-grade visualization module for Task 5a and Task 5b (12 PNG figures, L5-6 compliant)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from scipy import stats

from .config import CITY_MAIN, LEVEL_ORDER, PALETTE, ROLE_VN, SEQ_BLUES

BLUE = PALETTE["BLUE"]
ORANGE = PALETTE["ORANGE"]
INK = PALETTE["INK"]
INK2 = PALETTE["INK2"]
GRID = PALETTE["GRID"]
GREEN = PALETTE["GREEN"]
MUTED = PALETTE["MUTED"]


def _apply_theme() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
        "savefig.dpi": 180,
        "savefig.bbox": "tight",
    })


def _short_model_name(name: str) -> str:
    return (
        name.replace("Tier ", "T")
        .replace("HierarchicalCellMedian", "CellMedian Baseline")
        .replace("QuantileRegressor", "QuantileReg")
        .replace("DecisionTree Quantile", "DecisionTree")
        .replace("LightGBM Quantile", "LightGBM")
        .replace("Blended Ensemble", "Blended Ens")
    )


def plot_f5a_01(df_salary: pd.DataFrame, out_path: Path) -> None:
    """Histogram + KDE + Boxplot of raw salary_mid_m vs log(salary_mid_m) per L4."""
    _apply_theme()
    y = df_salary["salary_mid_m"].to_numpy(dtype=float)
    z = np.log(y)

    med_y = float(np.median(y))
    q25_y, q75_y = float(np.percentile(y, 25)), float(np.percentile(y, 75))
    skew_y, kurt_y = float(stats.skew(y)), float(stats.kurtosis(y))
    skew_z, kurt_z = float(stats.skew(z)), float(stats.kurtosis(z))
    med_z = float(np.median(z))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.2), gridspec_kw={"height_ratios": [1, 4.2], "hspace": 0.12, "wspace": 0.24})

    # Top row: Horizontal Boxplots
    for col_i, (arr, colr, xl) in enumerate(((y, BLUE, "triệu VND/tháng"), (z, GREEN, "log(triệu VND)"))):
        ax_b = axes[0, col_i]
        bp = ax_b.boxplot(arr, vert=False, widths=0.55, patch_artist=True,
                          boxprops={"facecolor": colr, "alpha": 0.35, "edgecolor": colr},
                          medianprops={"color": INK, "linewidth": 2},
                          whiskerprops={"color": colr}, capprops={"color": colr},
                          flierprops={"marker": ".", "markersize": 3, "markerfacecolor": MUTED, "markeredgecolor": "none"})
        ax_b.set_yticks([])
        ax_b.grid(axis="y", visible=False)
        ax_b.spines["left"].set_visible(False)
        if col_i == 0:
            ax_b.set_title(f"Lương gốc lệch phải mạnh (Median={med_y:.1f} | IQR={q75_y - q25_y:.1f} tr)", loc="left", pad=8)
        else:
            ax_b.set_title(f"Biến đổi log đưa phân phối về gần đối xứng (Skewness {skew_y:.2f} → {skew_z:.2f})", loc="left", pad=8)

    # Bottom row: Histogram + KDE
    ax_l, ax_r = axes[1, 0], axes[1, 1]
    bins_y = np.arange(0, 185, 6)
    ax_l.hist(np.clip(y, 0, 180), bins=bins_y, density=True, color=BLUE, alpha=0.72, edgecolor="white", linewidth=0.8)
    kde_y = stats.gaussian_kde(y)
    xs_y = np.linspace(3, 180, 300)
    ax_l.plot(xs_y, kde_y(xs_y), color=ORANGE, linewidth=2.2, label="Mật độ KDE")
    ax_l.axvline(med_y, color=INK, linestyle="--", linewidth=1.4, label=f"Trung vị: {med_y:.1f} tr")
    ax_l.axvspan(q25_y, q75_y, color=BLUE, alpha=0.10, label=f"IQR: {q25_y:.1f}–{q75_y:.1f} tr")
    ax_l.text(0.97, 0.88, f"n = {len(y):,}\nSkew = {skew_y:.2f}\nKurtosis = {kurt_y:.2f}".replace(",", "."),
              transform=ax_l.transAxes, ha="right", va="top", fontsize=9,
              bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": GRID})
    ax_l.set_xlabel("Lương điểm giữa gốc (triệu VND/tháng, cắt hiển thị ≤180)")
    ax_l.set_ylabel("Mật độ xác suất")
    ax_l.legend(frameon=False, loc="center right", fontsize=8.5)

    bins_z = np.linspace(np.log(3), np.log(280), 28)
    ax_r.hist(z, bins=bins_z, density=True, color=GREEN, alpha=0.68, edgecolor="white", linewidth=0.8)
    kde_z = stats.gaussian_kde(z)
    xs_z = np.linspace(z.min(), z.max(), 300)
    ax_r.plot(xs_z, kde_z(xs_z), color=ORANGE, linewidth=2.2, label="Mật độ KDE")
    ax_r.axvline(med_z, color=INK, linestyle="--", linewidth=1.4, label=f"Trung vị log: {med_z:.2f}")
    ax_r.text(0.97, 0.88, f"Mean = {np.mean(z):.2f}\nSkew = {skew_z:.2f}\nKurtosis = {kurt_z:.2f}",
              transform=ax_r.transAxes, ha="right", va="top", fontsize=9,
              bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": GRID})
    ax_r.set_xlabel("Log-lương tự nhiên z = log(salary_mid_m)")
    ax_r.set_ylabel("Mật độ xác suất")
    ax_r.legend(frameon=False, loc="center right", fontsize=8.5)

    axes[0, 0].set_xlim(ax_l.get_xlim())
    axes[0, 1].set_xlim(ax_r.get_xlim())
    fig.suptitle(f"Chuẩn hóa log biến mục tiêu giúp ổn định phương sai và giảm độ lệch từ {skew_y:.2f} xuống {skew_z:.2f}",
                 x=0.02, ha="left", y=1.03, fontsize=13, fontweight="bold", color=INK)
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5a_02(df_comp: pd.DataFrame, primary_name: str, out_path: Path) -> None:
    """Benchmark of 5-tier model ladder on MAE, Mean Pinball, Winkler Score & Coverage 80%."""
    _apply_theme()
    df = df_comp.sort_values("mean_pinball_m", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    labels = [_short_model_name(m) for m in df["model"]]
    colors = [
        ORANGE if m == primary_name else (INK2 if "Baseline" in _short_model_name(m) else BLUE)
        for m in df["model"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), sharey=True, gridspec_kw={"wspace": 0.08})

    # Left: MAE + 95% Cluster Bootstrap CI
    ax1.barh(y, df["mae_m"], color=colors, height=0.62, alpha=0.88)
    xerr_lo = np.maximum(0.0, df["mae_m"] - df["mae_m_ci_low"])
    xerr_hi = np.maximum(0.0, df["mae_m_ci_high"] - df["mae_m"])
    ax1.errorbar(df["mae_m"], y, xerr=[xerr_lo, xerr_hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=2.5)
    for yy, val, pb in zip(y, df["mae_m"], df["mean_pinball_m"]):
        ax1.text(val + xerr_hi.iloc[yy] + 0.35, yy, f"{val:.2f} (PB {pb:.2f})", va="center", fontsize=8.3, color=INK)
    ax1.set_yticks(y, labels)
    ax1.set_xlabel("MAE dự đoán P50 (triệu VND/tháng) kèm KTC 95% Cluster Bootstrap")
    ax1.set_title("Độ chính xác điểm P50 (thấp hơn là tốt hơn)", loc="left")
    ax1.set_xlim(0, float((df["mae_m"] + xerr_hi).max()) * 1.28)
    ax1.grid(axis="y", visible=False)

    # Right: Coverage 80% vs Target Band [76%, 84%] + Winkler Score text
    ax2.axvspan(76, 84, color=GREEN, alpha=0.12, label="Vùng đạt chuẩn [76%, 84%]")
    ax2.axvline(80, color=GREEN, linestyle="--", linewidth=1.3, label="Mục tiêu danh nghĩa 80%")
    c_lo = np.maximum(0.0, df["coverage_80_pct"] - df["coverage_80_pct_ci_low"])
    c_hi = np.maximum(0.0, df["coverage_80_pct_ci_high"] - df["coverage_80_pct"])
    ax2.errorbar(df["coverage_80_pct"], y, xerr=[c_lo, c_hi], fmt="o", color=INK, ecolor=MUTED, elinewidth=1.2, capsize=2.5, zorder=3)
    for yy, cov, clr, wk, w in zip(y, df["coverage_80_pct"], colors, df["winkler_80_m"], df["mean_width_m"]):
        ax2.plot(cov, yy, "o", color=clr, markersize=7.5, zorder=4)
        ax2.text(max(cov + c_hi.iloc[yy], 84.5) + 1.2, yy, f"{cov:.1f}% | Winkler {wk:.1f} (W={w:.1f})", va="center", fontsize=8.2, color=INK2)
    ax2.set_xlabel("Độ phủ thực nghiệm khoảng [P10, P90] trên Outer 5-Fold GroupKFold (%)")
    ax2.set_title("Hiệu chuẩn phân vị [P10, P90] & điểm Winkler", loc="left")
    ax2.set_xlim(35, 118)
    ax2.grid(axis="y", visible=False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8.5)

    p_row = df[df["model"] == primary_name].iloc[0]
    b_row = df[df["model"].str.contains("Baseline|Hierarchical")].iloc[0]
    fig.suptitle(
        f"{_short_model_name(primary_name)} đạt MAE {p_row['mae_m']:.2f} tr (giảm {b_row['mae_m'] - p_row['mae_m']:.2f} tr vs Baseline, "
        f"p={p_row['delta_mae_m_p_value']:.4f}) & độ phủ {p_row['coverage_80_pct']:.1f}%",
        x=0.02, ha="left", y=1.02, fontsize=12.5, fontweight="bold", color=INK,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5a_03(diagnostics: dict[str, Any], out_path: Path) -> None:
    """Dual panel L7 diagnostics: Ridge/LASSO regularization path & Tree/LGBM Train-vs-Val curves."""
    _apply_theme()
    ridge_df = diagnostics["reg_paths"]["ridge_path"]
    tracked = diagnostics["reg_paths"]["tracked_features"][:6]
    dt_df = diagnostics["overfit_curves"]["decision_tree_depth"]
    lgb_df = diagnostics["overfit_curves"]["lgbm_iterations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"wspace": 0.32})

    # Left: Ridge Regularization Path
    cmap_lines = [BLUE, ORANGE, GREEN, "#7e57c2", "#d81b60", INK2]
    for idx, feat in enumerate(tracked):
        short_lbl = feat.replace("role_group_", "role:").replace("level_norm_", "lv:").replace("site_", "site:")[:24]
        ax1.plot(np.log10(ridge_df["alpha"]), ridge_df[feat], linewidth=2.0, color=cmap_lines[idx % len(cmap_lines)], label=short_lbl)
    ax1.axhline(0, color=INK, linewidth=0.8, linestyle=":")
    ax1.set_xlabel("log10(λ) — Cường độ chính quy hóa L2 (Ridge)")
    ax1.set_ylabel("Trọng số chuẩn hóa trên z = log(lương)")
    ax1.set_title("Đường co hệ số Ridge theo λ (L7 Slide 21)", loc="left", fontsize=10.8)
    ax1.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)

    # Right: Decision Tree Overfitting Curve (L7 Slide 50) + LightGBM validation reference
    ax2.plot(dt_df["max_depth"], dt_df["train_mae_m"], "o--", color=MUTED, linewidth=1.8, markersize=4.5, label="Decision Tree — Train MAE")
    ax2.plot(dt_df["max_depth"], dt_df["val_mae_m"], "o-", color=ORANGE, linewidth=2.2, markersize=5, label="Decision Tree — GroupKFold Val MAE")
    best_d = int(dt_df.loc[dt_df["val_mae_m"].idxmin(), "max_depth"])
    best_val = float(dt_df["val_mae_m"].min())
    ax2.axvline(best_d, color=ORANGE, linestyle=":", linewidth=1.2)
    ax2.annotate(f"Opt DT depth={best_d}\n({best_val:.2f} tr)", xy=(best_d, best_val), xytext=(best_d + 2.2, best_val - 1.7),
                 arrowprops={"arrowstyle": "->", "color": ORANGE}, fontsize=8.5, color=INK)
    ax2.axhline(float(lgb_df["val_mae_m"].min()), color=BLUE, linestyle="-.", linewidth=1.8,
                label=f"LightGBM tốt nhất ({lgb_df['val_mae_m'].min():.2f} tr)")
    ax2.set_xlabel("Độ sâu cây tối đa (max_depth)")
    ax2.set_ylabel("MAE (triệu VND/tháng)")
    ax2.set_title("Overfitting Cây quyết định theo max_depth (L7 Slide 50)", loc="left", fontsize=10.8)
    ax2.legend(frameon=False, fontsize=8.3, loc="lower left")

    fig.suptitle("Chẩn đoán chính quy hóa tuyến tính (L7) và ranh giới Overfitting giữa Cây đơn với Boosting",
                 x=0.02, ha="left", y=1.03, fontsize=12.5, fontweight="bold", color=INK)
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5a_04(df_oof: pd.DataFrame, metrics_primary: dict[str, float], out_path: Path) -> None:
    """Predicted [P10, P50, P90] sorted/binned ribbon & Residual vs Predicted P50."""
    _apply_theme()
    df_s = df_oof.sort_values("salary_mid_m").reset_index(drop=True)
    y = df_s["salary_mid_m"].to_numpy()
    p10, p50, p90 = df_s["pred_p10_m"].to_numpy(), df_s["pred_p50_m"].to_numpy(), df_s["pred_p90_m"].to_numpy()
    cov_flag = df_s["is_covered_80"].to_numpy() == 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"wspace": 0.28})

    # Left: Actual vs Predicted P50 with sample quantile vertical bars (subsample every 6th point cleanly + decile trend)
    idx_sub = np.linspace(0, len(df_s) - 1, min(140, len(df_s)), dtype=int)
    ax1.vlines(y[idx_sub], p10[idx_sub], p90[idx_sub], color=BLUE, alpha=0.22, linewidth=1.5, label="Khoảng dự đoán [P10, P90] (mẫu đại diện)")
    ax1.scatter(y[cov_flag], p50[cov_flag], s=14, color=BLUE, alpha=0.58, edgecolors="none", label="P50 nằm trong KTC 80%")
    ax1.scatter(y[~cov_flag], p50[~cov_flag], s=18, color=ORANGE, alpha=0.72, edgecolors="none", label="Ngoài khoảng [P10, P90]")
    lim_hi = float(min(185, max(y.max(), p90.max()) * 1.03))
    ax1.plot([0, lim_hi], [0, lim_hi], color=INK, linestyle="--", linewidth=1.3, label="Đường chéo hoàn hảo y = ŷ")
    ax1.set_xlim(0, lim_hi)
    ax1.set_ylim(0, lim_hi * 0.92)
    ax1.set_xlabel("Lương thực tế salary_mid_m (triệu VND/tháng)")
    ax1.set_ylabel("Lương dự đoán [P10, P50, P90] (triệu VND/tháng)")
    ax1.set_title(f"Khớp thực tế vs P50 (R²_log={metrics_primary['r2_log']:.3f}, MdAE={metrics_primary['mdae_m']:.2f} tr)", loc="left", fontsize=10.6)
    ax1.legend(frameon=False, fontsize=8.3, loc="upper left")

    # Right: Residual plot (Actual - P50 vs Predicted P50) with binned IQR bands
    res = y - p50
    ax2.scatter(p50, res, s=13, color=BLUE, alpha=0.45, edgecolors="none")
    ax2.axhline(0, color=INK, linestyle="--", linewidth=1.2)
    # Binned median & P10-P90 residual envelope
    bins = np.quantile(p50, np.linspace(0, 1, 9))
    bx, bm, bq10, bq90 = [], [], [], []
    for k in range(len(bins) - 1):
        m = (p50 >= bins[k]) & (p50 <= bins[k + 1] if k == len(bins) - 2 else p50 < bins[k + 1])
        if m.sum() >= 10:
            bx.append(float(np.median(p50[m])))
            bm.append(float(np.median(res[m])))
            bq10.append(float(np.percentile(res[m], 10)))
            bq90.append(float(np.percentile(res[m], 90)))
    ax2.plot(bx, bm, "o-", color=ORANGE, linewidth=2.0, markersize=5, label="Trung vị phần dư theo nhóm")
    ax2.fill_between(bx, bq10, bq90, color=ORANGE, alpha=0.14, label="Dải phần dư P10–P90")
    ax2.set_xlabel("Điểm dự đoán trung vị P50 (triệu VND/tháng)")
    ax2.set_ylabel("Phần dư Thực tế − P50 (triệu VND/tháng)")
    ax2.set_title("Phần dư theo mức lương: phương sai tăng ở dải cao", loc="left", fontsize=10.6)
    ax2.set_ylim(-65, 95)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.suptitle(f"Mô hình hiệu chỉnh tốt ở dải 10–60 triệu VND nhưng phương sai phần dư mở rộng ở phân khúc >80 triệu",
                 x=0.02, ha="left", y=1.03, fontsize=12.5, fontweight="bold", color=INK)
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5a_05(df_comp: pd.DataFrame, df_audit: pd.DataFrame, df_rob: pd.DataFrame, out_path: Path) -> None:
    """Calibration Raw vs +OOF-CQR, Subgroup Coverage Audit, and Wave 2 November OOT check."""
    _apply_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"wspace": 0.56})

    # Left: Paired Raw vs +CQR Coverage + Wave 2 OOT
    pairs = [
        ("QRF", "Tier 2b: QRF (Raw)", "Tier 2b+: QRF + OOF-CQR"),
        ("LightGBM", "Tier 3a: LightGBM Quantile (Raw)", "Tier 3b: LightGBM + OOF-CQR"),
        ("Blended Ens", "Tier 4a: Blended Ensemble (Raw)", "Tier 4b: Blended Ensemble + OOF-CQR"),
    ]
    comp_map = df_comp.set_index("model").to_dict(orient="index")
    x = np.arange(len(pairs) + 2)
    raw_cov = [comp_map[r]["coverage_80_pct"] for _, r, _ in pairs]
    cqr_cov = [comp_map[c]["coverage_80_pct"] for _, _, c in pairs]

    w2_all = df_rob[df_rob["test_suite"] == "5a_Wave2_OOT_All_New_Jobs"].iloc[0]
    w2_un = df_rob[df_rob["test_suite"] == "5b_Wave2_OOT_Unseen_Companies"].iloc[0]

    ax1.axhspan(76, 84, color=GREEN, alpha=0.12, label="Vùng đạt chuẩn [76%, 84%]")
    ax1.axhline(80, color=GREEN, linestyle="--", linewidth=1.3)
    b1 = ax1.bar(x[:3] - 0.19, raw_cov, width=0.34, color=MUTED, label="Trước hiệu chỉnh (Raw)")
    b2 = ax1.bar(x[:3] + 0.19, cqr_cov, width=0.34, color=BLUE, label="Sau OOF-CQR")
    b3 = ax1.bar(x[3:], [float(w2_all["coverage_80_pct"]), float(w2_un["coverage_80_pct"])], width=0.42, color=ORANGE, label="Wave 2 OOT (Tháng 11)")

    for b_idx, bars in enumerate((b1, b2, b3)):
        for rect in bars:
            h = rect.get_height()
            y_txt = h + (3.2 if b_idx == 0 and h > 79 else 1.0)
            ax1.text(rect.get_x() + rect.get_width() / 2, y_txt, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, color=INK)

    ax1.set_xticks(x, ["QRF\n(OOF)", "LightGBM\n(OOF)", "Blended\n(OOF)", f"Wave 2\n(n={int(w2_all['n'])})", f"Unseen\n(n={int(w2_un['n'])})"])
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Độ phủ thực nghiệm khoảng 80% (%)")
    ax1.set_title("Hiệu chỉnh OOF-CQR trên Wave 1 & Wave 2", loc="left", fontsize=10.6)
    ax1.grid(axis="x", visible=False)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    # Right: Subgroup Audit across site, city3, and key levels
    sub_sel = df_audit[df_audit["dimension"].isin(["site", "city3", "level_known_flag"])].copy()
    pretty_sub = {
        "level_known": "Đã rõ cấp bậc",
        "level_unknown": "Chưa rõ cấp bậc",
        "Tỉnh khác / nhiều tỉnh": "Tỉnh khác / nhiều tỉnh",
    }
    sub_sel["label"] = [
        f"{pretty_sub.get(sg, sg)} (n={int(nn)})"
        for sg, nn in zip(sub_sel["subgroup"], sub_sel["n"])
    ]
    sub_sel = sub_sel.sort_values("coverage_80_pct").reset_index(drop=True)
    yy = np.arange(len(sub_sel))
    ax2.axvspan(76, 84, color=GREEN, alpha=0.12)
    ax2.axvline(80, color=GREEN, linestyle="--", linewidth=1.2)
    ax2.hlines(yy, 50, sub_sel["coverage_80_pct"], color=GRID, linewidth=1.6)
    sc_cols = [ORANGE if c < 72 or c > 88 else BLUE for c in sub_sel["coverage_80_pct"]]
    ax2.scatter(sub_sel["coverage_80_pct"], yy, s=55, color=sc_cols, zorder=3)
    for idx_y, (cov, mae) in enumerate(zip(sub_sel["coverage_80_pct"], sub_sel["mae_m"])):
        ax2.text(cov + 1.2, idx_y, f"{cov:.1f}% (MAE {mae:.1f})", va="center", fontsize=8.0, color=INK2)
    ax2.set_yticks(yy, sub_sel["label"], fontsize=8.8)
    ax2.set_xlim(50, 112)
    ax2.set_xlabel("Độ phủ thực nghiệm [P10, P90] theo phân nhóm (%)")
    ax2.set_title("Kiểm toán độ phủ theo nguồn, vùng và cấp bậc", loc="left", fontsize=10.6)
    ax2.grid(axis="y", visible=False)

    fig.suptitle(f"OOF-CQR nâng độ phủ lên sát 80% trên Wave 1 và đạt {w2_all['coverage_80_pct']:.1f}% (MAE {w2_all['mae_m']:.2f} tr) trên Wave 2 ngoại thời gian",
                 x=0.02, ha="left", y=1.03, fontsize=12.2, fontweight="bold", color=INK)
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5a_06(df_ablation: pd.DataFrame, df_lc: pd.DataFrame, out_path: Path) -> None:
    """Dual panel: 4-Block Ablation Progression & L12 Learning Curve."""
    _apply_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"wspace": 0.25})

    # Left: Ablation A -> A+B -> A+B+C -> A+B+C+D
    x = np.arange(len(df_ablation))
    bars = ax1.bar(x, df_ablation["mae_m"], width=0.52, color=[MUTED, "#6da7ec", BLUE, GREEN], alpha=0.9)
    for rect, r2 in zip(bars, df_ablation["r2_log"]):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.18, f"MAE {h:.2f}\n(R²={r2:.3f})", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax1.axhline(0.42, color="none")
    ax1.set_xticks(x, ["A\nCơ bản", "A+B\n+Cty/Anh", "A+B+C\n+Kỹ năng/SVD", "A+B+C+D\n+Title An toàn"])
    ax1.set_ylim(0, float(df_ablation["mae_m"].max()) * 1.24)
    ax1.set_ylabel("MAE trên Outer 5-Fold GroupKFold (triệu VND)")
    ax1.set_title("Nghiên cứu cắt bỏ đặc trưng (Ablation Study)", loc="left")
    ax1.grid(axis="x", visible=False)

    # Right: L12 Slide 27 Learning Curve
    ax2.plot(df_lc["mean_train_rows"], df_lc["train_mae_m"], "o--", color=MUTED, linewidth=1.8, label="Train MAE (triệu VND)")
    ax2.plot(df_lc["mean_train_rows"], df_lc["val_mae_m"], "o-", color=BLUE, linewidth=2.3, label="Outer Val MAE (triệu VND)")
    for xr, vmae, r2v in zip(df_lc["mean_train_rows"], df_lc["val_mae_m"], df_lc["val_r2_log"]):
        ax2.text(xr, vmae + 0.35, f"{vmae:.2f}\n(R²={r2v:.2f})", ha="center", va="bottom", fontsize=8.1, color=INK)
    ax2.set_xlabel("Số mẫu huấn luyện trung bình theo tỉ lệ công ty (20% → 100%)")
    ax2.set_ylabel("MAE (triệu VND/tháng)")
    ax2.set_title("Đường cong học (Learning Curve — L12 Slide 27)", loc="left")
    ax2.set_ylim(0, max(df_lc["val_mae_m"].max(), df_lc["train_mae_m"].max()) * 1.22)
    ax2.legend(frameon=False, fontsize=8.8, loc="lower left")

    a0, a3 = df_ablation.iloc[0], df_ablation.iloc[-1]
    fig.suptitle(
        f"Bổ sung 4 khối đặc trưng giúp giảm MAE từ {a0['mae_m']:.2f} xuống {a3['mae_m']:.2f} tr (R²_log {a0['r2_log']:.3f} → {a3['r2_log']:.3f})",
        x=0.02, ha="left", y=1.03, fontsize=12.4, fontweight="bold", color=INK,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5a_07(df_imp: pd.DataFrame, df_cases: pd.DataFrame, out_path: Path) -> None:
    """Dual panel: Global TreeSHAP top 15 features & 5 Representative Case Studies vs ITviec benchmark."""
    _apply_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"wspace": 0.62})

    top15 = df_imp.head(15).iloc[::-1].reset_index(drop=True)
    y1 = np.arange(len(top15))
    cols1 = [BLUE if c >= 0 else ORANGE for c in top15["shap_direction_corr"]]
    ax1.barh(y1, top15["mean_abs_shap_log"], color=cols1, height=0.65, alpha=0.9)
    for yy, val in zip(y1, top15["mean_abs_shap_log"]):
        ax1.text(val + 0.002, yy, f"{val:.3f}", va="center", fontsize=8.0, color=INK2)
    ax1.set_yticks(y1, [f[:26] for f in top15["feature"]], fontsize=8.6)
    ax1.set_xlim(0, float(top15["mean_abs_shap_log"].max()) * 1.25)
    ax1.set_xlabel("Mean |TreeSHAP| trên z = log(lương)")
    ax1.set_title("Top 15 đặc trưng ảnh hưởng P50 (SHAP)", loc="left", fontsize=10.8)
    ax1.grid(axis="y", visible=False)

    # Right: Case Studies [P10, P50, P90] vs Actual & ITviec PDF benchmark
    cs = df_cases.iloc[::-1].reset_index(drop=True)
    y2 = np.arange(len(cs))
    ax2.hlines(y2, cs["pred_p10_m"], cs["pred_p90_m"], color=BLUE, linewidth=4.5, alpha=0.35, label="Khoảng dự đoán [P10, P90]")
    ax2.plot(cs["pred_p50_m"], y2, "o", color=BLUE, markersize=8, label="Dự đoán P50")
    ax2.plot(cs["actual_salary_mid_m"], y2, "D", color=INK, markersize=6.5, label="Thực tế (Actual)")
    has_bm = cs["itviec_pdf_role_median_m"].notna()
    if has_bm.any():
        ax2.plot(cs.loc[has_bm, "itviec_pdf_role_median_m"], y2[has_bm], "^", color=ORANGE, markersize=7.5, label="Mốc ITviec Report")
    for yy, p10, p50, p90, act in zip(y2, cs["pred_p10_m"], cs["pred_p50_m"], cs["pred_p90_m"], cs["actual_salary_mid_m"]):
        ax2.text(p90 + 1.5, yy, f"[{p10:.0f}–{p90:.0f}] | P50={p50:.1f} vs Act={act:.1f}", va="center", fontsize=8.0, color=INK)
    short_cases = [c.replace("Thực tập / Mới tốt nghiệp", "Intern/Fresher").replace("có Title Lead/Senior", "(Title Lead/Sr)") for c in cs["case_label"]]
    ax2.set_yticks(y2, short_cases, fontsize=8.8)
    ax2.set_xlim(0, float(max(cs["pred_p90_m"].max(), cs["actual_salary_mid_m"].max())) * 1.48)
    ax2.set_xlabel("Mức lương (triệu VND/tháng)")
    ax2.set_title("5 hồ sơ JD tiêu biểu vs ITviec Report", loc="left", fontsize=10.8)
    ax2.grid(axis="y", visible=False)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    fig.suptitle("Giải thích mô hình toàn cục (TreeSHAP) và kiểm tra hợp lý trên 5 hồ sơ JD tiêu biểu",
                 x=0.02, ha="left", y=1.02, fontsize=12.5, fontweight="bold", color=INK)
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5b_01(cube_res: dict[str, Any], out_path: Path) -> None:
    """3D Demand Heatmap (role_group x level_norm with <5 masked) & HHI/LQ HN vs HCM."""
    _apply_theme()
    pv = cube_res["pivot_role_level"].copy()
    pv.index = [ROLE_VN.get(r, r) for r in pv.index]

    rm = cube_res["role_metrics"].copy()
    rm_lq = rm[rm["lq_hanoi"].notna() & rm["lq_hcm"].notna() & (rm["role_group"] != "other")].head(12).copy()
    rm_lq["diff"] = rm_lq["lq_hcm"] - rm_lq["lq_hanoi"]
    rm_lq = rm_lq.sort_values("diff").reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 6.2), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.30})

    # Left: Heatmap masking <5 explicitly
    vals = pv.values.astype(float)
    masked_vals = np.where(vals >= 5, vals, np.where(vals > 0, 2.5, 0.0))
    bounds = [0, 0.5, 5, 15, 30, 60, 120, max(125, float(vals.max()) + 1)]
    cmap = ListedColormap(["#f4f3f0", "#ebe8e1"] + SEQ_BLUES[: len(bounds) - 3])
    norm = BoundaryNorm(bounds, cmap.N)
    ax1.imshow(masked_vals, cmap=cmap, norm=norm, aspect="auto")
    ax1.set_xticks(range(pv.shape[1]), pv.columns, rotation=30, ha="right", fontsize=8.5)
    ax1.set_yticks(range(pv.shape[0]), pv.index, fontsize=8.8)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = int(vals[i, j])
            if 0 < v < 5:
                ax1.text(j, i, "<5", ha="center", va="center", fontsize=7.5, color=INK2)
            elif v >= 5:
                ax1.text(j, i, str(v), ha="center", va="center", fontsize=7.8, color="white" if v >= 60 else INK)
    ax1.grid(False)
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.set_title(f"Ma trận Nhu cầu Vị trí × Cấp bậc (ẩn {cube_res['n_suppressed_cells']} ô 3D < 5 tin)", loc="left")

    # Right: Location Quotient comparison HN vs HCM
    y2 = np.arange(len(rm_lq))
    ax2.axvline(1.0, color=INK, linestyle="--", linewidth=1.2, label="Mặt bằng chung (LQ = 1,0)")
    ax2.hlines(y2, rm_lq["lq_hanoi"], rm_lq["lq_hcm"], color=GRID, linewidth=2.0)
    ax2.scatter(rm_lq["lq_hanoi"], y2, color=ORANGE, s=60, label="Hà Nội", zorder=3)
    ax2.scatter(rm_lq["lq_hcm"], y2, color=BLUE, s=60, label="TP. Hồ Chí Minh", zorder=3)
    for yy, vn, hn, hcm in zip(y2, rm_lq["role_vn"], rm_lq["lq_hanoi"], rm_lq["lq_hcm"]):
        ax2.text(max(hn, hcm) + 0.04, yy, f"HN {hn:.2f} | HCM {hcm:.2f}", va="center", fontsize=8.0, color=INK2)
    ax2.set_yticks(y2, rm_lq["role_vn"])
    ax2.set_xlabel("Location Quotient (LQ > 1: chuyên môn hóa cao hơn bình quân)")
    ax2.set_title("Chuyên môn hóa địa lý theo vùng: Hà Nội vs TP.HCM", loc="left")
    ax2.set_xlim(0.2, float(max(rm_lq["lq_hanoi"].max(), rm_lq["lq_hcm"].max())) + 0.55)
    ax2.grid(axis="y", visible=False)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)

    fig.suptitle(
        f"Phân bố 2.686 tin IT: Backend/BA/PM dẫn đầu; che {cube_res['n_suppressed_cells']} ô <5 bảo mật và chỉ rõ phân hóa HN–HCM",
        x=0.02, ha="left", y=1.02, fontsize=12.5, fontweight="bold", color=INK,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5b_02(demand_res: dict[str, Any], out_path: Path) -> None:
    """L4 Slides 23 & 73: Daily Run Sequence Plot with censoring zones, Lag-1/Lag-7 scatter, and DoW profile."""
    _apply_theme()
    df_s = demand_res["df_series"]
    daily = df_s[df_s["granularity"] == "daily"].copy()
    daily["dt"] = pd.to_datetime(daily["period_start"])
    daily = daily.sort_values("dt").reset_index(drop=True)
    # Trim ultra-sparse early July singletons for readability while keeping full Aug-Oct transition clear
    daily_vis = daily[daily["dt"] >= pd.Timestamp("2026-08-15")].copy()

    core = daily[daily["regime"] == "core_7w_sync"].sort_values("dt").reset_index(drop=True)
    diag = demand_res["ts_diagnostics"]

    fig = plt.figure(figsize=(13.8, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.30)
    ax_run = fig.add_subplot(gs[0, :])
    ax_lag = fig.add_subplot(gs[1, 0])
    ax_dow = fig.add_subplot(gs[1, 1])

    # Top: Run sequence plot
    ax_run.axvspan(daily_vis["dt"].min(), pd.Timestamp("2026-09-06"), color=MUTED, alpha=0.14,
                   label=f"Biên trái / Sống sót (<07/09: {diag['n_left_censored_pre_0907']} tin, chủ yếu CareerViet)")
    ax_run.axvspan(pd.Timestamp("2026-09-07"), pd.Timestamp("2026-10-25"), color=BLUE, alpha=0.08,
                   label=f"Cửa sổ đồng bộ 7 tuần (07/09–25/10: {diag['n_core_7w']:,} tin)".replace(",", "."))
    ax_run.axvspan(pd.Timestamp("2026-10-25 12:00"), daily_vis["dt"].max() + pd.Timedelta(days=1), color=ORANGE, alpha=0.13,
                   label=f"Biên phải (>25/10: {diag['n_right_censored_post_1025']} tin, hụt ITviec/VNW)")

    ax_run.plot(daily_vis["dt"], daily_vis["total_jobs"], color=BLUE, linewidth=1.7, marker="o", markersize=3.2)
    med_core = float(core["total_jobs"].median())
    ax_run.axhline(med_core, color=INK, linestyle="--", linewidth=1.1, label=f"Trung vị ngày lõi = {med_core:.0f} tin/ngày")
    ax_run.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax_run.set_ylabel("Số tin đăng / ngày")
    ax_run.set_title(
        f"Run Sequence Plot theo ngày đăng (L4 Slide 23): Wald–Wolfowitz Runs Test Z={diag['runs_test']['z_stat']:.2f}, "
        f"p={diag['runs_test']['p_value']:.4f}",
        loc="left",
    )
    ax_run.legend(frameon=True, facecolor="white", edgecolor=GRID, fontsize=8.3, loc="upper left", ncol=2)

    # Bottom Left: Lag-7 & Lag-1 scatter on core 7w
    yc = core["total_jobs"].to_numpy(dtype=float)
    ax_lag.scatter(yc[:-1], yc[1:], color=MUTED, alpha=0.55, s=26, label=f"Lag-1 (ngày kề): r = {diag['daily_lag1_r']:.2f} (p={diag['daily_lag1_p']:.3f})")
    ax_lag.scatter(yc[:-7], yc[7:], color=BLUE, alpha=0.82, s=34, label=f"Lag-7 (cùng thứ tuần trước): r = {diag['daily_lag7_r']:.2f} (p={diag['daily_lag7_p']:.4f})")
    lims = [0, float(yc.max()) * 1.06]
    ax_lag.plot(lims, lims, color=INK, linestyle=":", linewidth=1.0)
    ax_lag.set_xlabel("Số tin tại ngày t − k")
    ax_lag.set_ylabel("Số tin tại ngày t")
    ax_lag.set_title("Lag Plot (L4 Slide 73): Chu kỳ 7 ngày (Lag-7) rõ rệt hơn Lag-1", loc="left")
    ax_lag.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Bottom Right: Day of week distribution
    dow_df = pd.DataFrame(diag["dow_profile"])
    vn_days = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]
    d_cols = [BLUE, BLUE, BLUE, BLUE, BLUE, ORANGE, ORANGE]
    bars = ax_dow.bar(vn_days, dow_df["mean"], color=d_cols, width=0.6, alpha=0.9)
    for rect, v in zip(bars, dow_df["mean"]):
        ax_dow.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax_dow.set_ylabel("Trung bình tin đăng / ngày (cửa sổ 7 tuần)")
    ax_dow.set_title(
        f"Hiệu ứng ngày trong tuần: Ngày thường {diag['weekday_mean_jobs']:.1f} vs Cuối tuần {diag['weekend_mean_jobs']:.1f} "
        f"(gấp {diag['weekday_to_weekend_ratio']:.1f}x)",
        loc="left",
    )
    ax_dow.set_ylim(0, float(dow_df["mean"].max()) * 1.22)
    ax_dow.grid(axis="x", visible=False)

    fig.suptitle("Chẩn đoán chuỗi thời gian Task 5b: cần tách biên kiểm duyệt và mô hình hóa theo tuần W-SUN",
                 x=0.02, ha="left", y=0.99, fontsize=12.5, fontweight="bold", color=INK)
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5b_03(df_sig: pd.DataFrame, out_path: Path) -> None:
    """Weekly Hot/Cold Signal Forest Plot (Offset GLM IRR + 95% CI) & MK vs BH-FDR."""
    _apply_theme()
    fam = df_sig[df_sig["in_fdr_family"]].sort_values("irr_per_week").reset_index(drop=True)
    y = np.arange(len(fam))

    def _verdict_color(v: str) -> str:
        if "nóng" in v:
            return ORANGE
        if "nguội" in v:
            return BLUE
        if "thăm dò" in v:
            return GREEN
        return MUTED

    cols = [_verdict_color(v) for v in fam["verdict"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"wspace": 0.30})

    # Left: Forest plot of IRR per week
    ax1.axvline(1.0, color=INK, linestyle="--", linewidth=1.3, label="Ổn định (IRR = 1,0)")
    err_lo = np.maximum(0.0, fam["irr_per_week"] - fam["irr_ci_low"])
    err_hi = np.maximum(0.0, fam["irr_ci_high"] - fam["irr_per_week"])
    ax1.errorbar(fam["irr_per_week"], y, xerr=[err_lo, err_hi], fmt="none", ecolor=INK2, elinewidth=1.3, capsize=2.5)
    for yy, irr, q, c in zip(y, fam["irr_per_week"], fam["q_bh_glm"], cols):
        ax1.plot(irr, yy, "o", color=c, markersize=8, zorder=3)
        ax1.text(fam["irr_ci_high"].iloc[yy] + 0.015, yy, f"IRR {irr:.2f} (q={q:.3f})", va="center", fontsize=8.0, color=INK2)
    ax1.set_yticks(y, [f"{r} (n={int(n)})" for r, n in zip(fam["role_vn"], fam["n_7w"])])
    ax1.set_xlabel("Tỷ lệ tăng trưởng hàng tuần IRR = exp(β1) kèm KTC 95% (Offset GLM)")
    ax1.set_title("Hệ số xu hướng tuần Offset GLM (hiệu chỉnh φ)", loc="left", fontsize=10.6)
    ax1.set_xlim(float(fam["irr_ci_low"].min()) * 0.90, float(fam["irr_ci_high"].max()) * 1.26)
    ax1.grid(axis="y", visible=False)

    # Right: Volcano / Quadrant plot of Sen's Slope vs -log10(q_BH)
    q_min = np.minimum(fam["q_bh_glm"].fillna(1.0), fam["q_bh_mk"].fillna(1.0))
    neg_log_q = -np.log10(np.clip(q_min, 1e-4, 1.0))
    ax2.axhline(-np.log10(0.05), color=ORANGE, linestyle="--", linewidth=1.3, label="Ngưỡng BH FDR q = 0,05")
    ax2.axvline(0.0, color=INK, linestyle=":", linewidth=1.0)
    ax2.scatter(fam["sen_slope_share_pct_wk"], neg_log_q, s=fam["n_7w"] * 0.42 + 30, c=cols, alpha=0.88, edgecolors=INK2, linewidths=0.7)
    # Only annotate extreme/notable roles cleanly without overlap
    fam_plot = fam.assign(neg_log_q=neg_log_q).set_index("role_group")
    annot_offsets = {
        "embedded": (0.0, 0.08),
        "fullstack": (-0.02, 0.10),
        "pm_po": (0.0, 0.22),
        "business_analyst": (0.04, 0.11),
        "backend": (-0.06, 0.11),
        "qa_tester": (0.02, 0.22),
        "data_engineer": (-0.01, 0.11),
        "erp": (0.0, 0.09),
        "devops_cloud": (0.02, 0.22),
    }
    for rg_k, (dx, dy) in annot_offsets.items():
        if rg_k in fam_plot.index:
            r_row = fam_plot.loc[rg_k]
            sx, qy, rn = float(r_row["sen_slope_share_pct_wk"]), float(r_row["neg_log_q"]), str(r_row["role_vn"])
            ax2.annotate(rn, xy=(sx, qy), xytext=(sx + dx, min(1.22, qy + dy)),
                         ha="center", fontsize=7.8, color=INK,
                         arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
    ax2.set_ylim(-0.04, 1.40)
    ax2.set_xlim(float(fam["sen_slope_share_pct_wk"].min()) - 0.10, float(fam["sen_slope_share_pct_wk"].max()) + 0.10)
    ax2.set_xlabel("Sen's Slope trên tỷ trọng tuần (điểm % / tuần)")
    ax2.set_ylabel("-log10(min q_BH)")
    ax2.set_title("Ý nghĩa đa giả thuyết (MK & GLM BH-FDR)", loc="left", fontsize=10.6)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    n_firm = int(fam["verdict"].str.contains("vững").sum())
    n_exp = int(fam["verdict"].str.contains("thăm dò").sum())
    fig.suptitle(
        f"Kiểm định vị trí nóng/nguội trên {len(fam)} nhóm vị trí chính (7 tuần): {n_firm} tín hiệu vững, {n_exp} tín hiệu thăm dò sau hiệu chỉnh BH-FDR",
        x=0.02, ha="left", y=1.02, fontsize=12.2, fontweight="bold", color=INK,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5b_04(demand_res: dict[str, Any], out_path: Path) -> None:
    """Small multiples of weekly role share trajectories: Wave 1 (7w, 4 portals) vs Wave 1+2 (10w, ITviec+VNW)."""
    _apply_theme()
    sig = demand_res["df_signals_7w"]
    top8 = sig[sig["in_fdr_family"]].sort_values("n_7w", ascending=False).head(8)["role_group"].tolist()

    w1_df = demand_res["wave1_7w_df"]
    w12_df = demand_res["wave12_10w_df"]
    weeks7 = pd.date_range("2026-09-07", "2026-10-19", freq="W-MON")
    weeks10 = pd.date_range("2026-09-07", "2026-11-09", freq="W-MON")
    tot7 = w1_df.groupby("week_start").size().reindex(weeks7, fill_value=1).to_numpy(dtype=float)
    tot10 = w12_df.groupby("week_start").size().reindex(weeks10, fill_value=1).to_numpy(dtype=float)

    sig_map = sig.set_index("role_group").to_dict(orient="index")
    s10_map = demand_res["df_sensitivity_10w"].set_index("role_group").to_dict(orient="index")

    fig, axes = plt.subplots(2, 4, figsize=(14.4, 6.4), sharex=True, gridspec_kw={"hspace": 0.35, "wspace": 0.22})
    axes_flat = axes.flatten()
    x7 = np.arange(1, 8)
    x10 = np.arange(1, 11)

    for idx, rg in enumerate(top8):
        ax = axes_flat[idx]
        y7 = w1_df[w1_df["role_group"] == rg].groupby("week_start").size().reindex(weeks7, fill_value=0).to_numpy(dtype=float)
        y10 = w12_df[w12_df["role_group"] == rg].groupby("week_start").size().reindex(weeks10, fill_value=0).to_numpy(dtype=float)
        sh7 = y7 / tot7 * 100.0
        sh10 = y10 / tot10 * 100.0

        ax.plot(x7, sh7, "o-", color=BLUE, linewidth=2.0, markersize=4, label="Wave 1 (7 tuần, 4 sàn)")
        ax.plot(x10, sh10, "s--", color=ORANGE, linewidth=1.7, markersize=3.8, label="Wave 1+2 (10 tuần, 2 sàn)")
        ax.axvline(7.5, color=MUTED, linestyle=":", linewidth=1.1)
        s_info = sig_map.get(rg, {})
        s10_info = s10_map.get(rg, {})
        ax.set_title(
            f"{ROLE_VN.get(rg, rg)}\nIRR7={s_info.get('irr_per_week', 1):.2f} | IRR10={s10_info.get('w12_10w_irr', 1):.2f}",
            loc="left",
            fontsize=9.2,
        )
        if idx % 4 == 0:
            ax.set_ylabel("Tỷ trọng tuần (%)")
        if idx >= 4:
            ax.set_xticks([1, 3, 5, 7, 9, 10], ["W1", "W3", "W5", "W7", "W9", "W10"], fontsize=8.2)
        ax.set_ylim(0, max(float(sh7.max()), float(sh10.max())) * 1.28 + 1.0)

    axes_flat[0].legend(frameon=False, fontsize=8.0, loc="upper left")
    fig.suptitle(
        "Quỹ đạo tỷ trọng tuần Top 8 nhóm vị trí: đối chiếu Wave 1 (W1–W7) với kiểm chứng ngoại thời gian Wave 2 tháng 11 (W8–W10)",
        x=0.02, ha="left", y=1.01, fontsize=12.3, fontweight="bold", color=INK,
    )
    fig.savefig(out_path)
    plt.close(fig)


def plot_f5b_05(forecast_res: dict[str, Any], out_path: Path) -> None:
    """1-Week Forecast & Wave 2 November Out-of-Time Backtest visualization."""
    _apply_theme()
    tot_arr = forecast_res["w12_series"]["TOTAL_MARKET"]
    steps_df = forecast_res["df_backtest_steps"]
    agg_df = forecast_res["df_backtest_agg"]
    next_df = forecast_res["df_next_week"]

    best_m = forecast_res["best_model_total_oot"]
    tot_oot_steps = steps_df[
        (steps_df["backtest_regime"] == "Wave2_Nov_OOT_Backtest")
        & (steps_df["series"] == "TOTAL_MARKET")
        & (steps_df["model"] == best_m)
    ].sort_values("target_week")

    nxt_w12 = next_df[(next_df["panel_scope"] == "Post_Wave12_ITviec_VNW") & (next_df["series"] == "TOTAL_MARKET")].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.25})

    # Left: Actual W1..W10 + Backtest W8..W10 + Next-week W11 with 80%/95% PI
    x_hist = np.arange(1, 11)
    ax1.plot(x_hist[:7], tot_arr[:7], "o-", color=BLUE, linewidth=2.2, label="Thực tế Wave 1 (W1–W7, ITviec+VNW)")
    ax1.plot(x_hist[6:], tot_arr[6:], "o-", color=INK, linewidth=2.2, label="Thực tế Wave 2 Tháng 11 (W8–W10)")

    # Plot OOT 1-step forecasts on W8, W9, W10 + W11 next-week
    x_fc = np.array([8, 9, 10, 11])
    pts = np.append(tot_oot_steps["pred_point"].to_numpy(), float(nxt_w12["forecast_point_jobs"]))
    lo80 = np.append(tot_oot_steps["lo80"].to_numpy(), float(nxt_w12["pi80_low"]))
    hi80 = np.append(tot_oot_steps["hi80"].to_numpy(), float(nxt_w12["pi80_high"]))
    lo95 = np.append(tot_oot_steps["lo95"].to_numpy(), float(nxt_w12["pi95_low"]))
    hi95 = np.append(tot_oot_steps["hi95"].to_numpy(), float(nxt_w12["pi95_high"]))

    ax1.fill_between(x_fc, lo95, hi95, color=ORANGE, alpha=0.14, label="Khoảng dự báo 95%")
    ax1.fill_between(x_fc, lo80, hi80, color=ORANGE, alpha=0.28, label="Khoảng dự báo 80%")
    ax1.plot(x_fc, pts, "s--", color=ORANGE, linewidth=2.1, markersize=6, label=f"Dự báo 1 tuần ({best_m})")
    ax1.axvline(7.5, color=MUTED, linestyle=":", linewidth=1.2)
    ax1.text(7.55, float(tot_arr.max()) * 1.08, "Ranh giới Wave 2 OOT →", fontsize=8.3, color=INK2)
    ax1.annotate(f"W11: {pts[-1]:.0f} tin\n[{lo80[-1]:.0f}–{hi80[-1]:.0f}]",
                 xy=(11, pts[-1]), xytext=(9.4, pts[-1] + 85),
                 arrowprops={"arrowstyle": "->", "color": ORANGE}, fontsize=8.5, color=INK)
    ax1.set_xticks(np.arange(1, 12), [f"W{k}" for k in range(1, 12)])
    ax1.set_ylabel("Tổng số tin hợp lệ / tuần (ITviec + VietnamWorks)")
    ax1.set_ylim(0, float(max(hi95.max(), tot_arr.max())) * 1.18)
    ax1.set_title("Backtest 1 bước Tháng 11 (W8–W10) & Dự báo minh họa Tuần W11", loc="left")
    ax1.legend(frameon=False, fontsize=8.0, loc="lower left", ncol=2)

    # Right: Model Backtest Comparison (sMAPE across Wave 1 Rolling & Wave 2 OOT)
    agg_tot = agg_df[agg_df["target_scope"] == "Total_Market"]
    w1_agg = agg_tot[agg_tot["backtest_regime"] == "Wave1_Rolling_CV"].set_index("model")
    w2_agg = agg_tot[agg_tot["backtest_regime"] == "Wave2_Nov_OOT_Backtest"].set_index("model").sort_values("smape_pct", ascending=False)
    ym = np.arange(len(w2_agg))
    ax2.barh(ym - 0.18, w2_agg["smape_pct"], height=0.34, color=ORANGE, label="Wave 2 OOT Backtest (W8–W10)")
    ax2.barh(ym + 0.18, w1_agg.loc[w2_agg.index, "smape_pct"], height=0.34, color=BLUE, label="Wave 1 Rolling CV (W5–W7)")
    for idx_y, (m_id, row_w2) in enumerate(w2_agg.iterrows()):
        ax2.text(row_w2["smape_pct"] + 0.6, idx_y - 0.18, f"{row_w2['smape_pct']:.1f}% (MAE {row_w2['mae']:.0f})", va="center", fontsize=8.0, color=INK)
        v_w1 = w1_agg.loc[m_id, "smape_pct"]
        ax2.text(v_w1 + 0.6, idx_y + 0.18, f"{v_w1:.1f}%", va="center", fontsize=8.0, color=INK2)
    ax2.set_yticks(ym, list(w2_agg.index))
    ax2.set_xlabel("Sai số phần trăm đối xứng sMAPE (%) — thấp hơn là tốt hơn")
    ax2.set_title("So sánh 6 mô hình dự báo chuỗi ngắn trên 2 tầng Backtest", loc="left")
    ax2.set_xlim(0, float(max(w2_agg["smape_pct"].max(), w1_agg["smape_pct"].max())) * 1.38)
    ax2.grid(axis="y", visible=False)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    best_smape = float(w2_agg.iloc[-1]["smape_pct"])
    fig.suptitle(
        f"Dự báo nhu cầu 1 tuần: {best_m} đạt sMAPE {best_smape:.1f}% trên Wave 2 Tháng 11 (giữ ổn định trên chuỗi ngắn)",
        x=0.02, ha="left", y=1.02, fontsize=12.4, fontweight="bold", color=INK,
    )
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_figures(
    df_salary: pd.DataFrame,
    res_5a: dict[str, Any],
    cube_res: dict[str, Any],
    demand_res: dict[str, Any],
    forecast_res: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate all 12 Task 5 figures and return their file paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    t5a = res_5a["tables"]
    d5a = res_5a["diagnostics"]
    primary_name = res_5a["primary_model_name"]
    comp_df = t5a["5a_1_model_comparison_cv"]
    p_metrics = comp_df[comp_df["model"] == primary_name].iloc[0].to_dict()

    paths = [
        figures_dir / "f5a_01_target_distribution_and_log_transform.png",
        figures_dir / "f5a_02_model_ladder_benchmark.png",
        figures_dir / "f5a_03_regularization_and_overfitting_curves.png",
        figures_dir / "f5a_04_predicted_vs_actual_and_residuals.png",
        figures_dir / "f5a_05_calibration_and_subgroup_coverage.png",
        figures_dir / "f5a_06_ablation_and_learning_curve.png",
        figures_dir / "f5a_07_interpretability_shap_and_cases.png",
        figures_dir / "f5b_01_demand_cube_heatmap_and_lq.png",
        figures_dir / "f5b_02_daily_run_lag_and_dow_diagnostics.png",
        figures_dir / "f5b_03_weekly_hot_cold_signals.png",
        figures_dir / "f5b_04_role_trajectories_wave1_vs_wave12.png",
        figures_dir / "f5b_05_one_week_forecast_and_backtest.png",
    ]

    plot_f5a_01(df_salary, paths[0])
    plot_f5a_02(comp_df, primary_name, paths[1])
    plot_f5a_03(d5a, paths[2])
    plot_f5a_04(t5a["5a_7_oof_predictions_public"], p_metrics, paths[3])
    plot_f5a_05(comp_df, t5a["5a_3_subgroup_error_audit"], t5a["5a_4_robustness_and_oot_wave2"], paths[4])
    plot_f5a_06(t5a["5a_2_ablation_feature_blocks"], t5a["5a_5_learning_curve"], paths[5])
    plot_f5a_07(t5a["5a_6_feature_importance_and_linear_coefs"], t5a["5a_8_case_studies_explainability"], paths[6])
    plot_f5b_01(cube_res, paths[7])
    plot_f5b_02(demand_res, paths[8])
    plot_f5b_03(demand_res["df_signals_7w"], paths[9])
    plot_f5b_04(demand_res, paths[10])
    plot_f5b_05(forecast_res, paths[11])
    return paths
