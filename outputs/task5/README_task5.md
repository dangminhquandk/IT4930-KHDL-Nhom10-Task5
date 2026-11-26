# Báo cáo Kỹ thuật Task 5 — Dự đoán Khoảng Lương `[P10, P50, P90]` & Phân tích / Dự báo Nhu cầu Tuyển dụng IT Việt Nam

**Môn học:** IT4930 / IT4142 — Nhập môn Khoa học dữ liệu (GV: Thân Quang Khoát — Nhóm 10)  
**Tác vụ:** Task 5a (Hồi quy phân vị khoảng lương & API cho Task 6b) và Task 5b (Phân bố nhu cầu 3D, Kiểm định vị trí nóng/nguội theo tuần & Dự báo 1 tuần)  
**Khả năng tái lập:** Toàn bộ pipeline chạy cố định `SEED = 42` qua `.venv/bin/python -m src.task5.run_all`, kiểm chứng bằng 30 unit & integration tests (`tests/test_task5.py`).

---

## BLUF — Kết quả Cốt lõi Đạt được
1. **Task 5a (Dự đoán khoảng lương `[P10, P50, P90]`):** Mô hình chính **`Tier 4b: Blended Ensemble + OOF-CQR`** (kết hợp `LightGBM Quantile` + `Quantile Random Forest` + `Ridge (L2) + OOF Residual` hiệu chỉnh bằng Out-of-Fold Cross-Conformalized Quantile Regression) vượt Baseline `HierarchicalCellMedian` có ý nghĩa thống kê trên **toàn bộ độ đo** qua 5-fold `GroupKFold(company_group_key)`:
   - **MAE (P50):** `12,66 triệu VND/tháng` vs Baseline `13,96 tr` ($\Delta = -1,32\text{ tr}$, KTC 95% Cluster Bootstrap `[-1,81; -0,83]`, **$p < 0,001$**).
   - **$R^2_{\log}$:** **`0,4506`** (Baseline: `0,2471`); trên tập bỏ `intern` đạt **`0,4256`** (vượt mốc `0,363` chỉ dùng biến kiểm soát của Task 4b).
   - **Mean Pinball Loss & Winkler 80%:** `4,14 tr` (vs `4,82 tr`, $p < 0,001$) và `60,83 tr` (vs `74,81 tr`, $p < 0,001$).
   - **Hiệu chuẩn & Đơn điệu:** Độ phủ thực nghiệm `[P10, P90]` đạt **`80,05%`** (mục tiêu danh nghĩa 80%) với độ rộng trung bình **`39,95 tr`** hẹp hơn Baseline (`40,11 tr`), và **`0,00%` quantile crossing** trên mọi tập kiểm thử.
   - **Kiểm chứng ngoại thời gian Wave 2 Tháng 11 (`n = 164` tin mới):** Đạt **MAE `10,80 tr`** (Baseline `13,76 tr`), **$R^2_{\log} = 0,4338$**, **độ phủ `81,71%`** (`78,05%` trên 82 công ty hoàn toàn chưa từng thấy).
2. **Task 6b API (`SalaryIntervalPredictor`):** Đóng gói tại `outputs/task5/models/salary_model_bundle.joblib` (`3,34 MB`), hỗ trợ cả `predict_from_structured` lẫn `predict_from_raw_jd`, hoàn toàn **stateless**, độ trễ trung bình **`20,90 ms/JD`** (`< 50 ms` SLA).
3. **Task 5b (Nhu cầu & Dự báo):** Demand Cube `2.686` tin IT hợp lệ (`0` thiếu ngày đăng sau bản vá) che bảo mật `148/234` ô `< 5` tin; chẩn đoán chuỗi ngày phát hiện chu kỳ 7 ngày mạnh ($r_{\text{Lag-7}} = 0,776 \gg r_{\text{Lag-1}} = 0,314$, ngày thường gấp `7,7x` cuối tuần). Trên 7 tuần đồng bộ Wave 1, sau kiểm soát quá phân tán và hiệu chỉnh Benjamini–Hochberg FDR, chưa có nhóm vị trí nào đạt $q_{\text{BH}} < 0,05$ (`0` tín hiệu vững; `embedded` và `erp` ở mức thăm dò $p_{\text{raw}} < 0,05$), nhưng mở rộng lên **panel 10 tuần Wave 1+2** làm lộ rõ làn sóng tăng nhu cầu tháng 11 ở `Data Scientist/AI` ($q_{\text{BH}} = 0,0000$), `DevOps/Cloud` ($q_{\text{BH}} = 0,0077$) và `Security` ($q_{\text{BH}} = 0,0266$). Trong dự báo 1 tuần trên Wave 2 OOT, **SES** đạt **`sMAPE = 12,92%`** (`MAE = 30,82 tin/tuần`) cho toàn thị trường và **Damped Holt** dẫn đầu nhóm vị trí lớn (`sMAPE = 31,98%`).

---

## 1. Định nghĩa Bài toán, Dữ liệu & Các Bản vá Bắt buộc (`L0` Slides 8–9)

### 1.1 Bài toán & Input / Output
- **Task 5a — Dự đoán khoảng lương:** Cho một tin tuyển dụng IT $x_i$ (hoặc mô tả JD văn bản thô từ người dùng ở Task 6b) thuộc danh mục hợp lệ trước thời điểm thu thập lượt xem/đóng tin, mô hình dự đoán bộ ba phân vị đơn điệu $\hat{y}(x_i) = [\hat{q}_{0,10}(x_i), \hat{q}_{0,50}(x_i), \hat{q}_{0,90}(x_i)]$ tính bằng **triệu VND/tháng** sao cho $\hat{q}_{0,10} \le \hat{q}_{0,50} \le \hat{q}_{0,90}$ và $\mathbb{P}(Y \in [\hat{q}_{0,10}, \hat{q}_{0,90}]) \approx 80\%$.
- **Task 5b — Phân bố nhu cầu & Dự báo ngắn hạn:** Tổng hợp khối nhu cầu 3 chiều `(role_group × level_norm × city3)`, định lượng thiên lệch biên và tự tương quan chuỗi theo ngày, kiểm định xu hướng tuần `W-SUN` của từng nhóm vị trí, và dự báo số lượng tin đăng tuần kế tiếp $\hat{Y}_{t+1}$ kèm khoảng dự báo 80%/95%.

### 1.2 Dữ liệu Đầu vào & Khắc phục Lỗi Thực tế
| Tập dữ liệu | Quy mô chuẩn hóa | Bản vá / Quy tắc áp dụng (KHÔNG sửa file gốc) |
|---|---|---|
| **Wave 1 Nhu cầu (`df_demand`)** | **2.686 tin IT** (`VNW 949, ITviec 897, CareerViet 703, TopDev 137`; `1.034` cụm công ty) | **Bản vá #1:** Coalesce **đúng 6 cột** (`posted_date, posted_first, first_seen, last_seen, city_group, work_mode_clean`) cho `236` dòng VietnamWorks bị khuyết từ `du_lieu_bo_sung.csv` → `0` dòng thiếu `effective_posted_date`; áp dụng `city_fix` tạo `city3`. |
| **Wave 1 Lương chính (`df_salary`)** | **1.198 tin** (`ITviec 774, CareerViet 225, VNW 180, TopDev 19`; `575` cụm công ty) | Giữ nguyên 100% cột lương Excel chốt, áp dụng đúng 4 luật lọc bất thường của Task 4a (`48` tin bị loại: `34 intern>15tr, 8 ngoài [3,300], 6 fresher>30tr`). Median = **`35,00 tr`**, IQR = **`23,94 tr`** (`25,00–48,94 tr`). |
| **Wave 1 Tập kiểm định biên (`df_censored`)** | **110 tin** (`79 up_to`, `31 from` trong `[3, 300]`) | Tách khỏi tập train; chỉ dùng kiểm định tính nhất quán biên (`P10 <= salary_max_m`, `P90 >= salary_min_m`). |
| **Wave 2 OOT (`df_wave2_oot_salary`)** | **164 tin mới** (`85 VNW, 79 ITviec`; `82` công ty hoàn toàn mới) | **Khắc phục lỗi đơn vị ẩn:** Phát hiện các dòng ITviec Wave 2 ghi `currency='USD'` nhưng `salary_text` là VND (`'30 - 45m'`, `'18-20 tr vnđ/tháng'`) → kiểm tra token tiền tệ trong `salary_text` trước khi nhân tỷ giá `1 USD = 25.000 VND`; trích 203 kỹ năng bằng `Matcher(skills_dict.json)` và khử trùng chéo. |
| **Bản vá #2 Entity Resolution (`company_group_key`)** | Hợp nhất `3.055` tên về cụm doanh nghiệp gốc | Chuẩn hóa Unicode, cắt hậu tố pháp nhân (`TNHH, CP, TMCP, JSC, Co., Ltd...`) và gom alias tập đoàn (ví dụ **4 mã MB Bank `{247, 628, 675, 854}` → `mbbank`**). |

---

## 2. Biểu diễn Đặc trưng & Cơ sở Toán học trong Phạm vi Slide Môn học

### 2.1 Kiến trúc Đặc trưng 4 Khối (Fit 100% trong từng Fold — Zero Leakage)
Tất cả phép biến đổi nằm trong [`SalaryFeaturePipeline`](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/features.py), tạo **`302` đặc trưng đầu vào** trên toàn Wave 1 (chặn cứng `FORBIDDEN_LEAKAGE_COLS` và biến chứa số tiền):
- **Khối A (Core Metadata):** One-hot `role_group`, `level_norm`, `city3`, `site`, `exp_bin`; thứ tự `level_rank`, `exp_min_imputed` (trung vị phân tầng theo `level_norm` trong train fold), cờ `exp_missing`, `is_net`.
- **Khối B (Company & Language Context):** `company_type`, `work_mode_clean`, `company_size_band`, `n_provinces`, `jd_log_len`, bộ phát hiện JD tiếng Anh (`is_english_jd`, `english_stopword_ratio`), và **Empirical Bayes Target Encoding** (`role × level`, `role × city`, `role × company_type`, độ trơn $m=10$) tính **out-of-fold 5-fold GroupKFold nội bộ** trên train fold để chống rò rỉ nhãn.
- **Khối C (Multi-Layer Skills + `TruncatedSVD` — `L4` Slides 60–68):** Đếm kỹ năng đa tầng (`n_skills_total`, `n_skills_tech`, `n_skills_required`, `n_skills_preferred`, `n_skills_advanced`, `total_match_weight`), đếm theo nhóm `category`, nhị phân hóa kỹ năng phổ biến (`freq >= 15`), và **`TruncatedSVD(12 thành phần)`** trên ma trận TF-IDF 203 kỹ năng (giải thích `29,19%` phương sai chuẩn hóa).
- **Khối D (Safe Title Signals):** 12 cờ từ khóa thâm niên/chuyên môn (`senior`, `lead/principal`, `architect`, `manager`, `director`, `brse`, `ai/ml`...) cứu thông tin cho `734/1.198` (`61,3%`) tin lương có `level_norm == 'unknown'`.

### 2.2 Biến đổi Mục tiêu (`L4` Slides 28–30) & Thang Tiến hóa 5 Tầng Mô hình (`L7` + Ensemble + CQR)
Biến đổi $z = \log(\text{salary\_mid\_m})$ giảm **Skewness từ `1,735` xuống `-0,373`** và **Kurtosis từ `4,081` xuống `1,491`**, cho phép học ổn định trên miền log rồi quy đổi ngược $\hat{y}_\tau = \max\big(3, \min(300, \exp(\hat{z}_\tau))\big)$ kèm hàm chiếu đơn điệu `np.maximum.accumulate`:
1. **Tier 0 — `HierarchicalCellMedianModel`:** Trung vị và phân vị `[P10, P50, P90]` thực nghiệm theo bậc `(role × level × site) → (role × level) → ... → global` (ngưỡng tối thiểu `8` mẫu).
2. **Tier 1 — Mô hình Tuyến tính (`L7` Slides 12–24):** `OLS` bộc lộ đa cộng tuyến nặng ($\overline{\kappa(A^TA)} = 56.309,6$); `Ridge ($L_2$)` co hệ số khắc phục đa cộng tuyến đưa $R^2_{\log}$ từ `0,3317` (OLS) lên **`0,4656`**; `LASSO ($L_1$)` chọn lọc thưa còn trung bình **`31,8 / 302`** đặc trưng; `Linear QuantileRegressor` tối ưu trực tiếp Pinball Loss $\rho_\tau(u) = u(\tau - \mathbb{I}_{u<0})$.
3. **Tier 2 — Cây & Bagging (`L7` Slides 25–63):** `DecisionTree` quét `max_depth = 1..15` cho thấy điểm tối ưu ở `depth = 5` (`13,70 tr`) trước khi overfitting; **Quantile Random Forest (QRF)** trích xuất trực tiếp phân vị có trọng số từ tập lá của 220 cây.
4. **Tier 3 — Boosting (`LightGBMQuantileModel`):** Tối ưu riêng $\tau \in \{0,10; 0,50; 0,90\}$ bằng inner 3-fold `GroupKFold`.
5. **Tier 4 — `BlendedQuantileEnsemble + OOF-CQR`:** Kết hợp lồi `LightGBM + QRF + Ridge` trên không gian log và hiệu chỉnh hậu kỳ bằng **Out-of-Fold Conformalized Quantile Regression (CQR)** theo điểm bất hợp chuẩn $E_i = \max(\hat{z}_{0,10}^{(-k)}(x_i) - z_i,\; z_i - \hat{z}_{0,90}^{(-k)}(x_i))$ đảm bảo bảo chứng độ phủ hữu hạn mẫu $\approx 80\%$.

---

## 3. Đánh giá Mô hình 5a trên 6 Trục `L12` (Nested GroupKFold & Wave 2 OOT)

Bảng chi tiết đầy đủ xem tại [5a_1_model_comparison_cv.csv](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/outputs/task5/tables/5a_1_model_comparison_cv.csv) và workbook [bang_task5.xlsx](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/outputs/task5/bang_task5.xlsx):

| Mô hình | MAE (tr) | MdAE (tr) | $R^2_{\log}$ | Mean Pinball | Cov 80% | Width (tr) | Winkler 80% | $\Delta$ MAE vs Baseline (95% CI, $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Tier 0: HierarchicalCellMedian** | 13,96 | 8,75 | 0,2471 | 4,82 | 69,6% | 40,11 | 74,81 | — (Baseline) |
| Tier 1a: OLS + OOF Residual | 14,74 | 9,26 | 0,3317 | 4,92 | 83,8% | 52,61 | 73,83 | +0,75 `[-0,12; +1,60]`, $p=0,096$ |
| Tier 1b: Ridge ($L_2$) + OOF Res | 12,94 | 7,72 | **0,4656** | 4,30 | 80,5% | 41,27 | 64,36 | −1,04 `[-1,57; -0,53]`, $p<0,001$ |
| Tier 1c: LASSO ($L_1$) + OOF Res | 13,21 | 7,95 | 0,4566 | 4,40 | 79,5% | 40,94 | 66,06 | −0,78 `[-1,33; -0,26]`, $p=0,002$ |
| Tier 1d: Linear QuantileReg | 13,11 | 7,78 | 0,4506 | 4,41 | 75,7% | 39,98 | 66,76 | −0,87 `[-1,42; -0,37]`, $p<0,001$ |
| Tier 2a: DecisionTree Quantile | 13,67 | 8,43 | 0,3034 | 4,63 | 76,9% | 42,05 | 70,56 | −0,31 `[-0,83; +0,21]`, $p=0,218$ |
| Tier 2b+: QRF + OOF-CQR | 12,71 | 7,50 | 0,4190 | 4,16 | 82,6% | 42,66 | 61,19 | −1,26 `[-1,74; -0,79]`, $p<0,001$ |
| Tier 3a: LightGBM (Raw) | 12,86 | 7,38 | 0,3876 | 4,27 | 71,1% | 32,27 | 63,82 | −1,12 `[-1,58; -0,62]`, $p<0,001$ |
| Tier 3b: LightGBM + OOF-CQR | 12,86 | 7,38 | 0,3876 | 4,20 | 82,6% | 42,00 | 61,65 | −1,12 `[-1,59; -0,61]`, $p<0,001$ |
| **Tier 4b: Blended Ens + OOF-CQR (Primary)** | **12,66** | **7,26** | **0,4506** | **4,14** | **80,1%** | **39,95** | **60,83** | **−1,32 `[-1,81; -0,83]`, $p<0,001$** |

- **Khả năng mở rộng & Kiểm thử Độ vững (`5a_4`, `5a_5`):**
  - *Learning Curve (`L12` Slide 27):* Val MAE giảm đều từ `13,69 tr` (20% công ty, ~199 tin) xuống `12,86 tr` (100% công ty) khi cỡ mẫu tăng.
  - *App 6b Masking Stress Test:* Khi ẩn `level_norm` MAE tăng nhẹ lên `12,94 tr` (Cov `81,6%`); khi giới hạn `<= 3` kỹ năng MAE `12,92 tr`; khi ẩn cả `level` lẫn `exp_min_years` MAE `13,24 tr` (vẫn vượt Baseline và giữ Cov `80,6%`).
  - *Kiểm định biên `110` tin Censored:* `97,5%` tin `up_to` (`79` tin) có $P10 \le \text{trần}$, `83,9%` tin `from` (`31` tin) có $P90 \ge \text{sàn}$, `0,00%` quantile crossing.
  - *Đối chiếu Báo cáo Lương ITviec PDF (2024–2026):* Tương quan hạng Spearman theo nhóm vị trí đạt $\rho = 0,552$, chênh lệch trung bình giữa trung vị dự đoán trên ITviec và báo cáo ITviec là `5,29 tr/tháng`.
  - *Giải trình TreeSHAP (`5a_6`, `5a_8`):* `site_careerviet`, `exp_min_imputed`, `english_stopword_ratio`, `skill_svd_5`, `level_rank`, `te_role_level` là các biến phân tách mạnh nhất (diễn giải là **liên kết có điều kiện**, không phải quan hệ nhân quả).

---

## 4. Kết quả Task 5b — Phân bố Nhu cầu, Vị trí Nóng/Nguội & Dự báo 1 Tuần

- **Khối nhu cầu 3D (`5b_1`):** `234` tổ hợp có tin trên `2.686` tin; **`148` ô nhỏ (`< 5` tin)** được gắn cờ `suppress_lt5 = True` và hiển thị `"<5"` đúng chuẩn bảo mật nhóm. TP.HCM chuyên môn hóa cao hơn ở `ERP (LQ=1,33)` và `Backend (LQ=1,21)`, trong khi Hà Nội nổi trội ở `Business Analyst (LQ=1,20)`, `Security (LQ=1,18)` và `Data Scientist/AI (LQ=1,17)`.
- **Chẩn đoán chuỗi thời gian (`5b_2`, `L4` Slides 23, 73):**
  - Tách biệt rạch ròi **`165` tin biên trái `< 2026-09-07`** (thiên lệch sống sót CareerViet) và **`54` tin biên phải `> 2026-10-25`** (hụt ITviec/VNW) để xác lập **cửa sổ chuẩn 7 tuần đồng bộ (`2026-09-07 .. 2026-10-25`, `n = 2.467` tin)**.
  - Ngày thường đăng trung bình `67,0 tin/ngày` so với `8,7 tin/ngày` cuối tuần (**gấp `7,7x`**), tạo ra tự tương quan **Lag-7 = `0,776` ($p < 10^{-8}$)** vượt trội **Lag-1 = `0,314`**.
- **Kiểm định Nóng/Nguội (`5b_3`, `5b_4`):**
  - *Trên 7 tuần Wave 1 (`14` nhóm vị trí $\ge 25$ tin):* Các vị trí `Data Scientist/AI` ($\hat{\phi}=3,71$), `Business Analyst` ($\hat{\phi}=2,78$), `DevOps/Cloud` ($\hat{\phi}=2,25$) có quá phân tán mạnh; sau hiệu chỉnh Quasi-Poisson & Benjamini–Hochberg FDR, **`0` nhóm đạt $q_{\text{BH}} < 0,05$**, chỉ có `embedded` ($\text{IRR}=0,844, p=0,040, q=0,563$) và `erp` (Mann–Kendall $\tau=0,714, p=0,030, q=0,423$) ở mức **Tín hiệu thăm dò (yếu)**.
  - *Khám phá mới trên Panel 10 tuần Wave 1+2 (`07/09–15/11`, `ITviec+VNW`, `n = 2.541`):* Khi bổ sung 3 tuần tháng 11, lực lượng mẫu tăng lên làm lộ rõ **tín hiệu nóng mạnh** ở `Data Scientist/AI` ($\text{IRR}=1,139$, $q_{\text{BH}}=0,0000$), `DevOps/Cloud` ($\text{IRR}=1,139$, $q_{\text{BH}}=0,0077$) và `Security` ($\text{IRR}=1,126$, $q_{\text{BH}}=0,0266$), đồng thời `Fullstack` hạ nhiệt ($\text{IRR}=0,913$, $q_{\text{BH}}=0,0353$).
- **Backtest Dự báo 1 tuần (`5b_5`, `5b_6`):** Trên tập Out-of-Time tháng 11 (`W8–W10`), **`SES`** đạt `sMAPE = 12,92%`, `MAE = 30,82 tin/tuần`, `Coverage 80% = 100%` vượt xa `Ridge_AR` (`20,35%`) và `Poisson_Trend_GLM` (`25,10%`), chứng minh phương pháp làm trơn bảo thủ phù hợp hơn hồi quy xu hướng trên chuỗi rất ngắn ($T=7\text{–}9$ tuần).

---

## 5. Kiến trúc Mã nguồn & Hướng dẫn Tích hợp cho Task 6a / 6b (`L0` Slide 10)

| Module / File | Vai trò chính & Lớp / Hàm cốt lõi |
|---|---|
| [config.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/config.py) | `PATHS`, `SEED=42`, bảng màu đồng bộ Task 4a, `FORBIDDEN_LEAKAGE_COLS`. |
| [data_loader.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/data_loader.py) | `load_wave1_datasets()` (Bản vá #1 & #2), `load_wave2_and_panel()`, `load_itviec_pdf_benchmarks()`. |
| [features.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/features.py) | `SalaryFeaturePipeline` (4 khối A–D, OOF Target Encoding, `TruncatedSVD(12)`). |
| [salary_models.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/salary_models.py) | `HierarchicalCellMedianModel`, `LinearResidualQuantileModel`, `LinearQuantileRegressorModel`, `DecisionTreeQuantileModel`, `QuantileRandomForestModel`, `LightGBMQuantileModel`, `BlendedQuantileEnsemble`, `ConformalQuantileWrapper`. |
| [salary_eval.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/salary_eval.py) | `run_task5a_evaluation()`, `cluster_bootstrap_ci_and_pval()`, `compute_salary_metrics()`. |
| [predictor_api.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/predictor_api.py) | **`SalaryIntervalPredictor`** (`predict_from_structured`, `predict_from_raw_jd`) — dành riêng cho **App Task 6b**. |
| [demand_analysis.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/demand_analysis.py) | `build_demand_cube()`, `analyze_time_series_and_signals()`, `benjamini_hochberg()`. |
| [demand_forecast.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/demand_forecast.py) | `run_demand_forecasting()` (Naive, MA3, SES, Damped Holt, Poisson GLM, Ridge AR + 2-layer backtest). |
| [plotting.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/plotting.py) | `generate_all_figures()` xuất 12 biểu đồ PNG DPI 180. |
| [run_all.py](file:///Users/quandkh/Documents/Learning%20Hub/KHDL/src/task5/run_all.py) | CLI tái lập trọn gói tạo `tables/*.csv`, `bang_task5.xlsx`, `summary_task5.json`, `models/`, `figures/`. |

```python
from src.task5.predictor_api import SalaryIntervalPredictor

predictor = SalaryIntervalPredictor()  # nạp outputs/task5/models/salary_model_bundle.joblib
res = predictor.predict_from_raw_jd(
    jd_text="Senior Backend Engineer (Java, Spring Boot, AWS, Docker). 4+ years in Ho Chi Minh City.",
    title="Senior Java Backend Engineer",
)
# -> {'p10_m': ..., 'p50_m': ..., 'p90_m': ..., 'top_positive_drivers': [...], 'latency_ms': ~20.9}
```

---

## 6. Thư viện Kế thừa & Khám phá / Hạn chế Trung thực
- **Thư viện mã nguồn mở kế thừa:** `numpy`, `pandas`, `scipy` (Mann–Kendall, Theil–Sen, Skew/Kurtosis), `scikit-learn` (GroupKFold, Ridge, LASSO, QuantileRegressor, RandomForestRegressor, TruncatedSVD, TfidfVectorizer), `lightgbm` (Quantile Boosting), `statsmodels` (Poisson/Quasi-Poisson/Negative Binomial Offset GLM, SES, Damped Holt), `shap` (TreeExplainer), `matplotlib`, `openpyxl`, `joblib`, `pypdf`, `pytest`, `nbconvert`.
- **Hạn chế trung thực:** (1) Mẫu lương thiên về ITviec (`64,6%`) và các tin chịu công khai khoảng lương; (2) Sai số mở rộng mạnh ở phân khúc `> 80 triệu VND/tháng` do yếu tố thưởng/cổ phiếu/ngoại tệ không ghi đủ trong JD; (3) Chuỗi Wave 1 chỉ dài 7 tuần nên kiểm định đơn lẻ chưa đủ lực mẫu nếu thiếu Wave 2.
