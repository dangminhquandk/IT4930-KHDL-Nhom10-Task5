# IT4930 — Nhập môn Khoa học Dữ liệu (GV: Nguyễn Văn Sơn — Nhóm 10) — Task 5

Hệ thống mô hình hóa khoảng lương **\[P10, P50, P90\]** (`Task 5a`), API suy luận cho **Task 6b** (`SalaryIntervalPredictor`), và phân tích phân bố nhu cầu — kiểm định vị trí nóng/nguội — dự báo ngắn hạn **1 tuần** (`Task 5b`) trên dữ liệu tuyển dụng IT Việt Nam.

> **Bảo mật & Dữ liệu gốc:** Toàn bộ dữ liệu thô (`data/`), slide bài giảng (`slide/`), tài liệu nội bộ (`project/`, `đề cương/`) và môi trường ảo (`.venv/`) được loại trừ khỏi Git qua `.gitignore`. Repository chỉ chứa mã nguồn, notebook, kiểm thử tự động, báo cáo kỹ thuật, bảng tổng hợp đã che ô `<5`, biểu đồ và gói mô hình Task 6b (`3,50 MB`) được huấn luyện thuần trên bộ **203 kỹ năng chuẩn (`skills_rerun`)**.

---

## Kết quả Cốt lõi (`SEED = 42`)

### Task 5a — Dự đoán Khoảng Lương `[P10, P50, P90]` (`n = 1.198` tin hợp lệ, 5-fold `GroupKFold` theo `company_group_key`, `300` đặc trưng)
- **Mô hình chính:** `Tier 4b: Blended Ensemble + OOF-CQR` (`LightGBM Quantile` + `Quantile Random Forest` + `Ridge L2 + OOF Residual` + Out-of-Fold Conformalized Quantile Regression).
- **MAE (P50):** `12,65 triệu VND/tháng` vs Baseline `HierarchicalCellMedian` `13,96 tr` ($\Delta = -1,33\text{ tr}$, KTC 95% Cluster Bootstrap `[-1,82; -0,84]`, **$p < 0,001$**).
- **$R^2_{\log}$:** **`0,4531`** (Baseline: `0,2471`); trên tập bỏ `intern` (`n = 1.186`): **`0,4283`**.
- **Mean Pinball Loss / Winkler 80%:** `4,12 tr` (vs `4,82 tr`) / `60,28 tr` (vs `74,81 tr`).
- **Hiệu chuẩn & Đơn điệu:** Độ phủ thực nghiệm `[P10, P90]` đạt **`80,80%`** (mục tiêu `80%`), độ rộng trung bình **`39,93 tr`** (hẹp hơn Baseline `40,11 tr`), **`0,00%` quantile crossing**.
- **Kiểm chứng Ngoại thời gian Wave 2 (Tháng 11, `n = 164` tin mới):** `MAE = 10,78 tr` (Baseline: `13,78 tr`), $R^2_{\log} = 0,4435$, độ phủ `84,15%` (`80,49%` trên `82` công ty chưa từng xuất hiện).

### Task 5b — Phân bố Nhu cầu, Tín hiệu Nóng/Nguội & Dự báo 1 Tuần (`n = 2.686` tin IT hợp lệ)
- **Khối nhu cầu 3D (`role_group × level_norm × city3`):** `234` tổ hợp, tự động che **`148` ô `<5` tin**.
- **Chẩn đoán chuỗi thời gian:** Xác định **cửa sổ chuẩn 7 tuần đồng bộ** (`2026-09-07 .. 2026-10-25`, `n = 2.467`); ngày thường gấp **`7,7x`** cuối tuần ($r_{\text{Lag-7}} = 0,776 \gg r_{\text{Lag-1}} = 0,314$).
- **Kiểm định xu hướng tuần (Quasi-Poisson/NB GLM + Mann–Kendall + BH-FDR):** Trên 7 tuần Wave 1 chưa có vị trí đạt $q_{\text{BH}} < 0,05$ (`embedded`, `erp` ở mức thăm dò); trên panel 10 tuần Wave 1+2 lộ rõ xu hướng tăng ở `Data Scientist/AI` ($q_{\text{BH}} = 0,0000$), `DevOps/Cloud` ($q_{\text{BH}} = 0,0077$), `Security` ($q_{\text{BH}} = 0,0266$) và giảm ở `Fullstack` ($q_{\text{BH}} = 0,0353$).
- **Dự báo 1 tuần trên Wave 2 OOT:** `SES` đạt `sMAPE = 12,92%`, `MAE = 30,82 tin/tuần` cho toàn thị trường; `Damped_Holt` dẫn đầu nhóm vị trí lớn (`sMAPE = 31,98%`).

---

## Cấu trúc Thư mục

```text
.
├── src/task5/                  # Mã nguồn module hóa cho Task 5a, 5b & API 6b
│   ├── config.py
│   ├── data_loader.py
│   ├── features.py
│   ├── salary_models.py
│   ├── salary_eval.py
│   ├── predictor_api.py
│   ├── demand_analysis.py
│   ├── demand_forecast.py
│   ├── plotting.py
│   └── run_all.py
├── notebooks/                  # Notebooks đã thực thi đầy đủ output & biểu đồ
│   ├── task5a_salary_modeling.ipynb
│   └── task5b_demand_forecasting.ipynb
├── outputs/task5/
│   ├── README_task5.md         # Báo cáo kỹ thuật đầy đủ & giải trình thuật toán
│   ├── bang_task5.xlsx         # Workbook 15 sheets tổng hợp bảng 5a & 5b
│   ├── summary_task5.json      # Toàn bộ chỉ số đầu ra chuẩn hóa
│   ├── models/                 # salary_model_bundle.joblib (3,50 MB) & model_card.json
│   ├── tables/                 # 14 bảng CSV kết quả (5a_1..5a_8, 5b_1..5b_6)
│   └── figures/                # 12 biểu đồ chuẩn xuất bản (f5a_01..07, f5b_01..05)
├── tests/test_task5.py         # 33 unit & integration tests
├── requirements.txt
└── README.md
```

Báo cáo kỹ thuật chi tiết xem tại [outputs/task5/README_task5.md](outputs/task5/README_task5.md).

---

## Tích hợp Nhanh cho Task 6b (Không cần `data/`)

Gói mô hình [`outputs/task5/models/salary_model_bundle.joblib`](outputs/task5/models/salary_model_bundle.joblib) đã được đóng gói sẵn trong repo (stateless, độ trễ trung bình `23,05 ms/JD` < `50 ms` SLA):

```python
from src.task5.predictor_api import SalaryIntervalPredictor

predictor = SalaryIntervalPredictor()  # tự nạp outputs/task5/models/salary_model_bundle.joblib
res = predictor.predict_from_raw_jd(
    title="Senior Backend Engineer (Python, Go, Kubernetes)",
    jd_text="Yêu cầu 3 đến 5 năm kinh nghiệm Python, PostgreSQL, Docker, Kubernetes, AWS...",
    city="Hồ Chí Minh",
)
print(res["p10_m"], res["p50_m"], res["p90_m"], res["top_positive_drivers"])
```

---

## Cài đặt & Tái lập Toàn bộ Pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Chạy 33 kiểm thử tự động
pytest -v tests/test_task5.py

# Tái lập toàn bộ pipeline 5a + 5b (yêu cầu gắn thư mục data/raw_group/ cục bộ)
python -m src.task5.run_all
```
