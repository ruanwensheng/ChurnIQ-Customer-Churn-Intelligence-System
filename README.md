# ChurnIQ — Customer Churn Intelligence System

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?logo=fastapi)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-4.3-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?logo=powerbi)

> **End-to-end churn prediction system** — từ raw data đến interactive dashboard, tích hợp ML pipeline + SHAP explainability + Power BI report cho business stakeholders.
![alt text](static/1.gif)

## Mục lục

- [Tổng quan](#-tổng-quan)
- [Kiến trúc hệ thống](#-kiến-trúc-hệ-thống)
- [Kết quả model](#-kết-quả-model)
- [Tech stack](#-tech-stack)
- [Cài đặt & chạy](#-cài-đặt--chạy)
- [API Endpoints](#-api-endpoints)
- [Cấu trúc thư mục](#-cấu-trúc-thư-mục)

---

## Tổng quan

ChurnIQ là hệ thống dự đoán churn khách hàng B2B cho doanh nghiệp bảo hiểm, gồm 3 thành phần chính:

| Thành phần | Mô tả |
|---|---|
| **ML Pipeline** | Feature engineering (RFM), train XGBoost/LightGBM, output `.pkl` |
| **FastAPI Backend** | Serve model, tính SHAP, cung cấp REST API |
| **Interactive Dashboard** | HTML/JS frontend — filter, search, SHAP waterfall chart |
| **Power BI Report** | Business-facing report cho stakeholder không kỹ thuật |

**Bài toán:** Khách hàng nào có nguy cơ không tái tục hợp đồng bảo hiểm? → Ưu tiên chăm sóc đúng người, đúng lúc.

---

##  Kết quả model

![alt text](static/2.png)
| Metric | Score |
|---|---|
| **AUC-ROC** | *0.9946* |
| **Accuracy** | *0.98* |
| **Precision (Churn=1)** | *0.99* |
| **Recall (Churn=1)** | *0.97* |
| **F1-Score** | *0.9795* |

> Model được chọn qua cross-validation giữa XGBoost, LightGBM và Random Forest. Threshold tối ưu hóa theo business cost (false negative tốn kém hơn false positive).

**Top features (SHAP):**


- `recency_days` — Số ngày kể từ lần mua cuối
- `monetary` — Tổng phí bảo hiểm đã đóng
- `avg_contract_months` — Thời hạn hợp đồng trung bình
- `frequency` — Số lần giao dịch
- `n_products` — Số loại sản phẩm đang dùng

---

## Tech Stack

**Data & ML**
- `pandas` + `openpyxl` — xử lý Excel 3 sheets
- `scikit-learn` — pipeline, preprocessing
- `XGBoost` / `LightGBM` — gradient boosting models
- `SHAP` — model explainability (TreeExplainer)

**Backend**
- `FastAPI` — REST API server
- `uvicorn` — ASGI server

**Frontend & BI**
- Vanilla HTML/CSS/JS — interactive dashboard (zero framework dependency)
- `Power BI Desktop` — business report (file `.pbix`)

---

## Cài đặt & Chạy

### Yêu cầu
- Python 3.11
- Anaconda (khuyến nghị)

### 1. Clone repo & setup môi trường

```bash
git clone https://github.com/your-username/churniq.git
cd churniq

conda create -n churniq python=3.11 -y
conda activate churniq
pip install -r requirements.txt
```

### 2. Copy data & model

```
churniq/
├── data/
│   └── Data_V1_2026.xlsx    ← đặt file Excel vào đây
└── model/
    └── churn_model.pkl      ← output từ churn_prediction.ipynb
```

> **Lưu ý:** File Excel và model không được commit lên repo (dữ liệu nhạy cảm). Chạy notebook `churn_prediction.ipynb` để tạo lại `churn_model.pkl`.

### 3. Chạy server

```bash
conda activate churniq
uvicorn main:app --reload --port 8000
```

Lần đầu chạy mất ~1–2 phút để load data + tính SHAP.

### 4. Mở dashboard

```
http://localhost:8000
```

### 5. (Tùy chọn) Xem Power BI report

Mở file `DataEx__2_.pbix` bằng **Power BI Desktop** (miễn phí tại microsoft.com/powerbi).

---

## API Endpoints

| Method | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/` | Dashboard HTML |
| `GET` | `/api/summary` | KPI tổng quan (tổng KH, avg prob, churn rate) |
| `GET` | `/api/customers` | Danh sách có filter, sort, pagination |
| `GET` | `/api/customer/{MA_KH}` | Chi tiết 1 KH + SHAP values |

**Query params cho `/api/customers`:**

```
page=1&page_size=20&segment=High+Risk&search=KH001&sort_by=churn_probability&sort_dir=desc
```

**Ví dụ response `/api/customer/KH001`:**

```json
{
  "id": "KH001",
  "churn_probability": 0.8432,
  "segment": "Very High Risk",
  "recency_days": 420,
  "frequency": 2,
  "monetary": 12500000,
  "shap_base": 0.32,
  "shap_values": {
    "recency_days": 0.2341,
    "monetary": -0.0812,
    "frequency": 0.1203
  }
}
```

---

## Cấu trúc thư mục

```
churniq/
├── main.py                  ← FastAPI server (entry point)
├── pipeline.py              ← Feature engineering, scoring, SHAP
├── churn_prediction.ipynb   ← EDA + model training notebook
├── requirements.txt
├── data/
│   └── Data_V1_2026.xlsx    ← (không commit)
├── model/
│   └── churn_model.pkl      ← (không commit)
├── templates/
│   └── index.html           ← Dashboard frontend
├── static/                  ← CSS/JS static files
└── assets/                  ← Screenshots, GIFs cho README
```

---
