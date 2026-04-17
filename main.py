"""
main.py — FastAPI server cho Churn Dashboard
Chạy: uvicorn main:app --reload --port 8000
"""
import os, math, json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from pipeline import run_pipeline

# ─────────────────────────────────────────────
# CONFIG — chỉnh 2 dòng này nếu đổi đường dẫn
# ─────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_PATH  = BASE_DIR / "data" / "Data_V1_2026.xlsx"
MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"

app = FastAPI(title="Churn Intelligence API")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

# ── Global state (loaded once on startup) ────
_state: dict = {}


@app.on_event("startup")
async def startup():
    print("[server] Running pipeline …")
    result = run_pipeline(str(DATA_PATH), str(MODEL_PATH))
    _state.update(result)
    print(f"[server] Ready — {len(result['df']):,} customers scored ✓")


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def _seg_label(seg: str) -> str:
    return {"Low Risk": "Thấp", "Medium Risk": "Trung bình",
            "High Risk": "Cao", "Very High Risk": "Rất cao"}.get(seg, seg)


def _row_to_dict(row: pd.Series, idx: int) -> dict:
    shap_matrix = _state.get("shap_matrix")
    base_val    = _state.get("base_val", 0.32)
    feat_names  = _state.get("feat_names", [])

    shap_values = {}
    if shap_matrix is not None and idx < len(shap_matrix):
        shap_values = {
            feat_names[i]: round(float(shap_matrix[idx][i]), 4)
            for i in range(len(feat_names))
        }

    return {
        "id":                 str(row.get("MA_KH", "")),
        "churn_probability":  round(float(row["churn_probability"]), 4),
        "churn_predicted":    int(row["churn_predicted"]),
        "churn_actual":       int(row.get("CHURN", 0)),
        "segment":            str(row["churn_segment"]),
        "segment_label":      _seg_label(str(row["churn_segment"])),
        "tuoi":               int(row["TUOI"])    if pd.notna(row.get("TUOI"))    else None,
        "gioi_tinh":          str(row.get("GIOI_TINH", "")),
        "nghe_nghiep":        str(row.get("NGHENGHIEP", "")),
        "xhkh":               str(row.get("XHKH", "")),
        "recency_days":       int(row["recency_days"])         if pd.notna(row.get("recency_days"))        else None,
        "frequency":          int(row["frequency"])            if pd.notna(row.get("frequency"))           else None,
        "monetary":           float(row["monetary"])           if pd.notna(row.get("monetary"))            else None,
        "avg_contract_months":float(row["avg_contract_months"])if pd.notna(row.get("avg_contract_months"))else None,
        "n_products":         int(row["n_products"])           if pd.notna(row.get("n_products"))          else None,
        "n_channels":         int(row["n_channels"])           if pd.notna(row.get("n_channels"))          else None,
        "shap_base":          round(base_val, 4),
        "shap_values":        shap_values,
    }


# ─────────────────────────────────────────────
# ROUTES — DATA API
# ─────────────────────────────────────────────
@app.get("/api/summary")
def summary():
    df = _state["df"]
    seg_counts = df["churn_segment"].value_counts().to_dict()
    return {
        "total":           len(df),
        "avg_probability": round(float(df["churn_probability"].mean()), 4),
        "churn_rate_actual": round(float(df["CHURN"].mean()), 4),
        "model_name":      _state["saved"].get("model_name", "Unknown"),
        "threshold":       round(_state["saved"].get("threshold", 0.5), 3),
        "segments":        {k: int(v) for k, v in seg_counts.items()},
    }


@app.get("/api/customers")
def customers(
    page:     int = Query(1, ge=1),
    page_size:int = Query(20, ge=5, le=200),
    segment:  Optional[str] = None,
    search:   Optional[str] = None,
    sort_by:  str = "churn_probability",
    sort_dir: str = "desc",
):
    df = _state["df"].copy()

    # filter
    if segment and segment != "all":
        df = df[df["churn_segment"] == segment]
    if search:
        q = search.lower()
        mask = (
            df["MA_KH"].str.lower().str.contains(q, na=False) |
            df.get("NGHENGHIEP", pd.Series(dtype=str)).str.lower().str.contains(q, na=False) |
            df.get("XHKH",       pd.Series(dtype=str)).str.lower().str.contains(q, na=False)
        )
        df = df[mask]

    # sort
    asc = sort_dir == "asc"
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=asc)

    total      = len(df)
    total_pages= math.ceil(total / page_size) or 1
    start      = (page - 1) * page_size
    page_df    = df.iloc[start : start + page_size]

    # build rows (no shap for list — perf)
    rows = []
    for _, row in page_df.iterrows():
        rows.append({
            "id":               str(row.get("MA_KH", "")),
            "churn_probability":round(float(row["churn_probability"]), 4),
            "churn_actual":     int(row.get("CHURN", 0)),
            "segment":          str(row["churn_segment"]),
            "segment_label":    _seg_label(str(row["churn_segment"])),
            "nghe_nghiep":      str(row.get("NGHENGHIEP", "")),
            "tuoi":             int(row["TUOI"]) if pd.notna(row.get("TUOI")) else None,
            "xhkh":             str(row.get("XHKH", "")),
        })

    return {
        "total":       total,
        "total_pages": total_pages,
        "page":        page,
        "page_size":   page_size,
        "data":        rows,
    }


@app.get("/api/customer/{customer_id}")
def customer_detail(customer_id: str):
    df = _state["df"]
    # case-insensitive match
    mask = df["MA_KH"].str.lower() == customer_id.lower()
    if not mask.any():
        raise HTTPException(404, f"Không tìm thấy khách hàng: {customer_id}")

    idx = int(df[mask].index[0])
    # positional index in df for shap lookup
    pos = int(df.index.get_loc(idx)) if hasattr(df.index, 'get_loc') else idx
    row = df.loc[idx]
    return _row_to_dict(row, pos)


# ─────────────────────────────────────────────
# ROUTE — FRONTEND
# ─────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index():
    html_path = BASE_DIR / "templates" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))
