"""
pipeline.py — Load data, build features, score với model đã train
Dùng chung cho cả /api/customers và /api/customer/{id}
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

REFERENCE_DATE = pd.Timestamp("2026-01-01")

# ─────────────────────────────────────────────
# 1. LOAD & CACHE DATA
# ─────────────────────────────────────────────
_cache: dict = {}

def load_excel(data_path: str) -> dict[str, pd.DataFrame]:
    """Load toàn bộ sheets cần thiết, cache lại."""
    key = str(data_path)
    if key in _cache:
        return _cache[key]

    print("[pipeline] Loading Excel data …")
    sheets = pd.read_excel(
        data_path,
        sheet_name=["Khách hàng", "Đơn hàng", "Hợp đồng"],
        engine="openpyxl",
    )
    _cache[key] = sheets
    print("[pipeline] Excel loaded ✓")
    return sheets


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING  (giống notebook)
# ─────────────────────────────────────────────
def _parse_dates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = pd.to_datetime(df[c], errors="coerce", unit="d", origin="1899-12-30")
            else:
                df[c] = pd.to_datetime(df[c],errors='coerce')

    return df


def build_features(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df_kh = sheets["Khách hàng"].copy()
    df_dh = sheets["Đơn hàng"].copy()

    _parse_dates(df_dh, ["NGAY_KY_HD", "NGAY_HIEU_LUC", "NGAY_HET_HAN"])

    # ── Nhãn churn ──
    expired = df_dh[df_dh["NGAY_HET_HAN"] < REFERENCE_DATE][["MA_KH"]].drop_duplicates()
    renewal = df_dh[df_dh["LOAI_HD"].str.contains("Tái tục|tai tuc|renewal", case=False, na=False)]
    renewed = set(renewal["MA_KH"].unique())
    expired["CHURN"] = expired["MA_KH"].apply(lambda x: 0 if x in renewed else 1)

    # ── RFM từ Đơn hàng ──
    rfm = (
        df_dh.groupby("MA_KH")
        .agg(
            recency_days=("NGAY_KY_HD", lambda x: (REFERENCE_DATE - x.max()).days),
            frequency=("MA_DON", "count"),
            monetary=("PHIBH", "sum"),
            avg_contract_months=("THOI_HAN_THANG", "mean"),
            n_products=("MA_GSP", "nunique"),
            n_channels=("MA_KENHBANCHITIET", "nunique"),
            last_contract_value=("GIA_TIEN", "last"),
        )
        .reset_index()
    )

    # ── Merge ──
    df = (
        expired
        .merge(df_kh, on="MA_KH", how="left")
        .merge(rfm, on="MA_KH", how="left")
    )

    # ── Encode categoricals (giống notebook) ──
    cat_cols = [c for c in df.select_dtypes(include="object").columns if c != "MA_KH"]
    for col in cat_cols:
        df[col] = df[col].astype(str).fillna("Unknown")
        df[col], _ = pd.factorize(df[col])

    return df


# ─────────────────────────────────────────────
# 3. LOAD MODEL
# ─────────────────────────────────────────────
def load_model(model_path: str):
    with open(model_path, "rb") as f:
        saved = pickle.load(f)
    return saved  # dict: model, features, threshold, model_name, le_dict


# ─────────────────────────────────────────────
# 4. SCORE
# ─────────────────────────────────────────────
def score(df: pd.DataFrame, saved: dict) -> pd.DataFrame:
    model    = saved["model"]
    features = saved["features"]
    threshold = saved.get("threshold", 0.5)

    # Chỉ lấy features model cần, fill missing
    X = df.reindex(columns=features, fill_value=0)
    proba = model.predict_proba(X)[:, 1]

    df = df.copy()
    df["churn_probability"] = np.round(proba, 4)
    df["churn_predicted"]   = (proba >= threshold).astype(int)
    df["churn_segment"] = pd.cut(
        proba,
        bins=[-0.001, 0.30, 0.60, 0.80, 1.001],
        labels=["Low Risk", "Medium Risk", "High Risk", "Very High Risk"],
    )
    return df


# ─────────────────────────────────────────────
# 5. SHAP VALUES
# ─────────────────────────────────────────────
def compute_shap(df: pd.DataFrame, saved: dict, max_rows: int = 2000) -> np.ndarray | None:
    try:
        import shap
        model    = saved["model"]
        features = saved["features"]
        clf      = model.named_steps["clf"]
        pre      = model.named_steps["pre"]

        X = df.reindex(columns=features, fill_value=0)
        X_proc = pre.transform(X.iloc[:max_rows])

        try:
            explainer   = shap.TreeExplainer(clf)
            shap_vals   = explainer.shap_values(X_proc)
            base_val    = float(explainer.expected_value)
            if isinstance(shap_vals, list):          # RF returns list[class]
                shap_vals = shap_vals[1]
                base_val  = float(explainer.expected_value[1])
        except Exception:
            bg = X_proc[:50]
            explainer = shap.KernelExplainer(clf.predict_proba, bg)
            raw       = explainer.shap_values(X_proc[:max_rows])
            shap_vals = raw[:, :, 1]
            base_val  = float(explainer.expected_value[1])

        return shap_vals, base_val, features

    except Exception as e:
        print(f"[pipeline] SHAP failed: {e}")
        return None, 0.0, []


# ─────────────────────────────────────────────
# 6. FULL PIPELINE — gọi từ API
# ─────────────────────────────────────────────
def run_pipeline(data_path: str, model_path: str) -> dict:
    sheets  = load_excel(data_path)
    df      = build_features(sheets)
    saved   = load_model(model_path)
    df      = score(df, saved)

    shap_matrix, base_val, feat_names = compute_shap(df, saved, max_rows=len(df))

    return dict(
        df          = df,
        saved       = saved,
        shap_matrix = shap_matrix,
        base_val    = base_val,
        feat_names  = feat_names,
    )
