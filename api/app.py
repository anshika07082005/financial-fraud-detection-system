from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any

import pandas as pd
import joblib
import numpy as np
import os

# OPTIONAL SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except:
    SHAP_AVAILABLE = False

# =========================
# FASTAPI APP
# =========================

app = FastAPI(
    title="AI Fraud Detection API"
)

# =========================
# LOAD MODEL
# =========================

MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("✅ Model loaded")

# =========================
# SAFE SHAP LOADING
# =========================

explainer = None

if SHAP_AVAILABLE:

    try:
        explainer = shap.TreeExplainer(model)
        print("✅ SHAP Explainer loaded")

    except Exception as e:

        print(f"⚠️ SHAP disabled: {e}")

        explainer = None

# =========================
# ANALYTICS STORAGE
# =========================

analytics_data = {
    "total_predictions": 0,
    "frauds_detected": 0,
    "genuine_transactions": 0
}

# =========================
# REQUEST MODEL
# =========================

class BatchRequest(BaseModel):
    data: List[Dict[str, Any]]
    threshold: float = 0.5

# =========================
# ROOT ENDPOINT
# =========================

@app.get("/")
def home():

    return {
        "message": "Fraud Detection API Running"
    }

# =========================
# METRICS ENDPOINT
# =========================

@app.get("/metrics")
def metrics():

    return analytics_data

# =========================
# PREDICTION ENDPOINT
# =========================

@app.post("/predict_batch")
def predict_batch(request: BatchRequest):

    try:

        df = pd.DataFrame(request.data)

        # REMOVE CLASS COLUMN IF PRESENT
        if "Class" in df.columns:
            df = df.drop("Class", axis=1)

        # SCALE
        scaled_data = scaler.transform(df)

        # PREDICT
        probabilities = model.predict_proba(scaled_data)[:, 1]

        predictions = (
            probabilities >= request.threshold
        ).astype(int)

        # =========================
        # RISK LEVELS
        # =========================

        risk_levels = []

        for p in probabilities:

            if p > 0.8:
                risk_levels.append("HIGH")

            elif p > 0.5:
                risk_levels.append("MEDIUM")

            else:
                risk_levels.append("LOW")

        # =========================
        # SHAP VALUES
        # =========================

        shap_values_output = []

        if explainer is not None:

            try:

                # ONLY SMALL SAMPLE FOR SPEED
                sample_for_shap = scaled_data[:10]

                shap_values = explainer(sample_for_shap)

                shap_values_output = (
                    np.abs(shap_values.values)
                    .mean(axis=0)
                    .tolist()
                )

            except Exception as e:

                print("⚠️ SHAP runtime error:", e)

                shap_values_output = []

        # =========================
        # UPDATE ANALYTICS
        # =========================

        fraud_count = int(predictions.sum())

        analytics_data["total_predictions"] += len(predictions)

        analytics_data["frauds_detected"] += fraud_count

        analytics_data["genuine_transactions"] += (
            len(predictions) - fraud_count
        )

        # =========================
        # RESPONSE
        # =========================

        return {

            "predictions": predictions.tolist(),

            "probabilities": probabilities.tolist(),

            "risk_levels": risk_levels,

            "shap_values": shap_values_output
        }

    except Exception as e:

        return {
            "error": str(e)
        }