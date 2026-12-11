"""Flask API for a synthetic customer-churn classification baseline."""

import csv
import math
import os
from pathlib import Path

from flask import Flask, jsonify, request
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "customers.csv"
FEATURES = ["tenure_months", "monthly_spend", "support_tickets"]
APP_ENV = os.getenv("APP_ENV", "dev").lower()
if APP_ENV not in {"dev", "sit", "uat", "prod"}:
    raise ValueError("APP_ENV must be one of dev, sit, uat, prod")


def train_model():
    with DATA_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    x = [[float(row[key]) for key in FEATURES] for row in rows]
    y = [int(row["churned"]) for row in rows]
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=7))
    return model.fit(x, y)


MODEL = train_model()
app = Flask(__name__)


def validate(payload):
    if not isinstance(payload, dict):
        raise ValueError("JSON object required")
    values = []
    for key in FEATURES:
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        if value < 0:
            raise ValueError(f"{key} must be non-negative")
        values.append(float(value))
    return values


@app.get("/health")
def health():
    return jsonify({"status": "ok", "environment": APP_ENV})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    try:
        features = validate(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    prediction = int(MODEL.predict([features])[0])
    probability = float(MODEL.predict_proba([features])[0][prediction])
    return jsonify({"prediction": prediction, "class_probability": probability})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), debug=False)
