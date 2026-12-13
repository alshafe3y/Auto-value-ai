
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import model_io

BASE = Path(__file__).parent
ART = BASE / "artifacts"

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="")
app.json.sort_keys = False


# ---------- load the trained model once at start-up ----------
def load_artifacts():
    model_file, metrics_file = ART / "model.joblib", ART / "metrics.json"
    if not model_file.exists() or not metrics_file.exists():
        raise RuntimeError("Model files not found. Run:  python train_model.py")
    bundle = model_io.load_bundle(model_file)
    metrics = json.loads(metrics_file.read_text())
    return bundle, metrics


BUNDLE, METRICS = load_artifacts()
MODEL = BUNDLE["model"]
COLUMNS = BUNDLE["columns"]
FEATURES = BUNDLE["features"]
TOP_MAKES = set(BUNDLE["top_makes"])
TOP_MODELS = set(BUNDLE["top_models"])
CATALOG = BUNDLE["catalog"]
OPTIONS = BUNDLE["options"]
MODEL_YEAR = int(BUNDLE["model_year"])
YEAR_RANGE = (1990, MODEL_YEAR)
VERDICT = METRICS["verdict_rules"]
GREAT_BELOW = VERDICT["great_deal_below_pct"]
OVER_ABOVE = VERDICT["overpriced_above_pct"]


# ---------- validation (mirrors the rules shown in the UI) ----------
def _to_number(value):
    """Return float or None. Accepts numbers and numeric strings like '85,000'."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        text = value.replace(",", "").replace(" ", "").strip()
        if not text:
            return None
        try:
            num = float(text)
        except ValueError:
            return None
    else:
        return None
    return num if math.isfinite(num) else None


def validate(payload):
    """Return (clean_values, errors). errors maps field -> message."""
    errors, clean = {}, {}
    labels = {"year": "First registration year", "km": "Mileage", "hp": "Engine power",
              "ask": "Asking price"}
    for field in ("make", "model", "fuel", "transmission", "body"):
        raw = payload.get(field) if isinstance(payload, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            errors[field] = f"{field.capitalize()} is required."
        else:
            clean[field] = raw.strip()

    for field, label in labels.items():
        raw = payload.get(field) if isinstance(payload, dict) else None
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            errors[field] = f"{label} is required."
            continue
        num = _to_number(raw)
        if num is None:
            errors[field] = f"{label} must be a number."
            continue
        clean[field] = num

    if "year" in clean:
        v = clean["year"]
        if v != int(v):
            errors["year"] = "Year must be a whole number."
        elif not (YEAR_RANGE[0] <= v <= YEAR_RANGE[1]):
            errors["year"] = f"Year must be between {YEAR_RANGE[0]} and {YEAR_RANGE[1]}."
        else:
            clean["year"] = int(v)
    if "km" in clean:
        v = clean["km"]
        if not (0 <= v <= 400000):
            errors["km"] = "Mileage must be between 0 and 400,000 km."
    if "hp" in clean:
        v = clean["hp"]
        if not (40 <= v <= 700):
            errors["hp"] = "Engine power must be between 40 and 700 hp."
    if "ask" in clean and clean["ask"] <= 0:
        errors["ask"] = "Asking price must be more than 0."
    return clean, errors


# ---------- prediction ----------
def build_row(car):
    """Turn one car into the exact dummy-column row the forest was trained on."""
    age = max(0, MODEL_YEAR - car["year"])
    row = {
        "make_clean": car["make"] if car["make"] in TOP_MAKES else "Other",
        "model_clean": car["model"] if car["model"] in TOP_MODELS else "Other",
        "car_age": age,
        "mileage_km": car["km"],
        "km_per_year": car["km"] / (age + 1),
        "power_hp": car["hp"],
        "fuel_clean": car["fuel"],
        "transmission_clean": car["transmission"],
        "body_clean": car["body"],
    }
    frame = pd.DataFrame([row])[FEATURES]
    dummies = pd.get_dummies(frame)
    return dummies.reindex(columns=COLUMNS, fill_value=0)


def verdict_for(diff_pct):
    if diff_pct < GREAT_BELOW:
        return "Great Deal"
    if diff_pct > OVER_ABOVE:
        return "Overpriced"
    return "Fair Price"


def predict_one(car):
    fair = float(MODEL.predict(build_row(car))[0])
    fair = max(500.0, fair)
    diff = (car["ask"] - fair) / fair * 100
    return {
        "fair": int(round(fair)),
        "diff": round(diff, 1),
        "verdict": verdict_for(diff),
        "error": int(round(METRICS["mae"])),
    }


# ---------- API ----------
@app.get("/api/health")
def health():
    return jsonify(status="ok", model=METRICS["model"], listings=METRICS["listings"],
                   mae=round(METRICS["mae"]), trained_at=METRICS["trained_at"])


@app.get("/api/overview")
def overview():
    return jsonify(
        model=METRICS["model"],
        listings=METRICS["listings"],
        rowsRaw=METRICS["rows_raw"],
        rowsClean=METRICS["rows_clean"],
        sampleRows=METRICS["sample_rows"],
        trainRows=METRICS["train_rows"],
        testRows=METRICS["test_rows"],
        featureColumns=METRICS["feature_columns"],
        mae=round(METRICS["mae"]),
        rmse=round(METRICS["rmse"]),
        r2=round(METRICS["r2"], 3),
        bestDepth=METRICS["best_depth"],
        modelYear=MODEL_YEAR,
        yearRange=list(YEAR_RANGE),
        verdictRules=VERDICT,
        catalog=CATALOG,
        options=OPTIONS,
    )


@app.get("/api/results")
def results():
    m = METRICS
    return jsonify(
        rowsRaw=m["rows_raw"],
        rowsClean=m["rows_clean"],
        sampleRows=m["sample_rows"],
        train=m["train_rows"],
        test=m["test_rows"],
        featureColumns=m["feature_columns"],
        cleaningSteps=m["cleaning_steps"],
        models=[m["models"]["linear_regression"], m["models"]["decision_tree"], m["models"]["random_forest"]],
        chosenModel=m["model"],
        bestDepth=m["best_depth"],
        depthSweep=[{"maxDepth": r["max_depth"], "valMae": round(r["val_mae"])} for r in m["depth_sweep"]],
        cvFolds=m["cross_validation"]["folds"],
        cv=[{"model": name, "folds": [round(f, 3) for f in r["folds"]],
             "mean": round(r["mean"], 3), "std": round(r["std"], 3)}
            for name, r in m["cross_validation"]["results"].items()],
        residuals={k: round(v, 1) for k, v in m["residuals"].items()},
        verdictRules=m["verdict_rules"],
        dataset=m["dataset"],
        trainedAt=m["trained_at"],
    )


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="invalid_request", message="Send a JSON body."), 400
    values, errors = validate(payload)
    if errors:
        return jsonify(error="validation_error",
                       message="Check the fields: year 1990-2026, mileage 0-400,000 km, power 40-700 hp.",
                       fields=errors), 400
    return jsonify(predict_one(values))


# ---------- frontend ----------
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return jsonify(error="not_found"), 404
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
