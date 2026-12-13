from pathlib import Path
import json
import joblib, pandas as pd
from flask import Flask, jsonify, render_template, request

RF = joblib.load(Path(__file__).parent / "artifacts" / "model.joblib")
METRICS = json.loads((Path(__file__).parent / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
app = Flask(__name__, static_folder="static", static_url_path="")
app.json.sort_keys = False

@app.get("/")
def index():
    return app.send_static_file("index.html")

@app.get("/api/health")
def health():
    return jsonify(status="ok")

@app.get("/api/overview")
def overview():
    return jsonify(METRICS)

@app.post("/api/predict")
def predict():
    d = request.get_json(silent=True) or {}
    try:
        make, model = d["make"], d["model"]
        year, km, hp, ask = int(d["year"]), float(d["km"]), float(d["hp"]), float(d["ask"])
        assert model in METRICS["catalog"][make] and 1990 <= year <= 2026
        assert 0 <= km <= 400000 and 40 <= hp <= 700 and ask > 0
        for k in METRICS["options"]:
            assert d[k] in METRICS["options"][k]
    except (KeyError, ValueError, TypeError, AssertionError):
        return jsonify(error="Check the fields: year 1990-2026, mileage 0-400,000 km, power 40-700 hp."), 400
    age = 2026 - year
    row = dict.fromkeys(METRICS["columns"], 0)
    row.update(car_age=age, mileage_km=km, km_per_year=km / (age + 1), power_hp=hp)
    cats = {"make_clean": make if make in METRICS["known_makes"] else "Other",
            "model_clean": model if model in METRICS["known_models"] else "Other",
            **{k: d[k] for k in METRICS["options"]}}
    for k, v in cats.items():
        if f"{k}_{v}" in row:
            row[f"{k}_{v}"] = 1
    fair = float(RF.predict(pd.DataFrame([row], columns=METRICS["columns"]))[0])
    diff = (ask - fair) / fair * 100
    verdict = "Great Deal" if diff < -10 else "Overpriced" if diff > 10 else "Fair Price"
    return jsonify(fair=round(fair), diff=round(diff, 1), verdict=verdict)

if __name__ == "__main__":
    app.run(debug=False)
