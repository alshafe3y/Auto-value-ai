"""Runs the notebook's own cleaning + Random Forest cells and saves the model."""
import json, joblib, matplotlib; matplotlib.use("Agg")
import numpy as np, os
from pathlib import Path
here = Path(__file__).parent
cells = json.loads((here/"notebook.ipynb").read_text(encoding="utf-8"))["cells"]
os.chdir(here/"data"); (here/"artifacts").mkdir(exist_ok=True)
g = {"display": lambda *a: None}
for i in (2, 4, 11, 13, 15, 17, 21, 23, 25, 27, 29, 32, 34):
    exec("".join(cells[i]["source"]), g)
d, rf, X, y, pred = g["df_strong"], g["rf"], g["X"], g["y_test"], g["rf_pred"]
imp = {}
for col, v in zip(X.columns, rf.feature_importances_):
    key = next((f for f in g["features"] if col == f or col.startswith(f + "_")), col)
    imp[key.replace("_clean", "")] = imp.get(key.replace("_clean", ""), 0) + float(v)
known = d[d.model_group != "Unknown"]
sample = np.random.RandomState(42).choice(len(y), 350, replace=False)
metrics = {
  "raw_rows": len(g["df"]), "rows": len(d), "train": len(g["X_train"]), "test": len(y),
  "models": g["results"].to_dict("records"),
  "cleaning": [[s, int(n)] for s, n in g["steps"]],
  "depth_search": [[int(a), float(b)] for a, b in zip(g["depths"], g["val_mae"])],
  "importance": dict(sorted(imp.items(), key=lambda x: -x[1])),
  "brand_price": {k: float(v) for k, v in d.groupby("make").price_eur.median()[d.make.value_counts().head(10).index].sort_values(ascending=False).items()},
  "actual_vs_predicted": [[float(y.iloc[i]), round(float(pred[i]))] for i in sample],
  "columns": list(X.columns), "known_makes": sorted(map(str, g["top_makes"])), "known_models": sorted(map(str, g["top_models"])),
  "catalog": {k: sorted(map(str, v)) for k, v in known.groupby("make").model_group.unique().items()},
  "options": {c: sorted(d[c].dropna().astype(str).unique().tolist()) for c in ("fuel_clean", "transmission_clean", "body_clean")},
}
joblib.dump(rf, here/"artifacts"/"model.joblib", compress=("xz", 9))
(here/"artifacts"/"metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
print("rows", len(d), "MAE", np.mean(np.abs(y-pred)))
