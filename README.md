
```
(or `./run.sh`, which installs, trains if needed, and starts the app).
The trained model is already in `artifacts/`, so it starts immediately.

### Re-train from the raw data (optional)
```bash
# put the listings CSV in data/used_cars_europe.csv (see data/README.txt)
python train_model.py                 # rewrites artifacts/
python train_model.py --data other.csv
```
Training the full pipeline takes about 3 minutes on one core.

### Tests
```bash
python -m unittest discover -s tests -v
```

### Deploy

`Procfile` is included (`gunicorn app:app`), so it runs on any buildpack host.

**Render**
1. Push this folder to a GitHub repository.
2. Render → **New → Web Service** → connect the repo.
3. Settings: **Runtime** Python 3 · **Build Command** `pip install -r requirements.txt`
   · **Start Command** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2`.
4. **Create Web Service**. First build takes ~2 minutes; the app is live at
   `https://<name>.onrender.com`. No environment variables and no data file are needed,
   because `artifacts/` is committed.

**Railway**
1. Push this folder to a GitHub repository.
2. Railway → **New Project → Deploy from GitHub repo** → pick the repo.
3. Railway reads the `Procfile`; if it asks, set **Start Command**
   `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2`.
4. **Settings → Networking → Generate Domain** to get the public URL.

Both hosts run `gunicorn`, so `requirements.txt` must keep `gunicorn` in it.

## What the model does (same as the notebook)

1. **Load** 500,000 listings (9 columns: make, model_group, price_eur,
   mileage_km, reg_year, power_hp, fuel, transmission, body_type).
2. **Step 1, basic cleaning**: drop duplicates and rows missing make / price / mileage /
   year / power / fuel / gearbox, fill missing model and body with `Unknown`, unify the
   brand, fuel, transmission and body labels written in several languages, drop the
   original text columns, keep realistic limits (€2,500-150,000 · 0-400,000 km ·
   40-700 hp · 1990-2026), then add `car_age` and `km_per_year` → **447,814** rows.
3. **Step 2, extra cleaning** (not in the course): duplicates on the unified columns,
   brands with fewer than 20 listings, a 0 km car older than 2 years, more than
   100,000 km per year, and a wide 3×IQR rule on price, mileage, power and km per year
   → **426,107** rows.
4. **Group rare labels**: the top 40 brands and top 100 models stay, everything else
   becomes `Other`.
5. **Features**: `make_clean`, `model_clean`, `car_age`, `mileage_km`, `km_per_year`,
   `power_hp`, `fuel_clean`, `transmission_clean`, `body_clean` → `get_dummies`
   → **163** columns.
6. **Split**: a random sample of 150,000 cars, 80/20 →
   **120,000** train / **30,000** test.
7. **Models**: Linear Regression, Decision Tree (depth 18), and a Random Forest whose
   `max_depth` is chosen on a validation split of the training data.

Row count at every cleaning step:

| Step | Rows left |
|---|---|
| Step 1 result | 447,814 |
| Duplicates on unified columns | 445,427 |
| Wrong brands (fewer than 20 listings) | 445,130 |
| 0 km on an old car | 445,109 |
| Over 100,000 km per year | 445,107 |
| IQR rule (3x) on price_eur | 437,923 |
| IQR rule (3x) on mileage_km | 437,626 |
| IQR rule (3x) on power_hp | 427,411 |
| IQR rule (3x) on km_per_year | 426,107 |

## Results (on the 30,000 unseen test cars)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | €4,751 | €6,845 | 0.798 |
| Decision Tree | €3,725 | €5,935 | 0.848 |
| Random Forest | €2,999 | €4,681 | 0.906 |

The **Random Forest** is the model the app uses: **MAE €2,999**, RMSE €4,681,
R² 0.906. That MAE is the "average model error on unseen cars" shown in the verdict card.

`max_depth` sweep (validation MAE, 15 trees each):

| max_depth | Validation MAE |
|---|---|
| 10 | €3,844 |
| 14 | €3,357 |
| 18 | €3,171 |
| 22 | €3,099 |
| 26 | €3,079 |

Chosen depth: **26**.

5-fold cross-validation on the training data (R² per fold):

| Model | Folds | Mean |
|---|---|---|
| Linear Regression | 0.801 · 0.799 · 0.802 · 0.803 · 0.799 | 0.801 |
| Decision Tree | 0.850 · 0.835 · 0.845 · 0.850 · 0.843 | 0.845 |
| Random Forest (20 trees) | 0.902 · 0.897 · 0.901 · 0.905 · 0.897 | 0.901 |

Residuals of the forest: mean €-2,
median €-204,
5th-95th percentile €-6,503 to €7,090;
67% of test cars land within one MAE.

## The verdict

```
diff = (asking price - fair value) / fair value * 100
diff <  -10%  ->  Great Deal
|diff| <= 10% ->  Fair Price
diff >  +10%  ->  Overpriced
```

The meter maps diff onto −30%…+30%, so the knob sits left of centre for a good deal
and at the far right for a clearly overpriced car. The ±figure under the verdict is the
model's MAE, not a guess.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | service + model status |
| GET | `/api/overview` | catalogue for the dropdowns (brand → models, fuel, transmission, body) and the numbers the Home page shows |
| GET | `/api/results` | model quality: the three models, the depth sweep, the CV folds, rows per cleaning step |
| POST | `/api/predict` | value one car |

`POST /api/predict`
```json
{ "make": "Volkswagen", "model": "Golf", "year": 2019, "km": 85000, "hp": 150,
  "fuel": "Petrol", "transmission": "Manual", "body": "Small Car / Hatchback", "ask": 15900 }
```
→ `200`
```json
{ "fair": 0, "diff": 0.0, "verdict": "Fair Price", "error": 2999 }
```
(`fair`, `diff` and `verdict` are the model's answer; `error` is the MAE in euros.)

Invalid input → `400 { "error": "validation_error", "message": "…", "fields": { "km": "…" } }`.
Rules (identical in the browser and on the server): every field required · numbers only ·
year 1990-2026 · mileage 0-400,000 km · power 40-700 hp · asking price > 0.
A make or model the forest has never seen is not an error: it is treated as `Other`,
exactly like the training pipeline does, so the app always answers.

The dropdowns are built from the trained artifacts, not from a hardcoded list: a brand
only appears if it is one of the top 40, and only the models the forest actually saw are
offered. Re-train on a different CSV and the menus change with the model.

## UI states implemented (from the design)
Home · Analyze (empty, validation errors, loading, Great Deal / Fair Price / Overpriced,
server error) · mobile layout (390 px).

## Project layout
```
app.py            Flask backend + validation + prediction
train_model.py    full pipeline, writes artifacts/
artifacts/        model.joblib (forest + feature pipeline), metrics.json
static/           index.html, styles.css, app.js, fonts (no build step, no CDN)
tests/            API tests
data/             where the CSV goes if you want to re-train (README.txt)
Procfile, run.sh, requirements.txt
```

## Notes
* **Data.** The model was trained on his `used_cars_europe_part1_a_500k.csv` (500,000
  listings, the nine columns the notebook reads). That CSV is not part of this project:
  `data/README.txt` says where to put it if you want to re-train. The pipeline, the limits
  and the 150k training sample are the notebook's own, so the row counts and metrics here
  reproduce the numbers printed in his notebook.
* `artifacts/model.joblib` is ~9 MB: `model_io.py` stores the forest as compact arrays
  (int32 structure, float32 thresholds and leaf values) and rebuilds real scikit-learn trees
  on load. Unpacked at float64 the same forest is ~100 MB. Predictions are unchanged -
  scikit-learn compares thresholds in float32 anyway. It was written with scikit-learn
  1.7.2; on a different major version, re-run `python train_model.py`.
* The training year is 2026, matching the notebook's `car_age = 2026 - reg_year`.
* `metrics.json` is the single source of truth: the Home page figures, the verdict card's
  ±error and the API all read it.
