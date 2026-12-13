# AutoValue AI: Used Car Price Prediction and Deal Evaluation

## Run it
```bash
pip install -r requirements.txt
python app.py            # open http://localhost:5000
```
(or `./run.sh`)

### Re-train (optional)
Put the CSV in `data/`, then `python train_model.py`.

### Tests
```bash
python -m unittest discover -s tests -v
```

### Deploy
`Procfile` is included for Render / Railway / Heroku.
