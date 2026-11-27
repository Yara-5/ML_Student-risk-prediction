import os
import threading
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, jsonify, render_template, request

import database as db
import model_pipeline as mp

app = Flask(__name__)
db.init()
if not os.path.exists(mp.MODEL_PATH):
    mp.train_initial()          # first start: train automatically

lock = threading.Lock()
model = mp.load_model()


def reload_model():
    global model
    with lock:
        model = mp.load_model()


def retrain_job():
    result = mp.retrain(db.all_feedback())
    if result.get("accepted"):
        reload_model()
    print("Retrain:", result, flush=True)
    return result


# weekly automatic retraining (run gunicorn with ONE worker)
scheduler = BackgroundScheduler()
scheduler.add_job(retrain_job, "interval", weeks=1)
scheduler.start()


RANGES = {"attendance": (0, 100), "age": (0, 120)}


def clean_input(data):
    """Validate request JSON -> dict of features, or raise ValueError."""
    out = {}
    for f in mp.NUMERIC:
        try:
            v = float(data[f])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"'{f}' must be a number")
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"'{f}' must be a number")
        lo, hi = RANGES.get(f, (None, None))
        if lo is not None and not lo <= v <= hi:
            raise ValueError(f"'{f}' must be between {lo} and {hi}")
        out[f] = v
    for f in mp.CATEGORICAL:
        v = str(data.get(f, "")).strip()
        if not v:
            raise ValueError(f"'{f}' is required")
        out[f] = v
    return out


def p_fail(features):
    df = pd.DataFrame([features])[mp.FEATURES]
    with lock:
        proba = model.predict_proba(df)[0]
        classes = list(model.classes_)
    return float(proba[classes.index(0)])  # class 0 = Fail


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/api/options")
def options():
    """Form fields come from the config + trained encoder, so the UI needs no manual edits."""
    with lock:
        cats = model.named_steps["pre"].named_transformers_["cat"].categories_
    return jsonify(numeric=mp.NUMERIC,
                   categorical={c: [str(v) for v in vals]
                                for c, vals in zip(mp.CATEGORICAL, cats)})


@app.post("/api/predict")
def predict():
    try:
        features = clean_input(request.get_json(force=True, silent=True) or {})
    except ValueError as e:
        return jsonify(error=str(e)), 400
    pf = p_fail(features)
    return jsonify(prediction="Fail" if pf >= 0.5 else "Pass",
                   probability_fail=round(pf, 4), probability_pass=round(1 - pf, 4))


@app.post("/api/feedback")
def feedback():
    data = request.get_json(force=True, silent=True) or {}
    try:
        features = clean_input(data)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    actual = str(data.get("actual_outcome", "")).strip().capitalize()
    if actual not in ("Pass", "Fail"):
        return jsonify(error="actual_outcome must be 'Pass' or 'Fail'"), 400
    db.add(features, actual, str(data.get("predicted", "")))
    return jsonify(status="saved")


@app.post("/api/retrain")  # handy for demoing the online-learning bonus
def retrain_now():
    return jsonify(retrain_job())


if __name__ == "__main__":
    app.run(debug=False, port=int(os.getenv("PORT", 5000)))
