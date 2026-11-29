import os
import threading
import time
import numpy as np
import pandas as pd
from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, jsonify, render_template, request

import database as db
import model_pipeline as mp

app = Flask(__name__)
db.init()


def load_or_train():
    """Load the saved model; if it is missing or from an older code version, train a fresh one."""
    try:
        m = mp.load_model()
        m.named_steps["pre"].named_transformers_["cat"].named_steps["oh"]   # current structure?
        return m
    except Exception as e:
        print(f"Saved model missing or outdated ({type(e).__name__}); training a new one...", flush=True)
        print("Metrics:", mp.train_initial(), flush=True)
        return mp.load_model()


lock = threading.Lock()
model = load_or_train()


def reload_model():
    global model
    with lock:
        model = mp.load_model()


def retrain_job(force=False):
    fb = db.all_feedback()
    latest = int(fb["id"].max()) if not fb.empty else 0
    if not force and latest <= db.last_retrain_id():
        result = {"accepted": False, "reason": "no new feedback since the last retraining"}
    else:
        result = mp.retrain(fb)          # original train split + ALL feedback, from scratch
        if "reason" not in result:
            db.set_last_retrain_id(latest)
        if result.get("accepted"):
            reload_model()
    result["model_file_modified"] = time.strftime(
        "%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(mp.MODEL_PATH)))
    print("Retrain:", result, flush=True)
    return result


# weekly automatic retraining (run gunicorn with ONE worker)
scheduler = BackgroundScheduler()
scheduler.add_job(retrain_job, "interval", weeks=1)
scheduler.start()


MAX_MISSING = 5   # predictions allow up to this many blank fields (of 21)


def clean_input(data, allow_missing=False):
    """Validate request JSON -> (features, missing_fields), or raise ValueError.
    Blank fields become NaN and are imputed by the model pipeline (only if allow_missing)."""
    out, missing = {}, []
    for f in mp.NUMERIC:
        raw = data.get(f)
        if raw is None or str(raw).strip() == "":
            out[f] = np.nan
            missing.append(f)
            continue
        try:
            v = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"'{f}' must be a number")
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"'{f}' must be a number")
        lo, hi = mp.range_of(f)
        if not lo <= v <= hi:
            raise ValueError(f"'{f}' must be between {lo} and {hi}")
        out[f] = v
    for f in mp.CATEGORICAL:
        v = str(data.get(f) or "").strip()
        if not v:
            out[f] = np.nan
            missing.append(f)
        else:
            out[f] = v
    if missing and not allow_missing:
        raise ValueError("all fields are required (missing: " + ", ".join(missing) + ")")
    if len(missing) > MAX_MISSING:
        raise ValueError(f"too many blank fields ({len(missing)}); please fill in at least "
                         f"{len(mp.FEATURES) - MAX_MISSING} of {len(mp.FEATURES)}")
    return out, missing


def p_fail(features):
    df = pd.DataFrame([features])[mp.FEATURES]
    df[mp.CATEGORICAL] = df[mp.CATEGORICAL].astype(object)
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
        enc = model.named_steps["pre"].named_transformers_["cat"]
        cats = enc.named_steps["oh"].categories_
    return jsonify(numeric=mp.NUMERIC,
                   ranges={f: list(mp.range_of(f)) for f in mp.NUMERIC},
                   categorical={c: [str(v) for v in vals]
                                for c, vals in zip(mp.CATEGORICAL, cats)})


@app.post("/api/predict")
def predict():
    try:
        features, missing = clean_input(request.get_json(force=True, silent=True) or {},
                                        allow_missing=True)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    pf = p_fail(features)
    return jsonify(prediction="Fail" if pf >= 0.5 else "Pass",
                   probability_fail=round(pf, 4), probability_pass=round(1 - pf, 4),
                   missing_fields=missing)


@app.post("/api/feedback")
def feedback():
    data = request.get_json(force=True, silent=True) or {}
    try:
        features, _ = clean_input(data)   # feedback must be complete: it becomes training data
    except ValueError as e:
        return jsonify(error=str(e)), 400
    actual = str(data.get("actual_outcome", "")).strip().capitalize()
    if actual not in ("Pass", "Fail"):
        return jsonify(error="actual_outcome must be 'Pass' or 'Fail'"), 400
    db.add(features, actual, str(data.get("predicted", "")))
    return jsonify(status="saved")


@app.post("/api/retrain")  # handy for demoing the online-learning bonus
def retrain_now():
    return jsonify(retrain_job(force=request.args.get("force") == "1"))


if __name__ == "__main__":
    app.run(debug=False, port=int(os.getenv("PORT", 5000)))
