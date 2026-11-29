# Student Academic Risk Prediction

Logistic Regression model served by Flask, with a web UI and feedback-driven periodic retraining.

## Setup
```
pip install -r requirements.txt
```
1. Put your RAW dataset at `data/student_performance_prediction.csv` (not the cleaned/encoded one).
2. `python train_model.py`  (80/20 stratified split, seed 42, saves `artifacts/student_risk_model.joblib`)
3. `python app.py`  -> http://localhost:5000

The pipeline (see `model_pipeline.py`) drops final_grade, grade_category and student_id, standardizes the
14 numeric features, one-hot encodes the 7 categorical ones, and trains Logistic Regression.
Labels: Pass = 1, Fail = 0.

## API
| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Web app |
| `/api/predict` | POST | Student info -> Pass/Fail + probabilities |
| `/api/feedback` | POST | Student info + `actual_outcome` ("Pass"/"Fail") |
| `/api/options` | GET | Dropdown values from the trained encoder |
| `/api/retrain` | POST | Trigger retraining now |
| `/api/health` | GET | Health check |

Example:
```
curl -X POST localhost:5000/api/predict -H "Content-Type: application/json" \
 -d '{"age":19,"study_hours":3,"attendance":85, ...all 21 fields...}'
```

## Online learning (periodic batch retraining)
Advisors submit the *actual confirmed outcome*. Weekly (APScheduler inside the app), the
original training split + all feedback are used to train a candidate model. It is evaluated on
the fixed 20% test set and replaces the live model only if F1(Fail) is not worse by more than 0.01.
`LogisticRegression` has no `partial_fit`, hence batch retraining.

## Missing values
Predictions accept up to 5 blank fields (of 21); the pipeline fills them with the training median / most
frequent category and the API returns `missing_fields`. Feedback must be complete. Training drops rows with
missing values. If you change the pipeline, delete `artifacts/*.joblib` and run `python train_model.py` again.
